#!/usr/bin/env python3
"""On-demand isolated LoRA training plugin (`kern-foundry`) invoked by `turnq foundry`.

Supports three training backends behind one strict file-schema contract:
  - `mlx-lm`:   100% air-gapped Apple Silicon Metal QLoRA/LoRA training via `mlx-lm`
  - `cuda-trl`: RunPod / enterprise VPC PyTorch + PEFT LoRA training
  - `mock`:     Deterministic zero-GPU backend for CI / pipeline verification

Every completed run writes:
  - `adapters.safetensors` (or `.gguf` when converted)
  - `adapter_manifest.json` (SHA-256 integrity hash, base model, rank, trace count)
  - `train_metrics.json` (wall time, losses, backend metadata)
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

try:
    import yaml  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - pure-stdlib fallback for offline mock/CI
    yaml = None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _parse_flat_yaml(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        k, v = line.split(":", 1)
        k = k.strip()
        v = v.strip()
        if not v:
            out[k] = ""
        elif v.lower() == "true":
            out[k] = True
        elif v.lower() == "false":
            out[k] = False
        elif (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
            out[k] = v[1:-1]
        else:
            try:
                out[k] = int(v)
            except ValueError:
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
    return out


def load_recipe(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if yaml is not None:
        data = yaml.safe_load(text)
    else:
        data = _parse_flat_yaml(text)
    if not isinstance(data, dict):
        raise ValueError(f"Recipe {path} must be a YAML mapping.")
    return data


def validate_and_split_traces(
    traces_path: Path,
    work_data_dir: Path,
    *,
    max_trace_chars: int = 48_000,
    val_ratio: float = 0.15,
) -> dict[str, Any]:
    """Validate chat JSONL traces and split cleanly into MLX/TRL train/valid JSONL."""
    rows: list[dict[str, Any]] = []
    skipped_long = 0
    skipped_invalid = 0

    for raw_line in traces_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            skipped_invalid += 1
            continue
        msgs = obj.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            skipped_invalid += 1
            continue
        clean_msgs = []
        total_chars = 0
        has_assistant = False
        for m in msgs:
            role = m.get("role")
            content = m.get("content")
            if role in ("system", "user", "assistant") and isinstance(content, str) and content.strip():
                clean_msgs.append({"role": role, "content": content})
                total_chars += len(content)
                if role == "assistant":
                    has_assistant = True
        if not has_assistant or len(clean_msgs) < 2:
            skipped_invalid += 1
            continue
        if total_chars > max_trace_chars:
            skipped_long += 1
            continue
        rows.append({"messages": clean_msgs})

    if not rows:
        raise ValueError(
            f"No valid training traces found in {traces_path} "
            f"(skipped_invalid={skipped_invalid}, skipped_long={skipped_long})."
        )

    work_data_dir.mkdir(parents=True, exist_ok=True)
    if len(rows) == 1:
        train_rows = rows
        valid_rows = rows
    else:
        val_count = max(1, int(round(len(rows) * val_ratio)))
        train_rows = rows[:-val_count] or rows[:1]
        valid_rows = rows[-val_count:]

    (work_data_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n",
        encoding="utf-8",
    )
    (work_data_dir / "valid.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in valid_rows) + "\n",
        encoding="utf-8",
    )
    return {
        "valid_traces": len(rows),
        "train_traces": len(train_rows),
        "valid_split_traces": len(valid_rows),
        "skipped_invalid": skipped_invalid,
        "skipped_long": skipped_long,
    }


def _train_mlx(recipe: dict[str, Any], data_dir: Path, out_dir: Path) -> tuple[Path, dict[str, Any]]:
    mlx_cfg = out_dir / "mlx_lora_config.yaml"
    rank = int(recipe.get("rank", 32))
    alpha = int(recipe.get("alpha", rank * 2))
    mlx_cfg.write_text(
        yaml.safe_dump(
            {
                "model": str(recipe["base_model"]),
                "train": True,
                "fine_tune_type": "lora",
                "data": str(data_dir),
                "seed": int(recipe.get("seed", 42)),
                "num_layers": int(recipe.get("num_layers", 16)),
                "batch_size": int(recipe.get("batch_size", 1)),
                "iters": int(recipe.get("iters", 40)),
                "val_batches": int(recipe.get("val_batches", 4)),
                "learning_rate": float(recipe.get("learning_rate", 1e-4)),
                "steps_per_report": int(recipe.get("steps_per_report", 5)),
                "steps_per_eval": int(recipe.get("steps_per_eval", 10)),
                "max_seq_length": int(recipe.get("max_seq_length", 2048)),
                "grad_checkpoint": bool(recipe.get("grad_checkpoint", True)),
                "adapter_path": str(out_dir),
                "lora_parameters": {
                    "rank": rank,
                    "alpha": alpha,
                    "dropout": float(recipe.get("dropout", 0.0)),
                    "scale": float(recipe.get("scale", 2.0)),
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    t0 = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-m", "mlx_lm", "lora", "-c", str(mlx_cfg)],
        capture_output=True,
        text=True,
        check=False,
    )
    wall_s = round(time.monotonic() - t0, 2)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        raise RuntimeError(f"mlx_lm lora failed (exit {proc.returncode}): {combined[-800:]}")
    adapter_file = out_dir / "adapters.safetensors"
    if not adapter_file.exists():
        raise RuntimeError(f"mlx_lm lora completed but did not write {adapter_file}.")
    val_losses = [float(x) for x in re.findall(r"Val loss ([0-9.]+)", combined)]
    train_losses = [float(x) for x in re.findall(r"Train loss ([0-9.]+)", combined)]
    return adapter_file, {
        "wall_s": wall_s,
        "val_loss_start": val_losses[0] if val_losses else None,
        "val_loss_end": val_losses[-1] if val_losses else None,
        "train_loss_start": train_losses[0] if train_losses else None,
        "train_loss_end": train_losses[-1] if train_losses else None,
    }


def _train_cuda_trl(recipe: dict[str, Any], data_dir: Path, out_dir: Path) -> tuple[Path, dict[str, Any]]:
    try:
        import torch  # type: ignore[import-not-found]
        from peft import LoraConfig, get_peft_model  # type: ignore[import-not-found]
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "CUDA backend requires `kern-foundry[cuda]` (torch, transformers, peft). "
            "Install via `uv run --extra cuda` on a CUDA GPU node."
        ) from exc

    t0 = time.monotonic()
    model_id = str(recipe["base_model"])
    rank = int(recipe.get("rank", 32))
    alpha = int(recipe.get("alpha", rank * 2))
    lr = float(recipe.get("learning_rate", 3e-6))
    iters = int(recipe.get("iters", 40))
    max_seq = int(recipe.get("max_seq_length", 4096))

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")
    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        target_modules=recipe.get(
            "target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
        lora_dropout=float(recipe.get("dropout", 0.0)),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    train_rows = [json.loads(ln) for ln in (data_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    losses: list[float] = []
    for step in range(iters):
        row = train_rows[step % len(train_rows)]
        text = tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
        enc = tok(text, return_tensors="pt", truncation=True, max_length=max_seq).to(model.device)
        out = model(**enc, labels=enc["input_ids"])
        loss = out.loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(float(loss.detach().cpu()))

    model.save_pretrained(str(out_dir))
    adapter_file = out_dir / "adapter_model.safetensors"
    if not adapter_file.exists():
        raise RuntimeError(f"PEFT save_pretrained did not produce {adapter_file}.")
    return adapter_file, {
        "wall_s": round(time.monotonic() - t0, 2),
        "train_loss_start": round(losses[0], 4) if losses else None,
        "train_loss_end": round(losses[-1], 4) if losses else None,
    }


def _train_mock(recipe: dict[str, Any], data_dir: Path, out_dir: Path) -> tuple[Path, dict[str, Any]]:
    """Deterministic zero-GPU mock trainer that writes a valid GGUF-headered stub for CI tests."""
    t0 = time.monotonic()
    adapter_file = out_dir / "adapter.gguf"
    payload = json.dumps(
        {
            "mock_adapter": True,
            "base_model": recipe.get("base_model"),
            "rank": recipe.get("rank", 32),
            "train_lines": len((data_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()),
        },
        sort_keys=True,
    ).encode("utf-8")
    # Prefix with valid GGUF magic bytes so TurnQ's GGUF registration validator accepts it in CI tests.
    adapter_file.write_bytes(b"GGUF" + payload)
    return adapter_file, {
        "wall_s": round(time.monotonic() - t0, 3),
        "train_loss_start": 1.42,
        "train_loss_end": 0.68,
        "val_loss_start": 1.48,
        "val_loss_end": 0.74,
    }


def cmd_train(args: argparse.Namespace) -> int:
    recipe_path = Path(args.recipe).resolve()
    traces_path = Path(args.traces).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    recipe = load_recipe(recipe_path)
    backend = (args.backend or recipe.get("backend") or "mlx-lm").strip().lower()
    max_chars = int(recipe.get("max_trace_chars", 48_000))
    ds_stats = validate_and_split_traces(traces_path, out_dir / "data", max_trace_chars=max_chars)

    if args.dry_run:
        res = {
            "ok": True,
            "dry_run": True,
            "backend": backend,
            "base_model": recipe.get("base_model"),
            "dataset": ds_stats,
        }
        print(json.dumps(res, indent=2))
        return 0

    if backend == "mlx-lm":
        adapter_file, metrics = _train_mlx(recipe, out_dir / "data", out_dir)
    elif backend == "cuda-trl":
        adapter_file, metrics = _train_cuda_trl(recipe, out_dir / "data", out_dir)
    elif backend == "mock":
        adapter_file, metrics = _train_mock(recipe, out_dir / "data", out_dir)
    else:
        raise ValueError(f"Unsupported foundry backend: {backend!r} (expected mlx-lm, cuda-trl, or mock).")

    digest = sha256_file(adapter_file)
    manifest = {
        "schema_version": 1,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z"),
        "backend": backend,
        "base_model": str(recipe.get("base_model") or ""),
        "rank": int(recipe.get("rank", 32)),
        "adapter_file": adapter_file.name,
        "adapter_path": str(adapter_file),
        "adapter_sha256": digest,
        "adapter_bytes": adapter_file.stat().st_size,
        "trace_count": ds_stats["valid_traces"],
        "train_traces": ds_stats["train_traces"],
        "valid_traces": ds_stats["valid_split_traces"],
        "license_provenance": str(recipe.get("license_provenance", "apache-2.0")),
    }
    (out_dir / "adapter_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out_dir / "train_metrics.json").write_text(
        json.dumps({"dataset": ds_stats, "metrics": metrics}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"ok": True, "manifest": manifest, "metrics": metrics}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="kern-foundry", description="TurnQ isolated LoRA training plugin")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Train a verified VELM LoRA adapter from traces.jsonl")
    p_train.add_argument("--recipe", required=True, help="Path to foundry.yaml")
    p_train.add_argument("--traces", required=True, help="Path to verified traces.jsonl")
    p_train.add_argument("--out", required=True, help="Output directory for adapter and manifest")
    p_train.add_argument("--backend", default="", help="Override backend (mlx-lm|cuda-trl|mock)")
    p_train.add_argument("--dry-run", action="store_true", help="Validate recipe & traces without training")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "train":
            return cmd_train(args)
        return 2
    except Exception as exc:  # noqa: BLE001
        print(f"kern-foundry error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
