# Local KERN / VELM Workflow & Patch Verification

TurnQ supports one-command local model installation (`turnq install kern@27B`), adapter-aware KV prefix caching, quantized KV cache, lossless speculative decoding, built-in workspace coding tools, workspace file-based LoRA routing, and deterministic best-of-`k` patch verification (`turnq verify`).

## One-command model & adapter installation

```sh
# List built-in KERN models and VELM LoRA adapters
turnq install --list

# Download and register KERN-27B (16.7 GB Q4_K_M, 128K ctx, q8_0 KV, ngram-simple, coding_tools)
turnq install kern@27B

# Or install the 13.0 GB Q3_K_M build / compact KERN-14B / VELM LoRA experts
turnq install kern@27B --quant Q3_K_M
turnq install kern@14B
turnq install kern@27B:nextjs16

# Register an air-gapped or locally built GGUF directly with SHA-256 verification
turnq install kern@27B --from-file ./KERN-27B-Q4_K_M.gguf
```

## Recommended managed `llama.cpp` configuration

```toml
schema = 1
default_profile = "kern-27b"

[profiles.kern-27b]
provider = "llama.cpp"
engine = "llama-server"
model = "kern-27b"
context_tokens = 131072
max_output_tokens = 8192
tools = true
coding_tools = true
max_tool_output_bytes = 16384
max_steps = 40

# Managed llama-server tuning for 32 GB+ developer laptops
cache_prompt = true          # Adapter-aware KV reuse (flushes cleanly on LoRA switch)
kv_cache_type = "q8_0"       # Keeps 128K KV cache compact (~22 GB total working RAM)
reasoning = "off"            # Passes --reasoning off --reasoning-budget 0 --no-reasoning-preserve
spec_type = "ngram-simple"   # Lossless speculative speedup with zero extra draft RAM
spec_draft_n_max = 16
adapters = ["nextjs16", "polyglot-py"]

[profiles.kern-27b.lora_routing]
default = "off"
model_select = true

[[profiles.kern-27b.lora_routing.rules]]
files = ["next.config.*"]
adapter = "nextjs16"
scale = 1.0

[[profiles.kern-27b.lora_routing.rules]]
files = ["pyproject.toml", "setup.py"]
adapter = "polyglot-py"
scale = 1.0

[models.kern-27b]
file = "KERN-27B-Q4_K_M.gguf"

[adapters.nextjs16]
file = "KERN-27B-mod-nextjs16.gguf"
base = "kern-27b"

[adapters.polyglot-py]
file = "KERN-27B-mod-polyglot-py.gguf"
base = "kern-27b"
```

## Managed engine options

| Option | Values | Effect on `llama-server` |
| --- | --- | --- |
| `cache_prompt` | `true` (default) / `false` | Keeps KV prefix cache enabled and automatically flushes (`cache_prompt: false`) on startup or whenever the active LoRA adapter/scale changes. Set `false` to pass `--no-cache-prompt`. |
| `kv_cache_type` | `f16`, `bf16`, `q8_0`, `q4_0`, `q4_1`, `iq4_nl`, `q5_0`, `q5_1` | Passes `--cache-type-k <type> --cache-type-v <type>`. |
| `reasoning` | `off`, `on`, `auto` | `off` passes `--reasoning off --reasoning-budget 0 --no-reasoning-preserve` to keep prefix cache reuse intact. |
| `spec_type` | `ngram-simple`, `ngram-cache`, `ngram-mod`, `ngram-map-k`, `ngram-map-k4v` | Passes `--spec-type <type> --spec-draft-n-max <N>` (default `16`). |
| `extra_args` | array of strings (max 32) | Passes additional safe flags to `llama-server` without overriding TurnQ's loopback binding, authentication, or LoRA flags. |

## Built-in coding tools (`coding_tools = true`)

When `coding_tools = true` is set on a profile, TurnQ exposes a workspace-confined toolset with head+tail output truncation (`max_tool_output_bytes`, default `16384`):

- **Read-only (`Plan` and `Build` modes):** `read_file`, `glob_files`, `grep_files`
- **Mutating (`Build` mode only):** `edit_file`, `write_file`, `run_command`

## Best-of-`k` verification (`turnq verify`)

```sh
turnq verify \
  --profile kern-27b \
  --k 4 \
  --check "npx tsc --noEmit" \
  --check "npm test" \
  "Fix the cache invalidation race in src/router.ts"
```

1. Spawns `k` isolated temporary `git worktree` sandboxes (cleaned up automatically).
2. Runs the model with `coding_tools` inside each worktree using distinct seeds.
3. Applies deterministic `cand_gate`: rejects empty diffs, test-file modifications (unless `--allow-test-edits` is passed), and failing `--check` commands, then deduplicates identical diffs.
4. Ranks unique surviving candidates using the same local model weights in both `A/B` and `B/A` orders (`temperature = 0.0`) to cancel position bias, breaking ties by minimal diff size.
5. Prints the scorecard and winning diff (pass `--apply` to apply the winner to your working tree, or `--jsonl` for machine-readable JSON output).
