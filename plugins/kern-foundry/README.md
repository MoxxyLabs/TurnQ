# kern-foundry (TurnQ On-Demand Training Plugin)

Isolated Python plugin fetched on demand by `turnq foundry` (via `uv` or an offline air-gapped archive).

## Backends
- `mlx-lm`: 100% air-gapped Apple Silicon Metal QLoRA/LoRA (`uv run --extra mlx`)
- `cuda-trl`: RunPod / enterprise VPC PyTorch + PEFT LoRA (`uv run --extra cuda`)
- `mock`: Zero-GPU deterministic backend for CI verification
