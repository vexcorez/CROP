---
name: colab-gpu-runner
description: Prepares, validates, and executes PyTorch training and self-play notebooks on Google Colab Pro L4 or A100 GPUs while protecting compute units and Drive checkpoints. Use whenever running GPU workloads in notebooks/.
---

# Colab GPU Runner Protocol

1. **Zero-Cost CPU Dry Run:** Before connecting to a Colab GPU kernel, run the target entry point locally on CPU with `--dry-run --steps 2 --batch-size 4` to confirm clean imports, tensor shapes, and finite loss values.
2. **Thin Notebook Sync:** Verify the notebook in `notebooks/` mounts Google Drive (`/content/drive/MyDrive/crop_checkpoints/`), pulls the current `src/` commit, enables `bfloat16` mixed precision, and logs peak VRAM.
3. **Hard Wall-Clock Guardrail:** Pass `--max-wall-minutes` (typical default: 90 min on L4, 60 min on A100) so the loop saves a checkpoint cleanly and exits before idle compute burn occurs.
4. **Checkpoint & Discovery Verification:** Confirm latest `.pt` weights, `metrics.jsonl`, and any candidate hits in `data/discoveries/` are flushed to Drive before shutting down the runtime.
