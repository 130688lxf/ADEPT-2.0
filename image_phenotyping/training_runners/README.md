# Segmentation Training Runners

The final seed-42 and seed-123 runners were copied from the 2026-12-12 image-segmentation handoff archive. The seed-1024 runner and its 13 model launchers were copied from the same handoff archive.

- `seed42/`: final all-model runner plus the retained seed-42 Mamba launcher.
- `seed123/`: final all-model runner and 13 model-specific launchers.
- `seed1024/`: final all-model runner and 13 model-specific launchers.

These are research training runners, not a one-click end-user training service. They require the original training data, reference masks, compatible PyTorch/CUDA/Mamba packages, and sufficient GPU resources. Those data and model weights are not included.
