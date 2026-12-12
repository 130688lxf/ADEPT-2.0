#!/usr/bin/env bash
set -euo pipefail

# Run exactly one model for training seed 42.
# Keep one active training process per RTX 4090.
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

RUNNER="$ROOT/revision_segmentation_runner_seed42_allmodels.py"
OUT="$ROOT/revision_seed42_runs/04_unet_mamba_seed42"

if [[ ! -f "$RUNNER" ]]; then
  echo "ERROR: runner not found: $RUNNER" >&2
  exit 2
fi

if ! python -c 'import torch; assert torch.cuda.is_available()' >/dev/null 2>&1; then
  echo "ERROR: CUDA unavailable. Activate the torch environment first." >&2
  exit 3
fi

mkdir -p "$OUT"
echo "Model key: unet_mamba"
echo "Training seed: 42"
echo "DataLoader workers: 4"
echo "Output: $OUT"

exec python "$RUNNER" \
  --models "unet_mamba" \
  --seeds 42 \
  --num-workers 4 \
  --batch-size 2 \
  --eval-batch-size 1 \
  --image-size 512 688 \
  --folds 5 \
  --split-seed 42 \
  --fold-split-seed 42 \
  --output-dir "$OUT" \
  "$@"
