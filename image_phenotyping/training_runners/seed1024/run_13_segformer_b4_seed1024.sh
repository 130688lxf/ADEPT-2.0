#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ -z "${SEGFORMER_MODEL_DIR:-}" ]]; then
  for d in "$PWD/pretrained_models/segformer-b4-finetuned-ade-512-512" "$PWD/../ADEPT_seed123_with_shell_scripts/pretrained_models/segformer-b4-finetuned-ade-512-512"; do
    if [[ -f "$d/config.json" && ( -f "$d/pytorch_model.bin" || -f "$d/model.safetensors" ) ]]; then
      export SEGFORMER_MODEL_DIR="$d"
      break
    fi
  done
fi
exec python -u revision_segmentation_runner_seed1024_allmodels.py "$@" --models segformer_b4 --seeds 1024 --split-seed 42 --fold-split-seed 42 --output-dir ./revision_seed1024_results/13_segformer_b4_seed1024
