#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec python -u revision_segmentation_runner_seed1024_allmodels.py "$@" --models smp_unet_resnet34 --seeds 1024 --split-seed 42 --fold-split-seed 42 --output-dir ./revision_seed1024_results/11_smp_unet_resnet34_seed1024
