#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec python "revision_segmentation_runner_seed123_allmodels.py" --models smp_deeplabv3plus_resnet50 --seeds 123 --split-seed 42 --fold-split-seed 42 --output-dir ./revision_seed123_results "$@"
