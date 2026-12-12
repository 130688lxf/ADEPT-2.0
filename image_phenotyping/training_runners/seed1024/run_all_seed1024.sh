#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
for job in run_[0-9][0-9]_*_seed1024.sh; do
  echo "========== $job =========="
  bash "$job" "$@"
done
