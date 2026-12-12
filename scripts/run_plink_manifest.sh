#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
python "$ROOT/run_adept.py" run --config "$ROOT/config_templates/plink.template.json" --manifest-only
