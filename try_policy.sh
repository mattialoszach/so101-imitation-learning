#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
exec uv run --locked --extra robot python run_trial.py "$@"
