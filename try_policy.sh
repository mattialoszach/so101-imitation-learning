#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
case "${1:-}" in
  preview|trial|reset|save-return|save-clearance|save-rest|park)
    exec uv run --locked --extra robot python run_trial.py "$@"
    ;;
esac
exec uv run --locked --extra studio python -m trial_studio.gui "$@"
