#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ghostpath="${GHOSTPATH_ROOT:-$root/../ghostpath}"
mode="${1:-sim}"
port="${2:-8765}"
if [[ $# -gt 2 || ! "$port" =~ ^[0-9]+$ ]]; then
    printf 'Usage: bash try_policy.sh [sim|preview|trial] [port]\n' >&2
    exit 2
fi

case "$mode" in
    sim) set -- --policies --policy-motion simulation ;;
    preview) set -- --hardware --policies ;;
    trial) set -- --hardware --policies --policy-motion so101 ;;
    *) printf 'Usage: bash try_policy.sh [sim|preview|trial] [port]\n' >&2; exit 2 ;;
esac

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTORCH_ENABLE_MPS_FALLBACK="${PYTORCH_ENABLE_MPS_FALLBACK:-1}"

baselines="$root/outputs/blue-cube-baselines"
exec "$ghostpath/start.sh" "$@" --port "$port" \
    --policy-data "$root/data/blue-cube" \
    --policy-checkpoint "$baselines/act/checkpoints/020000/pretrained_model" \
    --policy-checkpoint "$baselines/diffusion/checkpoints/020000/pretrained_model"
