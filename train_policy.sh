#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
policy=${1:-}
device=${2:-mps}
steps=${3:-20000}
output=${4:-outputs/$policy}
dataset=${DATASET_ROOT:-data/blue-cube/train}
validation=${VALIDATION_ROOT:-data/blue-cube/validation}
batch_size=${BATCH_SIZE:-8}
workers=${NUM_WORKERS:-2}

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1

if [[ "$policy" == both ]]; then
    if [[ ! -f "$dataset/meta/info.json" || ! -f "$validation/meta/info.json" || -e "$output" ]]; then
        echo 'Both dataset splits must exist and the output path must be new.' >&2
        exit 2
    fi
    mkdir -p -- "$output"
    for model in act diffusion; do
        printf 'Training %s; logs: %s/%s.log\n' "$model" "$output" "$model"
        bash "$0" "$model" "$device" "$steps" "$output/$model" > "$output/$model.log" 2>&1
        uv run --locked python evaluate_policy.py \
            "$output/$model/checkpoints/last/pretrained_model" --dataset "$validation" \
            --device "$device" > "$output/$model-validation.json" 2>> "$output/$model.log"
        printf 'Finished %s; validation: %s/%s-validation.json\n' "$model" "$output" "$model"
    done
    exit 0
fi

case "$policy" in
    act) options=(--policy.chunk_size=64 --policy.n_action_steps=8) ;;
    diffusion) options=(
        --policy.horizon=32 --policy.n_action_steps=8 --policy.drop_n_last_frames=23
        '--policy.down_dims=[128,256,512]' --policy.do_mask_loss_for_padding=true
        --policy.noise_scheduler_type=DDIM --policy.num_inference_steps=10
    ) ;;
    *) echo 'Usage: bash train_policy.sh {act|diffusion|both} [device] [steps] [output]' >&2; exit 2 ;;
esac

if [[ ! -f "$dataset/meta/info.json" || -e "$output" ]]; then
    echo 'The training dataset must exist and the output path must be new.' >&2
    exit 2
fi

exec uv run --locked lerobot-train \
    --dataset.repo_id=local/blue-cube-train --dataset.root="$dataset" \
    --dataset.video_backend=pyav --dataset.return_uint8=true \
    --policy.type="$policy" --policy.device="$device" --policy.push_to_hub=false \
    --trackio.enable=false --env_eval_freq=0 --seed=1000 \
    --batch_size="$batch_size" --num_workers="$workers" --steps="$steps" \
    --save_freq=2000 --log_freq=100 --output_dir="$output" "${options[@]}"
