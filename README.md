# SO-101 Imitation Learning

Local ACT and Diffusion Policy baselines for picking up a blue cube and placing it in a fixed bowl.

## Prepare the dataset

Use `uv` with Python 3.12. From this checkout, with GhostPath checked out as a sibling:

```sh
uv sync --locked
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 uv run --locked python prepare_dataset.py \
  ../ghostpath/data/datasets/pick-and-place-v1 \
  ../ghostpath/data/datasets/pick-and-place-v2 \
  --holdouts 1,7,9 2,6,12
```

The split uses 34 complete episodes for training (17 per export) and 6 for validation (3 per
export). The held-out episodes span different cube placements and angles within the recorded area.
Neither policy trains or computes normalization statistics on them. The exporter checks that the
two recordings share a calibration and action schema. It keeps 0.35 s before the first substantial
command change and 0.5 s after the last substantial movement where available. Both RGB videos are
trimmed on the same 20 Hz indices as state and action, then resized to 320 × 240 without cropping.
The raw exports aren't modified. `data/blue-cube/provenance.json` maps every derived episode to its
source and original frame range.

## Train and compare

```sh
bash train_policy.sh both mps 20000 outputs/blue-cube-baselines
```

The runner trains ACT first, then Diffusion Policy, on the same data. Both are configured to
replan after 8 actions (0.4 s at 20 Hz). Diffusion uses a smaller U-Net and 10 DDIM inference steps.
Use `act` or `diffusion` in place of `both` for a single run, or `cuda` in place of `mps` on an
NVIDIA GPU. Set `BATCH_SIZE` and `NUM_WORKERS` to override the defaults of 8 and 2. The first run may
download ImageNet ResNet-18 weights from PyTorch. Hub uploads and remote tracking are disabled.
Training logs and checkpoints stay in `outputs/`, with a checkpoint every 2,000 steps.

`both` also writes `act-validation.json` and `diffusion-validation.json`. These compare the
first 8 predicted actions with held-out servo goals in joint degrees and gripper percentage points,
using the same sampled windows for both policies. The hold-position baseline repeats the measured
joint state for all 8 steps. These results can flag implausible actions, but low error on a
recording doesn't imply the robot can grasp or complete the task on its own.

To score another checkpoint:

```sh
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 uv run --locked \
  python evaluate_policy.py outputs/blue-cube-baselines/act/checkpoints/last/pretrained_model
```

## Physical evaluation (supervised)

Before enabling motor output, verify the live camera IDs and preview both views. Keep the same
calibration, joint order, 20 Hz action cadence, degrees/percent units, and 320 × 240 RGB preprocessing.
Reset the arm to the start of the trimmed data, not the parking pose. Use a controller that checks
servo goals, limits motion and tracking error, and can stop independently of the policy. Start in
the simulator where possible, and keep a physical power cutoff within reach during robot testing.
This repository's commands never connect to or move the arm.

Use the same 20–30 resets for each policy, mixing familiar placements and new positions and angles
inside the recorded area. Alternate policy order. Count a success only if the cube ends up in the
bowl without intervention. Record the first failure stage (start, approach, grasp, carry, release)
so the next demos target the places or orientations that actually need more coverage.
