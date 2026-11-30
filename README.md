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

## Try the saved policies

With a sibling GhostPath checkout that supports policy trials, stop any other GhostPath instance
before launching. Open GhostPath at `localhost:8765` and look for **Try a trained policy** after
connecting. These commands load the two saved 20,000-step, 34-demo checkpoints:

```sh
bash try_policy.sh sim      # Simulator only for policy motion
bash try_policy.sh preview  # SO-101 cameras and inference, no policy motor output
bash try_policy.sh trial    # Opt in to supervised SO-101 policy motion
```

1. Start with `sim` to learn the controls; the synthetic views don't test blue-cube success.
2. In `preview`, connect the calibrated SO-101 and select the same camera IDs and framing as in
   training: `workspace` and `wrist`, both enabled for recording at 640 × 480. Leave torque off
   if it is already off. Select a model and click **No-motion preview**. Open **Predicted first
   goal** to inspect the six commands and inference time. Retry if the first pass is still warming up.
3. In `trial`, clear the whole workspace, keep motor-power cutoff within reach and stay at the
   controls. Set the cube and bowl. With torque on, use **Select demo start**, then separately
   confirm **Return to start** if needed. The parking/rest pose is not the demonstrated task start.
4. Click **No-motion preview**, then **Run one trial** and confirm. Use **Stop & hold** when the
   cube lands in the bowl. Use **Stop motion** or **Esc** if anything looks wrong; use the physical
   cutoff if needed. A 30-second timeout ends the trial, not a learned completion signal.
5. The controller holds after a normal stop or timeout. It never auto-returns or starts another
   trial. Once the arm is safe, reset the cube by hand, confirm the arm's return to the task start,
   and run a new preview before the next trial.

Use the same 20–30 resets for each policy, mixing familiar placements and new positions and angles
inside the recorded area. Alternate policy order. Count a success only if the cube ends up in the
bowl without intervention. Record the first failure stage (start, approach, grasp, carry, release)
so the next demos target the places or orientations that actually need more coverage.
