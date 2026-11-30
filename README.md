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

The standalone test runner uses LeRobot directly. It does not require a GhostPath checkout or app.
Close any other app using the follower's serial port or either camera. From this repo:

```sh
bash try_policy.sh preview diffusion
bash try_policy.sh trial diffusion
```

Use `act` in place of `diffusion` for the other model. The defaults are the saved 20,000-step
checkpoints, calibration ID `my_awesome_follower_arm`, workspace camera `0`, and wrist camera `1`.
If auto-detection is ambiguous, use `--port`; if the views are wrong, use `--workspace` and `--wrist`.

1. **Preview:** In `preview`, the runner only reads the arm and cameras. It prints measured
   angles, the demo start, and the first predicted goal. Inspect `outputs/policy-test/workspace.jpg`
   and `outputs/policy-test/wrist.jpg` to verify camera mapping and framing.
2. **Position:** Start at the printed demo pose, not the rest/parking pose. When moving the
   arm by hand, support it and make sure torque is off first. Don't push against active servos.
   Set the cube and bowl before commanding motion.
3. **Trial:** Clear the workspace, stay with the arm, and keep the physical motor-power cutoff
   within reach. `trial` repeats the read-only checks and won't move until you type `RUN`.
   Press **Ctrl-C** as soon as the cube lands in the bowl, or if something goes wrong. The
   runner also stops after 30 seconds (`--seconds` can shorten it). The policy does not detect success.
   Small predictions past a nearby calibrated endpoint are clipped and reported. Large overshoots
   abort the trial; commanded positions never exceed the calibrated range.
4. **Reset:** A normal stop holds the measured pose with torque on. There is no automatic return
   or restart. Support the arm before switching off torque to reposition it. Reset the cube once
   the arm is safe, then launch the next trial yourself.

Use the same 20–30 resets for each policy, mixing familiar placements and new positions and angles
inside the recorded area. Alternate policy order. Count a success only if the cube ends up in the
bowl without intervention. Record the first failure stage (start, approach, grasp, carry, release)
so the next demos target the places or orientations that actually need more coverage.
