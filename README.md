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

## Try the saved policies in Trial Studio

```sh
bash try_policy.sh --simulate   # Built-in demo, no robot or cameras required
bash try_policy.sh              # Real SO-101 and two cameras
```

The GUI uses Tk. If `python -m tkinter` fails in the Python 3.12 environment, install a
Python 3.12 build with Tk support. Close GhostPath and any app holding the serial port or cameras
before connecting. Select the serial port if auto-detection is ambiguous. Use `--robot-id` and
`--calibration-dir` if needed; the saved LeRobot calibration must match the training data and arm.

1. **Connect and set the return poses.** For a custom rest pose, support the arm, choose **Release
   torque**, guide it by hand, then choose **Capture**. This saves it to
   `data/blue-cube/rest_pose.json` (override with `--rest-pose`). Use **Saved** to reload it or
   **Episode mean** for the mean of the first measured positions across the training episodes.
   Manually teach and **Capture emergency waypoint** for each connection, then select **Hold here**
   and verify the arm is supporting itself. Keep supporting the arm whenever torque is off. In
   simulation, a rest pose is preselected; just capture the simulated emergency waypoint.
2. **Select and load the policy.** Choose a local ACT or Diffusion checkpoint, or browse to a
   `pretrained_model` folder. Change **Action steps** (`n_action_steps`) and device before clicking
   **Load checkpoint**. Diffusion also exposes denoising steps (`num_inference_steps`); ACT can use
   temporal ensembling with one action step. Check both camera previews, clear the workspace, and
   place the arm at the demonstrated task start before pressing **Play Policy**.
3. **Run, pause or return.** **Play Policy** starts a green RUN phase. **Pause** or **Esc** stops
   new policy commands and asks the servos to hold their measured position. **Continue** resumes
   the same clock and trace, but replans from current observations instead of replaying queued
   actions. **Finish / Rest** ends the run and starts a direct return. After pausing, **Emergency
   Return via Waypoint** goes to the taught pose first, then to rest. Returns are orange PAUSE,
   do not add trace samples, and can be resumed with **Continue Return** after a pause. Neither
   return checks for collisions; both sweeps must be clear. This is not a hardware E-stop.
4. **Inspect the trace.** Select a joint and toggle any of the five curves (all on by default).
   Dots mark new policy actions; the waypoint is Ruckig's output, the sent goal is the quantized
   command, and the encoder and tracking error show the firmware position controller's response.
   They do not expose the firmware's internal PID effort. Click the plot or drag the slider to scrub,
   use the time-window selector to zoom, or choose **Follow live**. **Export CSV** saves all samples
   and all six joints regardless of visible curves. The trace stays available after a return until
   the next new run.

LeRobot handles checkpoint processors, inference, cameras and the Feetech motor bus. Ruckig
shapes waypoints using velocity, acceleration and jerk settings at a target rate of 60 Hz; policy
actions target the training rate of 20 Hz. There is no policy time cutoff or software joint-position
clipping. Out-of-calibration policy targets are warnings; firmware protections are left untouched.
Communication failures and invalid or unencodable commands cannot be executed. The policy does
not detect success. Supervise live runs and keep physical motor power cutoff within reach.

<details>
<summary>Legacy terminal runner (existing commands)</summary>

## Try the saved policies from the terminal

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
   If a later goal in a queued prediction is too far ahead of the measured arm, the runner skips it
   and replans from fresh observations. An outlying first goal from a fresh prediction still stops
   the trial. The speed and tracking limits apply to every command.
4. **Reset:** By default, a stop holds the measured pose with torque on. Support the arm before
   switching off torque to reposition it. Reset the cube once the arm is safe, then launch the
   next trial yourself. Parking at rest doesn't move the arm to the demo start.

### Optional reset and parking

The episodes begin in the task pose, not a separately recorded parking pose. Use the median training
episode start for a repeatable reset between trials:

- `bash try_policy.sh reset` previews the return to the demo start without loading a policy or cameras.
  It uses the same start tolerance as `trial` (2.5° per arm joint and 5 gripper percentage points).
  For a longer reset, it can reverse a matching training trajectory instead of making a large
  straight move. The return waits for the motors to catch up and reports which joint stops making
  progress if it stalls. Clear the cube and bowl out of the sweep first. If no recorded starting
  pose matches, support the arm and reposition with torque off before retrying.
- `bash try_policy.sh trial diffusion --return-to-start` offers the same move after a normal finish.
  Press **Enter** when the cube lands, or wait for the timeout. **Ctrl-C** or a fault just stops and
  holds; neither starts a reset. Use `act` to test ACT instead.
- For a separate parking pose, place the arm at rest and run `bash try_policy.sh save-rest`, then
  type `SAVE`. This only reads the encoders. Use `bash try_policy.sh park` for that target, or
  `--return-to-rest` instead of `--return-to-start` in a trial. The saved pose is tied to the
  calibration and stored locally in `data/blue-cube/rest_pose.json`.

Before typing `RESET` or `PARK`, verify the gripper is empty and the whole sweep is clear. This is a
slow joint-space move, not collision avoidance. Direct moves (including parking) are limited to 65°
on any arm joint and 15 percentage points on the gripper. Keep the motor cutoff in reach.
**Ctrl-C** stops the move, and finishing holds the pose with torque on. There is no automatic restart.

Use the same 20–30 resets for each policy, mixing familiar placements and new positions and angles
inside the recorded area. Alternate policy order. Count a success only if the cube ends up in the
bowl without intervention. Record the first failure stage (start, approach, grasp, carry, release)
so the next demos target the places or orientations that actually need more coverage.

</details>
