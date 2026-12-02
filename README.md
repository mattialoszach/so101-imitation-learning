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
recordings share a calibration and action schema. It keeps 0.35 s before the first substantial
command change and 0.5 s after the last substantial movement where available. Both RGB videos are
trimmed on the same 20 Hz indices as state and action, then resized to 320 × 240 without cropping.
The raw exports aren't modified. `data/blue-cube/provenance.json` maps every derived episode to its
source and original frame range.

To include all 20 recordings from the third export and keep the original six held-out episodes:

```sh
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 uv run --locked python prepare_dataset.py \
  ../ghostpath/data/datasets/pick-and-place-v1 \
  ../ghostpath/data/datasets/pick-and-place-v2 \
  ../ghostpath/data/datasets/pick-and-place-v3 \
  --holdouts 1,7,9 2,6,12 none --output data/blue-cube-54
```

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

For a fresh Diffusion comparison using the expanded 54-episode training split:

```sh
DATASET_ROOT=data/blue-cube-54/train bash train_policy.sh diffusion mps 20000 outputs/blue-cube-54-diffusion
```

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
2. **Select and load the policy.** Choose the model type, then a checkpoint, or browse to a
   `pretrained_model` folder to select both automatically. Real mode defaults to Diffusion and
   prefers the baseline's `last` checkpoint. Start with the checkpoint settings: for the Diffusion
   baseline that's 8 **Actions per chunk** (`n_action_steps`, 0.4 s at 20 Hz), 10 **Denoising steps**
   (`num_inference_steps`, DDIM iterations per prediction), and `mps` on this Mac. ACT shows its
   own temporal-ensemble setting instead, which requires one action step. Click **Load checkpoint**,
   check both camera previews, and place the arm at the demonstrated task start before playing.
   **Actions per chunk** is how often the policy replans: after that many 20 Hz action periods,
   the next fresh camera observation starts a new prediction. It must leave predicted steps
   beyond the replanning point (at most 30 for the Diffusion baseline).
3. **Run, pause or return.** **Play Policy** starts a green RUN phase. **Pause** or **Esc** stops
   new policy commands and asks the servos to hold their measured position. **Continue** resumes
   the same clock and trace, but replans from current observations instead of replaying queued
   actions. **Finish / Rest** ends the run and starts a direct return. After pausing, **Emergency
   Return via Waypoint** goes to the taught pose first, then to rest. Returns are orange PAUSE,
   do not add trace samples, and can be resumed with **Continue Return** after a pause. Neither
   return checks for collisions; both sweeps must be clear. This is not a hardware E-stop.
4. **Inspect the trace.** Select a joint and toggle curves. Enable **Raw policy target** to
   compare the active plan's own action against the blended control target.
   Dots mark where the active plan crosses a predicted action. The control target is the blended
   plan at that tick; the waypoint is the same target after the safety speed limit, the sent goal
   is the quantized command, and the encoder and tracking error show the firmware position
   controller's response. They do not expose the firmware's internal PID effort. **Chunk
   markers** show when inference finishes (triangle) and when that plan takes over (dot and
   vertical line); shading marks the handoff blend. Click the plot or drag the slider to scrub;
   use the **2 s** window to inspect a handoff, or choose **Follow live**. **Export CSV** saves all samples
   and all six joints regardless of visible curves. The trace stays available after a return until
   the next new run. `new_policy_chunk` marks each takeover; `chunk_start_offset_steps` (fractional)
   and `chunk_observation_age_ms` give how far the plan's clock had advanced since its
   observation, not the individual cameras' capture ages. `chunk_blend_steps` is the blend length
   in action periods; `*.raw_desired` is the active plan's unblended target and `*.desired` the
   blended control target. `*.overlap_desired` is the replaced plan's target during the blend, and
   `chunk_new_weight` the share of the new plan for arm joints (the gripper always uses the new
   plan). Match `ready_chunk_id` at `chunk_ready_seconds` to `active_chunk_id` at
   `chunk_takeover_seconds` to measure pickup delay. `chunk_inference_ms` is worker inference time,
   `chunk_action_step` is one-based, and `waiting_for_chunk` flags when the plan has run past its
   last predicted action. `align_chunk_timing` and `blend_chunk_handoffs` are always 1 and are
   kept so older exports compare column for column.

### How policy actions reach the servos

Every recorded action is the goal GhostPath streamed at the same tick it read the measured state,
with the servo firmware limiting motion to 50 °/s and 170 °/s² (gripper 48 %/s). The policy learned
how far the measured state trails its actions under exactly that response. Trial Studio therefore:

- writes the same firmware `Goal_Speed`, `Acceleration` and `Goal_Time` profile on connect, and caps
  the gripper `Torque_Limit` at 500 as GhostPath did. Other tools leave different values in these
  registers, which changes how far the arm lags. PID gains are not changed.
- treats each predicted chunk as a plan on its own clock: action *k* is the goal for the
  observation time plus *k* × 50 ms. At 60 Hz it sends the plan interpolated at the current time,
  so no extra lag is added and skipped steps never need rounding.
- takes over a new plan as soon as inference returns, blending arm joints from the previous plan
  over four action periods (0.2 s) with a smoothstep; the gripper switches immediately.
- limits the streamed goal to 90 °/s (gripper 90 %/s) as a guard against an implausible jump.
- pauses if a prediction returns too late to leave a full chunk, and holds the last predicted
  action while waiting for a late one.

Before this, each 20 Hz action was handed to Ruckig as a target to stop at, which added roughly
150–230 ms of lag on top of the servo. The arm then trailed the policy by about twice what it saw
in training. Each new chunk started from the lagging measured pose, behind the previous plan, so
every handoff pulled the target back and the arm swung back and forth at about 1–1.5 Hz.

Ruckig still shapes the returns to the waypoint and rest pose (25 °/s, 90 °/s², 500 °/s³), starting
from the run's current velocity when **Finish / Rest** interrupts a run. LeRobot handles checkpoint
processors, inference, cameras and the Feetech motor bus. There is no policy time cutoff or
software joint-position clipping. Out-of-calibration policy targets are warnings. Communication
failures and invalid or unencodable commands cannot be executed. The policy does not detect
success. Supervise live runs and keep physical motor power cutoff within reach.

<details>
<summary>Legacy terminal runner (existing commands)</summary>

## Try the saved policies from the terminal

The standalone runner does not need GhostPath. Close any app using the robot or cameras. From
this repo, in a terminal where you can respond to prompts:

```sh
bash try_policy.sh trial act
```

1. **Position:** The runner loads ACT and checks both cameras before asking you to move. Set the
   cube and bowl as in the demos: the cube starts in front of the gripper, visible in both cameras,
   not behind the open jaws. If the arm is outside the demo start, the runner shows live joint
   corrections. If the motors are holding, fully support the arm before typing `RELEASE`; this
   turns torque off. Keep supporting the arm, guide it until `READY`, and press **Enter**.
2. **Confirm:** Inspect `outputs/policy-test/workspace.jpg` and `outputs/policy-test/wrist.jpg`.
   Make sure both views and the scene are correct, stay with the arm, and keep the physical
   motor-power cutoff in reach. Type `RUN` to start, or press **Enter** to cancel.
3. **Stop:** Press **Enter** when the cube lands, or **Ctrl-C** immediately if anything goes wrong.
   The policy does not detect success. There is no preset timeout; use `--seconds` for an optional
   limit up to 120 seconds. The arm holds the measured pose with torque on when the trial ends.
   Run the same command again to set up the next trial; no saved route or separate reset is required.

Run `bash try_policy.sh preview act` to check both cameras, the measured and target joints, and the
first prediction without motor commands. Use `diffusion` in either command to select the other model.
Defaults are the 20,000-step checkpoint, calibration ID `my_awesome_follower_arm`, workspace camera
`0`, and wrist camera `1`. Override them with `--checkpoint`, `--robot-id`, `--workspace`, or `--wrist`.
Use `--port` if the serial port is ambiguous.

The runner starts inference before the current action chunk runs out and sends the time-aligned
policy goals directly, without blending, per-tick lead limits, elbow correction, or rejection based
on how far the prediction is from the measured arm. The calibrated position bounds and the servo
speed and acceleration limits still apply. Hardware and timing faults stop the trial; there is no
software stop based solely on position lag. Stay with the arm and stop it if it gets stuck. The
runner saves up to the last 120 seconds of measured poses, policy proposals, and sent goals to
`outputs/policy-test/act-last-rollout.json` (or `diffusion-last-rollout.json`), including on faults.

### Taught return with the bowl in place

Use the same command for setup, the trial, and the reset:

```sh
bash try_policy.sh trial act --auto-return
```

Before and after the trial, the runner prefers a matching taught lift. Without a match, it plans
a slow reset and waits for `SWEEP-CLEAR` after you remove the cube and bowl. No route needs to be
taught to use that fallback. A timeout holds and requires confirmation; **Ctrl-C** or a fault never
starts a return. Use plain `trial act` if you want to guide the arm to the start by hand instead.

1. At the usual end-of-trial pose, empty the gripper, leave the bowl fixed, and support the arm.
   Run `bash try_policy.sh save-return`.
   Type `TEACH` only when the arm is supported. This releases torque and leaves it off. Keep
   supporting the arm even if you cancel or recording fails.
2. Guide the arm slowly up along a path with generous clearance. When all links are well clear of
   the bowl and table, press **Enter** to mark that pose. Then guide it along the full clear path to
   the printed demo start. Use the live joint offsets to line it up and press **Enter** to save.
3. On the next trial with `--auto-return`, press **Enter** when it's ready to lift, or run
   `bash try_policy.sh reset` and type `RETURN` to replay separately. Watch the first replay from
   start to finish with the motor-power cutoff in reach. The arm checks that it has reached the
   taught clearance pose before following the second leg.

Only replay in the unchanged scene with an empty gripper and clear route. This checks joint
tracking, not physical clearance or obstacles. The runner can join the closest point on the taught
lift within 1° per arm joint and 1.5 gripper percentage points. If nothing matches, it won't guess
a path around the bowl. The route is stored in `data/blue-cube/return_path.json` for this calibration.

### Cleared-sweep reset to the demo start

The episodes begin in the task pose, not a separately recorded parking pose. Use the median training
episode start for a repeatable reset between trials:

- Run `bash try_policy.sh save-clearance` once to save a raised pose with the whole arm clear of
  the work area. If the motors are holding, fully support the arm before typing `RELEASE` to
  guide it by hand. At the raised pose, type `SAVE`. If released, torque stays off. The saved
  pose is tied to the calibration in `data/blue-cube/clearance_pose.json`.
- `bash try_policy.sh reset` checks the demo start without loading a policy. With no taught route
  or `--clear-sweep`, it does not command motion. It uses the same start tolerance as `trial`
  (2.5° per arm joint and 5 gripper percentage points).
  Only after removing the cube and bowl, use `bash try_policy.sh reset --clear-sweep`, check the
  path preview, and type `SWEEP-CLEAR` to confirm a powered return. The runner can move to the
  saved waypoint from different starting poses, verify the waypoint, then ease back to the start.
  Each leg must be within 65° per arm joint. The waypoint is not a vertical Cartesian lift: clear
  and supervise both sweeps, including around the table.
- Without an eligible waypoint, the runner uses a short direct move or reverses a matching demo.
  If no demo matches, it can reverse the measured path of a recent trial whose endpoint still
  matches the arm. It eases into and out of the move, rounds recorded corners, and stops if a
  joint stalls. If none of those paths are available, support the arm and reposition with torque off.
- `--reset` checks the demo start before a trial; `--return-to-start` offers a return after a normal
  finish. Without a taught path, they only move after an explicit `--clear-sweep` opt-in and a
  fresh `SWEEP-CLEAR` confirmation. **Ctrl-C** or a fault only stops and holds.
Before typing `SWEEP-CLEAR`, remove the cube and bowl, empty the gripper, and verify the whole
sweep is clear. This is a slow joint-space move, not collision avoidance. A single direct move
without a waypoint is limited to 65° per arm joint and 15 gripper percentage points. Keep the
motor cutoff in reach. A successful reset keeps the verified servo goals with torque on;
**Ctrl-C** or a fault holds the measured pose instead. There is no automatic restart.

### Park at rest

- `bash try_policy.sh park` previews the default rest pose: the per-joint median of the first
  measured positions in the training episodes. This is the same target used for the demo start;
  no saved pose file is needed.
- `bash try_policy.sh park --clear-sweep` offers a direct park from the powered hold.
  Empty the gripper, remove the cube and bowl, and confirm the entire sweep with `SWEEP-CLEAR`.
  Add `--return-to-rest --clear-sweep` to `trial act` to get the same confirmation after a trial.
- Like GhostPath, parking uses one coordinated, servo-profiled move from the existing holding
  goal, rather than streaming a series of waypoints. It verifies a stable rest and leaves torque
  on. Bounded shoulder and elbow correction is used only if needed after the move.
- To use a different rest pose, pass `--rest-pose PATH`. `bash try_policy.sh save-rest` only reads
  the encoders and writes a custom pose to `data/blue-cube/rest_pose.json` by default.

Use the same 20–30 resets for each policy, mixing familiar placements and new positions and angles
inside the recorded area. Alternate policy order. Count a success only if the cube ends up in the
bowl without intervention. Record the first failure stage (start, approach, grasp, carry, release)
so the next demos target the places or orientations that actually need more coverage.

</details>
