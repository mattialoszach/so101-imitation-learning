# Trial Studio

Trial Studio runs a local LeRobot checkpoint and plots the policy targets alongside
the measured joint positions. Use Python 3.12 with Tk support. Check with
`uv run --locked --extra studio python -m tkinter` if the window won't open.

## Before connecting hardware

Use a checkpoint and prepared reference dataset from the **same** arm calibration
and camera setup. Studio checks `provenance.json` in the reference directory
against the saved calibration. The Hub download alone is not a ready-to-run hardware
setup; train on your own recordings for a different arm or camera layout.

Close other apps using the arm or cameras, clear the workspace, and stay by the
robot's power cutoff. Software pause and returns are not a hardware E-stop.

```sh
bash try_policy.sh --reference data/blue-cube \
  --checkpoint outputs/cube-diffusion/checkpoints/last/pretrained_model
```

Set `--workspace` and `--wrist` to the camera indices if they aren't `0` and `1`.
Use `--port`, `--robot-id` and `--calibration-dir` if the default connection or
calibration lookup doesn't fit your setup.

## Run a trial

1. Connect and check both camera previews. Choose **Episode mean** for the rest
   pose or teach one with **Release torque** and **Capture**. Support the arm
   whenever torque is off. Teach and **Capture emergency waypoint** each time you
   connect, then choose **Hold here** and verify the arm is supporting itself.
2. Click **Load checkpoint**. Start with the saved settings: eight actions per
   replan for both policies and ten denoising steps for Diffusion Policy. Put the
   arm, cube and bowl in positions covered by the demos before clicking **Play Policy**.
3. **Pause** or `Esc` asks the servos to hold their measured position. **Continue**
   replans rather than replaying old actions. **Finish / Rest** returns directly to
   rest. **Emergency Return via Waypoint** uses the taught waypoint before rest.
   Neither route checks for collisions; clear the entire sweep first.

**Auto cycle** (panel 04, off by default) watches the measured gripper for a grasp, then a
release. It treats the gripper stalling above fully closed after closing from an open peak as
a grasp, and opening about 6% past the hold level as a release. After *Rest after release*
seconds it returns to rest, waits *Replay after rest* seconds so you can reset the cube, then
restarts the policy as a new trial. **Pause** or `Esc` cancels at any point, including during
the replay countdown. A missed grasp never triggers it. Each restart starts a fresh trace, so
export the CSV before the next run begins if you need it. The thresholds in
`trial_studio/cycle.py` were tuned on the 58 blue-cube demonstrations. Re-check them on
your own gripper and object.

**Export CSV** saves the full joint trace. Below the camera previews, select
**Workspace**, **Wrist** or both, then click **Record**. You can change the folder
while paused with **Save to…**; the default is `outputs/trial-studio/recordings/`.
Recordings span pauses and returns and save as one MP4 per selected camera when
stopped, disconnected or closed.

## Training split

Both published checkpoints used three GhostPath exports, with episode `1` from the
first and episode `12` from the second held out. To follow the same split with
matching exports:

```sh
uv run --locked python prepare_dataset.py /path/to/v1 /path/to/v2 /path/to/v3 \
  --holdouts 1 12 none --output data/blue-cube-58
DATASET_ROOT=data/blue-cube-58/train \
  bash train_policy.sh diffusion mps 20000 outputs/cube-diffusion
```
