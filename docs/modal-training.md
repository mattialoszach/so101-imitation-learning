# Resume ACT training on Modal

This optional workflow resumes a LeRobot ACT training run on one NVIDIA L4.
Bring your own prepared training split and a full ACT checkpoint created with
this repository's LeRobot version. The launcher uses `uv.lock` and switches the
saved policy to CUDA. Training uses the uploaded files without fetching the
dataset, checkpoint, or initial backbone weights from the internet.

## 1. Set up Modal

Run the commands from the repository root:

```sh
uv tool install --python 3.12 modal
modal setup
export SO101_MODAL_VOLUME=so101-act-training
modal volume create --version=2 "$SO101_MODAL_VOLUME"
```

Check your workspace's usage and spend limit before launching. Use a separate
Volume name for each independent run, and keep `SO101_MODAL_VOLUME` set in
shells where you run the launcher or access the Volume.

## 2. Upload the inputs once

Replace the local paths below with yours. Use the actual numbered checkpoint
directory, not the `last` symlink; `002000` is an example.

```sh
modal volume put "$SO101_MODAL_VOLUME" /path/to/train /train
modal volume put "$SO101_MODAL_VOLUME" \
  /path/to/run/checkpoints/002000 /act/checkpoints/002000
```

Upload the whole training split, including its videos, and both
`pretrained_model/` and `training_state/` from the checkpoint. You can keep your
validation split local.

## 3. Smoke-test, then train

```sh
modal run modal_train.py --seed-checkpoint 002000 --steps 2100
```

`--steps` is the **total** step count, so this example performs 100 updates.
Check for an NVIDIA L4 in the log and a saved checkpoint at step 2,100 before
starting the full run:

```sh
modal run --detach modal_train.py --steps 10000
```

Subsequent runs resume from `checkpoints/last` when it exists. The save interval
comes from the checkpoint config. The detached job keeps running if you close
your terminal. Use `modal app list` to find the app ID, then
`modal app logs -f APP_ID` to follow it or `modal app stop APP_ID` to stop it.
If interrupted, rerun the command to continue from the last saved checkpoint.
Don't run two training jobs against the same Volume at once.

## 4. Download the result

```sh
mkdir -p outputs/modal-act/checkpoints
modal volume get "$SO101_MODAL_VOLUME" /act/checkpoints/010000 \
  outputs/modal-act/checkpoints
```

To download only the files needed for inference, get `pretrained_model/`
instead of the full numbered checkpoint.
