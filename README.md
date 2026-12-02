# SO-101 cube pick and place

I trained an SO-101 arm to pick up a blue cube and drop it into a bowl using
[Diffusion Policy](https://diffusion-policy.cs.columbia.edu/) and LeRobot. The policy
uses two cameras and the arm's joint positions. I trained it on 58 demos and kept
two aside for validation.

![SO-101 picking up a blue cube and dropping it into a bowl](assets/demo.gif)

*Workspace camera at 4× speed.*

## Try it

With `uv` and Python 3.12 with Tk support, open Trial Studio without a robot:

```sh
bash try_policy.sh --simulate
```

The built-in demo moves a mock arm; it doesn't simulate grasping. To load the
[trained checkpoint](https://huggingface.co/0xMattia/so101-cube-diffusion) instead:

```sh
uv run --locked --extra studio hf download 0xMattia/so101-cube-diffusion \
  --local-dir outputs/so101-cube-diffusion
bash try_policy.sh --simulate --checkpoint outputs/so101-cube-diffusion
```

If you change **Device** (for example, to `cpu`), click **Load checkpoint** again.
For real hardware, see the [Trial Studio guide](docs/trial-studio.md). The checkpoint
is for the camera positions, arm calibration and workspace it was trained on.

## Train on your own demos

The original recordings aren't included. To train from a compatible GhostPath
export, choose which episodes to hold out and run:

```sh
uv run --locked python prepare_dataset.py /path/to/export --holdouts 1,12
bash train_policy.sh diffusion mps 20000 outputs/cube-diffusion
```

Use `cuda` for an NVIDIA GPU. The scripts keep the prepared data and checkpoints
under `data/` and `outputs/`.
