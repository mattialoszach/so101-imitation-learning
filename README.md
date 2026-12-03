# SO-101 cube pick and place

I trained an SO-101 arm to pick up a blue cube and drop it into a bowl using
[ACT (Action Chunking with Transformers)](https://arxiv.org/abs/2304.13705) and
[Diffusion Policy](https://diffusion-policy.cs.columbia.edu/). Both LeRobot policies
use workspace and wrist cameras plus the arm's joint positions. I trained them on
58 demos and kept two aside for validation.

| [ACT checkpoint](https://huggingface.co/0xMattia/so101-cube-act) | [Diffusion Policy checkpoint](https://huggingface.co/0xMattia/so101-cube-diffusion) |
| :---: | :---: |
| ![ACT picking up a blue cube and dropping it into a bowl](assets/demo-act.gif) | ![Diffusion Policy picking up a blue cube and dropping it into a bowl](assets/demo.gif) |
| 100,000 training steps | 20,000 training steps |

*Both demos show the workspace camera at 4× speed.*

## Try it

With `uv` and Python 3.12 with Tk support, open Trial Studio without a robot:

```sh
bash try_policy.sh --simulate
```

The built-in demo moves a mock arm; it doesn't simulate grasping. To load the
trained ACT checkpoint instead:

```sh
uv run --locked --extra studio hf download 0xMattia/so101-cube-act \
  --local-dir outputs/so101-cube-act
bash try_policy.sh --simulate --checkpoint outputs/so101-cube-act
```

For Diffusion Policy, replace `so101-cube-act` with `so101-cube-diffusion` in both
commands. If you change **Device**, click **Load checkpoint** again. For real
hardware, see the [Trial Studio guide](docs/trial-studio.md). Each checkpoint is
specific to the camera positions, arm calibration and workspace it was trained on.

## Train on your own demos

The original recordings aren't included. To train from a compatible GhostPath
export, choose which episodes to hold out and run:

```sh
uv run --locked python prepare_dataset.py /path/to/export --holdouts 1,12
bash train_policy.sh diffusion mps 20000 outputs/cube-diffusion
```

Pass `act` instead of `diffusion` to train ACT, or see the
[Modal guide](docs/modal-training.md) to resume ACT training on a cloud GPU. Use
`cuda` for an NVIDIA GPU. Prepared data and checkpoints stay under `data/` and
`outputs/`.
