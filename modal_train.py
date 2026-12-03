"""Resume an ACT training checkpoint on a Modal GPU."""

import json
import os
import subprocess
from pathlib import Path

import modal

PROJECT_ROOT = Path(__file__).resolve().parent
REMOTE_PROJECT = "/opt/so101"
VOLUME_ROOT = Path("/training")
DATASET_ROOT = VOLUME_ROOT / "train"
OUTPUT_DIR = VOLUME_ROOT / "act"
VOLUME_ENV = "SO101_MODAL_VOLUME"
VOLUME_NAME = os.environ.get(VOLUME_ENV, "so101-act-training")

app = modal.App("so101-act-resume")
volume = modal.Volume.from_name(VOLUME_NAME)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .pip_install("uv==0.13.8")
    .add_local_file(PROJECT_ROOT / "pyproject.toml", f"{REMOTE_PROJECT}/pyproject.toml", copy=True)
    .add_local_file(PROJECT_ROOT / "uv.lock", f"{REMOTE_PROJECT}/uv.lock", copy=True)
    .run_commands(
        f"uv sync --project {REMOTE_PROJECT} --locked --no-dev"
        " --default-index https://pypi.org/simple"
    )
    .env(
        {
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "PYTHONUNBUFFERED": "1",
            VOLUME_ENV: VOLUME_NAME,
        }
    )
)


@app.function(
    image=image,
    gpu="L4",
    cpu=2.0,
    memory=8192,
    timeout=6 * 60 * 60,
    volumes={str(VOLUME_ROOT): volume},
)
def train(steps: int, seed_checkpoint: str = "") -> None:
    if steps < 1:
        raise ValueError("--steps must be a positive total step count.")
    (DATASET_ROOT / "meta" / "info.json").resolve(strict=True)
    checkpoints = OUTPUT_DIR / "checkpoints"
    last = checkpoints / "last"
    if last.exists() or last.is_symlink():
        checkpoint = last.resolve(strict=True)
    elif seed_checkpoint.isascii() and seed_checkpoint.isdecimal():
        checkpoint = (checkpoints / seed_checkpoint).resolve(strict=True)
    else:
        raise ValueError("Pass --seed-checkpoint with the numbered directory you uploaded.")

    step_file = checkpoint / "training_state" / "training_step.json"
    saved_step = json.loads(step_file.read_text())["step"]
    if saved_step >= steps:
        print(f"Checkpoint already at step {saved_step:,}; target is {steps:,}.")
        return

    config = (checkpoint / "pretrained_model" / "train_config.json").resolve(strict=True)
    uv_run = ["uv", "run", "--project", REMOTE_PROJECT, "--locked", "--no-dev"]
    subprocess.run(
        [*uv_run, "python", "-c", "import torch; print('CUDA:', torch.cuda.get_device_name(0))"],
        check=True,
    )
    print(f"Resuming from step {saved_step:,} to {steps:,} ({steps - saved_step:,} updates).")
    subprocess.run(
        [
            *uv_run,
            "lerobot-train",
            f"--config_path={config}",
            "--resume=true",
            f"--steps={steps}",
            f"--dataset.root={DATASET_ROOT}",
            "--policy.device=cuda",
            "--policy.pretrained_backbone_weights=null",
            f"--output_dir={OUTPUT_DIR}",
        ],
        check=True,
    )
    volume.commit()
