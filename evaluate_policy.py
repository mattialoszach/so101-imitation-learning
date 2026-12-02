"""Score a checkpoint on held-out demonstrations without connecting to a robot."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from torch.utils.data import DataLoader, Subset

STATE = "observation.state"
ACTION = "action"
HORIZON = 8


@torch.inference_mode()
def evaluate(checkpoint: Path, dataset_root: Path, device: str, stride: int) -> dict:
    (checkpoint / "config.json").resolve(strict=True)
    (dataset_root / "meta/info.json").resolve(strict=True)
    torch.manual_seed(1000)
    config = PreTrainedConfig.from_pretrained(checkpoint, cli_overrides=[f"--device={device}"])
    config.pretrained_backbone_weights = None
    policy = get_policy_class(config.type).from_pretrained(checkpoint, config=config).eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        pretrained_path=checkpoint,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    metadata = LeRobotDatasetMetadata("local/blue-cube-validation", root=dataset_root)
    offsets = (
        {
            key: [index / metadata.fps for index in config.observation_delta_indices]
            for key in config.input_features
        }
        if config.observation_delta_indices
        else {}
    )
    offsets[ACTION] = [index / metadata.fps for index in range(HORIZON)]
    dataset = LeRobotDataset(
        "local/blue-cube-validation",
        root=dataset_root,
        video_backend="pyav",
        delta_timestamps=offsets,
    )
    report = []
    for episode in dataset.meta.episodes:
        start, stop = episode["dataset_from_index"], episode["dataset_to_index"]
        indices = range(start, stop - HORIZON + 1, stride)
        if not len(indices):
            raise ValueError(f"Validation episode {episode['episode_index']} is too short")
        errors, holds = [], []
        for batch in DataLoader(Subset(dataset, indices), batch_size=8):
            observations = {key: batch[key] for key in config.input_features}
            targets = batch[ACTION]
            current = batch[STATE][:, -1] if batch[STATE].ndim == 3 else batch[STATE]
            predicted = policy.predict_action_chunk(preprocessor(observations))[:, :HORIZON]
            predicted = postprocessor(predicted).cpu()
            if predicted.shape != targets.shape or not torch.isfinite(predicted).all():
                raise ValueError("Checkpoint returned invalid physical actions")
            errors.append((predicted - targets).abs().numpy())
            holds.append((current[:, None] - targets).abs().numpy())
        report.append(
            {
                "episode": episode["episode_index"],
                "windows": len(indices),
                "policy": summarize(np.concatenate(errors)),
                "hold_position": summarize(np.concatenate(holds)),
            }
        )
    return {
        "checkpoint": str(checkpoint),
        "fps": dataset.fps,
        "stride_frames": stride,
        "episode_mean": {
            method: {
                metric: float(np.mean([episode[method][metric] for episode in report]))
                for metric in report[0][method]
            }
            for method in ("policy", "hold_position")
        },
        "episodes": report,
    }


def summarize(errors: np.ndarray) -> dict[str, float]:
    return {
        "next_arm_mae_deg": float(errors[:, 0, :5].mean()),
        "next_gripper_mae_pct_points": float(errors[:, 0, 5].mean()),
        "chunk_arm_mae_deg": float(errors[:, :, :5].mean()),
        "chunk_gripper_mae_pct_points": float(errors[:, :, 5].mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--dataset", type=Path, default=Path("data/blue-cube/validation"))
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    parser.add_argument("--stride", type=int, default=10)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")
    with redirect_stdout(sys.stderr):
        report = evaluate(args.checkpoint, args.dataset, args.device, args.stride)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
