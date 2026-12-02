"""Build private LeRobot training and validation datasets from GhostPath exports."""

import argparse
import json
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
import pyarrow.parquet as pq
from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from PIL import Image

STATE = "observation.state"
ACTION = "action"
CAMERAS = ("observation.images.workspace", "observation.images.wrist")
FEATURES = (STATE, ACTION, *CAMERAS)
SIZE = (320, 240)
CONTEXT_SECONDS = 0.35
SETTLE_SECONDS = 0.5


def motion_window(actions: np.ndarray, fps: int) -> tuple[int, int]:
    if actions.shape[1:] != (6,) or len(actions) < 2 or not np.isfinite(actions).all():
        raise ValueError("Expected a finite sequence of six-joint absolute actions")
    displacement = np.abs(actions - actions[0])
    starts = np.flatnonzero((displacement[:, :5].max(axis=1) > 2) | (displacement[:, 5] > 3))
    changes = np.abs(np.diff(actions, axis=0)) * fps
    moves = np.flatnonzero((changes[:, :5].max(axis=1) > 4) | (changes[:, 5] > 6))
    if not len(starts) or not len(moves):
        raise ValueError("No substantial commanded movement")
    start = max(0, int(starts[0]) - round(CONTEXT_SECONDS * fps))
    stop = min(len(actions), int(moves[-1]) + 2 + round(SETTLE_SECONDS * fps))
    if stop <= start:
        raise ValueError("Inconsistent start and stop of commanded movement")
    return start, stop


def video_frames(path: Path, video_start: float, start: int, stop: int, fps: int):
    next_index = start
    with av.open(str(path)) as video:
        for frame in video.decode(video=0):
            offset = (float(frame.time) - video_start) * fps
            if offset < start - 0.002:
                continue
            if abs(offset - next_index) > 0.002:
                raise ValueError(f"{path}: missing or misaligned video frame {next_index}")
            yield np.asarray(frame.to_image().resize(SIZE, Image.Resampling.BOX))
            next_index += 1
            if next_index == stop:
                return
    raise ValueError(f"{path}: video ended before frame {stop - 1}")


def export_episode(source, target, index):
    episode = source.episodes[index]
    rows = pq.read_table(
        source.root / source.get_data_file_path(index),
        columns=["frame_index", "timestamp", STATE, ACTION],
        filters=[("episode_index", "=", index)],
    )
    fps = source.fps
    frame_indices = np.arange(episode["length"])
    if not np.array_equal(rows["frame_index"].to_numpy(), frame_indices) or not np.allclose(
        rows["timestamp"].to_numpy(), frame_indices / fps, rtol=0, atol=1e-5
    ):
        raise ValueError(f"{source.root.name} episode {index}: invalid row timestamps")
    states, actions = (
        np.asarray(rows[key].to_pylist(), dtype=np.float32) for key in (STATE, ACTION)
    )
    if states.shape != actions.shape or not np.isfinite(states).all():
        raise ValueError(f"{source.root.name} episode {index}: invalid measured state")
    start, stop = motion_window(actions, fps)
    with ExitStack() as stack:
        streams = [
            stack.enter_context(
                closing(
                    video_frames(
                        source.root / source.get_video_file_path(index, key),
                        episode[f"videos/{key}/from_timestamp"],
                        start,
                        stop,
                        fps,
                    )
                )
            )
            for key in CAMERAS
        ]
        for state, action, workspace, wrist in zip(
            states[start:stop], actions[start:stop], *streams, strict=True
        ):
            target.add_frame(
                {
                    "task": episode["tasks"][0],
                    STATE: state,
                    ACTION: action,
                    CAMERAS[0]: workspace,
                    CAMERAS[1]: wrist,
                }
            )
    target.save_episode()
    return start, stop


def prepare(sources: list[Path], holdouts: list[set[int]], output: Path) -> None:
    if len(sources) != len(holdouts) or not any(holdouts):
        raise ValueError("Specify one holdout group per export and at least one validation episode")
    sources = [path.resolve(strict=True) for path in sources]
    output = output.resolve()
    if (
        output.exists()
        or len(set(sources)) != len(sources)
        or any(output.is_relative_to(path) for path in sources)
    ):
        raise ValueError("Use distinct sources and a new output path outside the exports")

    sidecars = [json.loads((path / "ghostpath.json").read_text()) for path in sources]
    metadata = [LeRobotDatasetMetadata(f"local/{path.name}", root=path) for path in sources]
    policy_io = sidecars[0]["policy_io"]
    fps = metadata[0].fps
    features = {key: metadata[0].features[key].copy() for key in FEATURES}
    plan = {"train": [], "validation": []}
    path_ids = set()
    for source, sidecar, holdout in zip(metadata, sidecars, holdouts, strict=True):
        if (
            sidecar["policy_io"] != policy_io
            or source.fps != fps
            or source.robot_type != metadata[0].robot_type
            or any(source.features[key] != features[key] for key in FEATURES)
        ):
            raise ValueError(f"{source.root}: mismatched camera, calibration or action schema")
        indices = set(range(source.total_episodes))
        by_index = {episode["episode"]: episode for episode in sidecar["episodes"]}
        if set(by_index) != indices or not holdout < indices:
            raise ValueError(f"{source.root}: invalid sidecar or holdout episode indices")
        for index, episode in sorted(by_index.items()):
            path_id = episode["path_id"]
            if episode["stopped_early"] or path_id in path_ids:
                raise ValueError(f"{source.root}: stopped or duplicate episode {index}")
            path_ids.add(path_id)
            plan["validation" if index in holdout else "train"].append((source, index, path_id))

    for key in CAMERAS:
        features[key].pop("info", None)
        features[key]["shape"] = (SIZE[1], SIZE[0], 3)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".prepare-") as staging:
        staged_output = Path(staging) / "dataset"
        entries = []
        for split, episodes in plan.items():
            target = LeRobotDataset.create(
                f"local/blue-cube-{split}",
                fps=fps,
                robot_type=metadata[0].robot_type,
                features=features,
                root=staged_output / split,
                video_backend="pyav",
                rgb_encoder=RGBEncoderConfig(vcodec="h264", g=12, crf=19, preset="veryfast"),
                streaming_encoding=True,
                encoder_threads=2,
            )
            try:
                for new_index, (source, old_index, path_id) in enumerate(episodes):
                    start, stop = export_episode(source, target, old_index)
                    print(f"{split}/{new_index}: {source.root.name}/{old_index} [{start}:{stop}]")
                    entries.append(
                        {
                            "split": split,
                            "episode": new_index,
                            "source": source.root.name,
                            "source_episode": old_index,
                            "path_id": path_id,
                            "source_frame_start": start,
                            "source_frame_stop_exclusive": stop,
                        }
                    )
            finally:
                target.finalize()
        (staged_output / "provenance.json").write_text(
            json.dumps(
                {
                    "source_policy_io": policy_io,
                    "image_size_wh": SIZE,
                    "episodes": entries,
                },
                indent=2,
            )
            + "\n"
        )
        staged_output.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path, metavar="GHOSTPATH_EXPORT")
    parser.add_argument(
        "--holdouts",
        nargs="+",
        required=True,
        metavar="EP,EP,...|none",
        help="One selection per export, in the same order. Use 'none' for a training-only export.",
    )
    parser.add_argument("--output", default=Path("data/blue-cube"), type=Path)
    args = parser.parse_args()
    try:
        av.logging.set_libav_level(av.logging.ERROR)
        holdouts = [
            set() if selection == "none" else {int(index) for index in selection.split(",")}
            for selection in args.holdouts
        ]
        prepare(args.sources, holdouts, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
