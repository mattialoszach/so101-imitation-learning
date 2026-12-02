"""LeRobot policy, camera and motor adapters, plus a hardware-free test bench."""

import hashlib
import json
import time
from contextlib import ExitStack, suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
VIEWS = ("workspace", "wrist")
SIZE = (320, 240)
STATE = "observation.state"
FEATURES = {STATE: (6,)} | {f"observation.images.{view}": (3, 240, 320) for view in VIEWS}
DEMO = "Built-in motion demo"
# Servo firmware motion profile active for every GhostPath demonstration (its CONTROL settings).
# The policy learned how far the measured state trails the goal under this profile, so trials
# must reproduce it instead of inheriting whatever another tool last left in the registers.
RECORDED_SPEED = np.array([50.0] * 5 + [48.0])  # degrees/s, gripper %/s
RECORDED_ACCELERATION = np.full(len(JOINTS), 170.0)  # degrees/s², gripper %/s²
GRIPPER_TORQUE_LIMIT = 500


def positions(values):
    result = np.asarray(values, dtype=float)
    if result.shape != (len(JOINTS),) or not np.isfinite(result).all():
        raise ValueError("Expected six finite joint positions.")
    return result


@dataclass(frozen=True)
class Checkpoint:
    path: Path | None
    kind: str
    steps: int
    max_steps: int
    device: str
    inference_steps: int | None = None
    max_inference_steps: int | None = None
    ensemble: float | None = None

    @classmethod
    def read(cls, path):
        path = Path(path).expanduser().resolve()
        config = json.loads((path / "config.json").read_text())
        kind = config["type"]
        if kind not in {"act", "diffusion"}:
            raise ValueError(f"Unsupported checkpoint type: {kind}. Choose ACT or Diffusion.")
        train_steps = config["num_train_timesteps"] if kind == "diffusion" else None
        return cls(
            path,
            kind,
            config["n_action_steps"],
            config["chunk_size"]
            if kind == "act"
            else config["horizon"] - config["n_obs_steps"] + 1,
            config["device"],
            config.get("num_inference_steps") or train_steps,
            train_steps,
            config.get("temporal_ensemble_coeff"),
        )

    @property
    def checkpoint_label(self):
        if self.path is None:
            return DEMO
        if self.path.name == "pretrained_model" and self.path.parent.parent.name == "checkpoints":
            return f"{self.path.parent.name} · {self.path.parents[3].name}"
        return f"{self.path.parent.name} / {self.path.name}"

    @property
    def name(self):
        return f"{self.kind.upper()} · {self.checkpoint_label}" if self.path else DEMO

    def validate(self):
        if not 1 <= self.steps < self.max_steps:
            raise ValueError(
                f"Action steps must be between 1 and {self.max_steps - 1}, leaving predicted "
                "steps for inference latency and the handoff blend."
            )
        if self.ensemble is not None and (
            self.steps != 1 or not np.isfinite(self.ensemble) or self.ensemble < 0
        ):
            raise ValueError(
                "ACT temporal ensembling requires 1 action step and a nonnegative coefficient."
            )
        if (
            self.inference_steps is not None
            and not 1 <= self.inference_steps <= self.max_inference_steps
        ):
            raise ValueError(f"Denoising steps must be between 1 and {self.max_inference_steps}.")


def discover_checkpoints():
    found = [Checkpoint(None, "demo", 8, 64, "cpu")]
    for config in sorted(Path("outputs").glob("**/pretrained_model/config.json"), reverse=True):
        if config.parent.parent.name == "last":
            continue
        with suppress(OSError, KeyError, ValueError):
            found.append(Checkpoint.read(config.parent))
    return found


def checkpoints_for_model(checkpoints, kind):
    baseline = Path("outputs", "blue-cube-baselines", kind, "checkpoints").resolve()
    latest = (baseline / "last" / "pretrained_model").resolve()

    def rank(spec):
        if spec.path is None:
            return False, False, -1, ""
        step = spec.path.parent.name
        return (
            spec.path == latest,
            spec.path.parent.parent == baseline,
            int(step) if step.isascii() and step.isdecimal() else -1,
            str(spec.path),
        )

    return sorted((spec for spec in checkpoints if spec.kind == kind), key=rank, reverse=True)


class LeRobotPolicy:
    def __init__(self, spec):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        # Predict the whole horizon: plans are time-indexed and blended, so the controller needs
        # the actions beyond the replanning point. Temporal ensembling returns one action per call.
        self.prediction_steps = spec.steps if spec.ensemble is not None else spec.max_steps
        overrides = {"device": spec.device, "n_action_steps": self.prediction_steps}
        if spec.kind == "diffusion":
            overrides["num_inference_steps"] = spec.inference_steps
        else:
            overrides["temporal_ensemble_coeff"] = spec.ensemble
        config = PreTrainedConfig.from_pretrained(
            spec.path,
            cli_overrides=[f"--{key}={json.dumps(value)}" for key, value in overrides.items()],
        )
        if (
            config.type != spec.kind
            or {key: tuple(feature.shape) for key, feature in config.input_features.items()}
            != FEATURES
            or tuple(config.output_features["action"].shape) != (len(JOINTS),)
        ):
            raise ValueError(
                "Checkpoint features do not match the six-joint, two-camera SO-101 contract."
            )
        if spec.kind == "act":
            config.pretrained_backbone_weights = None
        self.model = get_policy_class(spec.kind).from_pretrained(spec.path, config=config).eval()
        self.pre, self.post = make_pre_post_processors(
            config,
            pretrained_path=spec.path,
            preprocessor_overrides={"device_processor": {"device": str(config.device)}},
        )
        self.spec = spec
        self.history = config.n_obs_steps
        self.device = str(config.device)
        self.torch = torch

    def predict(self, observations, _, reset):
        if reset:
            self.model.reset()
        arrays = {STATE: np.stack([state for state, _ in observations])}
        for view in VIEWS:
            frames = np.stack(
                [
                    np.asarray(Image.fromarray(images[view]).resize(SIZE, Image.Resampling.BOX))
                    for _, images in observations
                ]
            )
            arrays[f"observation.images.{view}"] = frames.transpose(0, 3, 1, 2) / 255.0
        with self.torch.inference_mode():
            batch = self.pre(
                {
                    key: self.torch.from_numpy(
                        np.asarray(
                            value[None, 0] if self.history == 1 else value[None],
                            dtype=np.float32,
                        )
                    )
                    for key, value in arrays.items()
                }
            )
            if self.spec.ensemble is None:
                chunk = self.model.predict_action_chunk(batch)[:, : self.prediction_steps]
            else:
                chunk = self.model.select_action(batch)[:, None]
            actions = self.post(chunk).cpu().numpy()
        if (
            actions.shape != (1, self.prediction_steps, len(JOINTS))
            or not np.isfinite(actions).all()
        ):
            raise RuntimeError("Policy returned an invalid action chunk.")
        return actions[0]


class DemoPolicy:
    history = 1
    device = "cpu"

    def __init__(self, spec):
        self.spec = spec

    def predict(self, observations, elapsed, reset):
        ticks = elapsed + np.arange(self.spec.max_steps)[:, None] / 20
        return np.sin(ticks * 1.5 + np.arange(6) * 0.55) * [34, 24, 30, 22, 35, 16] + [
            0,
            -12,
            15,
            0,
            0,
            40,
        ]


def load_policy(spec):
    spec.validate()
    return DemoPolicy(spec) if spec.kind == "demo" else LeRobotPolicy(spec)


def reference_contract(root):
    metadata = json.loads((root / "provenance.json").read_text())
    contract = metadata["source_policy_io"]
    if (
        metadata["image_size_wh"] != list(SIZE)
        or contract["fps"] != 20
        or contract["joint_order"] != list(JOINTS)
        or contract["units"]
        != (dict.fromkeys(JOINTS[:-1], "degrees") | {"gripper": "percent_calibrated_travel"})
        or contract["action"] != {"key": "action", "kind": "absolute_servo_position_goal"}
        or contract["state"] != {"key": STATE, "kind": "measured_position"}
        or contract["robot"]["device"] != "so101"
        or len(contract["cameras"]) != len(VIEWS)
        or {camera["name"] for camera in contract["cameras"]} != set(VIEWS)
    ):
        raise ValueError("Reference data does not match the SO-101 policy contract.")
    return contract


def episode_mean(root):
    import pyarrow.parquet as pq

    starts = []
    for path in sorted((root / "train" / "data").glob("*/*.parquet")):
        table = pq.read_table(path, columns=[STATE], filters=[("frame_index", "=", 0)])
        starts.extend(table[STATE].to_pylist())
    info = json.loads((root / "train" / "meta" / "info.json").read_text())
    if not starts or len(starts) != info["total_episodes"]:
        raise ValueError("Could not read one start position per training episode.")
    return np.mean(np.stack([positions(pose) for pose in starts]), axis=0)


def save_rest(path, calibration_hash, pose):
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "version": 1,
        "calibration_hash": calibration_hash,
        "position": dict(zip(JOINTS, pose)),
    }
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            json.dump(record, temporary, indent=2, allow_nan=False)
            temporary.write("\n")
            temporary.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def read_rest(path, calibration_hash):
    record = json.loads(path.read_text())
    if record["version"] != 1 or record["calibration_hash"] != calibration_hash:
        raise ValueError("Saved rest pose does not match this arm's calibration.")
    return positions([record["position"][joint] for joint in JOINTS])


@dataclass(frozen=True)
class Connection:
    simulate: bool
    reference: Path
    port: str = ""
    workspace: int = 0
    wrist: int = 1
    robot_id: str = "my_awesome_follower_arm"
    calibration_dir: Path | None = None


class LeRobotArm:
    def __init__(self, options):
        from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
        from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        from serial.tools.list_ports import comports

        if min(options.workspace, options.wrist) < 0 or options.workspace == options.wrist:
            raise ValueError("Choose two different, nonnegative camera indices.")
        contract = reference_contract(options.reference)
        port = options.port
        if not port:
            ports = [
                entry.device for entry in comports() if entry.vid or "usbmodem" in entry.device
            ]
            if len(ports) != 1:
                raise ValueError(
                    f"Specify a serial port. USB candidates: {', '.join(ports) or 'none'}."
                )
            port = ports[0]
        self.robot = SO101Follower(
            SO101FollowerConfig(
                port=port,
                id=options.robot_id,
                calibration_dir=options.calibration_dir,
                use_degrees=True,
                disable_torque_on_disconnect=False,
            )
        )
        self.bus = self.robot.bus
        calibration = self.robot.calibration
        self.calibration_hash = hashlib.sha256(
            json.dumps(
                {name: asdict(value) for name, value in calibration.items()},
                sort_keys=True,
            ).encode()
        ).hexdigest()
        if (
            set(calibration) != set(JOINTS)
            or self.calibration_hash != contract["robot"]["calibration_hash"]
        ):
            raise ValueError(f"Training calibration does not match {self.robot.calibration_fpath}.")
        low = np.array([calibration[joint].range_min for joint in JOINTS])
        high = np.array([calibration[joint].range_max for joint in JOINTS])
        if np.any((low < 0) | (low >= high) | (high > 4095)) or any(
            calibration[joint].id != self.bus.motors[joint].id
            or calibration[joint].drive_mode not in (0, 1)
            for joint in JOINTS
        ):
            raise ValueError("Invalid SO-101 calibration.")
        self.scale = np.array([4095 / 360] * 5 + [(high[-1] - low[-1]) / 100])
        self.zero = (low + high) / 2
        self.sign = np.ones(len(JOINTS))
        inverted = calibration["gripper"].drive_mode == 1
        self.zero[-1] = high[-1] if inverted else low[-1]
        self.sign[-1] = -1 if inverted else 1
        self.limits = np.array([contract["robot"]["position_limits"][joint] for joint in JOINTS])
        span = (high - low) / self.scale
        expected = np.column_stack((-span / 2, span / 2))
        expected[-1] = [0, 100]
        if self.limits.shape != expected.shape or not np.allclose(self.limits, expected):
            raise ValueError("Reference position ranges do not match the calibration.")
        self.cameras = {}
        self.stack = ExitStack()
        with self.stack:
            self.bus.connect()
            self.stack.callback(self.bus.disconnect, disable_torque=False)
            if not self.bus.is_calibrated:
                raise ValueError(
                    "Servo calibration does not match the training calibration on disk."
                )
            self.torque = self.read_torque()
            if set(self.register("Operating_Mode").values()) != {0} or any(
                value & 0x10 for value in self.register("Phase").values()
            ):
                raise ValueError(
                    "Expected SO-101 servos configured for single-turn position control."
                )
            self.apply_recorded_profile()
            self.gains = tuple(self.register(f"{term}_Coefficient") for term in ("P", "I", "D"))
            indices = {"workspace": options.workspace, "wrist": options.wrist}
            for entry in contract["cameras"]:
                name = entry["name"]
                if entry["color_order"] != "RGB" or entry["key"] != f"observation.images.{name}":
                    raise ValueError(f"Invalid reference settings for camera {name}.")
                camera = OpenCVCamera(
                    OpenCVCameraConfig(
                        index_or_path=indices[name],
                        width=entry["width"],
                        height=entry["height"],
                        fps=entry["capture_fps"],
                    )
                )
                try:
                    camera.connect()
                except Exception as exc:
                    if camera.is_connected:
                        with suppress(Exception):
                            camera.disconnect()
                    raise RuntimeError(
                        f"Could not open {name} camera (index {indices[name]}): {exc}"
                    ) from exc
                self.stack.callback(camera.disconnect)
                self.cameras[name] = camera
            resources = self.stack.pop_all()
        self.stack = resources

    def close(self):
        self.stack.close()

    def apply_recorded_profile(self):
        """Write the demonstrations' firmware speed/acceleration profile; goals are unchanged."""
        for register, values in (
            ("Goal_Speed", np.maximum(1, np.floor(RECORDED_SPEED * self.scale))),
            (
                "Acceleration",
                np.clip(np.floor(RECORDED_ACCELERATION * self.scale / 100), 1, 254),
            ),
            ("Goal_Time", np.zeros(len(JOINTS))),
        ):
            settings = {joint: int(value) for joint, value in zip(JOINTS, values, strict=True)}
            self.bus.sync_write(register, settings, normalize=False)
            if self.register(register) != settings:
                raise RuntimeError(f"Could not verify the servo {register} profile.")
        current = self.bus.read("Torque_Limit", "gripper", normalize=False, num_retry=1)
        limit = min(GRIPPER_TORQUE_LIMIT, current)
        self.bus.write("Torque_Limit", "gripper", limit, normalize=False, num_retry=1)
        if self.bus.read("Torque_Limit", "gripper", normalize=False, num_retry=1) != limit:
            raise RuntimeError("Could not verify the gripper torque limit.")

    def register(self, name):
        return self.bus.sync_read(name, normalize=False, num_retry=1)

    def read_torque(self):
        states = set(self.register("Torque_Enable").values())
        if states not in ({0}, {1}):
            raise RuntimeError("Servo torque is not uniformly on or off.")
        return states == {1}

    def read(self):
        ticks = self.register("Present_Position")
        return (np.array([ticks[joint] for joint in JOINTS]) - self.zero) * self.sign / self.scale

    def send(self, goal, *, verify=False, motors=JOINTS):
        ticks = np.rint(positions(goal) * self.scale * self.sign + self.zero)
        if np.any(np.abs(ticks) > 32767):
            raise RuntimeError(
                "Unencodable goal: the value does not fit the servo position register."
            )
        command = {joint: int(value) for joint, value in zip(JOINTS, ticks) if joint in motors}
        if command:
            self.bus.sync_write("Goal_Position", command, normalize=False)
        if verify:
            echoed = self.register("Goal_Position")
            if any(echoed[joint] != value for joint, value in command.items()):
                raise RuntimeError("The servos did not accept the measured-position hold.")
        return (ticks - self.zero) * self.sign / self.scale

    def arm(self):
        powered = self.read_torque()
        pose = self.read()
        held = self.send(pose, verify=True)
        if not powered:
            self.bus.enable_torque(num_retry=1)
        self.torque = self.read_torque()
        if not self.torque:
            raise RuntimeError("Torque could not be enabled.")
        return held

    def hold(self):
        motors = tuple(
            joint for joint, value in self.register("Torque_Enable").items() if value == 1
        )
        if motors:
            self.send(self.read(), verify=True, motors=motors)
        self.torque = len(motors) == len(JOINTS)
        if motors and not self.torque:
            raise RuntimeError("Held responding powered servos, but torque is not uniform.")

    def release(self):
        self.bus.disable_torque(num_retry=1)
        self.torque = self.read_torque()
        if self.torque:
            raise RuntimeError("Torque is still on. Do not guide the arm by hand.")

    def frames(self):
        frames = {
            name: camera.read_latest(max_age_ms=float("inf"))
            for name, camera in self.cameras.items()
        }
        for name, frame in frames.items():
            camera = self.cameras[name]
            if frame.shape != (camera.height, camera.width, 3) or frame.dtype != np.uint8:
                raise RuntimeError(f"Invalid frame from the {name} camera.")
        age = max(time.perf_counter() - camera.latest_timestamp for camera in self.cameras.values())
        return frames, "Camera frames are stale." if age > 0.2 else ""


class SimArm:
    calibration_hash = "simulation"
    limits = np.array([[-100, 100]] * 5 + [[0, 100]])
    gains = None

    def __init__(self, options):
        self.pose = np.array([19.0, -14, 24, 0, 12, 45])
        self.target = self.pose.copy()
        self.torque = True
        self.last_read = time.monotonic()
        self.images = {view: np.zeros((SIZE[1], SIZE[0], 3), dtype=np.uint8) for view in VIEWS}

    def read(self):
        now = time.monotonic()
        if self.torque:
            self.pose += (self.target - self.pose) * (1 - np.exp(-(now - self.last_read) / 0.035))
        self.last_read = now
        return self.pose.copy()

    def send(self, goal):
        self.target = np.round(goal, 2)
        return self.target.copy()

    def hold(self):
        self.target = self.read()

    def arm(self):
        self.hold()
        self.torque = True
        return self.target.copy()

    def release(self):
        self.torque = False

    def frames(self):
        return self.images, ""

    def close(self):
        pass
