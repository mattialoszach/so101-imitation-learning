"""Standalone, supervised rollout of the saved SO-101 policies."""

import argparse
import hashlib
import json
import signal
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager, suppress
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from select import select
from tempfile import NamedTemporaryFile
from threading import Event

import numpy as np
from PIL import Image

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
VIEWS = ("workspace", "wrist")
STATE = "observation.state"
PERIOD = 1 / 20
STEPS = 8
PREFETCH_STEPS = 4
SIZE = (320, 240)
SPEED = np.array([50] * 5 + [48])
LEAD = np.array([6] * 5 + [9])
START_TOLERANCE = np.array([2.5] * 5 + [5])
MAX_FRAME_AGE = 0.15
MAX_FRAME_SKEW = 0.05
MAX_INFERENCE = 0.25
MAX_TRIAL_SECONDS = 120
RETURN_SPEED = np.array([12] * 5 + [10])
RETURN_ACCELERATION = 60
RETURN_SMOOTH_RADIUS = 0.08
RETURN_RAMP = 0.8
DIRECT_RETURN_TRAVEL = np.array([65] * 5 + [15])
RETURN_TOLERANCE = np.array([1.0] * 5 + [1.5])
RETURN_TRACKING_LIMIT = 4 * RETURN_TOLERANCE
RETURN_PROGRESS = RETURN_TOLERANCE / 4
RETURN_STALL_SECONDS = 2
RETURN_TRIM_LIMIT = np.array([0, 4.5, 4.5, 0, 0, 0])
RETURN_TRIM_RATE = 1.25
RETURN_WATCHDOG = 0.25
PARK_PERIOD = 1 / 60
PARK_SPEED = 22
PARK_ACCELERATION = 75
PARK_TOLERANCE = np.array([2.0] * 5 + [2.5])
PARK_SETTLE_SECONDS = 0.55
PARK_SETTLE_DRIFT = np.array([0.45] * 5 + [0.7])
DEMO_RETURN_MATCH = 4
DEMO_RETURN_ALIGNMENT_LIMIT = 6
MAX_RETURN_SECONDS = 90
CLEARANCE_FILE = "clearance_pose.json"
TAUGHT_RETURN_FILE = "return_path.json"
TAUGHT_SAMPLE_STEP = np.array([5] * 5 + [8])
TAUGHT_TRACKING_LIMIT = 3 * RETURN_TOLERANCE
TRIAL_OUTPUT = Path("outputs/policy-test")


def joint_list(mask):
    return ", ".join(np.asarray(JOINTS)[mask])


def pose_error_details(measured, goal, mask):
    return ", ".join(
        f"{joint} measured {position:.1f}{unit}, goal {target:.1f}{unit}"
        for joint, position, target, unit, outside in zip(
            JOINTS, measured, goal, ["°"] * 5 + ["%"], mask, strict=True
        )
        if outside
    )


def load_reference(root):
    import pyarrow.parquet as pq

    provenance = json.loads((root / "provenance.json").read_text())
    contract = provenance["source_policy_io"]
    expected_units = dict.fromkeys(JOINTS[:-1], "degrees") | {
        "gripper": "percent_calibrated_travel",
    }
    if (
        provenance["image_size_wh"] != list(SIZE)
        or contract["fps"] != 20
        or contract["joint_order"] != list(JOINTS)
        or contract["units"] != expected_units
        or contract["action"] != {"key": "action", "kind": "absolute_servo_position_goal"}
        or contract["state"] != {"key": STATE, "kind": "measured_position"}
        or contract["robot"]["device"] != "so101"
        or {camera["name"] for camera in contract["cameras"]} != set(VIEWS)
    ):
        raise ValueError("The reference data does not match the SO-101 policy contract.")
    starts = []
    for file in sorted((root / "train" / "data").glob("*/*.parquet")):
        table = pq.read_table(file, columns=[STATE], filters=[("frame_index", "=", 0)])
        starts.extend(table[STATE].to_pylist())
    info = json.loads((root / "train" / "meta" / "info.json").read_text())
    states = np.asarray(starts)
    if not len(states) or states.shape != (info["total_episodes"], len(JOINTS)):
        raise ValueError("Could not read the demonstrated start poses.")
    if not np.isfinite(states).all():
        raise ValueError("A demonstrated start pose contains invalid values.")
    return contract, np.median(states, axis=0)


class Policy:
    def __init__(self, path, kind, device):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        path = path.resolve(strict=True)
        for file in (
            "config.json",
            "model.safetensors",
            "policy_preprocessor.json",
            "policy_postprocessor.json",
        ):
            if not (path / file).is_file():
                raise ValueError(f"Missing checkpoint file: {path / file}")
        kwargs = {"device": device} if device else {}
        config = PreTrainedConfig.from_pretrained(path, **kwargs)
        self.history = {"act": 1, "diffusion": 2}[kind]
        features = {STATE: (6,)} | {f"observation.images.{view}": (3, 240, 320) for view in VIEWS}
        if (
            config.type != kind
            or config.n_obs_steps != self.history
            or config.n_action_steps != STEPS
            or {key: tuple(feature.shape) for key, feature in config.input_features.items()}
            != features
            or tuple(config.output_features["action"].shape) != (6,)
        ):
            raise ValueError("Checkpoint features do not match the trained policy contract.")
        config.pretrained_backbone_weights = None
        self.model = get_policy_class(kind).from_pretrained(path, config=config).eval()
        self.pre, self.post = make_pre_post_processors(
            config,
            pretrained_path=path,
            preprocessor_overrides={"device_processor": {"device": str(config.device)}},
        )
        self.torch = torch

    def predict(self, observations):
        with self.torch.inference_mode():
            arrays = {STATE: np.asarray([state for state, _ in observations], dtype=np.float32)}
            for view in VIEWS:
                images = np.stack(
                    [
                        np.asarray(Image.fromarray(frames[view]).resize(SIZE, Image.Resampling.BOX))
                        for _, frames in observations
                    ]
                )
                arrays[f"observation.images.{view}"] = images.transpose(0, 3, 1, 2) / 255.0
            batch = {
                key: self.torch.from_numpy(
                    np.asarray(value[None, 0] if self.history == 1 else value[None], np.float32)
                )
                for key, value in arrays.items()
            }
            actions = self.post(self.model.predict_action_chunk(self.pre(batch))[:, :STEPS])
            actions = actions.cpu().numpy()
        if actions.shape != (1, STEPS, len(JOINTS)) or not np.isfinite(actions).all():
            raise RuntimeError("Policy returned an invalid action chunk.")
        return actions[0]


class Arm:
    def __init__(self, port, robot_id, calibration_dir, contract):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        self.robot = SO101Follower(
            SO101FollowerConfig(
                port=port,
                id=robot_id,
                calibration_dir=calibration_dir,
                use_degrees=True,
                disable_torque_on_disconnect=False,
            )
        )
        calibration = self.robot.calibration
        fingerprint = hashlib.sha256(
            json.dumps(
                {name: asdict(value) for name, value in calibration.items()},
                sort_keys=True,
            ).encode()
        ).hexdigest()
        if fingerprint != contract["robot"]["calibration_hash"] or set(calibration) != set(JOINTS):
            raise ValueError(f"Training calibration does not match {self.robot.calibration_fpath}.")
        self.calibration_hash = fingerprint
        for joint in JOINTS:
            motor = calibration[joint]
            if (
                not 0 <= motor.range_min < motor.range_max <= 4095
                or motor.id != self.robot.bus.motors[joint].id
                or motor.drive_mode not in (0, 1)
            ):
                raise ValueError(f"Invalid calibration for {joint}.")
        self.bus = self.robot.bus
        self.limits = np.asarray([contract["robot"]["position_limits"][joint] for joint in JOINTS])
        self.raw_min = np.array([calibration[joint].range_min for joint in JOINTS])
        self.raw_max = np.array([calibration[joint].range_max for joint in JOINTS])
        self.scale = np.array([4095 / 360] * 5 + [(self.raw_max[-1] - self.raw_min[-1]) / 100])
        span = (self.raw_max - self.raw_min) / self.scale
        calibrated = np.stack((-span / 2, span / 2), axis=1)
        calibrated[-1] = [0, 100]
        if self.limits.shape != calibrated.shape or not np.allclose(self.limits, calibrated):
            raise ValueError("Training position limits do not match the calibration.")
        self.zero = (self.raw_min + self.raw_max) / 2
        self.invert_gripper = bool(calibration["gripper"].drive_mode)
        self.zero[-1] = self.raw_max[-1] if self.invert_gripper else self.raw_min[-1]
        self.sign = np.array([1] * 5 + [-1 if self.invert_gripper else 1])
        self.armed = False
        self.sent = None

    def read_register(self, register):
        return self.bus.sync_read(register, normalize=False, num_retry=1)

    def connect(self):
        self.bus.connect()
        if not self.bus.is_calibrated:
            raise RuntimeError("Servo calibration does not match the local file.")

    def close(self):
        self.bus.disconnect(disable_torque=False)

    def release_torque(self):
        if self.check_mode():
            self.bus.disable_torque(num_retry=1)
        if self.check_mode():
            raise RuntimeError("Could not verify torque is off. Keep supporting the arm.")
        self.armed = False
        self.sent = None

    def decode(self, ticks):
        raw = np.array([ticks[joint] for joint in JOINTS])
        if (raw < self.raw_min - 2 * self.scale).any() or (
            raw > self.raw_max + 2 * self.scale
        ).any():
            raise RuntimeError("Encoder position is outside the calibrated range.")
        return (raw - self.zero) * self.sign / self.scale

    def read(self):
        return self.decode(self.read_register("Present_Position"))

    def check_pose(self, pose):
        low, high = self.limits.T
        if (
            np.shape(pose) != (len(JOINTS),)
            or not np.isfinite(pose).all()
            or np.any((pose < low - 1e-8) | (pose > high + 1e-8))
        ):
            raise RuntimeError("Pose must be inside the calibrated range.")

    def check_mode(self):
        torque = set(self.read_register("Torque_Enable").values())
        if torque not in ({0}, {1}) or set(self.read_register("Operating_Mode").values()) != {0}:
            raise RuntimeError("Expected uniform torque and position-mode servos.")
        if any(value & 0x10 for value in self.read_register("Phase").values()):
            raise RuntimeError("Servo phase differs from the supported position configuration.")
        return torque == {1}

    def write_goals(self, goals, joints=JOINTS, *, only_changed=False):
        if np.shape(goals) != (len(JOINTS),) or not np.isfinite(goals).all():
            raise RuntimeError("Refusing an invalid motor goal.")
        ticks = np.rint(goals * self.scale * self.sign + self.zero)
        ticks = np.clip(ticks, self.raw_min, self.raw_max).astype(int)
        command = {joint: int(value) for joint, value in zip(JOINTS, ticks, strict=True)}
        values = {
            joint: command[joint]
            for joint in joints
            if not only_changed or self.sent is None or command[joint] != self.sent[joint]
        }
        if values:
            self.bus.sync_write("Goal_Position", values, normalize=False)
        self.sent = command
        return self.decode(command)

    def set_profile(self, speed, acceleration, stopped):
        for register, values in {
            "Goal_Speed": np.maximum(1, np.floor(speed * self.scale)).astype(int),
            "Acceleration": np.maximum(1, np.floor(acceleration * self.scale / 100)).astype(int),
            "Goal_Time": np.zeros(len(JOINTS), dtype=int),
        }.items():
            if stopped.is_set():
                raise RuntimeError("Stopped before enabling motion.")
            settings = {joint: int(value) for joint, value in zip(JOINTS, values, strict=True)}
            self.bus.sync_write(register, settings, normalize=False)
            if self.read_register(register) != settings:
                raise RuntimeError(f"Could not verify {register} on the servos.")

    def limit_gripper(self):
        limit = min(500, self.bus.read("Torque_Limit", "gripper", normalize=False, num_retry=1))
        self.bus.write("Torque_Limit", "gripper", limit, normalize=False, num_retry=1)
        if self.bus.read("Torque_Limit", "gripper", normalize=False, num_retry=1) != limit:
            raise RuntimeError("Could not verify the gripper torque limit.")

    def motion_start(self):
        if not self.check_mode():
            raise RuntimeError("Torque is off. Parking requires the arm to be holding already.")
        measured = self.read()
        goals = self.read_register("Goal_Position")
        held = self.decode(goals)
        self.check_pose(held)
        check_tracking(held, measured)
        self.sent = goals
        return measured, held

    def arm(self, check_origin, stopped, *, speed=SPEED, acceleration=170, require_powered=False):
        powered = self.check_mode()
        if require_powered and not powered:
            raise RuntimeError("Torque is off. No automatic return started.")
        measured = self.read()
        self.check_pose(measured)
        check_origin(measured)
        if powered:
            check_tracking(self.decode(self.read_register("Goal_Position")), measured)
        self.set_profile(speed, acceleration, stopped)
        self.limit_gripper()
        measured = self.read()
        self.check_pose(measured)
        check_origin(measured)
        if stopped.is_set():
            raise RuntimeError("Stopped before enabling motion.")
        self.armed = True
        held = self.write_goals(measured)
        if self.read_register("Goal_Position") != self.sent:
            raise RuntimeError("Could not verify the measured-position hold.")
        if not powered and not stopped.is_set():
            self.bus.enable_torque(num_retry=1)
        self.verify()
        return held

    def verify(self):
        if set(self.read_register("Torque_Enable").values()) != {1}:
            raise RuntimeError("Motor torque changed unexpectedly.")
        if self.read_register("Goal_Position") != self.sent:
            raise RuntimeError("A servo goal register changed unexpectedly.")

    def hold(self):
        if self.armed:
            reported = self.read_register("Torque_Enable")
            powered = tuple(joint for joint in JOINTS if reported[joint] == 1)
            if powered:
                self.write_goals(self.read(), powered)
                echoed = self.read_register("Goal_Position")
                if any(echoed[joint] != self.sent[joint] for joint in powered):
                    raise RuntimeError("Could not verify the final hold.")
            return bool(powered)
        return False


class Cameras:
    def __init__(self, stack, contract, indices):
        from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
        from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig

        self.cameras = {}
        for spec in contract["cameras"]:
            name = spec["name"]
            if spec["color_order"] != "RGB" or spec["key"] != f"observation.images.{name}":
                raise ValueError("Camera names or color formats do not match the policy.")
            camera = OpenCVCamera(
                OpenCVCameraConfig(
                    index_or_path=indices[name],
                    width=spec["width"],
                    height=spec["height"],
                    fps=spec["capture_fps"],
                )
            )
            try:
                camera.connect()
            except (OSError, RuntimeError, ValueError) as exc:
                raise RuntimeError(
                    f"Could not open the {name} camera (index {indices[name]}). "
                    f"Close other camera apps or check --{name}: {exc}"
                ) from exc
            stack.callback(camera.disconnect)
            self.cameras[name] = camera
        self.previous = {}

    def read(self):
        frames, stamps = {}, {}
        for name, camera in self.cameras.items():
            with camera.frame_lock:
                frame, stamp = camera.latest_frame, camera.latest_timestamp
            if frame is None or stamp is None or stamp <= self.previous.get(name, -1):
                return None
            if frame.shape != (camera.height, camera.width, 3) or frame.dtype != np.uint8:
                raise RuntimeError(f"{name} camera changed resolution or pixel format.")
            frames[name], stamps[name] = frame, stamp
        newest, oldest = max(stamps.values()), min(stamps.values())
        if newest - oldest > MAX_FRAME_SKEW or time.perf_counter() - oldest > MAX_FRAME_AGE:
            return None
        self.previous = stamps
        return frames, oldest


def check_start(pose, start):
    outside = np.abs(pose - start) > START_TOLERANCE
    if outside.any():
        details = pose_error_details(pose, start, outside)
        raise RuntimeError(f"The arm is outside the demo start tolerance: {details}.")


def check_tracking(goal, pose, tolerance=LEAD + 0.5):
    outside = np.abs(goal - pose) > tolerance
    if outside.any():
        details = pose_error_details(pose, goal, outside)
        raise RuntimeError(f"Arm is not tracking its goal: {details}. Check for an obstruction.")


def inset_pose(pose, limits):
    low, high = limits.T
    margin = np.minimum((high - low) / 4, [1.2] * 5 + [0])
    return np.clip(pose, low + margin, high - margin)


def timed_prediction(policy, observations):
    actions = policy.predict(observations)
    return actions, time.perf_counter()


@contextmanager
def trial_diagnostics(path, calibration_hash):
    trace = {
        "started_at": datetime.now(UTC).isoformat(),
        "joints": JOINTS,
        "calibration_hash": calibration_hash,
        "ticks": deque(maxlen=1 + round(MAX_TRIAL_SECONDS / PERIOD)),
    }
    try:
        yield trace
    except BaseException as error:
        trace["fault"] = str(error) or type(error).__name__
        raise
    finally:
        trace["ticks"] = list(trace["ticks"])
        temporary = None
        try:
            with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(trace, stream, separators=(",", ":"), allow_nan=False)
            temporary.replace(path)
            temporary = None
        except (OSError, ValueError) as error:
            print(f"Could not save trial diagnostics: {error}", file=sys.stderr)
        else:
            print(f"Trial diagnostics: {path}", flush=True)
        finally:
            if temporary is not None:
                with suppress(OSError):
                    temporary.unlink(missing_ok=True)


def rollout(arm, cameras, policy, previous, worker, stopped, seconds, finish=None, *, trace=None):
    history = deque(maxlen=policy.history)
    empty = np.empty((0, len(JOINTS)))
    pending, actions = None, empty
    submitted = 0.0
    frame = submitted_frame = -1
    clock = time.perf_counter
    started = tick = last_camera = next_check = clock()
    expires = float("inf") if seconds is None else started + seconds
    sent = 0
    buffer_gaps = camera_misses = 0
    peak_inference = 0.0
    reason = "Time limit"
    clipped = np.zeros(len(JOINTS), dtype=bool)
    while not stopped.is_set() and clock() < expires:
        if stopped.wait(max(0, min(tick, expires) - clock())) or clock() >= expires:
            break
        if finish is not None and finish():
            reason = "Operator finished trial"
            break
        now = clock()
        if now - tick > MAX_FRAME_AGE:
            raise RuntimeError("The control loop missed its deadline.")
        missed = max(0, int((now - tick) / PERIOD))
        tick += (missed + 1) * PERIOD
        frame += missed + 1
        actions = actions[missed:]
        measured = arm.read()
        if trace is not None:
            sample = {
                "t": round(now - started, 3),
                "pose": measured.tolist(),
                "held_goal": previous.tolist(),
            }
            trace["ticks"].append(sample)
        if now >= next_check:
            arm.verify()
            next_check = now + 0.3
        pair = cameras.read()
        if trace is not None:
            sample["fresh_pair"] = pair is not None
        if pair is None:
            history.clear()
            camera_misses += 1
        else:
            frames, last_camera = pair
            if missed:
                history.clear()
            history.append((measured, frames))
        if clock() - last_camera > MAX_FRAME_AGE:
            raise RuntimeError("No fresh, synchronized camera pair.")
        if pending is not None and pending.done():
            raw, completed = pending.result()
            latency = completed - submitted
            if latency > MAX_INFERENCE:
                raise RuntimeError("Policy inference missed its deadline.")
            peak_inference = max(peak_inference, latency)
            upcoming = raw[frame - submitted_frame :]
            if len(upcoming):
                actions = upcoming
            pending = None
        elif pending is not None and clock() - submitted > MAX_INFERENCE:
            raise RuntimeError("Policy inference missed its deadline.")
        if pending is None and len(history) == policy.history and len(actions) <= PREFETCH_STEPS:
            submitted, submitted_frame = clock(), frame
            pending = worker.submit(timed_prediction, policy, tuple(history))
        if not len(actions):
            buffer_gaps += bool(sent)
            continue
        proposal = actions[0]
        if trace is not None:
            sample["proposal"] = proposal.tolist()
        goal = np.clip(proposal, *arm.limits.T)
        clipped |= goal != proposal
        if stopped.is_set() or clock() >= expires:
            break
        if clock() - min(now, last_camera) > MAX_FRAME_AGE:
            raise RuntimeError("Observation is too old to command the arm.")
        previous = arm.write_goals(goal, only_changed=True)
        if trace is not None:
            sample["sent_goal"] = previous.tolist()
        actions = actions[1:]
        sent += 1
    rate = sent / max(PERIOD, clock() - started)
    if stopped.is_set():
        reason = "Operator stop"
    if trace is not None:
        trace["result"] = reason
    print(f"{reason}; {sent} actions sent ({rate:.1f} Hz).")
    print(
        f"Timing: {buffer_gaps} empty-buffer ticks after startup, "
        f"{camera_misses} ticks without a new camera pair, peak inference {peak_inference * 1000:.0f} ms."
    )
    if clipped.any():
        print(f"Position limits clipped predictions for: {joint_list(clipped)}.")
    return reason == "Operator finished trial" and not stopped.is_set()


def capture_observations(arm, cameras, history_size):
    history = deque(maxlen=history_size)
    expires = time.perf_counter() + 5
    while time.perf_counter() < expires:
        if (pair := cameras.read()) is not None:
            frames, _ = pair
            history.append((arm.read(), frames))
            if len(history) == history_size:
                return tuple(history)
        else:
            history.clear()
        time.sleep(PERIOD)
    raise RuntimeError("Could not capture synchronized frames from both cameras. Check camera indices.")


def preview(arm, cameras, policy, worker, output, *, warm_up=True):
    history = capture_observations(arm, cameras, policy.history)
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in history[-1][1].items():
        Image.fromarray(frame).save(output / f"{name}.jpg")
    if warm_up:
        worker.submit(policy.predict, history).result(timeout=30)
    began = time.perf_counter()
    actions = worker.submit(policy.predict, history).result(timeout=30)
    return history[-1][0], actions, time.perf_counter() - began


@contextmanager
def stop_on_signal(stopped):
    signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    handlers = {sig: signal.signal(sig, lambda *_: stopped.set()) for sig in signals}
    try:
        yield
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


@contextmanager
def motion_with_hold(arm, *, keep_verified_goal=False):
    stopped = Event()
    completed = False
    with stop_on_signal(stopped):
        try:
            yield stopped
            completed = True
        finally:
            if not (keep_verified_goal and completed and not stopped.is_set()):
                try:
                    if arm.hold():
                        print("Holding measured position.")
                except Exception as exc:
                    raise RuntimeError(f"Hold not verified. Use the physical cutoff: {exc}") from exc


def save_pose(arm, path, label):
    powered = arm.check_mode()
    print(f"Motor torque: {'on' if powered else 'off'}. No powered movement will be sent.")
    print("Support the arm if torque is off. Don't push it against powered servos.")
    release_for_teaching = label == "clearance pose" and powered and sys.stdin.isatty()
    if label == "clearance pose":
        print("Choose a raised pose with the whole arm and empty gripper clear of the work area.")
    prompt = f"Type SAVE to {'replace' if path.exists() else 'store'} the {label}"
    if release_for_teaching:
        print("Fully support the arm before releasing torque. It can fall.")
        prompt += ", RELEASE to guide it by hand"
    answer = input(f"{prompt}, or press Enter to cancel: ")
    if answer == "RELEASE" and release_for_teaching:
        arm.release_torque()
        print("Torque is off and stays off. Keep supporting the arm and guide it to the raised pose.")
        answer = input("Type SAVE at the raised pose, or press Enter to cancel: ")
    if answer != "SAVE":
        return
    first = arm.read()
    time.sleep(0.25)
    measured = arm.read()
    arm.check_pose(first)
    arm.check_pose(measured)
    if np.any(np.abs(first - measured) > RETURN_TOLERANCE / 2):
        raise RuntimeError(f"Keep the supported arm still while saving the {label}.")
    target = inset_pose(measured, arm.limits)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "version": 1,
        "calibration_hash": arm.calibration_hash,
        "position": dict(zip(JOINTS, target.tolist(), strict=True)),
    }
    path.write_text(json.dumps(data, indent=2) + "\n")
    print(f"Saved {label} to {path}.")


def load_pose(arm, path, label, *, ghostpath_name=None):
    if not path.is_file():
        command = "save-rest" if label == "rest pose" else "save-clearance"
        raise RuntimeError(f"No {label} at {path}. Run `bash try_policy.sh {command}` first.")
    saved = json.loads(path.read_text())
    if (
        not isinstance(saved, dict)
        or saved.get("version") != 1
        or not (
            saved.get("calibration_hash") == arm.calibration_hash
            or ("calibration_hash" not in saved and path.name == ghostpath_name)
        )
    ):
        raise RuntimeError(f"The saved {label} does not match this arm's calibration.")
    position = saved.get("position")
    if (
        not isinstance(position, dict)
        or set(position) != set(JOINTS)
        or any(type(value) not in (int, float) for value in position.values())
    ):
        raise ValueError(f"The saved {label} must contain a numeric position for all six joints.")
    target = np.array([position[joint] for joint in JOINTS], dtype=float)
    arm.check_pose(target)
    return inset_pose(target, arm.limits)


def load_rest_pose(arm, path, robot_id):
    ghostpath_name = f"{robot_id}-{arm.calibration_hash}-rest.json"
    target = load_pose(arm, path, "rest pose", ghostpath_name=ghostpath_name)
    print(f"Rest pose: {path}")
    return target


def leg_times(points):
    return np.max(np.abs(np.diff(points, axis=0)) / RETURN_SPEED, axis=1)


class NoRecordedReturn(RuntimeError):
    pass


def recorded_return(reference, origin, target, limits):
    import pyarrow.parquet as pq

    columns = ["episode_index", "frame_index", STATE]
    rows = pq.read_table(reference / "train" / "data", columns=columns)
    rows = rows.sort_by([(column, "ascending") for column in columns[:2]])
    episodes = rows["episode_index"].to_numpy()
    frames = rows["frame_index"].to_numpy()
    positions = np.asarray(rows[STATE].to_pylist())
    if positions.shape != (len(episodes), len(JOINTS)) or not np.isfinite(positions).all():
        raise ValueError("The training poses for recorded return are invalid.")
    poses = inset_pose(positions, limits)
    poses[:, -1] = origin[-1]
    best = None
    for indices in np.split(np.arange(len(episodes)), np.flatnonzero(np.diff(episodes)) + 1):
        if not len(indices) or not np.array_equal(frames[indices], np.arange(len(indices))):
            continue
        route = poses[indices]
        gap = np.abs(route - origin)
        entry_gaps = gap[:, :-1].max(axis=1)
        path_cost = np.r_[0.0, np.cumsum(leg_times(route))]
        entry_cost = (gap / RETURN_SPEED).max(axis=1)
        home_cost = leg_times(np.stack((route[0], target)))[0]
        duration = path_cost + entry_cost + home_cost + RETURN_RAMP + 2 * RETURN_SMOOTH_RADIUS
        reachable = duration <= MAX_RETURN_SECONDS
        matches = np.flatnonzero(reachable & (entry_gaps <= DEMO_RETURN_MATCH))
        if len(matches):
            frame = int(matches[np.argmin(duration[matches])])
            rank = (False, 0, duration[frame])
        else:
            matches = np.flatnonzero(reachable & (entry_gaps <= DEMO_RETURN_ALIGNMENT_LIMIT))
            if not len(matches):
                continue
            choice = np.lexsort((duration[matches], entry_gaps[matches]))[0]
            frame = int(matches[choice])
            rank = (True, entry_gaps[frame], duration[frame])
        if best is None or rank < best[0]:
            best = (rank, int(episodes[indices[0]]), frame, route[: frame + 1][::-1])
    if best is None:
        raise NoRecordedReturn("No recorded demo route matches this arm pose.")
    _, episode, frame, waypoints = best
    return episode, frame, waypoints


def return_samples(duration):
    if duration > MAX_RETURN_SECONDS:
        raise NoRecordedReturn("The return would take too long. Use a shorter route.")
    steps = max(1, int(np.ceil(duration / PERIOD)))
    return np.arange(1, steps + 1) / steps


def smoothed_polyline(points, times, progress, radius):
    widths = np.diff(times)[:, None]
    slopes = np.diff(points, axis=0) / widths
    areas = (points[:-1] + points[1:]) * widths / 2
    integrals = np.vstack((np.zeros(len(JOINTS)), np.cumsum(areas, axis=0)))

    def integral_at(query):
        clipped = np.clip(query, times[0], times[-1])
        segment = np.clip(np.searchsorted(times, clipped, side="right") - 1, 0, len(slopes) - 1)
        local = (clipped - times[segment])[:, None]
        offset = (query - clipped)[:, None]
        endpoint = np.where(offset < 0, points[0], points[-1])
        return integrals[segment] + local * (points[segment] + local * slopes[segment] / 2) + (
            offset * endpoint
        )

    result = (integral_at(progress + radius) - integral_at(progress - radius)) / (2 * radius)
    return np.clip(result, points.min(axis=0), points.max(axis=0))


def return_goals(origin, target, via):
    if not len(via):
        travel = np.abs(target - origin)
        duration = max(
            1.875 * np.max(travel / RETURN_SPEED),
            np.sqrt(5.774 * np.max(travel / RETURN_ACCELERATION)),
        )
        ratio = return_samples(duration)
        blend = ratio**3 * (10 + ratio * (-15 + 6 * ratio))
        goals = origin + blend[:, None] * (target - origin)
    else:
        points = np.vstack((origin, via, target))
        lengths = leg_times(points)
        keep = np.r_[True, lengths > 1e-9]
        times = np.r_[0.0, np.cumsum(lengths)][keep]
        if len(times) == 1:
            return target[None, :]
        radius = RETURN_SMOOTH_RADIUS
        span = times[-1] + 2 * radius
        ramp = min(RETURN_RAMP, span)
        duration = span + ramp
        stretch = 1.0
        while True:
            elapsed = return_samples(duration * stretch) * duration
            edge = np.minimum(elapsed, duration - elapsed)
            fraction = np.minimum(edge / ramp, 1)
            eased = ramp * fraction**3 * (1 - fraction / 2) + np.maximum(edge - ramp, 0)
            progress = np.where(elapsed < duration / 2, eased, span - eased) - radius
            goals = smoothed_polyline(points[keep], times, progress, radius)
            goals[-1] = target
            velocity = np.diff(np.vstack((origin, goals)), axis=0) / PERIOD
            acceleration = np.diff(np.pad(velocity, ((1, 1), (0, 0))), axis=0) / PERIOD
            excess = np.max(np.abs(acceleration)) / RETURN_ACCELERATION
            if excess <= 1:
                break
            stretch *= max(1.03, np.sqrt(excess))
    goals[-1] = target
    return goals


def recent_trial_return(arm, origin, expected, target):
    best = None
    for policy in ("act", "diffusion"):
        path = TRIAL_OUTPUT / f"{policy}-last-rollout.json"
        try:
            trace = json.loads(path.read_text())
            if trace["calibration_hash"] != arm.calibration_hash or tuple(trace["joints"]) != JOINTS:
                continue
            ticks = trace["ticks"]
            if not 2 <= len(ticks) <= 1 + MAX_TRIAL_SECONDS / PERIOD:
                continue
            elapsed = np.asarray([tick["t"] for tick in ticks], dtype=float)
            poses = np.asarray([tick["pose"] for tick in ticks], dtype=float)
        except (OSError, ValueError, TypeError, KeyError):
            continue
        if poses.shape != (len(ticks), len(JOINTS)) or not np.isfinite(poses).all():
            continue
        low, high = arm.limits.T
        if np.any((poses < low - 1e-8) | (poses > high + 1e-8)):
            continue
        intervals = np.diff(elapsed)
        if (
            not np.isfinite(elapsed).all()
            or not 0 <= elapsed[0] <= PERIOD
            or elapsed[-1] > MAX_TRIAL_SECONDS
            or np.any((intervals <= 0) | (intervals > RETURN_WATCHDOG))
            or np.any(np.abs(np.diff(poses, axis=0)) > intervals[:, None] * SPEED + 1)
            or np.any(np.abs(poses[0] - expected) > START_TOLERANCE)
            or route_entry_gap(origin, poses[-1]) > 2
        ):
            continue
        via = inset_pose(poses[::-1], arm.limits)
        via[:, -1] = origin[-1]
        if route_entry_gap(origin, via[0]) > DEMO_RETURN_MATCH:
            continue
        try:
            steps = len(return_goals(origin, target, via))
        except NoRecordedReturn:
            continue
        if best is None or steps < best[0]:
            best = (steps, via, policy)
    if best is None:
        raise NoRecordedReturn(
            "No return route from this pose. Use save-clearance to save a raised waypoint, "
            "or reposition by hand with torque off while supporting the arm."
        )
    _, via, policy = best
    return via, f"the measured path of the last {policy.upper()} trial"


class LoadTrim:
    def __init__(self, limits):
        self.filtered_error = np.zeros(len(JOINTS))
        self.bias = np.zeros(len(JOINTS))
        self.soft_low, self.soft_high = inset_pose(limits.T, limits)

    def update(self, reference, measured, dt, *, active=True):
        error = np.where(active, reference - measured, 0)
        self.filtered_error += min(1, dt / 0.20) * (error - self.filtered_error)
        residual = np.sign(self.filtered_error) * np.maximum(0, np.abs(self.filtered_error) - 0.7)
        correction = np.clip(0.8 * residual, -RETURN_TRIM_RATE, RETURN_TRIM_RATE)
        self.bias = np.clip(
            self.bias + np.where(active, correction, 0) * dt, -RETURN_TRIM_LIMIT, RETURN_TRIM_LIMIT
        )

    def goal(self, reference):
        return np.clip(
            reference + self.bias,
            np.minimum(reference, self.soft_low),
            np.maximum(reference, self.soft_high),
        )


class ReturnMotion:
    def __init__(self, arm, origin, stopped, tracking_limit=RETURN_TRACKING_LIMIT):
        self.arm = arm
        self.stopped = stopped
        self.reference = self.command = origin
        self.tracking_limit = tracking_limit
        self.goal_lead = tracking_limit - 0.5 / arm.scale
        self.trim = LoadTrim(arm.limits)

    def follow(self, goals, *, expected, tolerance):
        step = 0
        best_gap = np.full(len(JOINTS), np.inf)
        started = previous_tick = time.perf_counter()
        last_progress = np.full(len(JOINTS), started)
        deadline = started + len(goals) * PERIOD * 2 + 5
        while not self.stopped.wait(PERIOD):
            self.arm.verify()
            measured = self.arm.read()
            self.arm.check_pose(measured)
            if self.stopped.is_set():
                return
            now = time.perf_counter()
            elapsed, previous_tick = now - previous_tick, now
            if elapsed > RETURN_WATCHDOG:
                raise RuntimeError("The return loop missed its deadline.")
            tracking_gap = np.abs(self.reference - measured)
            drifted = (tracking_gap > self.tracking_limit) | (
                np.abs(self.command - measured) > self.tracking_limit + RETURN_TRIM_LIMIT
            )
            if drifted.any():
                details = pose_error_details(measured, self.reference, drifted)
                raise RuntimeError(f"Return tracking error: {details}.")
            settling = step == len(goals)
            goal = expected if settling else goals[step]
            requested_gap = np.abs(goal - measured)
            waiting = requested_gap > (tolerance if settling else self.goal_lead)
            if waiting.any():
                gap = requested_gap if settling else tracking_gap
                progressed = gap <= best_gap - RETURN_PROGRESS
                best_gap[progressed] = gap[progressed]
                best_gap[~waiting] = np.inf
                last_progress[progressed | ~waiting] = now
                stalled = waiting & (now - last_progress >= RETURN_STALL_SECONDS)
                if stalled.any():
                    details = pose_error_details(measured, self.reference, stalled)
                    raise RuntimeError(f"Return stalled: {details}. Check for load or obstruction.")
            elif settling:
                return
            else:
                self.reference = goal
                step += 1
                best_gap.fill(np.inf)
            if now >= deadline:
                raise RuntimeError("The return ran out of time before reaching the target pose.")
            self.trim.update(self.reference, measured, min(elapsed, 1.3 * PERIOD))
            if not self.stopped.is_set():
                self.command = self.arm.write_goals(
                    self.trim.goal(self.reference), only_changed=True
                )


def route_entry_gap(pose, entry):
    return np.max(np.abs(pose[:-1] - entry[:-1]))


def follow_return(arm, origin, target, via, stopped, *, expected, tolerance):
    motion = ReturnMotion(arm, origin, stopped)
    if len(via) and route_entry_gap(origin, via[0]) > DEMO_RETURN_MATCH:
        entry = via[0]
        alignment = return_goals(origin, entry, via[:0])
        entry_tolerance = RETURN_TOLERANCE.copy()
        entry_tolerance[:-1] = DEMO_RETURN_MATCH - 0.5
        print("Aligning to the recorded route.", flush=True)
        motion.follow(alignment, expected=entry, tolerance=entry_tolerance)
        if stopped.is_set():
            return
        arm.verify()
        measured = arm.read()
        arm.check_pose(measured)
        if route_entry_gap(measured, entry) > DEMO_RETURN_MATCH:
            raise RuntimeError("Could not reach the recorded return route.")
        origin, via = entry, via[1:]
        print("Matched the recorded route. Continuing the reset.", flush=True)
    goals = return_goals(origin, target, via)
    motion.follow(goals, expected=expected, tolerance=tolerance)


def validate_taught_return(arm, lift, home, expected):
    for points in (lift, home):
        if (
            points.ndim != 2
            or points.shape[1] != len(JOINTS)
            or not 2 <= len(points) <= MAX_RETURN_SECONDS / PERIOD + 2
            or not np.isfinite(points).all()
        ):
            raise ValueError("A taught return segment has invalid samples.")
        if not np.allclose(points, inset_pose(points, arm.limits), rtol=0, atol=1e-8):
            raise ValueError("Teach the return away from the arm joint travel limits.")
        if np.any(np.abs(np.diff(points, axis=0)) > TAUGHT_SAMPLE_STEP):
            raise ValueError("The taught return has a joint jump. Record it again more slowly.")
    if not np.array_equal(lift[-1], home[0]):
        raise ValueError("The two taught segments must meet at the clearance pose.")
    if np.all(np.abs(lift[-1, :-1] - lift[0, :-1]) <= 2 * RETURN_TOLERANCE[:-1]):
        raise ValueError("No distinct clearance pose was recorded.")
    if np.any(np.abs(home[-1] - expected) > START_TOLERANCE - RETURN_TOLERANCE):
        raise ValueError("Finish teaching closer to the printed demo start.")
    if 1.5 * (leg_times(lift).sum() + leg_times(home).sum()) > MAX_RETURN_SECONDS:
        raise ValueError("The taught return is too long to replay.")


def capture_return_leg(arm, first, *, expected=None):
    points = [first]
    started = next_report = time.perf_counter()
    while True:
        finished = finish_requested()
        if set(arm.read_register("Torque_Enable").values()) != {0}:
            raise RuntimeError("Torque changed during teaching. No path saved.")
        position = arm.read()
        arm.check_pose(position)
        points.append(position)
        if finished:
            if expected is not None:
                print()
            return np.asarray(points)
        now = time.perf_counter()
        if now - started >= MAX_RETURN_SECONDS:
            raise RuntimeError("Teaching timed out. No path saved.")
        if expected is not None and now >= next_report:
            errors = " ".join(f"{error:+.1f}" for error in position - expected)
            print(f"\rJoint offsets from demo start: {errors:<42}", end="", flush=True)
            next_report = now + 0.25
        time.sleep(PERIOD)


def save_taught_return(arm, path, expected):
    if not sys.stdin.isatty():
        raise RuntimeError("Teaching a return requires an interactive terminal.")
    arm.check_mode()
    print(
        "Start at the pose where you normally finish. Empty the gripper and leave the bowl fixed."
    )
    print("Support the arm before proceeding. Teaching releases torque; the arm can fall.")
    print("Once released, torque stays off even if teaching fails or is cancelled.")
    print("Stay away from joint travel limits and leave generous clearance along both segments.")
    aim = inset_pose(expected, arm.limits)
    print("Demo start target:", dict(zip(JOINTS, np.round(aim, 1).tolist(), strict=True)))
    prompt = "replace the saved route" if path.exists() else "record a new return route"
    if input(f"Type TEACH to {prompt}, or press Enter to cancel: ") != "TEACH":
        return
    arm.release_torque()
    first = arm.read()
    arm.check_pose(first)
    print("Guide the arm up. Press Enter only when all links are well clear of the bowl and table.")
    lift = capture_return_leg(arm, first)
    print("Guide the arm along a clear path from here to the demo start, then press Enter.")
    home = capture_return_leg(arm, lift[-1], expected=aim)
    validate_taught_return(arm, lift, home, expected)
    data = {
        "version": 1,
        "calibration_hash": arm.calibration_hash,
        "lift": lift.tolist(),
        "home": home.tolist(),
    }
    path.write_text(json.dumps(data) + "\n")
    print(f"Saved the lift and return to {path}. Torque is off; keep the arm supported.")


def load_taught_return(arm, path, expected):
    data = json.loads(path.read_text())
    if (
        not isinstance(data, dict)
        or data.get("version") != 1
        or data.get("calibration_hash") != arm.calibration_hash
    ):
        raise ValueError("The taught return does not match this arm's calibration.")
    try:
        lift = np.asarray(data.get("lift"), dtype=float)
        home = np.asarray(data.get("home"), dtype=float)
    except TypeError as exc:
        raise ValueError("The taught return has invalid samples.") from exc
    validate_taught_return(arm, lift, home, expected)
    return lift, home


def verify_held_return(arm, stopped, expected, label, tolerance):
    if stopped.wait(0.25):
        print("Return stopped.")
        return False
    arm.verify()
    measured = arm.read()
    arm.check_pose(measured)
    outside = np.abs(measured - expected) > tolerance
    if outside.any():
        details = pose_error_details(measured, expected, outside)
        raise RuntimeError(
            f"The arm drifted outside the target tolerance while holding: {details}."
        )
    print(f"Reached the {label}. Holding the verified goal with torque on.")
    return True


def park_profile(held, target):
    distance = np.abs(target - held)
    duration = max(
        1.0,
        np.max(1.875 * distance / PARK_SPEED),
        np.max(np.sqrt(5.774 * distance / PARK_ACCELERATION)),
    )
    moving = distance >= 0.08
    speed = np.where(moving, np.minimum(PARK_SPEED, 2 * distance / duration), 5.0)
    acceleration = np.where(moving, np.minimum(PARK_ACCELERATION, 4 * distance / duration**2), 25.0)
    return duration, speed, acceleration


class NativePark:
    """Supervise the firmware move and trim only steady load error at the endpoint."""

    def __init__(self, measured, held, target, limits, started, duration):
        self.target = target
        self.duration = duration
        self.started = self.last = self.next_trim = started
        self.low = np.minimum(np.minimum(held, target), measured) - 2.6
        self.high = np.maximum(np.maximum(held, target), measured) + 2.6
        self.best_gap = np.full(len(JOINTS), np.inf)
        self.last_progress = np.full(len(JOINTS), started)
        self.stall_window = max(1.8, min(4.5, duration / 4))
        self.trim = LoadTrim(limits)
        self.settled = None

    def step(self, now, measured):
        dt, self.last = now - self.last, now
        if not 0 <= dt <= RETURN_WATCHDOG:
            raise RuntimeError("The park loop missed its deadline.")
        off_route = (measured < self.low) | (measured > self.high)
        if off_route.any():
            details = pose_error_details(measured, self.target, off_route)
            raise RuntimeError(f"Arm left the parking corridor: {details}.")
        gap = np.abs(measured - self.target)
        outside = gap > PARK_TOLERANCE
        progressed = ~outside | (self.best_gap - gap >= 0.30)
        self.best_gap[progressed] = gap[progressed]
        self.last_progress[progressed] = now
        idle = now - self.last_progress
        near_load = (RETURN_TRIM_LIMIT > 0) & (gap < LEAD)
        can_trim = near_load & (np.abs(self.trim.bias) < RETURN_TRIM_LIMIT - 0.15) & (idle < 4.8)
        stalled = outside & (idle > self.stall_window) & ~can_trim
        if stalled.any():
            details = pose_error_details(measured, self.target, stalled)
            raise RuntimeError(f"Parking stalled: {details}. Check for load or obstruction.")
        elapsed = now - self.started
        if elapsed > 2 * self.duration + 5:
            raise RuntimeError("The arm could not settle at the rest pose in time.")
        if elapsed < self.duration:
            return None, False
        if outside.any():
            self.settled = None
            active = outside & near_load
            if active.any():
                self.trim.update(self.target, measured, min(dt, 1.3 * PARK_PERIOD), active=active)
                if now >= self.next_trim:
                    self.next_trim = now + 0.080
                    return self.trim.goal(self.target), False
            return None, False
        if self.settled is None or np.any(np.abs(measured - self.settled[1]) > PARK_SETTLE_DRIFT):
            self.settled = now, measured.copy()
        return None, now - self.settled[0] >= PARK_SETTLE_SECONDS


def run_park(arm, target, *, clear_sweep=False):
    powered = arm.check_mode()
    origin = arm.read()
    arm.check_pose(target)
    print(f"{'Joint':<16}{'Measured':>10}{'Rest Pose':>14}")
    for joint, measured, goal in zip(JOINTS, origin, target, strict=True):
        print(f"{joint:<16}{measured:10.1f}{goal:14.1f}")
    if not clear_sweep or not sys.stdin.isatty():
        print("No motion. Use park --clear-sweep in an interactive terminal to confirm parking.")
        return False
    if not powered:
        raise RuntimeError("Torque is off. Parking requires the arm to be holding already.")
    print("The arm will move directly to rest. This move does not avoid obstacles.")
    print("Remove the cube and bowl, empty the gripper, and clear the entire sweep.")
    print("Stay with the arm and keep the motor-power cutoff in reach.")
    if input("Type SWEEP-CLEAR to park, or press Enter to cancel: ") != "SWEEP-CLEAR":
        return False

    def check_origin(measured):
        if np.any(np.abs(measured - origin) > RETURN_TOLERANCE):
            raise RuntimeError("The arm moved since the park preview. Preview it again.")

    with motion_with_hold(arm, keep_verified_goal=True) as stopped:
        measured, held = arm.motion_start()
        check_origin(measured)
        duration, speed, acceleration = park_profile(held, target)
        arm.set_profile(speed, acceleration, stopped)
        arm.limit_gripper()
        arm.verify()
        measured = arm.read()
        check_origin(measured)
        check_tracking(held, measured)
        if stopped.is_set():
            return False
        print("Parking with a native servo move. Press Ctrl-C to stop and hold.", flush=True)
        arm.armed = True
        started = time.perf_counter()
        arm.write_goals(target, only_changed=True)
        park = NativePark(measured, held, target, arm.limits, started, duration)
        tick = next_verify = started
        while not stopped.wait(max(0.0, tick - time.perf_counter())):
            if time.perf_counter() >= next_verify:
                arm.verify()
                next_verify = time.perf_counter() + 0.3
            measured = arm.read()
            now = time.perf_counter()
            tick = max(tick + PARK_PERIOD, now)
            command, done = park.step(now, measured)
            if stopped.is_set():
                break
            if done:
                return verify_held_return(arm, stopped, target, "rest pose", PARK_TOLERANCE)
            if command is not None:
                arm.write_goals(command, only_changed=True)
        print("Parking stopped.")
        return False


def matching_taught_return(origin, route):
    if route is None:
        return None
    lift, home = route
    gaps = (np.abs(lift - origin) / RETURN_TOLERANCE).max(axis=1)
    entry = int(np.argmin(gaps))
    if gaps[entry] <= 1:
        return lift[entry:], home
    return None


def replay_taught_return(
    arm, origin, lift, home, expected, tolerance, *, confirmed=False, require_powered=False
):
    entry, clearance = lift[0], lift[-1]
    off_route = np.abs(origin - entry) > RETURN_TOLERANCE
    if off_route.any():
        details = pose_error_details(origin, entry, off_route)
        print(f"No return motion sent. Not at the start of the taught lift: {details}.")
        return False
    first_leg = return_goals(origin, clearance, lift[:-1])
    second_leg = return_goals(clearance, home[-1], home[1:-1])
    seconds = (len(first_leg) + len(second_leg)) * PERIOD
    print(f"Taught return: lift, then return to demo start (~{seconds:.0f}s).")
    print("Proceed only with the bowl unchanged, the gripper empty, and the taught path clear.")
    print(
        "Support the arm if torque is off. Keep the cutoff in reach; there is no obstacle detection."
    )
    if not sys.stdin.isatty():
        return False
    if not confirmed and input("Type RETURN to replay, or press Enter to cancel: ") != "RETURN":
        return False

    def check_origin(measured):
        if np.any(np.abs(measured - entry) > RETURN_TOLERANCE):
            raise RuntimeError("The arm moved outside the taught lift entry. No return started.")

    with motion_with_hold(arm, keep_verified_goal=True) as stopped:
        latched = arm.arm(
            check_origin,
            stopped,
            speed=RETURN_SPEED,
            acceleration=RETURN_ACCELERATION,
            require_powered=confirmed or require_powered,
        )
        print("Lifting along the taught path. Press Ctrl-C to stop and hold.", flush=True)
        motion = ReturnMotion(arm, latched, stopped, TAUGHT_TRACKING_LIMIT)
        motion.follow(
            return_goals(latched, clearance, lift[:-1]),
            expected=clearance,
            tolerance=RETURN_TOLERANCE,
        )
        if not stopped.wait(0.25):
            arm.verify()
            if np.any(np.abs(arm.read() - clearance) > RETURN_TOLERANCE):
                raise RuntimeError("Clearance pose not reached; stopped before returning home.")
            print("Clearance pose verified. Following the taught route home.", flush=True)
            motion.follow(
                second_leg,
                expected=expected,
                tolerance=tolerance,
            )
        return verify_held_return(arm, stopped, expected, "demo start", tolerance)


def clearance_waypoint(arm, reference, origin, target):
    if reference is None or not (path := reference / CLEARANCE_FILE).is_file():
        return None
    try:
        waypoint = load_pose(arm, path, "clearance pose")
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Saved clearance pose is unavailable: {error}")
        return None
    travel_limit = DIRECT_RETURN_TRAVEL[:-1]
    if np.any(np.abs(waypoint[:-1] - origin[:-1]) > travel_limit) or np.any(
        np.abs(target[:-1] - waypoint[:-1]) > travel_limit
    ):
        print("Saved clearance pose is too far for one of the two legs; checking recorded routes.")
        return None
    waypoint[-1] = origin[-1]
    return waypoint


def run_return(
    arm,
    expected,
    label,
    tolerance=RETURN_TOLERANCE,
    reference=None,
    *,
    clear_sweep=False,
    require_powered=False,
):
    powered = arm.check_mode()
    if require_powered and not powered:
        raise RuntimeError("Torque is off. No automatic return started.")
    origin = arm.read()
    arm.check_pose(origin)
    if np.all(np.abs(expected - origin) <= tolerance):
        print(f"Already within tolerance of the {label}. No move sent.")
        return True
    target = inset_pose(expected, arm.limits)
    print(f"{'Joint':<16}{'Measured':>10}{label.title():>14}")
    for name, measured, goal in zip(JOINTS, origin, target, strict=True):
        print(f"{name:<16}{measured:10.1f}{goal:14.1f}")
    if not clear_sweep:
        path = reference / TAUGHT_RETURN_FILE if reference is not None else None
        if path is not None and path.is_file():
            route = load_taught_return(arm, path, expected)
            return replay_taught_return(
                arm,
                origin,
                *(matching_taught_return(origin, route) or route),
                expected,
                tolerance,
                require_powered=require_powered,
            )
        print(f"No return motion sent. Motor torque is {'on' if powered else 'off'}.")
        if reference is not None:
            print("Use save-return to teach a lift-then-home route for this scene.")
            print("Or run 'bash try_policy.sh trial act' for guided setup and a trial.")
        print("Support the arm with torque off before repositioning it by hand.")
        print("Only use --clear-sweep for powered return with the cube and bowl removed.")
        return False
    no_via = np.empty((0, len(JOINTS)))
    via, entry_limit = no_via, None
    waypoint = clearance_waypoint(arm, reference, origin, target)
    if waypoint is not None:
        first_leg = return_goals(origin, waypoint, no_via)
        second_leg = return_goals(waypoint, target, no_via)
        seconds = (len(first_leg) + len(second_leg)) * PERIOD
        angles = ", ".join(
            f"{name} {angle:.1f}°" for name, angle in zip(JOINTS[:-1], waypoint[:-1], strict=True)
        )
        print(f"Two smooth legs via the saved raised waypoint (~{seconds:.0f}s plus settling).")
        print(f"Waypoint: {angles}")
        print("Verify both sweeps, including the table. This is not a vertical Cartesian lift.")
    elif (direct_excess := np.abs(target - origin) > DIRECT_RETURN_TRAVEL).any():
        if reference is None:
            raise RuntimeError(f"Too far for a direct return to rest: {joint_list(direct_excess)}.")
        try:
            episode, frame, via = recorded_return(reference, origin, target, arm.limits)
            seconds = len(return_goals(origin, target, via)) * PERIOD
            entry_limit = DEMO_RETURN_ALIGNMENT_LIMIT
            source = f"training episode {episode}, frame {frame}"
        except NoRecordedReturn:
            via, source = recent_trial_return(arm, origin, expected, target)
            entry_limit = DEMO_RETURN_MATCH
            seconds = len(return_goals(origin, target, via)) * PERIOD
        print(f"Recorded reset: reverse route from {source} (~{seconds:.0f}s plus settling).")
        if (entry_gap := route_entry_gap(origin, via[0])) > DEMO_RETURN_MATCH:
            print(f"The arm first aligns to the route (largest joint change: {entry_gap:.1f}°).")
        print("Clear the pickup and bowl areas: the arm retraces a recorded path.")
    else:
        seconds = len(return_goals(origin, target, no_via)) * PERIOD
        print(f"Smooth direct joint-space return (~{seconds:.0f}s plus settling).")
    if not sys.stdin.isatty():
        print("No motion. An interactive terminal is required to confirm the return.")
        return False
    print("Remove the cube and bowl, empty the gripper, and clear the entire sweep.")
    print("This move does not avoid obstacles.")
    if not powered:
        print("Torque is off. Support the arm before confirming.")
    print("Stay with the arm and keep the motor-power cutoff in reach.")
    if input("Type SWEEP-CLEAR to confirm, or press Enter to cancel: ") != "SWEEP-CLEAR":
        return False

    def check_origin(measured):
        if np.any(np.abs(measured - origin) > RETURN_TOLERANCE):
            raise RuntimeError("The arm moved since the preview. Preview it again.")
        if waypoint is not None:
            if np.any(np.abs(measured[:-1] - waypoint[:-1]) > DIRECT_RETURN_TRAVEL[:-1]):
                raise RuntimeError(
                    "The arm moved too far from the clearance waypoint. Preview it again."
                )
            return
        if entry_limit is not None and route_entry_gap(measured, via[0]) > entry_limit:
            raise RuntimeError(
                "The arm moved away from the recorded return route. Preview it again."
            )
        if entry_limit is None and np.any(np.abs(measured - target) > DIRECT_RETURN_TRAVEL):
            raise RuntimeError("The arm moved away from the direct return range. Preview it again.")
        return_goals(measured, target, via)

    with motion_with_hold(arm, keep_verified_goal=True) as stopped:
        latched = arm.arm(
            check_origin,
            stopped,
            speed=RETURN_SPEED,
            acceleration=RETURN_ACCELERATION,
            require_powered=require_powered,
        )
        print(
            f"Returning to the {label} at the arm's pace. Press Ctrl-C to stop and hold.",
            flush=True,
        )
        if waypoint is not None:
            waypoint[-1] = latched[-1]
            motion = ReturnMotion(arm, latched, stopped)
            motion.follow(
                return_goals(latched, waypoint, no_via),
                expected=waypoint,
                tolerance=RETURN_TOLERANCE,
            )
            if not verify_held_return(arm, stopped, waypoint, "clearance waypoint", RETURN_TOLERANCE):
                return False
            print("Clearance waypoint verified. Returning to the start.", flush=True)
            motion.follow(
                return_goals(waypoint, target, no_via), expected=expected, tolerance=tolerance
            )
        else:
            via[:, -1] = latched[-1]
            follow_return(arm, latched, target, via, stopped, expected=expected, tolerance=tolerance)
        return verify_held_return(arm, stopped, expected, label, tolerance)


def finish_requested():
    if not select([sys.stdin], [], [], 0)[0]:
        return False
    line = sys.stdin.readline()
    if not line:
        raise EOFError
    return line == "\n"


def start_ready(position, start, limits):
    low, high = limits.T
    return np.all(
        (position >= low) & (position <= high) & (np.abs(position - start) <= START_TOLERANCE)
    )


def guide_to_start(arm, start):
    if arm.check_mode():
        print("The motors are holding. Do not push against them.")
        print("Fully support the arm before releasing torque; it can fall.")
        if input("Type RELEASE only once fully supported, or press Enter to cancel: ") != "RELEASE":
            return False
        arm.release_torque()
    aim = inset_pose(start, arm.limits)
    print("Torque is off. Support the arm and guide it to the demo start along a clear path.")
    print("Numbers show how far to move each joint (degrees, gripper percentage points).")
    print("Press Enter when READY, or Ctrl-C to cancel. Keep the arm supported.")
    widths = tuple(len(joint) + 1 for joint in JOINTS)
    print("".join(f"{joint:>{width}}" for joint, width in zip(JOINTS, widths, strict=True)))
    last_status = None
    try:
        while True:
            if arm.check_mode():
                raise RuntimeError("Torque is no longer off. Stop guiding the arm.")
            position = arm.read()
            ready = start_ready(position, start, arm.limits)
            offsets = "".join(
                f"{delta:+{width}.1f}" for delta, width in zip(aim - position, widths, strict=True)
            )
            status = f"{offsets}   {'READY' if ready else 'align':<5}"
            if status != last_status:
                print(f"\r{status}", end="", flush=True)
                last_status = status
            if finish_requested() and ready:
                return True
            time.sleep(0.15)
    finally:
        print()


def offer_sweep_return(arm, start, reference, *, require_powered=False):
    print("No matching taught lift. A powered reset is only available with the sweep cleared.")
    return run_return(
        arm,
        start,
        "demo start",
        START_TOLERANCE,
        reference,
        clear_sweep=True,
        require_powered=require_powered,
    )


def prepare_trial_start(arm, start, route, reference=None):
    origin = arm.read()
    if start_ready(origin, start, arm.limits):
        return True
    if (matched := matching_taught_return(origin, route)) is not None:
        arm.check_pose(origin)
        returned = replay_taught_return(arm, origin, *matched, start, START_TOLERANCE)
    elif reference is not None:
        returned = offer_sweep_return(arm, start, reference)
    else:
        return guide_to_start(arm, start)
    return returned and not input("Set the cube and bowl. Press Enter to preview, or type STOP: ")


def finish_auto_return(arm, start, reference, route, finished):
    arm.verify()
    origin = arm.read()
    arm.check_pose(origin)
    if np.all(np.abs(origin - start) <= START_TOLERANCE):
        print("Already within tolerance of the demo start. No return needed.")
        return
    if not finished:
        print("Time limit reached. The arm is holding until you confirm a return.")
    if (matched := matching_taught_return(origin, route)) is not None:
        replay_taught_return(
            arm, origin, *matched, start, START_TOLERANCE, confirmed=finished, require_powered=True
        )
    else:
        offer_sweep_return(arm, start, reference, require_powered=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=("preview", "trial", "reset", "save-return", "save-clearance", "save-rest", "park"),
    )
    parser.add_argument("policy", choices=("act", "diffusion"), nargs="?")
    parser.add_argument("--port", help="Serial port; auto-detected if exactly one USB port matches")
    parser.add_argument("--workspace", type=int, default=0, help="Workspace camera index")
    parser.add_argument("--wrist", type=int, default=1, help="Wrist camera index")
    parser.add_argument("--robot-id", default="my_awesome_follower_arm")
    parser.add_argument("--calibration-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("data/blue-cube"))
    parser.add_argument("--device")
    parser.add_argument(
        "--seconds",
        type=float,
        help=f"Optional trial timeout in seconds (max {MAX_TRIAL_SECONDS})",
    )
    parser.add_argument("--reset", action="store_true", help="Check the demo start before a trial")
    parser.add_argument(
        "--clear-sweep",
        action="store_true",
        help="Offer powered return only after removing the cube and bowl and clearing the sweep",
    )
    parser.add_argument(
        "--rest-pose", type=Path, help="Override the median training episode start with a pose file"
    )
    return_options = parser.add_mutually_exclusive_group()
    return_options.add_argument(
        "--return-to-rest", action="store_true", help="Offer parking after a normal trial"
    )
    return_options.add_argument(
        "--return-to-start", action="store_true", help="Offer the demo start after a normal trial"
    )
    return_options.add_argument(
        "--auto-return",
        action="store_true",
        help="Use a matching taught lift or offer a cleared-sweep reset before and after a trial",
    )
    args = parser.parse_args()
    if (args.mode in {"preview", "trial"}) != (args.policy is not None):
        parser.error("Choose act or diffusion for preview/trial only.")
    if args.mode == "trial" and not sys.stdin.isatty():
        parser.error("Run trial in an interactive terminal; piped confirmations are not accepted.")
    if args.mode != "trial" and (
        args.reset or args.return_to_rest or args.return_to_start or args.auto_return
    ):
        parser.error("--reset and the trial return options require trial mode.")
    if args.auto_return and (args.reset or args.clear_sweep):
        parser.error("--auto-return already offers resets; use it without --reset or --clear-sweep.")
    if args.clear_sweep and not (
        args.mode in {"reset", "park"} or args.reset or args.return_to_rest or args.return_to_start
    ):
        parser.error("--clear-sweep requires reset, park, or a trial return option.")
    if (args.seconds is not None and not 0 < args.seconds <= MAX_TRIAL_SECONDS) or min(
        args.workspace, args.wrist
    ) < 0:
        parser.error(f"Use a duration in (0, {MAX_TRIAL_SECONDS}] and nonnegative camera indices.")
    if args.workspace == args.wrist:
        parser.error("Choose different camera indices for workspace and wrist.")
    from serial.tools.list_ports import comports

    port = args.port
    if port is None:
        ports = [entry.device for entry in comports() if entry.vid or "usbmodem" in entry.device]
        if len(ports) != 1:
            parser.error(f"Specify --port. USB serial candidates: {', '.join(ports) or 'none'}.")
        port = ports[0]
    contract, start = load_reference(args.reference)
    arm = Arm(port, args.robot_id, args.calibration_dir, contract)
    return_path = args.reference / TAUGHT_RETURN_FILE
    if args.mode in {"save-rest", "save-clearance", "save-return"}:
        with closing(arm):
            arm.connect()
            if args.mode == "save-return":
                save_taught_return(arm, return_path, start)
            elif args.mode == "save-clearance":
                save_pose(arm, args.reference / CLEARANCE_FILE, "clearance pose")
            else:
                save_pose(arm, args.rest_pose or args.reference / "rest_pose.json", "rest pose")
        return
    reset_to = (start, "demo start", START_TOLERANCE, args.reference)
    rest_target = None
    if args.return_to_rest or args.mode == "park":
        if args.rest_pose is None:
            rest_target = start
            print("Rest pose: median of the training episode starts.")
        else:
            rest_target = load_rest_pose(arm, args.rest_pose, args.robot_id)
    if args.mode in {"park", "reset"}:
        with closing(arm):
            arm.connect()
            if args.mode == "park":
                run_park(arm, rest_target, clear_sweep=args.clear_sweep)
            else:
                run_return(arm, *reset_to, clear_sweep=args.clear_sweep)
        return
    checkpoint = args.checkpoint or Path(
        f"outputs/blue-cube-baselines/{args.policy}/checkpoints/020000/pretrained_model"
    )
    output = TRIAL_OUTPUT
    with ExitStack() as stack:
        stack.callback(arm.close)
        arm.connect()
        print(f"Loading {args.policy.upper()} and opening both cameras before setup.", flush=True)
        policy = Policy(checkpoint, args.policy, args.device)
        worker = ThreadPoolExecutor(max_workers=1)
        stack.callback(worker.shutdown, wait=False, cancel_futures=True)
        cameras = Cameras(stack, contract, {"workspace": args.workspace, "wrist": args.wrist})
        route = None
        if args.mode == "trial":
            worker.submit(
                policy.predict, capture_observations(arm, cameras, policy.history)
            ).result(timeout=30)
            if args.auto_return and return_path.is_file():
                try:
                    route = load_taught_return(arm, return_path, start)
                except (OSError, ValueError) as exc:
                    print(f"Saved lift is unavailable: {exc}")
            if args.reset:
                if not run_return(arm, *reset_to, clear_sweep=args.clear_sweep):
                    return
                if input("Set the cube and bowl. Press Enter to preview, or type STOP to cancel: "):
                    return
            else:
                print("The final preview expects the cube and bowl in their demo positions.")
                if not prepare_trial_start(
                    arm, start, route, args.reference if args.auto_return else None
                ):
                    return
        powered = arm.check_mode()
        pose, actions, latency = preview(
            arm, cameras, policy, worker, output, warm_up=args.mode == "preview"
        )
        print(f"No-motion preview: {args.policy}, {latency * 1000:.0f} ms, views in {output}/")
        print(f"Motor torque: {'on' if powered else 'off'}. Angles in degrees; gripper in %.")
        print(f"{'Joint':<16}{'Measured':>10}{'Demo start':>12}{'First goal':>12}")
        for joint, measured, expected, goal in zip(JOINTS, pose, start, actions[0], strict=True):
            print(f"{joint:<16}{measured:10.1f}{expected:12.1f}{goal:12.1f}")
        try:
            check_start(pose, start)
        except RuntimeError as exc:
            if args.mode == "trial":
                raise
            print(f"Trial not ready: {exc}")
        clipped = np.any(np.clip(actions, *arm.limits.T) != actions, axis=0)
        if clipped.any():
            print(f"Position limits would clip the first chunk for: {joint_list(clipped)}.")
        if args.mode == "preview":
            return
        if latency >= MAX_INFERENCE:
            raise RuntimeError("Inference is too slow for a timed rollout.")
        print(
            "Verify both views, set the cube and bowl, and keep the workspace clear. "
            "Support the arm if torque is off and keep the motor-power cutoff within reach. "
            "Torque will stay on after a trial."
        )
        if args.auto_return:
            if route is not None:
                print("Entering RUN enables both the trial and the supervised return on Enter.")
                print("Return only with an empty gripper, unchanged bowl, and clear taught path.")
            print("Without a matching lift, the runner holds and offers a cleared-sweep reset.")
        if input("Type RUN to enable one trial, or press Enter to cancel: ") != "RUN":
            return
        with (
            trial_diagnostics(
                output / f"{args.policy}-last-rollout.json", arm.calibration_hash
            ) as trace,
            motion_with_hold(arm) as stopped,
        ):
            previous = arm.arm(lambda measured: check_start(measured, start), stopped)
            print("Trial active. Press Ctrl-C to stop and hold.", flush=True)
            if args.auto_return and route is not None:
                print(
                    "Press Enter with an empty gripper and clear path to finish and return.",
                    flush=True,
                )
            elif args.auto_return:
                print("Press Enter to finish and review the reset.", flush=True)
            elif args.return_to_rest:
                print("Press Enter to finish normally and review the park at rest.", flush=True)
            elif args.return_to_start:
                print(
                    "Press Enter to finish normally and review the return to the demo start.",
                    flush=True,
                )
            else:
                print("Press Enter when done to finish and hold.", flush=True)
            finished = rollout(
                arm,
                cameras,
                policy,
                previous,
                worker,
                stopped,
                args.seconds,
                finish=finish_requested,
                trace=trace,
            )
        return_requested = args.auto_return or args.return_to_rest or args.return_to_start
        if return_requested and not stopped.wait(0.25):
            if args.auto_return:
                finish_auto_return(arm, start, args.reference, route, finished)
            else:
                arm.verify()
                if args.return_to_rest:
                    run_park(arm, rest_target, clear_sweep=args.clear_sweep)
                else:
                    run_return(arm, *reset_to, clear_sweep=args.clear_sweep, require_powered=True)


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        raise SystemExit("Cancelled.") from None
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(f"Stopped: {error}") from None
