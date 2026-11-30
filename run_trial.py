"""Standalone, supervised rollout of the saved SO-101 policies."""

import argparse
import hashlib
import json
import signal
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path
from threading import Event

import numpy as np
from PIL import Image

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
VIEWS = ("workspace", "wrist")
STATE = "observation.state"
PERIOD = 1 / 20
STEPS = 8
SIZE = (320, 240)
SPEED = np.array([50] * 5 + [48])
LEAD = np.array([6] * 5 + [9])
START_TOLERANCE = np.array([2.5] * 5 + [5])
MAX_FRAME_AGE = 0.15
MAX_FRAME_SKEW = 0.05
MAX_INFERENCE = 0.25


def joint_list(mask):
    return ", ".join(np.asarray(JOINTS)[mask])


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

    def decode(self, ticks):
        raw = np.array([ticks[joint] for joint in JOINTS])
        if (raw < self.raw_min - 2 * self.scale).any() or (
            raw > self.raw_max + 2 * self.scale
        ).any():
            raise RuntimeError("Encoder position is outside the calibrated range.")
        return (raw - self.zero) * self.sign / self.scale

    def read(self):
        return self.decode(self.read_register("Present_Position"))

    def check_mode(self):
        torque = set(self.read_register("Torque_Enable").values())
        if torque not in ({0}, {1}) or set(self.read_register("Operating_Mode").values()) != {0}:
            raise RuntimeError("Expected uniform torque and position-mode servos.")
        if any(value & 0x10 for value in self.read_register("Phase").values()):
            raise RuntimeError("Servo phase differs from the supported position configuration.")
        return torque == {1}

    def write_goals(self, goals, joints=JOINTS):
        if np.shape(goals) != (len(JOINTS),) or not np.isfinite(goals).all():
            raise RuntimeError("Refusing an invalid motor goal.")
        ticks = np.rint(goals * self.scale * self.sign + self.zero)
        ticks = np.clip(ticks, self.raw_min, self.raw_max).astype(int)
        command = {joint: int(value) for joint, value in zip(JOINTS, ticks, strict=True)}
        self.bus.sync_write(
            "Goal_Position", {joint: command[joint] for joint in joints}, normalize=False
        )
        self.sent = command
        return self.decode(command)

    def arm(self, start, stopped):
        powered = self.check_mode()
        measured = self.read()
        low, high = self.limits.T
        if np.any((measured < low) | (measured > high)):
            raise RuntimeError("Move inside the calibrated range before enabling motion.")
        check_start(measured, start)
        if powered:
            check_tracking(self.decode(self.read_register("Goal_Position")), measured)
        for register, values in {
            "Goal_Speed": np.maximum(1, np.floor(SPEED * self.scale)).astype(int),
            "Acceleration": np.maximum(1, np.floor(170 * self.scale / 100)).astype(int),
            "Goal_Time": np.zeros(len(JOINTS), dtype=int),
        }.items():
            if stopped.is_set():
                raise RuntimeError("Stopped before enabling motion.")
            settings = {joint: int(value) for joint, value in zip(JOINTS, values, strict=True)}
            self.bus.sync_write(register, settings, normalize=False)
            if self.read_register(register) != settings:
                raise RuntimeError(f"Could not verify {register} on the servos.")
        limit = min(500, self.bus.read("Torque_Limit", "gripper", normalize=False, num_retry=1))
        self.bus.write("Torque_Limit", "gripper", limit, normalize=False, num_retry=1)
        if self.bus.read("Torque_Limit", "gripper", normalize=False, num_retry=1) != limit:
            raise RuntimeError("Could not verify the gripper torque limit.")
        measured = self.read()
        if np.any((measured < low) | (measured > high)):
            raise RuntimeError("Move inside the calibrated range before enabling motion.")
        check_start(measured, start)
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
            camera.connect()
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
        return frames


def check_start(pose, start):
    outside = np.abs(pose - start) > START_TOLERANCE
    if outside.any():
        raise RuntimeError(f"Reposition to the demo start first: {joint_list(outside)}.")


def check_tracking(goal, pose):
    if np.any(np.abs(goal - pose) > LEAD + 0.5):
        raise RuntimeError("Arm is not tracking its previous goal. Check for an obstruction.")


def checked_chunk(actions, limits, measured):
    if np.shape(actions) != (STEPS, len(JOINTS)) or not np.isfinite(actions).all():
        raise RuntimeError("Policy returned an invalid action chunk.")
    low, high = limits.T
    low_slack = np.where(measured - low <= 3, 5, 2)
    high_slack = np.where(high - measured <= 3, 5, 2)
    outside = np.any((actions < low - low_slack) | (actions > high + high_slack), axis=0)
    if outside.any():
        raise RuntimeError(
            f"Predicted goal too far outside the calibrated range: {joint_list(outside)}."
        )
    margin = np.minimum((high - low) / 4, [1.2] * 5 + [0])
    return np.clip(actions, low + margin, high - margin)


def safe_goal(proposal, previous, measured):
    if np.any(np.abs(proposal - measured) > [15] * 5 + [20]):
        raise RuntimeError("Policy goal is too far from the measured arm pose.")
    near = np.clip(proposal, measured - LEAD, measured + LEAD)
    return previous + np.clip(near - previous, -SPEED * PERIOD, SPEED * PERIOD)


def rollout(arm, cameras, policy, previous, worker, stopped, seconds):
    history = deque(maxlen=policy.history)
    pending, actions = None, deque()
    invalidated = False
    submitted = 0.0
    clock = time.perf_counter
    started = tick = last_camera = next_check = clock()
    expires = started + seconds
    sent = 0
    clipped = np.zeros(len(JOINTS), dtype=bool)
    while not stopped.is_set() and clock() < expires:
        if stopped.wait(max(0, min(tick, expires) - clock())) or clock() >= expires:
            break
        now = clock()
        if now - tick > MAX_FRAME_AGE:
            raise RuntimeError("The control loop missed its deadline.")
        tick += max(1, 1 + int((now - tick) / PERIOD)) * PERIOD
        measured = arm.read()
        check_tracking(previous, measured)
        if now >= next_check:
            arm.verify()
            next_check = now + 0.3
        if pending and clock() - submitted > MAX_INFERENCE:
            raise RuntimeError("Policy inference missed its deadline.")
        if pending and pending.done() and invalidated:
            pending.result()
            pending = None
        frames = cameras.read()
        if frames is None:
            history.clear()
            actions.clear()
            invalidated = True
            if clock() - last_camera > MAX_FRAME_AGE:
                raise RuntimeError("No fresh, synchronized camera pair.")
            continue
        last_camera = now
        history.append((measured, frames))
        if not actions:
            if pending is None:
                if len(history) == policy.history:
                    submitted = clock()
                    invalidated = False
                    pending = worker.submit(policy.predict, tuple(history))
                continue
            if not pending.done():
                continue
            raw = pending.result()
            bounded = checked_chunk(raw, arm.limits, measured)
            clipped |= np.any(bounded != raw, axis=0)
            actions.extend(bounded)
            pending = None
        goal = safe_goal(actions.popleft(), previous, measured)
        if stopped.is_set() or clock() >= expires:
            break
        if clock() - now > MAX_FRAME_AGE:
            raise RuntimeError("Observation is too old to command the arm.")
        previous = arm.write_goals(goal)
        sent += 1
    print(f"{'Operator stop' if stopped.is_set() else 'Time limit'}; {sent} actions sent.")
    if clipped.any():
        print(f"Position limits clipped predictions for: {joint_list(clipped)}.")


def preview(arm, cameras, policy, worker, output):
    history = deque(maxlen=policy.history)
    expires = time.perf_counter() + 5
    while time.perf_counter() < expires:
        if (frames := cameras.read()) is not None:
            history.append((arm.read(), frames))
            if len(history) == policy.history:
                break
        else:
            history.clear()
        time.sleep(PERIOD)
    else:
        raise RuntimeError("Could not capture two-camera observations. Check camera indices.")
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in history[-1][1].items():
        Image.fromarray(frame).save(output / f"{name}.jpg")
    worker.submit(policy.predict, tuple(history)).result(timeout=30)
    began = time.perf_counter()
    actions = worker.submit(policy.predict, tuple(history)).result(timeout=30)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preview", "trial"))
    parser.add_argument("policy", choices=("act", "diffusion"))
    parser.add_argument("--port", help="Serial port; auto-detected if exactly one USB port matches")
    parser.add_argument("--workspace", type=int, default=0, help="Workspace camera index")
    parser.add_argument("--wrist", type=int, default=1, help="Wrist camera index")
    parser.add_argument("--robot-id", default="my_awesome_follower_arm")
    parser.add_argument("--calibration-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("data/blue-cube"))
    parser.add_argument("--device")
    parser.add_argument("--seconds", type=float, default=30)
    args = parser.parse_args()
    if not 0 < args.seconds <= 30 or min(args.workspace, args.wrist) < 0:
        parser.error("Use a duration in (0, 30] and nonnegative camera indices.")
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
    checkpoint = args.checkpoint or Path(
        f"outputs/blue-cube-baselines/{args.policy}/checkpoints/020000/pretrained_model"
    )
    policy = Policy(checkpoint, args.policy, args.device)
    arm = Arm(port, args.robot_id, args.calibration_dir, contract)
    worker = ThreadPoolExecutor(max_workers=1)
    output = Path("outputs/policy-test")
    with ExitStack() as stack:
        stack.callback(worker.shutdown, wait=False, cancel_futures=True)
        cameras = Cameras(stack, contract, {"workspace": args.workspace, "wrist": args.wrist})
        stack.callback(arm.close)
        arm.connect()
        powered = arm.check_mode()
        pose, actions, latency = preview(arm, cameras, policy, worker, output)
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
        try:
            bounded = checked_chunk(actions, arm.limits, pose)
        except RuntimeError as exc:
            if args.mode == "trial":
                raise
            print(f"Trial not ready: {exc}")
        else:
            clipped = np.any(bounded != actions, axis=0)
            if clipped.any():
                print(f"Position limits would clip the first chunk for: {joint_list(clipped)}.")
        if args.mode == "preview":
            return
        if latency >= MAX_INFERENCE:
            raise RuntimeError("Inference is too slow for a timed rollout.")
        print(
            "Verify both views and scene. Support the arm, clear the workspace, and keep the "
            "motor-power cutoff within reach. Torque will stay on after a trial."
        )
        if input("Type RUN to enable one trial, or press Enter to cancel: ") != "RUN":
            return
        stopped = Event()
        with stop_on_signal(stopped):
            try:
                previous = arm.arm(start, stopped)
                print("Trial active. Press Ctrl-C to stop and hold.", flush=True)
                rollout(arm, cameras, policy, previous, worker, stopped, args.seconds)
            finally:
                try:
                    if arm.hold():
                        print("Holding measured position. No automatic return or restart.")
                except Exception as exc:
                    raise RuntimeError(
                        f"Hold not verified. Use the physical cutoff: {exc}"
                    ) from exc


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        raise SystemExit("Cancelled.") from None
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(f"Stopped: {error}") from None
