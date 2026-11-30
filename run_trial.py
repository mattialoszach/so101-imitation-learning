"""Standalone, supervised rollout of the saved SO-101 policies."""

import argparse
import hashlib
import json
import signal
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict
from pathlib import Path
from select import select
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
PROPOSAL_LIMIT = np.array([15] * 5 + [20])
START_TOLERANCE = np.array([2.5] * 5 + [5])
MAX_FRAME_AGE = 0.15
MAX_FRAME_SKEW = 0.05
MAX_INFERENCE = 0.25
RETURN_SPEED = np.array([12] * 5 + [10])
DIRECT_RETURN_TRAVEL = np.array([65] * 5 + [15])
RETURN_TOLERANCE = np.array([1.0] * 5 + [1.5])
RETURN_LEAD = 3 * RETURN_TOLERANCE
RETURN_PROGRESS = RETURN_TOLERANCE / 4
RETURN_STALL_SECONDS = 2
DEMO_RETURN_MATCH = 4
MAX_RETURN_SECONDS = 60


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

    def arm(self, check_origin, stopped, *, speed=SPEED, acceleration=170):
        powered = self.check_mode()
        measured = self.read()
        self.check_pose(measured)
        check_origin(measured)
        if powered:
            check_tracking(self.decode(self.read_register("Goal_Position")), measured)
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
        limit = min(500, self.bus.read("Torque_Limit", "gripper", normalize=False, num_retry=1))
        self.bus.write("Torque_Limit", "gripper", limit, normalize=False, num_retry=1)
        if self.bus.read("Torque_Limit", "gripper", normalize=False, num_retry=1) != limit:
            raise RuntimeError("Could not verify the gripper torque limit.")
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


def check_tracking(goal, pose, tolerance=LEAD + 0.5):
    if np.any(np.abs(goal - pose) > tolerance):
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
    return inset_pose(actions, limits)


def inset_pose(pose, limits):
    low, high = limits.T
    margin = np.minimum((high - low) / 4, [1.2] * 5 + [0])
    return np.clip(pose, low + margin, high - margin)


def check_proposal(proposal, measured):
    outside = np.abs(proposal - measured) > PROPOSAL_LIMIT
    if outside.any():
        details = ", ".join(
            f"{name} {actual:.1f} → {target:.1f}{unit} (max change {limit:g}{unit})"
            for name, actual, target, unit, limit, reject in zip(
                JOINTS,
                measured,
                proposal,
                ["°"] * 5 + [" pp"],
                PROPOSAL_LIMIT,
                outside,
                strict=True,
            )
            if reject
        )
        raise RuntimeError(f"Fresh policy goal is too far from the measured pose: {details}.")


def safe_goal(proposal, previous, measured):
    check_proposal(proposal, measured)
    near = np.clip(proposal, measured - LEAD, measured + LEAD)
    return previous + np.clip(near - previous, -SPEED * PERIOD, SPEED * PERIOD)


def rollout(arm, cameras, policy, previous, worker, stopped, seconds, finish=None):
    history = deque(maxlen=policy.history)
    pending, actions = None, deque()
    invalidated = False
    submitted = 0.0
    clock = time.perf_counter
    started = tick = last_camera = next_check = clock()
    expires = started + seconds
    sent = 0
    replans = 0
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
        if actions and np.any(np.abs(actions[0] - measured) > PROPOSAL_LIMIT):
            actions.clear()
            replans += 1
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
    print(f"{'Operator stop' if stopped.is_set() else reason}; {sent} actions sent.")
    if replans:
        print(f"Replanned early {replans} time(s) because the next queued goal was too far.")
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


@contextmanager
def motion_with_hold(arm):
    stopped = Event()
    with stop_on_signal(stopped):
        try:
            yield stopped
        finally:
            try:
                if arm.hold():
                    print("Holding measured position.")
            except Exception as exc:
                raise RuntimeError(f"Hold not verified. Use the physical cutoff: {exc}") from exc


def save_rest(arm, path):
    powered = arm.check_mode()
    print(f"Motor torque: {'on' if powered else 'off'}. This command does not move the arm.")
    print("Support the arm if torque is off. Don't push it against powered servos.")
    action = "replace the saved rest pose" if path.exists() else "save the current pose as rest"
    if input(f"Type SAVE to {action}, or press Enter to cancel: ") != "SAVE":
        return
    first = arm.read()
    time.sleep(0.25)
    measured = arm.read()
    arm.check_pose(first)
    arm.check_pose(measured)
    if np.any(np.abs(first - measured) > RETURN_TOLERANCE / 2):
        raise RuntimeError("Keep the supported arm still while saving its rest pose.")
    target = inset_pose(measured, arm.limits)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "version": 1,
        "calibration_hash": arm.calibration_hash,
        "position": dict(zip(JOINTS, target.tolist(), strict=True)),
    }
    path.write_text(json.dumps(data, indent=2) + "\n")
    print(f"Saved rest target to {path}.")


def load_rest(arm, path):
    if not path.is_file():
        raise RuntimeError(f"No rest pose at {path}. Run `bash try_policy.sh save-rest` first.")
    saved = json.loads(path.read_text())
    if (
        not isinstance(saved, dict)
        or saved.get("version") != 1
        or saved.get("calibration_hash") != arm.calibration_hash
    ):
        raise RuntimeError("Saved rest pose does not match this arm's calibration.")
    position = saved.get("position")
    if (
        not isinstance(position, dict)
        or set(position) != set(JOINTS)
        or any(type(value) not in (int, float) for value in position.values())
    ):
        raise ValueError("Saved rest pose must contain a numeric position for all six joints.")
    target = np.array([position[joint] for joint in JOINTS], dtype=float)
    arm.check_pose(target)
    return inset_pose(target, arm.limits)


def leg_times(points):
    return np.max(np.abs(np.diff(points, axis=0)) / RETURN_SPEED, axis=1)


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
        matches = np.flatnonzero(gap[:, :-1].max(axis=1) <= DEMO_RETURN_MATCH)
        if not len(matches):
            continue
        path_cost = np.r_[0.0, np.cumsum(leg_times(route))]
        cost = path_cost[matches] + (gap[matches] / RETURN_SPEED).max(axis=1)
        choice = int(np.argmin(cost))
        frame = int(matches[choice])
        duration = 1.5 * (cost[choice] + leg_times(np.stack((route[0], target)))[0])
        if best is None or duration < best[0]:
            best = (duration, int(episodes[indices[0]]), frame, route[: frame + 1][::-1])
    if best is None:
        raise RuntimeError(
            "No recorded reset route matches this arm pose. Reposition with torque off first."
        )
    _, episode, frame, waypoints = best
    return episode, frame, waypoints


def return_goals(origin, target, via):
    points = np.vstack((origin, via, target))
    lengths = leg_times(points)
    keep = np.r_[True, lengths > 1e-9]
    times = np.r_[0.0, np.cumsum(lengths)][keep]
    duration = 1.5 * times[-1]
    if duration > MAX_RETURN_SECONDS:
        raise RuntimeError("The recorded return is too long. Reposition with torque off first.")
    steps = max(1, int(np.ceil(duration / PERIOD)))
    ratio = np.arange(1, steps + 1) / steps
    progress = ratio**2 * (3 - 2 * ratio) * times[-1]
    return np.column_stack([np.interp(progress, times, joint) for joint in points[keep].T])


def return_joint_details(measured, goal, mask):
    return ", ".join(
        f"{joint} measured {position:.1f}{unit}, goal {target:.1f}{unit}"
        for joint, position, target, unit, outside in zip(
            JOINTS, measured, goal, ["°"] * 5 + ["%"], mask, strict=True
        )
        if outside
    )


def move_to_pose(arm, origin, goals, stopped, *, expected, tolerance):
    step = 0
    previous = origin
    best_gap = np.full(len(JOINTS), np.inf)
    started = time.perf_counter()
    last_progress = np.full(len(JOINTS), started)
    deadline = started + len(goals) * PERIOD * 2 + 5
    while not stopped.wait(PERIOD):
        arm.verify()
        measured = arm.read()
        arm.check_pose(measured)
        if stopped.is_set():
            return
        drifted = np.abs(previous - measured) > RETURN_LEAD + RETURN_TOLERANCE
        if drifted.any():
            details = return_joint_details(measured, previous, drifted)
            raise RuntimeError(f"Return tracking error: {details}.")
        now = time.perf_counter()
        settling = step == len(goals)
        goal = expected if settling else goals[step]
        gap = np.abs(goal - measured)
        waiting = gap > (tolerance if settling else RETURN_LEAD)
        if waiting.any():
            progressed = gap <= best_gap - RETURN_PROGRESS
            best_gap[progressed] = gap[progressed]
            best_gap[~waiting] = np.inf
            last_progress[progressed | ~waiting] = now
            stalled = waiting & (now - last_progress >= RETURN_STALL_SECONDS)
            if stalled.any():
                details = return_joint_details(measured, previous, stalled)
                raise RuntimeError(f"Return stalled: {details}. Check the arm before retrying.")
        elif settling:
            return
        if now >= deadline:
            raise RuntimeError("The return ran out of time before reaching the target pose.")
        if not waiting.any() and not stopped.is_set():
            previous = arm.write_goals(goal)
            step += 1
            best_gap.fill(np.inf)


def run_return(arm, expected, label, confirmation, tolerance=RETURN_TOLERANCE, reference=None):
    arm.check_mode()
    origin = arm.read()
    arm.check_pose(origin)
    if np.all(np.abs(expected - origin) <= tolerance):
        print(f"Already within tolerance of the {label}. No move sent.")
        return
    target = inset_pose(expected, arm.limits)
    direct_excess = np.abs(target - origin) > DIRECT_RETURN_TRAVEL
    recorded = direct_excess.any()
    via = np.empty((0, len(JOINTS)))
    if recorded:
        if reference is None:
            raise RuntimeError(f"Too far for a direct return to rest: {joint_list(direct_excess)}.")
        episode, frame, via = recorded_return(reference, origin, target, arm.limits)
    planned = return_goals(origin, target, via)
    print(f"{'Joint':<16}{'Measured':>10}{label.title():>14}")
    for name, measured, goal in zip(JOINTS, origin, target, strict=True):
        print(f"{name:<16}{measured:10.1f}{goal:14.1f}")
    if recorded:
        seconds = len(planned) * PERIOD
        print(
            f"Recorded reset: reverse route from training episode {episode}, frame {frame} "
            f"(~{seconds:.0f}s before any pauses)."
        )
        print("Clear the pickup and bowl areas: the arm retraces part of the demo.")
    if not sys.stdin.isatty():
        print("No motion. An interactive terminal is required to confirm the return.")
        return
    print("Empty the gripper and clear the entire sweep. This move does not avoid obstacles.")
    print("Stay with the arm and keep the motor-power cutoff in reach.")
    if (
        input(f"Type {confirmation} to return to the {label}, or press Enter to cancel: ")
        != confirmation
    ):
        return

    def check_origin(measured):
        if np.any(np.abs(measured - origin) > RETURN_TOLERANCE):
            raise RuntimeError("The arm moved since the preview. Preview it again.")
        if recorded and np.any(np.abs(measured[:-1] - via[0, :-1]) > DEMO_RETURN_MATCH):
            raise RuntimeError(
                "The arm moved away from the recorded return route. Preview it again."
            )
        if not recorded and np.any(np.abs(measured - target) > DIRECT_RETURN_TRAVEL):
            raise RuntimeError("The arm moved away from the direct return range. Preview it again.")
        return_goals(measured, target, via)

    with motion_with_hold(arm) as stopped:
        latched = arm.arm(check_origin, stopped, speed=RETURN_SPEED, acceleration=60)
        print(
            f"Returning to the {label} at the arm's pace. Press Ctrl-C to stop and hold.",
            flush=True,
        )
        if recorded:
            via[:, -1] = latched[-1]
        goals = return_goals(latched, target, via)
        move_to_pose(arm, latched, goals, stopped, expected=expected, tolerance=tolerance)
    print("Return stopped." if stopped.is_set() else f"Reached the {label}. No automatic restart.")


def finish_requested():
    return bool(select([sys.stdin], [], [], 0)[0]) and sys.stdin.readline() == "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preview", "trial", "reset", "save-rest", "park"))
    parser.add_argument("policy", choices=("act", "diffusion"), nargs="?")
    parser.add_argument("--port", help="Serial port; auto-detected if exactly one USB port matches")
    parser.add_argument("--workspace", type=int, default=0, help="Workspace camera index")
    parser.add_argument("--wrist", type=int, default=1, help="Wrist camera index")
    parser.add_argument("--robot-id", default="my_awesome_follower_arm")
    parser.add_argument("--calibration-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("data/blue-cube"))
    parser.add_argument("--device")
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument(
        "--rest-pose", type=Path, help="Rest pose file; defaults to <reference>/rest_pose.json"
    )
    return_options = parser.add_mutually_exclusive_group()
    return_options.add_argument(
        "--return-to-rest", action="store_true", help="Offer parking after a normal trial"
    )
    return_options.add_argument(
        "--return-to-start", action="store_true", help="Offer the demo start after a normal trial"
    )
    args = parser.parse_args()
    if (args.mode in {"preview", "trial"}) != (args.policy is not None):
        parser.error("Choose act or diffusion for preview/trial only.")
    if (args.return_to_rest or args.return_to_start) and (
        args.mode != "trial" or not sys.stdin.isatty()
    ):
        parser.error("Return options require a trial in an interactive terminal.")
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
    arm = Arm(port, args.robot_id, args.calibration_dir, contract)
    rest_path = args.rest_pose or args.reference / "rest_pose.json"
    if args.mode == "save-rest":
        with closing(arm):
            arm.connect()
            save_rest(arm, rest_path)
        return
    return_to = None
    if args.return_to_rest or args.mode == "park":
        return_to = (load_rest(arm, rest_path), "rest pose", "PARK")
    elif args.return_to_start or args.mode == "reset":
        return_to = (start, "demo start", "RESET", START_TOLERANCE, args.reference)
    if args.mode in {"park", "reset"}:
        with closing(arm):
            arm.connect()
            run_return(arm, *return_to)
        return
    checkpoint = args.checkpoint or Path(
        f"outputs/blue-cube-baselines/{args.policy}/checkpoints/020000/pretrained_model"
    )
    policy = Policy(checkpoint, args.policy, args.device)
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
            check_proposal(bounded[0], pose)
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
        with motion_with_hold(arm) as stopped:
            previous = arm.arm(lambda measured: check_start(measured, start), stopped)
            print("Trial active. Press Ctrl-C to stop and hold.", flush=True)
            if return_to is not None:
                print(
                    f"Press Enter to finish normally and review the return to the {return_to[1]}.",
                    flush=True,
                )
            rollout(
                arm,
                cameras,
                policy,
                previous,
                worker,
                stopped,
                args.seconds,
                finish=finish_requested if return_to is not None else None,
            )
        if return_to is not None and not stopped.is_set():
            arm.verify()
            run_return(arm, *return_to)


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        raise SystemExit("Cancelled.") from None
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(f"Stopped: {error}") from None
