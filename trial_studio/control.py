"""Policy clock, trajectory generation, telemetry and the single motor owner."""

import csv
import logging
import math
import time
from bisect import bisect_left, bisect_right
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from queue import Empty, Queue
from threading import Lock, Thread

import numpy as np
from ruckig import InputParameter, OutputParameter, Result, Ruckig

from .backends import JOINTS, LeRobotArm, SimArm, episode_mean, load_policy, read_rest, save_rest

CONTROL_PERIOD = 1 / 60
POLICY_PERIOD = 1 / 20
RETURN_TOLERANCE = np.array([2.0] * 5 + [3.0])
RUN_PROFILE = (90.0, 360.0, 2400.0)
RETURN_PROFILE = (25.0, 90.0, 500.0)
CURVES = ("desired", "waypoint", "sent", "measured", "error")
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Sample:
    seconds: float
    segment: int
    action_changed: bool
    desired: tuple | None
    waypoint: tuple
    sent: tuple
    measured: tuple

    @property
    def error(self):
        return tuple(goal - actual for goal, actual in zip(self.sent, self.measured))


class Trace:
    def __init__(self, spec=None, simulate=False):
        self.spec = spec
        self.simulate = simulate
        self._samples = []
        self._lock = Lock()

    def append(self, sample):
        with self._lock:
            self._samples.append(sample)

    def snapshot(self, start=-math.inf, end=math.inf):
        with self._lock:
            first = bisect_left(self._samples, start, key=lambda row: row.seconds)
            last = bisect_right(self._samples, end, key=lambda row: row.seconds)
            return self._samples[first:last]

    def export(self, path):
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "active_seconds",
                    "segment",
                    "new_policy_action",
                    "policy",
                    "checkpoint",
                    "simulated",
                    "n_action_steps",
                    "num_inference_steps",
                    "temporal_ensemble_coeff",
                    *(f"{joint}.{curve}" for joint in JOINTS for curve in CURVES),
                ]
            )
            for row in self.snapshot():
                values = [getattr(row, curve) for curve in CURVES]
                writer.writerow(
                    [
                        f"{row.seconds:.6f}",
                        row.segment,
                        int(row.action_changed),
                        self.spec.kind,
                        self.spec.path or "",
                        int(self.simulate),
                        self.spec.steps,
                        self.spec.inference_steps,
                        self.spec.ensemble,
                        *(
                            valueset[index] if valueset is not None else None
                            for index in range(len(JOINTS))
                            for valueset in values
                        ),
                    ]
                )


class Motion:
    def __init__(self, pose, profile):
        self.generator = Ruckig(len(JOINTS), CONTROL_PERIOD)
        self.input = InputParameter(len(JOINTS))
        self.output = OutputParameter(len(JOINTS))
        self.input.current_position = list(pose)
        self.input.target_position = list(pose)
        self.profile(profile)

    def profile(self, settings):
        velocity, acceleration, jerk = settings
        self.input.max_velocity = [velocity] * len(JOINTS)
        self.input.max_acceleration = [acceleration] * len(JOINTS)
        self.input.max_jerk = [jerk] * len(JOINTS)

    def step(self, goal):
        self.input.target_position = list(goal)
        result = self.generator.update(self.input, self.output)
        if result not in (Result.Working, Result.Finished):
            raise RuntimeError(f"Ruckig could not plan a waypoint: {result}")
        self.output.pass_to_input(self.input)
        return self.output.new_position, result == Result.Finished


@dataclass(frozen=True)
class Status:
    mode: str = "paused"
    notice: str = "Choose a connection to begin."
    warning: str = ""
    connected: bool = False
    fault: bool = False
    busy: bool = False
    torque: bool = False
    rest: str = ""
    emergency: bool = False
    policy: str = ""
    resumable: bool = False
    return_pending: bool = False
    elapsed: float = 0.0
    trace: Trace = field(default_factory=Trace)
    measured: tuple = ()
    gains: tuple | None = None
    frames: dict = field(default_factory=dict)


class CommandError(Exception):
    pass


class Controller:
    def __init__(self, inference):
        self.inference = inference
        self.arm = self.policy = self.loading = self.prediction = None
        self.motion = self.active_since = self.rest = self.emergency = None
        self.mode = "paused"
        self.notice = "Choose a connection to begin."
        self.warning = self.camera_warning = self.rest_source = ""
        self.fault = self.resumable = False
        self.elapsed = 0.0
        self.trace = Trace()
        self.frames = {}
        self.measured = ()
        self.camera_due = 0.0
        self.segment = 0
        self.route = deque()

    def status(self, now):
        return Status(
            mode=self.mode,
            notice=self.notice,
            warning=" ".join(filter(None, (self.warning, self.camera_warning))),
            connected=self.arm is not None,
            fault=self.fault,
            busy=self.loading is not None,
            torque=bool(self.arm and self.arm.torque),
            rest=self.rest_source,
            emergency=self.emergency is not None,
            policy=self.policy_label,
            resumable=self.resumable,
            return_pending=self.mode == "paused" and bool(self.route),
            elapsed=self.clock(now),
            trace=self.trace,
            measured=tuple(self.measured),
            gains=self.arm.gains if self.arm else None,
            frames=self.frames,
        )

    @property
    def policy_label(self):
        if self.policy is None:
            return ""
        spec = self.policy.spec
        return f"{spec.name} · {spec.steps} steps · {self.policy.device}"

    def clock(self, now):
        return (
            self.elapsed
            if self.active_since is None
            else self.elapsed + max(0, now - self.active_since)
        )

    def freeze(self, now):
        self.elapsed = self.clock(now)
        self.active_since = None
        if self.prediction is not None:
            self.prediction.cancel()
            self.prediction = None

    def pause(self, now, notice=None):
        self.freeze(now)
        label = "Return paused" if self.mode == "returning" else "Paused"
        self.mode = "paused"
        self.motion = None
        self.arm.hold()
        self.notice = notice or f"{label}. Arm holds its measured position."

    def fail(self, now, exc):
        self.freeze(now)
        self.mode = "paused"
        self.motion = None
        self.resumable = False
        self.route.clear()
        self.fault = self.arm is not None
        self.warning = str(exc)
        self.notice = (
            "Hardware fault — use the physical cutoff if unsafe."
            if self.fault
            else "Not connected."
        )
        if self.arm is not None:
            try:
                self.arm.hold()
            except Exception as hold_error:
                LOGGER.exception("Could not verify the fault hold")
                self.warning += f" Hold was not verified: {hold_error}"

    def disconnect(self, now):
        self.freeze(now)
        try:
            if self.arm is not None:
                arm, self.arm = self.arm, None
                try:
                    if self.mode != "paused" or self.fault:
                        arm.hold()
                finally:
                    arm.close()
        finally:
            self.mode = "paused"
            self.fault = self.resumable = False
            self.rest = self.emergency = self.motion = None
            self.route.clear()
            self.rest_source = self.camera_warning = self.warning = ""
            self.frames = {}
            self.measured = ()
        self.notice = "Disconnected. Motor torque was not changed."

    def handle(self, command, value, now):
        try:
            self._handle(command, value, now)
        except CommandError as exc:
            self.warning = str(exc)
        except Exception as exc:
            LOGGER.exception("Could not %s", command)
            self.fail(time.monotonic(), exc)

    def _handle(self, command, value, now):
        if command in {"pause", "disconnect"}:
            if command == "disconnect":
                self.disconnect(now)
            elif self.mode != "paused":
                self.pause(now)
            return
        if command not in {"finish", "emergency_return"} and self.mode != "paused":
            raise CommandError("Pause motion before changing settings.")
        self.warning = ""
        if command == "connect":
            if self.arm is not None:
                raise CommandError("Disconnect before changing the connection.")
            self.connection = value
            try:
                self.arm = SimArm(value) if value.simulate else LeRobotArm(value)
            except (OSError, ValueError, RuntimeError) as exc:
                self.notice = "Not connected."
                raise CommandError(str(exc)) from exc
            self.camera_due = 0.0
            self.notice = "Connected. Choose a rest pose and teach the emergency waypoint."
            if value.simulate:
                self.rest = np.array([0.0] * 5 + [35.0])
                self.rest_source = "Simulated rest"
            return
        if command == "load":
            if self.loading is not None:
                raise CommandError("Wait for the current checkpoint to finish loading.")
            self.policy = None
            self.resumable = False
            self.loading = self.inference.submit(load_policy, value)
            self.notice = f"Loading {value.name}…"
            return
        if self.arm is None or self.fault:
            raise CommandError("Connect a working arm before using that control.")
        if command in {"capture_rest", "saved_rest", "episode_rest"}:
            try:
                self.set_rest(command, value)
            except (OSError, ValueError, KeyError) as exc:
                raise CommandError(str(exc)) from exc
        elif command == "capture_emergency":
            self.emergency = self.arm.read()
            self.route.clear()
            self.notice = "Emergency waypoint captured for this connection."
        elif command == "release":
            self.arm.release()
            self.route.clear()
            self.notice = "Torque off. Keep supporting the arm while teaching."
        elif command == "hold":
            self.arm.arm()
            self.notice = "Holding the measured position."
        elif command == "play":
            self.play()
        elif command in {"finish", "emergency_return"}:
            self.return_to_rest(command == "emergency_return", now)

    def set_rest(self, command, path):
        if command == "capture_rest":
            pose = self.arm.read()
            save_rest(path, self.arm.calibration_hash, pose)
            source = "Captured and saved"
        elif command == "saved_rest":
            pose, source = read_rest(path, self.arm.calibration_hash), "Saved pose"
        else:
            pose, source = episode_mean(self.connection.reference), "Mean training start"
        self.rest, self.rest_source = pose, source
        self.route.clear()
        self.notice = f"Rest pose ready · {source}. Verify the whole return sweep is clear."

    def play(self):
        if self.route:
            self.start_return()
            return
        if self.policy is None or self.rest is None or self.emergency is None:
            raise CommandError(
                "Load a policy, choose rest and capture the emergency waypoint first."
            )
        if not self.connection.simulate and self.policy.spec.kind == "demo":
            raise CommandError("The built-in demo only runs in simulation.")
        try:
            frames, self.camera_warning = self.arm.frames()
        except (OSError, RuntimeError, ValueError) as exc:
            raise CommandError(f"Cannot start policy without camera input: {exc}") from exc
        self.frames = frames
        self.waypoint = self.sent = self.arm.arm()
        self.motion = Motion(self.waypoint, RUN_PROFILE)
        if not self.resumable:
            self.trace = Trace(self.policy.spec, self.connection.simulate)
            self.elapsed = self.segment = 0
        self.segment += 1
        self.resumable = True
        self.desired = None
        self.actions = deque()
        self.history = deque(maxlen=self.policy.history)
        self.history.extend([(self.waypoint, self.frames)] * self.policy.history)
        self.reset_policy = True
        self.latency = 0.0
        self.active_since = self.action_due = time.monotonic()
        self.mode = "running"
        self.notice = "Waiting for the first policy action…"

    def return_to_rest(self, emergency, now):
        if self.mode == "returning" or (emergency and self.mode != "paused"):
            raise CommandError(
                "Pause motion before requesting an emergency return or a different route."
            )
        if self.rest is None or (emergency and self.emergency is None):
            raise CommandError("Choose the required return poses first.")
        self.freeze(now)
        self.resumable = False
        self.route.clear()
        if emergency:
            self.route.append(("Emergency waypoint", self.emergency))
        self.route.append(("Rest pose", self.rest))
        self.start_return()

    def start_return(self):
        if self.mode == "running":
            self.motion.profile(RETURN_PROFILE)
        else:
            self.motion = Motion(self.arm.arm(), RETURN_PROFILE)
        self.mode = "returning"
        self.settled_since = None
        self.notice = f"Returning · {self.route[0][0]}"

    def step(self, now):
        if self.loading is not None and self.loading.done():
            future, self.loading = self.loading, None
            try:
                self.policy = future.result()
            except Exception as exc:
                LOGGER.exception("Checkpoint could not be loaded")
                self.warning = f"Checkpoint could not be loaded: {exc}"
            else:
                if self.mode == "paused":
                    self.notice = f"Loaded · {self.policy_label}"
        if self.arm is None or self.fault:
            return
        try:
            self.measured = self.arm.read()
            if now >= self.camera_due:
                self.camera_due = max(self.camera_due + POLICY_PERIOD, now + CONTROL_PERIOD)
                try:
                    self.frames, self.camera_warning = self.arm.frames()
                except (OSError, RuntimeError, ValueError) as exc:
                    self.camera_warning = f"Camera unavailable: {exc}"
                    self.frames = {}
                    if self.mode == "running":
                        self.pause(now, "Camera disconnected. Policy paused.")
                else:
                    if self.mode == "running":
                        self.history.append((self.measured, self.frames))
            if self.mode == "running":
                self.run_tick(now)
            elif self.mode == "returning":
                self.return_tick(now)
        except Exception as exc:
            LOGGER.exception("Control cycle failed")
            self.fail(time.monotonic(), exc)

    def run_tick(self, now):
        changed = False
        if not self.actions and self.prediction is not None and self.prediction.done():
            future, self.prediction = self.prediction, None
            try:
                chunk, latency = future.result()
            except Exception as exc:
                LOGGER.exception("Policy prediction failed")
                self.pause(now, "Inference failed. Policy paused; return remains available.")
                self.warning = str(exc)
                return
            self.latency = latency if not self.latency else 0.75 * self.latency + 0.25 * latency
            self.actions.extend(chunk)
        if now >= self.action_due and self.actions:
            self.desired = self.actions.popleft()
            self.action_due = max(self.action_due + POLICY_PERIOD, now + CONTROL_PERIOD * 2)
            changed = True
            outside = np.any(
                (self.desired < self.arm.limits[:, 0]) | (self.desired > self.arm.limits[:, 1])
            )
            self.warning = (
                "Policy target outside calibrated travel (not clipped)." if outside else ""
            )
            self.notice = "Policy running."
        lead = min(self.policy.spec.steps - 1, max(1, math.ceil(self.latency / POLICY_PERIOD)))
        if self.prediction is None and len(self.actions) <= lead:
            start = self.clock(now) + len(self.actions) * POLICY_PERIOD
            self.prediction = self.inference.submit(
                self.predict,
                self.policy,
                tuple(self.history),
                start,
                self.reset_policy,
            )
            self.reset_policy = False
        if self.desired is not None:
            self.waypoint, _ = self.motion.step(self.desired)
            self.sent = self.arm.send(self.waypoint)
        if self.desired is not None and not self.actions and now >= self.action_due:
            self.notice = "Waiting for inference · tracking the last action."
        self.trace.append(
            Sample(
                self.clock(now),
                self.segment,
                changed,
                tuple(self.desired) if self.desired is not None else None,
                tuple(self.waypoint),
                tuple(self.sent),
                tuple(self.measured),
            )
        )

    @staticmethod
    def predict(policy, history, elapsed, reset):
        started = time.monotonic()
        return policy.predict(history, elapsed, reset), time.monotonic() - started

    def return_tick(self, now):
        label, goal = self.route[0]
        waypoint, finished = self.motion.step(goal)
        self.arm.send(waypoint)
        if not finished:
            return
        if np.any(np.abs(goal - self.measured) > RETURN_TOLERANCE):
            self.settled_since = None
            self.warning = f"Waiting for encoder feedback at {label.lower()}. Pause if it cannot reach the pose."
            return
        if self.settled_since is None:
            self.settled_since = now
        elif now - self.settled_since >= 0.2:
            self.route.popleft()
            self.warning = ""
            self.settled_since = None
            if self.route:
                self.notice = f"Returning · {self.route[0][0]}"
            else:
                self.mode = "paused"
                self.motion = None
                self.notice = "Rest reached. The arm is holding; inspect or export the trace."


class Session:
    def __init__(self):
        self.status = Status()
        self.commands = Queue()
        self.thread = Thread(target=self._loop, name="SO-101 motor owner")
        self.thread.start()

    def request(self, command, value=None):
        self.commands.put((command, value))

    def _loop(self):
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy")
        control = Controller(executor)
        deadline = time.monotonic()
        try:
            while True:
                try:
                    command, value = self.commands.get(timeout=max(0, deadline - time.monotonic()))
                except Empty:
                    now = time.monotonic()
                    control.step(now)
                    deadline = max(deadline + CONTROL_PERIOD, now + CONTROL_PERIOD / 2)
                else:
                    now = time.monotonic()
                    if command == "close":
                        control.handle("disconnect", None, now)
                        return
                    control.handle(command, value, now)
                self.status = control.status(time.monotonic())
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
