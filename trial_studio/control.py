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

from .backends import (
    JOINTS,
    Checkpoint,
    LeRobotArm,
    SimArm,
    episode_mean,
    load_policy,
    read_rest,
    save_rest,
)
from .cycle import CycleSettings, ReleaseMonitor

CONTROL_PERIOD = 1 / 60
POLICY_PERIOD = 1 / 20
HANDOFF_BLEND_STEPS = 4
# Safety slew limit on streamed policy goals (deg/s, gripper %/s). The servo firmware applies the
# recorded speed and acceleration profile; this only stops a wild prediction from jumping the goal.
RUN_SPEED_LIMIT = 90.0
RETURN_TOLERANCE = np.array([2.0] * 5 + [3.0])
RETURN_PROFILE = (25.0, 90.0, 500.0)
CURVES = ("desired", "waypoint", "sent", "measured", "error")
LOGGER = logging.getLogger(__name__)


def smoothstep(fraction):
    fraction = min(max(fraction, 0.0), 1.0)
    return fraction * fraction * (3 - 2 * fraction)


class Plan:
    """One predicted chunk on its own clock: action k is the goal for observed_at + k periods.

    Demonstrations recorded each action as the goal streamed at the same tick as the measured
    state, so the chunk is sampled at the exact current time instead of being replayed as 20 Hz
    steps. A new plan cross-fades the arm joints from the plan it replaces; the gripper switches
    immediately.
    """

    def __init__(self, actions, observed_at, started=None, previous=None, blend=0.0):
        self.actions = np.asarray(actions, dtype=float)
        self.observed_at = observed_at
        self.started = observed_at if started is None else started
        self.previous = previous
        self.blend = blend

    def position(self, now):
        return (now - self.observed_at) / POLICY_PERIOD

    def sample(self, now):
        last = len(self.actions) - 1
        position = min(max(self.position(now), 0.0), last)
        index = min(int(position), max(last - 1, 0))
        if not last:
            return self.actions[0].copy()
        return self.actions[index] + (position - index) * (
            self.actions[index + 1] - self.actions[index]
        )

    def evaluate(self, now):
        """Return the blended target, this plan's own target, the replaced target and weight."""
        own = self.sample(now)
        if self.previous is not None:
            weight = smoothstep((now - self.started) / self.blend) if self.blend > 0 else 1.0
            if weight < 1:
                old = self.previous.evaluate(now)[0]
                target = own.copy()
                target[:-1] = old[:-1] + weight * (own[:-1] - old[:-1])
                return target, own, old, weight
            self.previous = None
        return own, own, None, 1.0


@dataclass(frozen=True)
class ChunkReady:
    chunk_id: int
    seconds: float
    inference_time: float


@dataclass(frozen=True)
class Sample:
    seconds: float
    segment: int
    action_changed: bool
    desired: tuple | None
    waypoint: tuple
    sent: tuple
    measured: tuple
    chunk_offset: int | None = None
    observation_age: float | None = None
    chunk_blend_steps: int | None = None
    raw_desired: tuple | None = None
    chunk_id: int | None = None
    chunk_step: int | None = None
    chunk_ready: ChunkReady | None = None
    chunk_takeover_time: float | None = None
    chunk_new_weight: float | None = None
    overlap_desired: tuple | None = None
    waiting_for_chunk: bool = False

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
                    "align_chunk_timing",
                    "new_policy_chunk",
                    "chunk_start_offset_steps",
                    "chunk_observation_age_ms",
                    "blend_chunk_handoffs",
                    "chunk_blend_steps",
                    *(f"{joint}.raw_desired" for joint in JOINTS),
                    "active_chunk_id",
                    "chunk_action_step",
                    "ready_chunk_id",
                    "chunk_ready_seconds",
                    "chunk_inference_ms",
                    "chunk_takeover_seconds",
                    "chunk_new_weight",
                    "waiting_for_chunk",
                    *(f"{joint}.overlap_desired" for joint in JOINTS),
                ]
            )
            for row in self.snapshot():
                values = [getattr(row, curve) for curve in CURVES]
                ready = row.chunk_ready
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
                        1,
                        int(row.chunk_offset is not None),
                        None if row.chunk_offset is None else f"{row.chunk_offset:.3f}",
                        None
                        if row.observation_age is None
                        else f"{row.observation_age * 1000:.3f}",
                        1,
                        row.chunk_blend_steps,
                        *(
                            row.raw_desired
                            if row.raw_desired is not None
                            else (None,) * len(JOINTS)
                        ),
                        row.chunk_id,
                        row.chunk_step,
                        ready.chunk_id if ready else None,
                        f"{ready.seconds:.6f}" if ready else None,
                        f"{ready.inference_time * 1000:.3f}" if ready else None,
                        None
                        if row.chunk_takeover_time is None
                        else f"{row.chunk_takeover_time:.6f}",
                        row.chunk_new_weight,
                        int(row.waiting_for_chunk),
                        *(
                            row.overlap_desired
                            if row.overlap_desired is not None
                            else (None,) * len(JOINTS)
                        ),
                    ]
                )


class Motion:
    def __init__(self, pose, profile, velocity=None):
        self.generator = Ruckig(len(JOINTS), CONTROL_PERIOD)
        self.input = InputParameter(len(JOINTS))
        self.output = OutputParameter(len(JOINTS))
        self.input.current_position = list(pose)
        self.input.target_position = list(pose)
        if velocity is not None:
            # Ruckig brakes first if this is above the profile's limit.
            self.input.current_velocity = list(velocity)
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
    policy_settings: Checkpoint | None = None
    resumable: bool = False
    return_pending: bool = False
    restarting: bool = False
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
        self.recording = None
        self.measured = ()
        self.camera_due = 0.0
        self.segment = 0
        self.route = deque()
        self.cycle = CycleSettings()
        self.monitor = ReleaseMonitor()
        self.release_at = self.resume_at = None
        self.auto_resume = False
        self.cycle_runs = 0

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
            policy_settings=self.policy.spec if self.policy else None,
            resumable=self.resumable,
            return_pending=self.mode == "paused" and bool(self.route),
            restarting=self.resume_at is not None,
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
        details = [f"{spec.steps} actions", self.policy.device]
        if spec.inference_steps is not None:
            details.append(f"{spec.inference_steps} denoising steps")
        if spec.ensemble is not None:
            details.append(f"ensemble {spec.ensemble:g}")
        return "Loaded · " + " · ".join(details)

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

    def cancel_cycle(self):
        """Drop any pending automatic rest or replay; manual control always wins."""
        waiting = self.resume_at is not None
        self.release_at = self.resume_at = None
        self.auto_resume = False
        if waiting:
            self.notice = "Automatic restart cancelled. The arm holds at rest."

    def pause(self, now, notice=None):
        self.cancel_cycle()
        self.freeze(now)
        label = "Return paused" if self.mode == "returning" else "Paused"
        self.mode = "paused"
        self.motion = None
        self.arm.hold()
        self.notice = notice or f"{label}. Arm holds its measured position."

    def fail(self, now, exc):
        self.stop_recording()
        self.cancel_cycle()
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
        self.stop_recording()
        self.cancel_cycle()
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

    def stop_recording(self):
        if self.recording is not None:
            self.recording.stop()
            self.recording = None

    def _handle(self, command, value, now):
        if command in {"start_recording", "stop_recording"}:
            self.stop_recording()
            if command == "start_recording":
                if self.arm is None or self.fault:
                    value.stop()
                else:
                    self.recording = value
            return
        self.cancel_cycle()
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
            if value is not None:
                self.cycle = value
            self.cycle_runs = 0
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
        self.release_at = self.resume_at = None
        if self.route:
            self.start_return()
            return
        if self.policy is None or self.rest is None or self.emergency is None:
            raise CommandError(
                "Load a policy, choose rest and capture the emergency waypoint first."
            )
        if not self.connection.simulate and self.policy.spec.kind == "demo":
            raise CommandError("The built-in demo only runs in simulation.")
        self.observed_at = time.monotonic()
        try:
            frames, self.camera_warning = self.arm.frames()
        except (OSError, RuntimeError, ValueError) as exc:
            raise CommandError(f"Cannot start policy without camera input: {exc}") from exc
        self.frames = frames
        self.waypoint = self.sent = self.arm.arm()
        self.velocity = np.zeros(len(JOINTS))
        self.motion = None
        if not self.resumable:
            self.trace = Trace(self.policy.spec, self.connection.simulate)
            self.elapsed = self.segment = 0
            self.prediction_id = 0
            self.monitor = ReleaseMonitor()
        self.segment += 1
        self.resumable = True
        self.plan = None
        self.chunk_id = self.chunk_step = self.knot = None
        self.chunk_start = 0
        self.fresh_observation = False
        self.history = deque(maxlen=self.policy.history)
        self.history.extend([(self.waypoint, self.frames)] * self.policy.history)
        self.reset_policy = True
        self.active_since = self.last_tick = time.monotonic()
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
            self.motion = Motion(self.waypoint, RETURN_PROFILE, self.velocity)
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
                    self.notice = f"Loaded · {self.policy.spec.name}"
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
                    if self.recording is not None:
                        self.recording.submit(self.frames, now)
                    if self.mode == "running":
                        self.history.append((self.measured, self.frames))
                        self.observed_at = now
                        self.fresh_observation = True
            if self.mode == "running":
                if not self.watch_release(now):
                    self.run_tick(now)
            elif self.mode == "returning":
                self.return_tick(now)
            elif self.resume_at is not None:
                self.await_restart(now)
        except Exception as exc:
            LOGGER.exception("Control cycle failed")
            self.fail(time.monotonic(), exc)

    def run_tick(self, now):
        spec = self.policy.spec
        ready = takeover_time = chunk_offset = observation_age = blend_steps = None
        if self.prediction is not None and self.prediction.done():
            future, self.prediction = self.prediction, None
            try:
                chunk, latency, observed_at, finished_at = future.result()
            except Exception as exc:
                LOGGER.exception("Policy prediction failed")
                self.pause(now, "Inference failed. Policy paused; return remains available.")
                self.warning = str(exc)
                return
            ready = ChunkReady(self.prediction_id, self.clock(finished_at), latency)
            if self.plan is None:
                # The arm held still during the first inference, so start at the first action.
                observed_at = now
            observation_age = now - observed_at
            chunk_offset = observation_age / POLICY_PERIOD
            if len(chunk) > 1 and chunk_offset + spec.steps > len(chunk) - 1:
                self.pause(now, "Prediction too old for a full chunk. Policy paused.")
                self.warning = (
                    f"Observation age {observation_age * 1000:.0f} ms leaves only "
                    f"{max(0.0, len(chunk) - 1 - chunk_offset):.1f} predicted actions; "
                    f"need {spec.steps}."
                )
                return
            blend_steps = min(HANDOFF_BLEND_STEPS, spec.steps)
            previous = self.plan if self.plan is not None else Plan([self.waypoint], now)
            self.plan = Plan(chunk, observed_at, now, previous, blend_steps * POLICY_PERIOD)
            self.chunk_id = self.prediction_id
            self.chunk_start = math.floor(chunk_offset)
            self.knot = None
            takeover_time = self.clock(now)
        # Replan on a fresh observation once this plan has run its configured number of actions.
        # Each plan is time-indexed, so it can take over as soon as it arrives.
        replan_due = self.plan is None or (
            self.fresh_observation
            and now - self.plan.observed_at >= spec.steps * POLICY_PERIOD - CONTROL_PERIOD / 2
        )
        self.fresh_observation = False
        if self.prediction is None and replan_due:
            self.prediction_id += 1
            self.prediction = self.inference.submit(
                self.predict,
                self.policy,
                tuple(self.history),
                self.clock(self.observed_at),
                self.reset_policy,
                self.observed_at,
            )
            self.reset_policy = False
        dt = min(max(now - self.last_tick, 0.0), 2 * CONTROL_PERIOD)
        self.last_tick = now
        if self.plan is None:
            self.trace.append(
                Sample(
                    self.clock(now),
                    self.segment,
                    False,
                    None,
                    tuple(self.waypoint),
                    tuple(self.sent),
                    tuple(self.measured),
                    chunk_ready=ready,
                )
            )
            return
        desired, raw, overlap, weight = self.plan.evaluate(now)
        position = self.plan.position(now)
        knot = math.floor(position)
        changed = knot != self.knot
        self.knot = knot
        self.chunk_step = max(1, knot - self.chunk_start + 1)
        if changed:
            outside = np.any((desired < self.arm.limits[:, 0]) | (desired > self.arm.limits[:, 1]))
            self.warning = (
                "Control target outside calibrated travel (not clipped)." if outside else ""
            )
        step = np.clip(desired - self.waypoint, -RUN_SPEED_LIMIT * dt, RUN_SPEED_LIMIT * dt)
        self.waypoint = self.waypoint + step
        self.velocity = step / dt if dt > 0 else np.zeros(len(JOINTS))
        self.sent = self.arm.send(self.waypoint)
        waiting = position >= len(self.plan.actions)
        self.notice = (
            "Waiting for inference · holding the last predicted action."
            if waiting
            else "Policy running." + self.cycle_note()
        )
        self.trace.append(
            Sample(
                self.clock(now),
                self.segment,
                changed,
                tuple(desired),
                tuple(self.waypoint),
                tuple(self.sent),
                tuple(self.measured),
                chunk_offset,
                observation_age,
                blend_steps,
                tuple(raw),
                chunk_id=self.chunk_id,
                chunk_step=self.chunk_step,
                chunk_ready=ready,
                chunk_takeover_time=takeover_time,
                chunk_new_weight=weight,
                overlap_desired=None if overlap is None else tuple(overlap),
                waiting_for_chunk=waiting,
            )
        )

    def cycle_note(self):
        if not self.cycle.enabled:
            return ""
        run = f" Run {self.cycle_runs + 1}." if self.cycle_runs else ""
        if self.release_at is not None:
            return f"{run} Release detected · returning to rest shortly."
        return f"{run} {'Grasp detected.' if self.monitor.grasped else 'Watching for grasp.'}"

    def watch_release(self, now):
        """Return True once the release has been seen and the return to rest has started."""
        if not self.cycle.enabled:
            return False
        if self.release_at is None:
            if self.monitor.update(now, self.measured[-1]):
                self.release_at = now
            return False
        if now - self.release_at < self.cycle.rest_delay:
            return False
        self.release_at = None
        self.return_to_rest(False, now)
        self.auto_resume = True
        self.notice = "Released · returning to rest, then restarting. Pause / Esc cancels."
        return True

    def await_restart(self, now):
        remaining = self.resume_at - now
        if remaining > 0:
            self.notice = (
                f"Rest reached · restarting in {math.ceil(remaining)} s. "
                "Reset the cube now; Pause / Esc cancels."
            )
            return
        self.resume_at = None
        self.cycle_runs += 1
        try:
            self.play()
        except CommandError as exc:
            self.cycle_runs = 0
            self.warning = f"Automatic restart stopped: {exc}"

    @staticmethod
    def predict(policy, history, elapsed, reset, observed_at):
        started = time.monotonic()
        chunk = policy.predict(history, elapsed, reset)
        finished_at = time.monotonic()
        return chunk, finished_at - started, observed_at, finished_at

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
                if self.auto_resume:
                    self.auto_resume = False
                    self.resume_at = now + self.cycle.resume_delay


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
            control.stop_recording()
            executor.shutdown(wait=False, cancel_futures=True)
