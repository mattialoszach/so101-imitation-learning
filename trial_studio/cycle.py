"""Release detection and settings for hands-free trial cycles."""

from collections import deque
from dataclasses import dataclass

# Gripper %, tuned on the demonstrations: fully closed reads ~1, the cube holds it at ~14 and it
# opens to 28-40 over the cube and again over the bowl.
HOLD_MIN = 5.0  # below this the jaws are closed on nothing
HOLD_DROP = 8.0  # a hold sits at least this far below the open peak it closed from...
HOLD_FRACTION = 0.7  # ...and at most this fraction of it, so hovering half-open is not a grasp
STALL_BAND = 2.0  # max-min over the stall window
STALL_TIME = 0.5  # s the jaws must stay put before the cube counts as grasped
RELEASE_RISE = 6.0  # opening this far past the hold level counts as letting go
MAX_GAP = 0.25  # s; a longer gap (pause, camera stall) invalidates the stall window


@dataclass(frozen=True)
class CycleSettings:
    """Automatic rest-and-replay after the policy lets go of the object."""

    enabled: bool = False
    rest_delay: float = 1.0  # s between release and the return to rest
    resume_delay: float = 3.0  # s at rest before the policy starts again (time to reset the cube)

    def __post_init__(self):
        if not 0 <= self.rest_delay <= 30 or not 0 <= self.resume_delay <= 300:
            raise ValueError("Cycle delays must be 0-30 s (return) and 0-300 s (restart).")


class ReleaseMonitor:
    """Watches the measured gripper for grasp (stall after closing) then release (opening).

    Feed it every control tick. `update` returns True exactly once per grasp, on the tick the
    jaws open past the hold level. A grasp that slips out (jaws fully closed) is forgotten, so a
    later regrasp is detected afresh. State survives a pause: only the stall window is dropped.
    """

    def __init__(self):
        self.window = deque()
        self.peak = 0.0
        self.held = None
        self.released = False

    @property
    def grasped(self):
        return self.held is not None and not self.released

    def update(self, now, gripper):
        window = self.window
        if window and now - window[-1][0] > MAX_GAP:
            window.clear()
        window.append((now, gripper))
        while len(window) > 1 and now - window[1][0] >= STALL_TIME:
            window.popleft()
        if self.released:
            return False
        if gripper < HOLD_MIN:
            self.peak, self.held = 0.0, None
            return False
        self.peak = max(self.peak, gripper)
        if self.held is not None:
            if gripper >= self.held + RELEASE_RISE:
                self.released = True
                return True
            return False
        if now - window[0][0] >= STALL_TIME:
            values = [value for _, value in window]
            level = sum(values) / len(values)
            if (
                max(values) - min(values) <= STALL_BAND
                and self.peak - level >= HOLD_DROP
                and level <= HOLD_FRACTION * self.peak
            ):
                self.held = level
        return False
