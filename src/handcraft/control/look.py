"""Camera look: rate control with a dead zone and a clutch.

The design that makes this usable rather than infuriating:

* **Rate, not absolute.** The hand's offset from a neutral reference is a *velocity*
  of rotation (a joystick), not a target angle. Absolute mapping means the camera
  stops when your hand stops, which is unusable for looking around.
* **Fist = clutch.** Making a fist re-references the neutral point to wherever the
  hand currently is. Without it, returning your hand to your side yanks the camera
  back, and every look ends with a snap.
* **Max delta per frame.** A single lost frame with a large offset must not produce a
  200-degree flick.
* **1 EUR on the output.** The landmarks are already filtered upstream; the *rate*
  needs its own smoothing or a shaky hand becomes a shaky camera.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..actions.semantic import LookDelta
from ..config import Controls
from ..filters import OneEuroArray
from ..temporal.engine import Hysteresis


@dataclass
class LookCalibration:
    """Where the hand sits when the user is looking straight ahead."""

    neutral_x: float = 0.0
    neutral_y: float = 0.0
    span: float = 0.35  # shoulder widths of hand travel for full deflection
    calibrated: bool = False

    def offset(self, point: np.ndarray) -> np.ndarray:
        return np.asarray(point, dtype=np.float64)[:2] - np.array([self.neutral_x, self.neutral_y])

    def set_neutral(self, point: np.ndarray) -> None:
        self.neutral_x = float(point[0])
        self.neutral_y = float(point[1])
        self.calibrated = True


@dataclass
class LookController:
    """Hand offset -> per-frame yaw/pitch delta in degrees."""

    config: Controls.Camera
    calibration: LookCalibration = field(default_factory=LookCalibration)
    sensitivity_x: float | None = None
    sensitivity_y: float | None = None
    deadzone: float | None = None
    max_delta_per_frame: int | None = None
    # Hand speed below which the hand counts as settled, shoulder widths per second.
    stationary_speed: float = 0.10
    reset_idle_s: float = 0.4  # still this long => the hand has settled

    _filter: OneEuroArray = field(init=False)
    _recenter: float = field(default=0.0, init=False)
    _still_since: float | None = field(default=None, init=False)
    _last_point: np.ndarray | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self._filter = OneEuroArray(2, min_cutoff_hz=1.6, beta=0.02)
        self.sensitivity_x = self.config.sensitivity_x if self.sensitivity_x is None else self.sensitivity_x
        self.sensitivity_y = self.config.sensitivity_y if self.sensitivity_y is None else self.sensitivity_y
        self.deadzone = self.config.deadzone if self.deadzone is None else self.deadzone
        self.max_delta_per_frame = (
            self.config.max_delta_per_frame
            if self.max_delta_per_frame is None
            else self.max_delta_per_frame
        )

    def reset(self) -> None:
        self._filter.reset()
        self._recenter = 0.0
        self._still_since = None
        self._last_point = None
        self.calibration.calibrated = False

    # -- clutch ---------------------------------------------------------------

    def clutch(self, strength: float = 1.0) -> None:
        """Make the current hand position the new neutral. `strength` in 0..1.

        Applied over several frames rather than instantly: a single-frame jump of the
        reference would produce one huge bogus delta on the very frame the clutch lands.
        """
        self._recenter = max(0.0, min(1.0, strength))

    def recentre_step(self, point: np.ndarray) -> np.ndarray:
        if self._recenter <= 0.0:
            return point
        alpha = self._recenter * 0.35
        self.calibration.neutral_x += (point[0] - self.calibration.neutral_x) * alpha
        self.calibration.neutral_y += (point[1] - self.calibration.neutral_y) * alpha
        self._recenter = max(0.0, self._recenter - 0.25)
        return np.array([self.calibration.neutral_x, self.calibration.neutral_y])

    @property
    def mid_recentre(self) -> bool:
        return self._recenter > 0.0

    # -- output ---------------------------------------------------------------

    def apply_deadzone(self, offset: np.ndarray) -> np.ndarray:
        """Shrink small offsets to zero, and rescale so the response stays continuous.

        Without the rescale, an offset just past the dead zone jumps straight to full
        deflection, which feels like the camera hitting a wall.
        """
        mag = float(np.linalg.norm(offset))
        if mag <= self.deadzone:
            return np.zeros(2)
        scaled = (mag - self.deadzone) / max(1.0 - self.deadzone, 1e-6)
        return offset / max(mag, 1e-9) * scaled

    def update(self, hand_point: np.ndarray | None, dt: float, enabled: bool = True) -> LookDelta:
        if hand_point is None or not enabled or dt <= 0:
            return LookDelta()

        point = np.asarray(hand_point, dtype=np.float64)[:2]
        if not self.calibration.calibrated:
            # First usable frame becomes the reference. Without this the very first
            # frame reads as a full-scale deflection and the camera snaps, because the
            # default neutral (0,0) is nowhere near where a hand actually rests.
            self.calibration.set_neutral(point)
            self._last_point = point
            self._still_since = 0.0
            return LookDelta()

        # Auto-resettle. A hand at rest drifts (fatigue, breathing, the arm relaxing),
        # and without this the offset creeps until the camera is permanently off-axis
        # and every look has to fight it. Once the hand has been still briefly, the
        # reference quietly follows it -- which is also what a clutch does by hand.
        speed = 0.0 if self._last_point is None else float(np.linalg.norm(point - self._last_point)) / dt
        self._last_point = point
        if speed < self.stationary_speed:
            if self._still_since is None:
                self._still_since = 0.0
            self._still_since += dt
            if self._still_since >= self.reset_idle_s:
                self.calibration.set_neutral(point)
                self._still_since = 0.0
                return LookDelta()
        else:
            self._still_since = None

        reference = self.recentre_step(point)
        offset = self.apply_deadzone(point - reference)
        smooth = self._filter.filter(offset, dt)

        # Degrees per second, scaled by the calibration span, then converted to a
        # per-frame delta. span is in shoulder widths, so a bigger person gets the
        # same comfortable rotation from a smaller physical movement.
        span = max(self.calibration.span, 1e-6)
        yaw_rate = (smooth[0] / span) * 180.0 * self.sensitivity_x
        pitch_rate = (smooth[1] / span) * 180.0 * self.sensitivity_y

        # Moving the hand right should turn the view right, which is a *negative*
        # yaw delta in Minecraft (yaw increases counter-clockwise).
        dyaw = -yaw_rate * dt
        # Image y grows downward and pitch grows downward too, so no sign flip here.
        dpitch = pitch_rate * dt

        cap = float(self.max_delta_per_frame)
        dyaw = max(-cap, min(cap, dyaw))
        dpitch = max(-cap, min(cap, dpitch))
        return LookDelta(dyaw=dyaw, dpitch=dpitch)

    def absolute(self, hand_point: np.ndarray, current_yaw: float, current_pitch: float) -> LookDelta:
        """Absolute mode: the hand maps to a target angle.

        Provided because `camera.mode: absolute` is a config option, but rate is the
        default and the one that works. Absolute mode has no way to express "keep
        looking where you are", which is why it is not the default.
        """
        if hand_point is None:
            return LookDelta()
        span = max(self.calibration.span, 1e-6)
        target_yaw = current_yaw + (hand_point[0] - self.calibration.neutral_x) / span * 90.0
        target_pitch = current_pitch + (hand_point[1] - self.calibration.neutral_y) / span * 45.0
        return LookDelta(dyaw=target_yaw - current_yaw, dpitch=target_pitch - current_pitch)

    @property
    def should_recentre_now(self) -> bool:
        return self._recenter > 0.0


def clamp_pitch(pitch: float) -> float:
    """Minecraft clamps pitch to +-90; matching it avoids a mod-side surprise."""
    return max(-90.0, min(90.0, pitch))


def yaw_to_degrees(yaw: float) -> float:
    return math.degrees(yaw)
