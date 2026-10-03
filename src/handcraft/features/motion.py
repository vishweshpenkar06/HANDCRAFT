"""Rolling-window motion features.

Turns a 30-frame trajectory into the handful of numbers that distinguish a deliberate
swipe from a twitch: displacement, peak speed, direction, amplitude, frequency,
duration. All velocities are in **units per second** (shoulder widths or palm sizes),
not per frame, so a 60 fps machine and a 15 fps machine produce comparable numbers.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

EPS = 1e-6

# A trajectory must reverse direction at least this many times before it counts as
# rhythmic. Three crossings is 1.5 full cycles, which is the point where "someone is
# swinging their arm" separates from "the window happened to contain a slow sway".
MIN_FLIPS_FOR_RHYTHM = 3


@dataclass(frozen=True)
class MotionStats:
    """Summary of a trajectory over the window."""

    displacement: float  # straight-line start -> end, units
    path_length: float  # total distance travelled, units (>= displacement)
    peak_speed: float  # units per second
    mean_speed: float
    net_direction: float  # radians, atan2(dy, dx); +x = right, +y = down
    dominant_direction: float  # radians, net direction of the largest excursion
    amplitude: float  # max distance from the window mean
    frequency_hz: float  # sign changes per second of the axis of greatest travel
    duration_s: float
    net_dx: float
    net_dy: float
    net_dz: float = 0.0

    @property
    def straightness(self) -> float:
        """1.0 = clean straight line, 0.0 = wandered. Separates a swipe from a circle."""
        return self.displacement / max(self.path_length, EPS)

    @property
    def is_directional(self) -> bool:
        return self.straightness > 0.6


def trajectory_stats(points: np.ndarray, times: np.ndarray) -> MotionStats | None:
    """Summarise a (N,D) trajectory sampled at `times` seconds.

    Scalar signals (depth, lean offset) are accepted: they are zero-padded to 2-D so
    one implementation serves both screen-space and scalar signals.
    """
    pts = np.asarray(points, dtype=np.float64)
    t = np.asarray(times, dtype=np.float64)
    if len(pts) < 2:
        return None
    if pts.ndim == 1:
        pts = pts[:, None]
    if pts.shape[1] == 1:
        # Mirror a scalar signal into both axes rather than padding with zeros.
        # Zero-padding leaves net_dy permanently 0, so every rule that reads net_dy
        # (body burst, body drop, lean) silently never fires -- and the failure looks
        # like a threshold problem rather than a shape problem.
        pts = np.hstack([pts, pts])

    deltas = np.diff(pts, axis=0)
    dt = np.diff(t)
    dt = np.where(dt <= EPS, 1.0 / 30.0, dt)  # a repeated timestamp is a 30fps frame

    step_len = np.linalg.norm(deltas, axis=1)
    speeds = step_len / dt
    duration = float(t[-1] - t[0])

    net = pts[-1] - pts[0]
    net_xy = float(net[0]), float(net[1])
    displacement = float(np.linalg.norm(net[:2]))

    centre = pts.mean(axis=0)
    offsets = pts[:, :2] - centre[:2]
    amp = np.linalg.norm(offsets, axis=1)
    dominant = float(np.arctan2(offsets[int(np.argmax(amp))][1], offsets[int(np.argmax(amp))][0]))

    # Frequency: count sign flips along whichever axis carries the most travel,
    # ignoring dead-band noise so a resting hand does not read as 8 Hz trembling.
    # A minimum flip count is required: a slow sway inside a 1 s window produces only
    # one or two crossings and would otherwise be reported as ~2 Hz "rhythmic", which
    # is exactly the phantom-walking failure mode.
    travel = np.abs(deltas[:, :2]).sum(axis=0)
    axis = int(np.argmax(travel)) if len(travel) else 0
    series = pts[:, axis]
    dead_band = max(float(np.std(series)) * 0.5, EPS)
    centred = series - float(np.mean(series))
    sign = np.sign(np.where(np.abs(centred) > dead_band, centred, 0.0))
    sign = sign[sign != 0]
    flips = int(np.count_nonzero(np.diff(sign))) if len(sign) > 1 else 0
    frequency = flips / duration if duration > EPS else 0.0
    if flips < MIN_FLIPS_FOR_RHYTHM:
        frequency = 0.0

    return MotionStats(
        displacement=displacement,
        path_length=float(np.sum(step_len)),
        peak_speed=float(np.max(speeds)),
        mean_speed=float(np.mean(speeds)),
        net_direction=float(np.arctan2(net_xy[1], net_xy[0])),
        dominant_direction=dominant,
        amplitude=float(np.max(amp)),
        frequency_hz=float(frequency),
        duration_s=duration,
        net_dx=float(net[0]),
        net_dy=float(net[1]),
        net_dz=float(net[2]) if net.shape[0] > 2 else 0.0,
    )


class RollingWindow:
    """Fixed-length time window of (t, point) pairs.

    Time-based, not frame-based: a machine that drops frames must still see the same
    slice of motion, or thresholds tuned at 30 fps silently change meaning at 15.
    """

    def __init__(self, window_s: float = 1.0, maxlen: int = 240) -> None:
        self.window_s = window_s
        self._items: deque[tuple[float, np.ndarray]] = deque(maxlen=maxlen)

    def push(self, t: float, point: np.ndarray) -> None:
        self._items.append((float(t), np.asarray(point, dtype=np.float64)))

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)

    @property
    def seconds(self) -> float:
        return self._items[-1][0] - self._items[0][0] if len(self._items) > 1 else 0.0

    def points(self) -> np.ndarray:
        return np.array([p for _t, p in self._items]) if self._items else np.zeros((0, 2))

    def times(self) -> np.ndarray:
        return np.array([t for t, _p in self._items]) if self._items else np.zeros(0)

    def stats(self) -> MotionStats | None:
        if len(self._items) < 2:
            return None
        return trajectory_stats(self.points(), self.times())

    def baseline(self, exclude_s: float = 0.15) -> np.ndarray | None:
        """Mean position over the older part of the window.

        Motion is measured against where the limb *was*, not against the whole-window
        mean, otherwise a slow drift reads as a swipe.
        """
        if len(self._items) < 3:
            return None
        t_now = self._items[-1][0]
        old = [p for t, p in self._items if t <= t_now - exclude_s]
        if not old:
            return None
        return np.mean(np.array(old), axis=0)
