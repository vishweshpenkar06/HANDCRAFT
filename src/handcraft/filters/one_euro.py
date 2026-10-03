"""The 1 EUR filter, implemented from the published algorithm.

Casiez, Roussel & Vogel, "1 EUR Filter: A Simple Speed-based Low-pass Filter for
Noisy Input in Interactive Systems", CHI 2012.

Written from the paper rather than adapted from a repository: `casiez/OneEuroFilter`
is the author's canonical C++ implementation but carries **no LICENSE file**, so it is
all rights reserved, and `jaantollander/oneeurofilter` is MIT but is a second-hand
port. The algorithm is ~30 lines; a dependency would cost more than the code.

The point of the filter, in one line: a low-pass whose cutoff rises with speed, so a
slow hand is heavily smoothed (no jitter) while a fast swipe is barely touched (no lag).
A fixed low-pass has to choose one or the other.
"""

from __future__ import annotations

import math
import numpy as np


def _smoothing_alpha(cutoff_hz: float, dt: float) -> float:
    """alpha = 1 / (1 + tau/te) with tau = 1/(2*pi*cutoff)."""
    if cutoff_hz <= 0 or dt <= 0:
        return 1.0
    tau = 1.0 / (2.0 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


class LowPass:
    """Exponential low-pass with a settable alpha."""

    __slots__ = ("_value", "_initialised")

    def __init__(self) -> None:
        self._value: float = 0.0
        self._initialised = False

    def filter(self, value: float, alpha: float) -> float:
        if not self._initialised:
            self._value = value
            self._initialised = True
        else:
            self._value = alpha * value + (1.0 - alpha) * self._value
        return self._value

    @property
    def value(self) -> float:
        return self._value

    @property
    def initialised(self) -> bool:
        return self._initialised

    def reset(self) -> None:
        self._initialised = False
        self._value = 0.0


class OneEuro:
    """Scalar 1 EUR filter.

    min_cutoff_hz : cutoff at zero speed. Lower = smoother at rest, more lag when slow.
    beta          : how much the cutoff opens up with speed. Higher = less lag when fast.
    d_cutoff_hz   : cutoff for the speed estimate itself; ~1 Hz is the paper's default.
    """

    def __init__(
        self,
        min_cutoff_hz: float = 1.0,
        beta: float = 0.007,
        d_cutoff_hz: float = 1.0,
    ) -> None:
        if min_cutoff_hz <= 0:
            raise ValueError("min_cutoff_hz must be > 0")
        self.min_cutoff_hz = min_cutoff_hz
        self.beta = beta
        self.d_cutoff_hz = d_cutoff_hz
        self._x = LowPass()
        self._dx = LowPass()

    def reset(self) -> None:
        self._x.reset()
        self._dx.reset()

    def filter(self, value: float, dt: float) -> float:
        if dt <= 0:
            # No elapsed time means no new information; repeat rather than divide by 0.
            return self._x.value if self._x.initialised else value
        d_value = (value - self._x.value) / dt if self._x.initialised else 0.0
        d_hat = self._dx.filter(d_value, _smoothing_alpha(self.d_cutoff_hz, dt))
        cutoff = self.min_cutoff_hz + self.beta * abs(d_hat)
        return self._x.filter(value, _smoothing_alpha(cutoff, dt))

    def filter_array(self, values: np.ndarray, dt: float) -> np.ndarray:
        out = np.empty_like(values, dtype=np.float64)
        flat_in = np.asarray(values, dtype=np.float64).ravel()
        flat_out = out.ravel()
        for i, v in enumerate(flat_in):
            flat_out[i] = self.filter(float(v), dt)
        return out


class OneEuroArray:
    """Independent 1 EUR filter per component, for a landmark point.

    One filter per axis, not one shared scalar filter: the axes have independent
    velocities, and sharing one speed estimate makes diagonal motion lag.
    """

    def __init__(self, dims: int, min_cutoff_hz: float = 1.0, beta: float = 0.007, d_cutoff_hz: float = 1.0):
        self.dims = dims
        self.filters = [OneEuro(min_cutoff_hz, beta, d_cutoff_hz) for _ in range(dims)]

    def reset(self) -> None:
        for f in self.filters:
            f.reset()

    def filter(self, point: np.ndarray, dt: float) -> np.ndarray:
        return np.array([f.filter(float(v), dt) for f, v in zip(self.filters, point, strict=True)])


def one_euro_2d(
    xs: np.ndarray,
    ys: np.ndarray,
    dt: float,
    min_cutoff_hz: float = 1.0,
    beta: float = 0.007,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter a whole trajectory at once. Used by replay and by the filter benchmark."""
    fx, fy = OneEuro(min_cutoff_hz, beta), OneEuro(min_cutoff_hz, beta)
    out_x = np.empty(len(xs), dtype=np.float64)
    out_y = np.empty(len(ys), dtype=np.float64)
    for i in range(len(xs)):
        out_x[i] = fx.filter(float(xs[i]), dt)
        out_y[i] = fy.filter(float(ys[i]), dt)
    return out_x, out_y


def jitter(signal: np.ndarray) -> float:
    """Mean absolute second difference. High-frequency noise, not real motion.

    A smooth trajectory has a small value regardless of how fast it moves, so this
    measures noise independently of amplitude.
    """
    s = np.asarray(signal, dtype=np.float64)
    if len(s) < 3:
        return 0.0
    return float(np.mean(np.abs(np.diff(s, n=2))))


def make_filter_bank(
    count: int,
    dims: int = 3,
    min_cutoff_hz: float = 1.0,
    beta: float = 0.007,
) -> list[OneEuroArray]:
    """One filter per landmark index. Used by the tracking filter."""
    return [OneEuroArray(dims, min_cutoff_hz, beta) for _ in range(count)]


def apply_filter_bank(
    bank: list[OneEuroArray],
    landmarks: np.ndarray,
    dt: float,
) -> np.ndarray:
    out = np.empty_like(landmarks, dtype=np.float64)
    for i in range(min(len(bank), len(landmarks))):
        out[i] = bank[i].filter(landmarks[i], dt)
    return out
