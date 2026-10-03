"""Air runes: trace a shape with the index finger and get an action.

masterplan §11.2. Deliberately a template matcher, not a neural network: a rune is a
known 2-D shape the user deliberately draws, so shape descriptors answer the question
exactly and train instantly on five examples. An ML model here would be strictly worse
and slower.

Recognition is scale- and position-invariant by construction: the stroke is normalised
to its own bounding box before matching, so a rune drawn in any corner at any size
matches the same template.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np


class Rune(StrEnum):
    CIRCLE = "circle"
    TRIANGLE = "triangle"
    ZIGZAG = "zigzag"
    CHECK = "check"
    LINE = "line"
    CROSS = "cross"


# Point sequences, normalised to a unit box. Order matters; these are templates to be
# drawn, not statistical shapes.
TEMPLATES: dict[Rune, np.ndarray] = {
    Rune.CIRCLE: np.array(
        [(0.5 + 0.5 * math.cos(t), 0.5 + 0.5 * math.sin(t))
         for t in np.linspace(0, 2 * math.pi, 24, endpoint=False)]
    ),
    Rune.TRIANGLE: np.array([(0.5, 0.0), (1.0, 1.0), (0.0, 1.0), (0.5, 0.0)]),
    Rune.ZIGZAG: np.array([(0.0, 0.0), (0.33, 1.0), (0.66, 0.0), (1.0, 1.0)]),
    Rune.CHECK: np.array([(0.0, 0.6), (0.35, 1.0), (1.0, 0.0)]),
    Rune.LINE: np.array([(0.0, 0.5), (1.0, 0.5)]),
    Rune.CROSS: np.array([(0.0, 0.0), (1.0, 1.0), (1.0, 0.0), (0.0, 1.0)]),
}


def normalize_stroke(points: np.ndarray) -> np.ndarray:
    """Scale a stroke into a unit box, preserving aspect ratio via the larger axis."""
    pts = np.asarray(points, dtype=np.float64)
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    span = float(max(hi[0] - lo[0], hi[1] - lo[1]))
    if span <= 1e-9:
        return np.zeros_like(pts)
    out = (pts - lo) / span
    # Centre the smaller axis so a tall stroke and a wide stroke compare fairly.
    for axis in (0, 1):
        extent = out[:, axis].max() - out[:, axis].min()
        if extent < 1.0:
            mid = (out[:, axis].max() + out[:, axis].min()) / 2.0
            out[:, axis] += (0.5 - mid)
    return out


def resample(points: np.ndarray, n: int) -> np.ndarray:
    """Uniform arc-length resampling, so a slow stroke and a fast one compare equal."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 2:
        return np.repeat(pts, n, axis=0)[:n]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(seg.sum())
    if total <= 1e-9:
        return np.repeat(pts[:1], n, axis=0)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    targets = np.linspace(0.0, total, n)
    out = np.empty((n, 2))
    for axis in (0, 1):
        out[:, axis] = np.interp(targets, cum, pts[:, axis])
    return out


def stroke_distance(a: np.ndarray, b: np.ndarray, n: int = 24) -> float:
    """Mean point-to-point distance between two normalised, resampled strokes.

    Point-wise rather than Fréchet: a Fréchet implementation is a page of code for a
    difference that does not change any decision here, and mean point distance already
    separates a circle from a triangle by a wide margin.
    """
    return float(np.linalg.norm(resample(normalize_stroke(a), n) - resample(normalize_stroke(b), n), axis=1).mean())


def stroke_length(points: np.ndarray) -> float:
    pts = np.asarray(points, dtype=np.float64)
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


@dataclass
class RuneMatch:
    rune: Rune
    distance: float
    confidence: float
    runner_up: Rune | None = None

    @property
    def accepted(self) -> bool:
        return self.confidence >= 0.80


@dataclass
class RuneRecognizer:
    """Collects a stroke, then matches it against every template."""

    min_points: int = 8
    min_size: float = 0.04  # normalised frame units, smaller is not a deliberate rune
    max_stroke_seconds: float = 2.0
    accept_distance: float = 0.14  # tuned against the synthetic strokes below

    _points: list[np.ndarray] = field(default_factory=list)
    _times: list[float] = field(default_factory=list)

    def reset(self) -> None:
        self._points.clear()
        self._times.clear()

    @property
    def drawing(self) -> bool:
        return len(self._points) >= self.min_points

    def push(self, t: float, point) -> bool:
        """Add a point. Returns True when the stroke is ready to be matched."""
        p = np.asarray(point, dtype=np.float64)[:2]
        if self._points:
            gap = float(np.linalg.norm(p - self._points[-1]))
            if gap < 0.004:
                return False  # duplicate sample, not movement
            if gap > 0.28:
                self.reset()  # a jump this large is a new stroke, not a fast one
        self._points.append(p)
        self._times.append(t)
        if self._times[-1] - self._times[0] > self.max_stroke_seconds:
            self.reset()
            return False
        return len(self._points) >= self.min_points

    def match(self) -> RuneMatch | None:
        if not self.drawing:
            return None
        stroke = np.array(self._points)
        extent = float(max(stroke[:, 0].max() - stroke[:, 0].min(), stroke[:, 1].max() - stroke[:, 1].min()))
        if extent < self.min_size:
            self.reset()
            return None

        scored = sorted(
            ((stroke_distance(stroke, tpl), rune) for rune, tpl in TEMPLATES.items()),
            key=lambda kv: kv[0],
        )
        best_d, best = scored[0]
        second_d, second = scored[1] if len(scored) > 1 else (float("inf"), None)
        # Confidence blends absolute fit with the margin over the runner-up, so a stroke
        # that is a mediocre match to *everything* is not reported as a confident circle.
        absolute = max(0.0, 1.0 - best_d / max(self.accept_distance, 1e-6))
        # A wide gap to the runner-up is what makes a match trustworthy. A stroke that
        # is nearly as good a fit to two different shapes is a near-tie, and guessing
        # between them is exactly how a rune ends up casting the wrong command.
        margin = 0.0 if second_d == float("inf") else min(1.0, max(0.0, (second_d - best_d) / 0.10))
        return RuneMatch(
            rune=best,
            distance=best_d,
            confidence=round(min(absolute, 0.5 + 0.5 * margin), 3),
            runner_up=second,
        )


def synthetic_stroke(rune: Rune, n: int = 30, jitter: float = 0.0, scale: float = 0.2) -> np.ndarray:
    """A jittered, offset, scaled template. Used by tests and the tutorial."""
    base = np.asarray(TEMPLATES[rune], dtype=np.float64)
    idx = np.linspace(0, len(base) - 1e-9, n)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, len(base) - 1)
    frac = (idx - lo)[:, None]
    stroke = base[lo] * (1 - frac) + base[hi] * frac
    if jitter:
        stroke = stroke + np.random.default_rng(5).normal(0.0, jitter, stroke.shape)
    return stroke * scale + 0.3


def trace_rune(rune: Rune, t0: float = 0.0, fps: float = 30.0, n: int = 30):
    """Yield (t, point) pairs that draw a rune, for tests and the practice arena."""
    pts = synthetic_stroke(rune, n=n)
    for i, p in enumerate(pts):
        yield t0 + i / fps, p
