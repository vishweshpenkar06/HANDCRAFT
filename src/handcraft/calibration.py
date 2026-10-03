"""Calibration: measure the user, then write a profile.

What gets measured and why it matters:

* **neutral pose** -- without a reference, "leaning left" can only mean "shoulders are
  left of hips in this frame", which is true of everybody standing normally.
* **hand size and jitter** -- a resting hand is never perfectly still; the measured
  jitter becomes the floor below which nothing is considered movement.
* **range of motion** -- reach high, reach left, reach right. Sets the span that makes
  the look and cursor controllers comfortable for *this* body.

Output is a flat YAML of dotted-path threshold overrides (see `config.load`), because
that is the only thing calibration is allowed to change: bodies differ in scale, not in
which rules exist.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .config import Config
from .features.engine import FrameFeatures
from .features.normalize import palm_size, shoulder_width
from .landmarks import Handedness
from .paths import PATHS


@dataclass
class NeutralMeasurement:
    pose: np.ndarray | None = None
    hand_neutral: dict[str, list[float]] = field(default_factory=dict)
    shoulder_width: float = 0.0
    hand_sizes: dict[str, float] = field(default_factory=dict)
    jitter: dict[str, float] = field(default_factory=dict)
    samples: int = 0


@dataclass
class RangeOfMotion:
    """How far the user can comfortably reach, in shoulder widths."""

    up: float = 0.0
    down: float = 0.0
    left: float = 0.0
    right: float = 0.0

    @property
    def horizontal_span(self) -> float:
        return self.left + self.right

    def as_dict(self) -> dict[str, float]:
        return {k: round(v, 4) for k, v in asdict(self).items()}


class Calibrator:
    """Accumulates measurements across frames, then emits a profile."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.neutral = NeutralMeasurement()
        self.rom = RangeOfMotion()
        self._pose_samples: list[np.ndarray] = []
        self._hand_samples: dict[str, list[np.ndarray]] = {}
        self._extent: dict[str, tuple[float, float]] = {}

    # -- accumulation --------------------------------------------------------

    def add(self, f: FrameFeatures, raw_hands: dict[Handedness, np.ndarray]) -> None:
        """Fold one frame into the running measurement."""
        if f.raw_pose is not None:
            self._pose_samples.append(np.asarray(f.raw_pose, dtype=np.float64).copy())
            self.neutral.shoulder_width = float(f.shoulder_span)

        for which, raw in raw_hands.items():
            self._hand_samples.setdefault(str(which), []).append(np.asarray(raw, dtype=np.float64).copy())
            self.neutral.hand_sizes[str(which)] = float(palm_size(raw))

        # Track the extremes reached, which is the range of motion.
        if f.pose is not None and f.raw_pose is not None:
            centre = np.asarray(f.raw_pose, dtype=np.float64)[[11, 12]].mean(axis=0)
            span = max(self.neutral.shoulder_width, 1e-6)
            for which, raw in raw_hands.items():
                dy = (centre[1] - float(raw[0][1])) / span
                dx = (float(raw[0][0]) - centre[0]) / span
                key = str(which)
                lo, hi = self._extent.get(key, (0.0, 0.0))
                self._extent[key] = (min(lo, dy), max(hi, dy))
                self._extent[f"{key}_x"] = (min(lo, dx), max(hi, dx))

    def add_many(self, features_and_hands) -> None:
        for f, raw in features_and_hands:
            self.add(f, raw)

    # -- finalisation --------------------------------------------------------

    def finish(self) -> CalibrationResult:
        """Compute the profile from what was collected."""
        if not self._pose_samples:
            raise ValueError(
                "no pose samples collected; the user's upper body was never visible"
            )

        pose = np.mean(np.array(self._pose_samples), axis=0)
        self.neutral.pose = pose

        for key, samples in self._hand_samples.items():
            arr = np.array(samples)
            self.neutral.hand_neutral[key] = list(np.median(arr[:, 0, :2], axis=0))
            # Jitter: per-axis mean absolute second difference, in shoulder widths.
            span = max(self.neutral.shoulder_width, 1e-6)
            if len(arr) > 2:
                self.neutral.jitter[key] = float(
                    np.mean(np.abs(np.diff(arr[:, 0, :2], n=2, axis=0))) / span
                )

        lo, hi = self._extent.get("right", (0.0, 0.0))
        xlo, xhi = self._extent.get("right_x", (0.0, 0.0))
        self.rom = RangeOfMotion(up=hi, down=-lo, left=-xlo, right=xhi)

        return CalibrationResult(
            profile=self.build_profile(),
            neutral=self.neutral,
            rom=self.rom,
            shoulder_width=self.neutral.shoulder_width,
        )

    # -- profile -------------------------------------------------------------

    def build_profile(self) -> dict[str, float | dict[str, float]]:
        """Threshold overrides derived from the measurements.

        Only three things are worth overriding automatically:

        * `hand.pinch_*` from the measured resting thumb/index gap, because thumb
          length relative to the palm varies more between people than anything else;
        * `motion.stationary_speed` from the measured resting jitter, so the
          false-trigger floor is the user's own hand rather than a guess;
        * nothing else. The look and cursor spans are runtime state, not thresholds,
          and are handled by the calibration wizard rather than written to YAML.
        """
        out: dict[str, float | dict[str, float]] = {}
        rest = self.neutral.hand_neutral.get("right")
        if rest:
            raw = np.array(self._hand_samples["right"])[:, [4, 8], :2]
            gap = float(np.median(np.linalg.norm(raw[:, 0] - raw[:, 1], axis=1)))
            span = max(self.neutral.shoulder_width, 1e-6)
            palm = max(self.neutral.hand_sizes.get("right", 1e-6), 1e-6)
            ratio = gap / palm
            enter = round(max(0.18, min(0.55, ratio * 0.42)), 3)
            out["hand.pinch_enter"] = enter
            out["hand.pinch_exit"] = round(enter * 1.32, 3)

        jitter = self.neutral.jitter.get("right")
        if jitter is not None:
            # Measured resting jitter is the floor for "moving". Give it headroom so
            # ordinary breathing does not register, but do not exceed the shipped
            # default: raising this makes the system less responsive for no gain.
            out["motion.stationary_speed"] = round(min(0.18, max(0.06, jitter * 6.0)), 3)
        return out

    def save(self, name: str, profile: dict, profiles_dir: Path | None = None) -> Path:
        import yaml

        target = Path(profiles_dir or PATHS.profiles) / f"{name}.yaml"
        target.parent.mkdir(parents=True, exist_ok=True)
        header = (
            f"# HandCraft calibration for {name}\n"
            f"# Generated by `handcraft calibrate`. Flat dotted-path overrides of\n"
            f"# thresholds.yaml -- bodies differ in scale, not in which rules exist.\n"
        )
        body = yaml.safe_dump(profile, sort_keys=True)
        target.write_text(header + body, encoding="utf-8")
        return target


@dataclass
class CalibrationResult:
    profile: dict
    neutral: NeutralMeasurement
    rom: RangeOfMotion
    shoulder_width: float

    def scorecard(self) -> dict[str, object]:
        return {
            "shoulder_width_px_fraction": round(self.shoulder_width, 4),
            "hand_sizes": {k: round(v, 4) for k, v in self.neutral.hand_sizes.items()},
            "jitter": {k: round(v, 5) for k, v in self.neutral.jitter.items()},
            "range_of_motion": self.rom.as_dict(),
            "overrides": self.profile,
        }


def span_for_look(rom: RangeOfMotion) -> float:
    """How far the hand may travel before the camera is at full deflection.

    Derived from measured reach rather than a constant, so a person with a small
    comfortable range is not asked to move their arm further than they can.
    """
    horizontal = rom.horizontal_span
    if horizontal <= 0.05:
        return 0.35
    return round(max(0.12, min(0.6, horizontal * 0.55)), 3)


def span_for_cursor(rom: RangeOfMotion) -> float:
    horizontal = rom.horizontal_span
    if horizontal <= 0.05:
        return 0.30
    return round(max(0.10, min(0.5, horizontal * 0.5)), 3)


def acceptable_span(value: float, lo: float, hi: float) -> bool:
    return lo <= value <= hi


def span_hint(value: float, lo: float, hi: float) -> str:
    if value < lo:
        return "Move back until your shoulders are about a third of the frame."
    if value > hi:
        return "Move closer until your shoulders are about half the frame."
    return "Good distance."


def degrees_per_span(value: float) -> float:
    return math.degrees(math.atan2(1.0, max(value, 1e-6)))
