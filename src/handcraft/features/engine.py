"""The feature engine: one Frame in, one normalised bundle out.

Sits between tracking and recognition and owns the translation from "landmarks in an
image" to "quantities a threshold can be written against". Everything downstream --
static rules, motion rules, the cursor, the camera-look rate -- reads this and nothing
else, which is what keeps every threshold in one unit system.

The signal that matters most: hand motion must be measured **relative to the body**
(shoulder centre, scaled by shoulder width), not relative to the hand's own wrist.
A wrist-relative signal is translation-invariant and therefore literally cannot
detect a swipe, which is an easy mistake to make and an invisible one -- the numbers
look fine and simply never change.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import Thresholds
from ..filters import OneEuroArray
from ..landmarks import Frame, Handedness, PoseSample
from .motion import RollingWindow
from .normalize import HandFeatures, PoseFeatures, dist, hand_features, pose_features, shoulder_center, shoulder_width

# Landmark used as the "where is this hand" point. The wrist is stable and is not
# obscured by finger motion, so it is the honest proxy for hand position.
_WRIST = 0
_MIDDLE_MCP = 9


@dataclass
class FrameFeatures:
    """Normalised view of one frame."""

    t: float
    dt: float
    hands: dict[Handedness, HandFeatures] = field(default_factory=dict)
    raw_hands: dict[Handedness, np.ndarray] = field(default_factory=dict)
    pose: PoseFeatures | None = None
    raw_pose: np.ndarray | None = None
    shoulder_span: float = 0.0
    span_fraction: float = 0.0

    @property
    def primary(self) -> Handedness:
        """The hand that drives the cursor and the camera: the right one if present."""
        return Handedness.RIGHT if Handedness.RIGHT in self.hands else (
            Handedness.LEFT if Handedness.LEFT in self.hands else Handedness.UNKNOWN
        )

    def hand_position(self, which: Handedness) -> np.ndarray | None:
        """Body-relative hand position, in shoulder widths. `None` if unavailable."""
        lm = self.raw_hands.get(which)
        if lm is None:
            return None
        wrist = lm[_WRIST].astype(np.float64)
        if self.raw_pose is not None and self.shoulder_span > 0:
            return (wrist - shoulder_center(self.raw_pose)) / self.shoulder_span
        return wrist

    def hand_depth(self, which: Handedness) -> float | None:
        lm = self.raw_hands.get(which)
        if lm is None:
            return None
        return float(np.mean(lm[:, 2]))

    def hand_scale(self, which: Handedness) -> float | None:
        lm = self.raw_hands.get(which)
        if lm is None:
            return None
        return dist(lm[_WRIST], lm[_MIDDLE_MCP])


class FeatureEngine:
    """Stateful: owns the rolling motion windows and the output smoothing filters."""

    def __init__(self, thresholds: Thresholds, window_s: float | None = None) -> None:
        self.th = thresholds
        self.window_s = window_s or (thresholds.temporal.window_frames / 30.0)
        self._right_hand = RollingWindow(self.window_s)
        self._left_hand = RollingWindow(self.window_s)
        self._depth = RollingWindow(self.window_s)
        self._lean_x = RollingWindow(self.window_s)
        self._torso = RollingWindow(self.window_s)
        self._sprint = RollingWindow(self.window_s)
        # Cursor and look need smoothing on their *output*, not per landmark: the raw
        # landmarks are already filtered by the tracker, and double-filtering there
        # would add lag to gestures while leaving the cursor just as jittery.
        self._cursor = OneEuroArray(2, min_cutoff_hz=2.2, beta=0.03)
        # Lean and crouch are measured *relative to a reference pose*. Without one,
        # `lean_x` is identically zero and every lean gesture is silently dead -- so
        # the first usable pose becomes the reference until calibration overrides it.
        self._neutral: np.ndarray | None = None

    def set_neutral(self, pose: np.ndarray | None) -> None:
        self._neutral = None if pose is None else np.asarray(pose, dtype=np.float64)

    @property
    def neutral(self) -> np.ndarray | None:
        return self._neutral

    def reset(self) -> None:
        self._neutral = None
        for w in (
            self._right_hand,
            self._left_hand,
            self._depth,
            self._lean_x,
            self._torso,
            self._sprint,
        ):
            w.clear()
        self._cursor.reset()

    def process(self, frame: Frame, frame_width: float = 1.0) -> FrameFeatures:
        out = FrameFeatures(t=frame.t, dt=frame.dt)

        if frame.pose is not None:
            raw_pose = np.asarray(frame.pose.landmarks, dtype=np.float64)
            out.raw_pose = raw_pose
            out.shoulder_span = shoulder_width(raw_pose)
            if self._neutral is None:
                self._neutral = raw_pose.copy()
            out.pose = pose_features(frame.pose, neutral=self._neutral, frame_width=frame_width)
            out.span_fraction = out.pose.span_fraction
            self._lean_x.push(frame.t, [out.pose.lean_x])
            self._torso.push(frame.t, [out.pose.torso_drop])

        for which, sample in frame.hands.items():
            out.hands[which] = hand_features(sample, curl_ratio=self.th.hand.curl_ratio)
            out.raw_hands[which] = np.asarray(sample.landmarks, dtype=np.float64)
            pos = out.hand_position(which)
            if pos is not None:
                (self._left_hand if which is Handedness.LEFT else self._right_hand).push(
                    frame.t, pos
                )
            depth = out.hand_depth(which)
            if depth is not None:
                self._depth.push(frame.t, [depth])

        return out

    # -- rolling windows for the motion classifier ---------------------------

    def windows(self) -> dict[str, RollingWindow]:
        return {
            "right_hand": self._right_hand,
            "left_hand": self._left_hand,
            "depth": self._depth,
            "lean_x": self._lean_x,
            "torso": self._torso,
        }

    @property
    def active_hand_window(self) -> RollingWindow:
        return self._right_hand if len(self._right_hand) else self._left_hand

    # -- smoothed outputs ----------------------------------------------------

    def smooth_cursor(self, point: np.ndarray, dt: float) -> np.ndarray:
        return self._cursor.filter(np.asarray(point, dtype=np.float64), dt)

    def calibrate_neutral(self, pose: PoseSample) -> np.ndarray:
        return np.asarray(pose.landmarks, dtype=np.float64)


def normalised_cursor(f: FrameFeatures, which: Handedness, roi: tuple[float, float, float, float]) -> np.ndarray:
    """Index fingertip mapped into a screen ROI, as (0..1, 0..1) within that ROI.

    The inventory cursor needs a fraction, not a pixel, because the GUI moves but the
    fraction does not.
    """
    hf = f.hands.get(which)
    if hf is None:
        return np.zeros(2)
    x0, y0, x1, y1 = roi
    tip = hf.normalised[8][:2]
    return np.array(
        [
            float(np.clip((tip[0] - x0) / max(x1 - x0, 1e-6), 0.0, 1.0)),
            float(np.clip((tip[1] - y0) / max(y1 - y0, 1e-6), 0.0, 1.0)),
        ]
    )


def palm_normalised_hand(f: FrameFeatures, which: Handedness) -> np.ndarray | None:
    return f.hands[which].normalised if which in f.hands else None
