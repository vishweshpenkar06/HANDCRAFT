"""Body-scale normalisation and feature extraction.

This is where pixels stop. A threshold written as "index tip within 0.4 of the thumb"
means nothing until it is divided by the user's own hand; a threshold written as
"index tip within 40 px" means nothing at all, because it changes when the user leans
closer to the camera. Everything downstream reads normalised units:

* hand coordinates -> relative to the wrist, divided by palm size
* pose coordinates -> relative to the shoulder centre, divided by shoulder width

So `hand.pinch_enter: 0.42` is "the thumb and index tips are 0.42 palm-lengths apart",
for every hand in every room.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..landmarks import (
    FINGERS,
    LEFT_HIP,
    LEFT_SHOULDER,
    POSE_HIPS,
    POSE_SHOULDERS,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    THUMB_TIP,
    WRIST,
    HandSample,
    PoseSample,
)

EPS = 1e-6


# --- geometry primitives -----------------------------------------------------


def dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)))


def angle_at(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Interior angle at b, in degrees. Handles 2-D (x,y) or 3-D points."""
    ba = np.asarray(a, dtype=np.float64)[:2] - np.asarray(b, dtype=np.float64)[:2]
    bc = np.asarray(c, dtype=np.float64)[:2] - np.asarray(b, dtype=np.float64)[:2]
    na, nb = np.linalg.norm(ba), np.linalg.norm(bc)
    if na < EPS or nb < EPS:
        return 0.0
    cos = float(np.clip(np.dot(ba, bc) / (na * nb), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos)))


def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > EPS else np.zeros_like(v, dtype=np.float64)


# --- scale references --------------------------------------------------------


def palm_size(hand: np.ndarray) -> float:
    """Wrist -> middle-finger MCP. The canonical hand length.

    Preferred over palm *width* because it barely changes when the hand rotates about
    the vertical axis, which width does.
    """
    return max(dist(hand[WRIST], hand[9]), EPS)


def shoulder_width(pose: np.ndarray) -> float:
    return max(dist(pose[LEFT_SHOULDER], pose[RIGHT_SHOULDER]), EPS)


def shoulder_center(pose: np.ndarray) -> np.ndarray:
    return (np.asarray(pose[LEFT_SHOULDER]) + np.asarray(pose[RIGHT_SHOULDER])) / 2.0


def hip_center(pose: np.ndarray) -> np.ndarray:
    return (np.asarray(pose[LEFT_HIP]) + np.asarray(pose[RIGHT_HIP])) / 2.0


# --- normalisation -----------------------------------------------------------


def normalize_hand(hand: HandSample) -> np.ndarray:
    """(21,3) wrist-relative, palm-normalised. Origin at the wrist."""
    out = np.asarray(hand.landmarks, dtype=np.float64).copy()
    out -= out[WRIST]
    out /= palm_size(out)
    return out


def normalize_pose(pose: PoseSample | np.ndarray) -> np.ndarray:
    """(33,3) shoulder-relative, shoulder-width-normalised."""
    arr = pose.landmarks if isinstance(pose, PoseSample) else np.asarray(pose, dtype=np.float64)
    out = arr.astype(np.float64, copy=True)
    out -= shoulder_center(out)
    out /= shoulder_width(out)
    return out


# --- hand features -----------------------------------------------------------


@dataclass(frozen=True)
class HandFeatures:
    """Everything the static classifier needs, all in palm units."""

    normalised: np.ndarray  # (21,3)
    finger_extended: dict[str, bool]
    curl: dict[str, float]  # tip/pip distance ratio, <1 means curled
    pinch_ratio: float  # thumb-tip to index-tip distance / palm size
    spread: float  # mean fingertip distance from wrist, normalised
    palm_facing_camera: float  # -1 (away) .. +1 (toward)
    thumb_extended: bool
    extended_count: int
    # How decisively each finger is extended or curled. +1 = unambiguously extended,
    # -1 = unambiguously curled, ~0 = sitting on the threshold. Binary `finger_extended`
    # alone is not enough: it says anything past 50% closure is "not extended", so a hand
    # caught mid-curl reads as a full FIST and clutches the camera mid-turn.
    margins: dict[str, float] = field(default_factory=dict)

    @property
    def tip(self) -> np.ndarray:
        return self.normalised[8]  # index fingertip, the cursor driver

    @property
    def wrist(self) -> np.ndarray:
        return self.normalised[WRIST]

    @property
    def decisiveness(self) -> float:
        """0..1: how far every finger is from the extended/curled boundary.

        1.0 means every finger is clearly one thing or the other; 0.0 means at least one
        is ambiguous. Rules multiply their score by this, so a hand in transition scores
        low and lands in the CANDIDATE band rather than executing.
        """
        if not self.margins:
            return 1.0
        return float(np.clip(min(abs(m) for m in self.margins.values()), 0.0, 1.0))

    def margin_of(self, name: str) -> float:
        return self.margins.get(name, 0.0)


# How far past the curl threshold, in tip/pip ratio units, a finger must sit before it
# counts as unambiguous. Calibrated from the synthetic hand: fully open fingers measure
# about 1.25-1.32 and a tight fist about 0.66-0.72, so 0.15 saturates every real pose
# at +/-1 while a hand genuinely sitting on the threshold stays near 0.
BORDERLINE_MARGIN = 0.15


def hand_features(sample: HandSample, curl_ratio: float = 1.0) -> HandFeatures:
    """Derive the static-gesture features.

    `curl_ratio` is the tip-to-PIP distance ratio, normalised by the same distances to
    the wrist. 1.0 is the geometrically meaningful split: an extended finger's tip is
    farther from the wrist than its own middle joint, a curled one's is closer. It is
    scale-free, so one number covers every hand.
    """
    n = normalize_hand(sample)
    finger_extended: dict[str, bool] = {}
    curl: dict[str, float] = {}
    margins: dict[str, float] = {}
    for name, (tip, pip, _mcp) in FINGERS.items():
        ratio = dist(n[tip], n[WRIST]) / max(dist(n[pip], n[WRIST]), EPS)
        curl[name] = ratio
        margin = (ratio - curl_ratio) / max(BORDERLINE_MARGIN, EPS)
        margins[name] = float(np.clip(margin, -1.0, 1.0))
        finger_extended[name] = ratio > curl_ratio

    tips = [n[tip] for tip, _pip, _mcp in FINGERS.values()]
    spread = float(np.mean([dist(t, n[WRIST]) for t in tips]))

    # Palm normal from two in-palm axes. z grows toward the camera in MediaPipe image
    # space, so the sign of the y/z components tells us which way the palm faces.
    across = n[5] - n[17]  # index MCP -> pinky MCP
    along = n[9] - n[WRIST]  # middle MCP -> wrist
    normal = unit(np.cross(across, along))
    palm_facing = float(np.clip(normal[2] * 2.0, -1.0, 1.0))

    thumb_extended = curl["thumb"] > curl_ratio
    extended_count = sum(1 for v in finger_extended.values() if v)

    return HandFeatures(
        normalised=n,
        finger_extended=finger_extended,
        curl=curl,
        pinch_ratio=dist(n[THUMB_TIP], n[8]),
        spread=spread,
        palm_facing_camera=palm_facing,
        thumb_extended=thumb_extended,
        extended_count=extended_count,
        margins=margins,
    )


# --- pose features -----------------------------------------------------------


@dataclass(frozen=True)
class PoseFeatures:
    """Upper-body pose in shoulder widths. All values are calibration-relative."""

    normalised: np.ndarray
    span_fraction: float  # shoulder width as a fraction of frame width, for distance hints
    shoulder_y: float  # shoulder centre height, frame fraction
    lean_x: float  # shoulder centre offset from hips, + = subject's right
    lean_forward: float  # shoulder/hip separation change vs neutral
    torso_drop: float  # how far the shoulders sit below the neutral height
    arm_span: dict[str, float]  # wrist distance from shoulder centre, per side
    visible: bool


def pose_features(
    pose: PoseSample,
    neutral: np.ndarray | None = None,
    frame_width: float = 1.0,
) -> PoseFeatures:
    """Extract posture features.

    `neutral` is the calibration reference (see `calibration.profile`): without it,
    lean and crouch can only be measured relative to the current frame, which is
    useless. With it, they become "how far from the pose you held at rest".
    """
    raw = np.asarray(pose.landmarks, dtype=np.float64)
    n = normalize_pose(pose)
    visible = pose.visible(*POSE_SHOULDERS, min_visibility=0.5) and pose.visible(
        *POSE_HIPS, min_visibility=0.3
    )

    span = dist(raw[LEFT_SHOULDER], raw[RIGHT_SHOULDER])
    sc, hc = shoulder_center(raw), hip_center(raw)

    lean_x = 0.0
    lean_forward = 0.0
    torso_drop = 0.0
    if neutral is not None:
        nsc, nhc = shoulder_center(neutral), hip_center(neutral)
        # Both offsets are divided by the *current* shoulder span, so leaning toward
        # the camera (which foreshortens the span) does not read as a sideways lean.
        lean_x = float(sc[0] - nsc[0]) / max(span, EPS)
        neutral_torso = abs(nsc[1] - nhc[1])
        torso = abs(sc[1] - hc[1])
        lean_forward = (neutral_torso - torso) / max(neutral_torso, EPS)
        torso_drop = float(sc[1] - nsc[1]) / max(span, EPS)

    arm_span = {
        "left": dist(raw[15], raw[LEFT_SHOULDER]) / max(span, EPS),
        "right": dist(raw[16], raw[RIGHT_SHOULDER]) / max(span, EPS),
    }

    return PoseFeatures(
        normalised=n,
        span_fraction=span / max(frame_width, EPS),
        shoulder_y=float(sc[1]),
        lean_x=lean_x,
        lean_forward=lean_forward,
        torso_drop=torso_drop,
        arm_span=arm_span,
        visible=visible,
    )
