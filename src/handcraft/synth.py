"""Synthetic landmark generator.

Lets every downstream stage be tested and measured without a webcam, without
MediaPipe and without a person in the room: the fake tracker emits anatomically
shaped 21-point hands and 33-point poses, and a scripted session can perform a named
gesture over time.

Hands are built from a canonical open-palm template and then *curled* by rotating
each phalanx about its joint, which is how a real finger closes. That means a
synthetic pinch actually has its thumb and index tips close together in the same
place a real pinch does, so thresholds measured here transfer to the real thing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .landmarks import Frame, HandSample, Handedness, PoseSample, now

# Canonical right hand, palm toward camera, origin at the wrist, +y up.
# Distances are in palm lengths, where palm length = dist(wrist, middle MCP) = 1.
_TEMPLATE: dict[int, tuple[float, float]] = {
    0: (0.00, 0.00),  # WRIST
    1: (-0.34, 0.14),  # THUMB_CMC
    2: (-0.48, 0.34),  # THUMB_MCP
    3: (-0.57, 0.50),  # THUMB_IP
    4: (-0.64, 0.64),  # THUMB_TIP
    5: (-0.22, 0.95),  # INDEX_MCP
    6: (-0.24, 1.24),  # INDEX_PIP
    7: (-0.25, 1.43),  # INDEX_DIP
    8: (-0.26, 1.60),  # INDEX_TIP
    9: (-0.02, 1.00),  # MIDDLE_MCP
    10: (-0.02, 1.32),
    11: (-0.02, 1.54),
    12: (-0.02, 1.74),
    13: (0.17, 0.97),  # RING_MCP
    14: (0.19, 1.27),
    15: (0.20, 1.47),
    16: (0.21, 1.65),
    17: (0.34, 0.88),  # PINKY_MCP
    18: (0.37, 1.11),
    19: (0.38, 1.27),
    20: (0.39, 1.41),
}

# joint chain per finger, from MCP outward: (mcp, pip, dip, tip)
_CHAINS: dict[str, tuple[int, ...]] = {
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
    "thumb": (2, 3, 4),
}

# How far each phalanx rotates at full curl, degrees. Distal joints curl more, which
# is what makes a flat hand become a fist rather than a zig-zag.
_PHALANX_CURL = (90.0, 70.0, 55.0)

# Canonical pose, normalised image coords (x right, y down).
_POSE_TEMPLATE: dict[int, tuple[float, float]] = {
    0: (0.500, 0.170),  # NOSE
    11: (0.415, 0.330),  # LEFT_SHOULDER (subject's left = image right when unmirrored)
    12: (0.585, 0.330),  # RIGHT_SHOULDER
    13: (0.375, 0.470),  # LEFT_ELBOW
    14: (0.625, 0.470),  # RIGHT_ELBOW
    15: (0.360, 0.610),  # LEFT_WRIST
    16: (0.640, 0.610),  # RIGHT_WRIST
    23: (0.450, 0.700),  # LEFT_HIP
    24: (0.550, 0.700),  # RIGHT_HIP
    25: (0.448, 0.860),
    26: (0.552, 0.860),
    27: (0.446, 0.990),
    28: (0.554, 0.990),
}
for _i in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 19, 20, 21, 22, 29, 30, 31, 32):
    # Points MediaPipe does not reliably see. Deliberately excludes 11/12 (shoulders)
    # and 15/16 (wrists): overwriting the shoulders with the same coordinate makes
    # shoulder_width zero, which silently destroys every body-scale measurement.
    _POSE_TEMPLATE[_i] = (_POSE_TEMPLATE[0][0], 0.5)


def _rotate_about(point: np.ndarray, pivot: np.ndarray, degrees: float) -> np.ndarray:
    if abs(degrees) < 1e-9:
        return point
    rad = math.radians(degrees)
    c, s = math.cos(rad), math.sin(rad)
    v = point - pivot
    return pivot + np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def curl_finger(points: dict[int, np.ndarray], chain: tuple[int, ...], amount: float) -> None:
    """Rotate a finger's phalanges about their joints, in place."""
    amount = float(np.clip(amount, 0.0, 1.0))
    if amount <= 0.0:
        return
    for depth in range(1, len(chain)):
        pivot = points[chain[depth - 1]]
        angle = _PHALANX_CURL[min(depth - 1, len(_PHALANX_CURL) - 1)] * amount
        for further in range(depth, len(chain)):
            points[chain[further]] = _rotate_about(points[chain[further]], pivot, angle)


def pinch_thumb(points: dict[int, np.ndarray], amount: float) -> None:
    """Bring the thumb tip toward the index tip.

    Rotating the thumb alone cannot reach the index tip, so this interpolates the
    thumb chain directly. `amount` 0 = fully open, 1 = tips touching.
    """
    amount = float(np.clip(amount, 0.0, 1.0))
    index_tip = points[8].copy()
    for idx, closeness in ((4, 1.0), (3, 0.55), (2, 0.18), (1, 0.05)):
        # closeness 1.0 == exactly on the index tip, so the residual open offset is
        # what gets scaled away.
        target = index_tip + (points[idx] - index_tip) * (1.0 - closeness)
        points[idx] = points[idx] + (target - points[idx]) * amount


def hand_landmarks(
    position: tuple[float, float] = (0.5, 0.6),
    scale: float = 0.16,
    curl: dict[str, float] | None = None,
    pinch: float = 0.0,
    rotation_deg: float = 0.0,
    mirror_x: bool = False,
) -> np.ndarray:
    """Build one (21,3) hand in normalised image coords.

    `scale` is palm length as a fraction of frame width. `rotation_deg` turns the
    hand about the wrist, which is how a thumb-up is distinguished from a thumb-down.
    """
    curl = curl or {}
    pts = {i: np.array(p, dtype=np.float64) for i, p in _TEMPLATE.items()}
    for name, chain in _CHAINS.items():
        curl_finger(pts, chain, curl.get(name, 0.0))
    if pinch > 0:
        pinch_thumb(pts, pinch)

    arr = np.zeros((21, 3), dtype=np.float64)
    rad = math.radians(rotation_deg)
    c, s = math.cos(rad), math.sin(rad)
    for i, p in pts.items():
        x = p[0] * c - p[1] * s
        y = p[0] * s + p[1] * c
        # template +y is up, image +y is down
        arr[i] = [position[0] + x * scale, position[1] - y * scale, 0.0]

    if mirror_x:
        arr[:, 0] = 1.0 - arr[:, 0]
    return arr.astype(np.float32)


# Curl recipes for the static gesture vocabulary. Values are per-finger closure.
GESTURE_POSE: dict[str, dict] = {
    "OPEN_PALM": {"curl": {}, "pinch": 0.0, "rotation_deg": 0.0},
    "FIST": {"curl": {f: 1.0 for f in ("index", "middle", "ring", "pinky")}, "pinch": 0.0},
    "POINT": {"curl": {"middle": 1.0, "ring": 1.0, "pinky": 1.0}, "rotation_deg": 0.0},
    "TWO_FINGER": {"curl": {"ring": 1.0, "pinky": 1.0}, "rotation_deg": 0.0},
    "THREE_FINGER": {"curl": {"pinky": 1.0}, "rotation_deg": 0.0},
    "PINCH": {"curl": {"middle": 0.7, "ring": 0.8, "pinky": 0.9}, "pinch": 1.0},
    "THUMB_UP": {"curl": {f: 0.8 for f in ("index", "middle", "ring", "pinky")}, "rotation_deg": -90.0},
    "THUMB_DOWN": {
        "curl": {f: 0.8 for f in ("index", "middle", "ring", "pinky")},
        "rotation_deg": 90.0,
    },
}


def hand_for_gesture(name: str, **kwargs) -> np.ndarray:
    spec = dict(GESTURE_POSE.get(name, GESTURE_POSE["OPEN_PALM"]))
    spec.update(kwargs)
    return hand_landmarks(**spec)


def pose_landmarks(
    lean_x: float = 0.0,
    torso_drop: float = 0.0,
    lean_forward: float = 0.0,
    arm_left: tuple[float, float] = (0.36, 0.61),
    arm_right: tuple[float, float] = (0.64, 0.61),
    shoulder_span: float = 1.0,
    visibility: float = 0.95,
) -> np.ndarray:
    """Build one (33,3) pose in normalised image coords.

    Offsets are fractions of frame size. `lean_x` moves the upper body sideways,
    `torso_drop` lowers it (a crouch), `lean_forward` shortens the torso the way
    leaning toward the camera does.
    """
    arr = np.zeros((33, 3), dtype=np.float64)
    centre = np.array([0.5 + lean_x * 0.5, 0.5 + torso_drop * 0.5])
    span = shoulder_span

    for i, (x, y) in _POSE_TEMPLATE.items():
        pt = np.array([0.5 + (x - 0.5) * span, y])
        # Leaning forward shortens the torso and lowers the shoulders in frame.
        if i in (0, 11, 12, 13, 14, 15, 16):
            pt[1] += lean_forward * (0.35 - y) * 0.5
        pt = pt - np.array([0.5, 0.5]) + centre
        arr[i] = [pt[0], pt[1], visibility]

    arr[15] = [centre[0] + (arm_left[0] - 0.5) * span, centre[1] + arm_left[1] - 0.5, visibility]
    arr[16] = [centre[0] + (arm_right[0] - 0.5) * span, centre[1] + arm_right[1] - 0.5, visibility]
    return arr.astype(np.float32)


@dataclass
class FakeTracker:
    """Stands in for `Tracker`: emits frames from a scripted gesture.

    `gesture` names an entry in GESTURE_POSE; `motion` shifts the hand along a path
    so the dynamic classifiers have something with real velocity to chew on.
    """

    fps: float = 30.0
    hands: tuple[Handedness, ...] = (Handedness.RIGHT,)
    mirror_x: bool = False
    include_pose: bool = True
    noise: float = 0.0

    def frame(
        self,
        t: float,
        gesture: str = "OPEN_PALM",
        right_offset: tuple[float, float] = (0.0, 0.0),
        right_depth: float = 0.0,
        pose_kwargs: dict | None = None,
    ) -> Frame:
        dt = 1.0 / self.fps
        hands: dict[Handedness, HandSample] = {}
        for which in self.hands:
            pos = (0.5 + right_offset[0], 0.6 + right_offset[1]) if which is Handedness.RIGHT else (
                0.32,
                0.6,
            )
            lm = hand_for_gesture(gesture, position=pos, mirror_x=self.mirror_x)
            lm = lm.copy()
            # Depth is only observable through the z channel and by the hand growing.
            lm[:, 2] += right_depth
            if right_depth:
                scale = 1.0 + right_depth
                lm[:, :2] = 0.5 + (lm[:, :2] - 0.5) * scale
            if self.noise:
                lm = lm + np.random.normal(0.0, self.noise, lm.shape).astype(np.float32)
            lm = lm.astype(np.float32)
            hands[which] = HandSample(landmarks=lm, handedness=which, score=0.95)

        pose = None
        if self.include_pose:
            pose = PoseSample(landmarks=pose_landmarks(**(pose_kwargs or {})))
        return Frame(t=t, dt=dt, hands=hands, pose=pose, index=int(t * self.fps))

    # -- scripted sessions ---------------------------------------------------

    def hold(self, gesture: str, seconds: float, t0: float = 0.0, step: float = 0.0):
        """Static gesture held still. `step` is a per-frame offset (a small drift)."""
        n = int(seconds * self.fps)
        for i in range(n):
            off = (step * i, 0.0) if step else (0.0, 0.0)
            yield self.frame(t0 + i / self.fps, gesture, right_offset=off)

    def swipe(self, direction: str, seconds: float = 0.35, t0: float = 0.0, amplitude: float = 0.28):
        """A fast directional sweep, then still. The shape a swipe detector must find."""
        vectors = {
            "left": (-1.0, 0.0),
            "right": (1.0, 0.0),
            "up": (0.0, -1.0),
            "down": (0.0, 1.0),
        }
        vx, vy = vectors[direction]
        n = max(int(seconds * self.fps), 2)
        for i in range(n):
            u = i / (n - 1)
            ease = u * u * (3.0 - 2.0 * u)  # smoothstep: slow ends, fast middle
            yield self.frame(
                t0 + i / self.fps,
                "OPEN_PALM",
                right_offset=(vx * amplitude * ease, vy * amplitude * ease),
            )
        for i in range(12):
            yield self.frame(
                t0 + (n + i) / self.fps,
                "OPEN_PALM",
                right_offset=(vx * amplitude, vy * amplitude),
            )

    def punch(self, seconds: float = 0.25, t0: float = 0.0, depth: float = 0.22):
        """Forward thrust: the hand grows and its z rises, then returns."""
        n = max(int(seconds * self.fps), 2)
        for i in range(n):
            u = i / (n - 1)
            ease = math.sin(u * math.pi)
            yield self.frame(t0 + i / self.fps, "FIST", right_depth=ease * depth)

    def stab(self, seconds: float = 0.25, t0: float = 0.0, distance: float = 0.22):
        n = max(int(seconds * self.fps), 2)
        for i in range(n):
            u = i / (n - 1)
            ease = math.sin(u * math.pi)
            yield self.frame(t0 + i / self.fps, "POINT", right_offset=(0.0, ease * distance))

    def burst(self, up: bool = True, seconds: float = 0.22, t0: float = 0.0, amount: float = 0.16):
        """Whole-body upward hop or downward drop."""
        n = max(int(seconds * self.fps), 2)
        for i in range(n):
            u = i / (n - 1)
            ease = math.sin(u * math.pi)
            drop = -ease * amount if up else ease * amount
            yield self.frame(t0 + i / self.fps, "FIST", pose_kwargs={"torso_drop": drop})
        for i in range(10):
            yield self.frame(t0 + (n + i) / self.fps, "FIST")

    def lean(self, direction: str, seconds: float = 0.4, t0: float = 0.0, amount: float = 0.09):
        """Hold a lean, then return. Exercises hysteresis."""
        n = max(int(seconds * self.fps), 2)
        sx = {"left": -1.0, "right": 1.0, "forward": 0.0}[direction]
        kw = {"lean_x": sx * amount} if direction != "forward" else {"lean_forward": amount}
        for i in range(n):
            u = min(i / (n * 0.3), 1.0)
            yield self.frame(t0 + i / self.fps, "FIST", pose_kwargs={k: v * u for k, v in kw.items()})
        for i in range(n):
            u = max(1.0 - i / (n * 0.3), 0.0)
            yield self.frame(t0 + (n + i) / self.fps, "FIST", pose_kwargs={k: v * u for k, v in kw.items()})

    def arm_swing(self, cycles: float = 2.0, t0: float = 0.0, hz: float = 1.6, amplitude: float = 0.16):
        """Alternating arm motion -- the walk/run cadence source."""
        n = int(cycles / hz * self.fps)
        for i in range(n):
            phase = 2.0 * math.pi * hz * (i / self.fps)
            yield self.frame(
                t0 + i / self.fps,
                "FIST",
                right_offset=(amplitude * math.sin(phase), 0.0),
            )

    def idle(self, seconds: float, t0: float = 0.0, jitter_px: float = 0.004):
        """Resting hands with a little tremor. Must never trigger anything."""
        n = int(seconds * self.fps)
        rng = np.random.default_rng(7)
        base = None
        for i in range(n):
            wob = rng.normal(0.0, jitter_px, 2) if base is None else base + rng.normal(0.0, jitter_px * 0.3, 2)
            base = np.zeros(2) if base is None else base * 0.9
            yield self.frame(t0 + i / self.fps, "OPEN_PALM", right_offset=tuple(wob))
