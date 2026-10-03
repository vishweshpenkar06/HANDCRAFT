"""Landmark data structures and the timestamped ring buffer.

Every stage downstream of tracking speaks these types, so they are defined once.
Coordinates are kept in MediaPipe's normalised image space (x, y in [0,1], origin
top-left) plus z relative depth. Normalisation into body-scale units happens in
`features.normalize`, never here, so raw and scaled coordinates can coexist.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

# MediaPipe HandLandmark indices (21 points).
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

# (tip, pip, mcp) per finger, thumb last because its geometry differs.
FINGERS: dict[str, tuple[int, int, int]] = {
    "index": (INDEX_TIP, INDEX_PIP, INDEX_MCP),
    "middle": (MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP),
    "ring": (RING_TIP, RING_PIP, RING_MCP),
    "pinky": (PINKY_TIP, PINKY_PIP, PINKY_MCP),
    "thumb": (THUMB_TIP, THUMB_IP, THUMB_MCP),
}

# MediaPipe PoseLandmark indices (33 points).
NOSE = 0
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_KNEE, RIGHT_KNEE = 25, 26
LEFT_ANKLE, RIGHT_ANKLE = 27, 28

POSE_SHOULDERS = (LEFT_SHOULDER, RIGHT_SHOULDER)
POSE_HIPS = (LEFT_HIP, RIGHT_HIP)


class Handedness(StrEnum):
    """Which hand, in *the user's* terms."""

    LEFT = "left"
    RIGHT = "right"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class HandSample:
    """One hand in one frame."""

    landmarks: np.ndarray  # (21, 3) float32, normalised image coords
    handedness: Handedness
    score: float = 1.0
    world: np.ndarray | None = None  # (21, 3) metric, wrist-origin

    def __post_init__(self) -> None:
        if self.landmarks.shape != (21, 3):
            raise ValueError(f"hand landmarks must be (21,3), got {self.landmarks.shape}")

    def point(self, idx: int) -> np.ndarray:
        return self.landmarks[idx]


@dataclass(frozen=True)
class PoseSample:
    """Upper body in one frame. `landmarks[i, 2]` doubles as visibility in Tasks API
    image space, so it is kept as-is and read via `visibility()`."""

    landmarks: np.ndarray  # (33, 3) float32
    score: float = 1.0

    def __post_init__(self) -> None:
        if self.landmarks.shape != (33, 3):
            raise ValueError(f"pose landmarks must be (33,3), got {self.landmarks.shape}")

    def visibility(self, idx: int) -> float:
        return float(self.landmarks[idx, 2])

    def visible(self, *indices: tuple[int, ...], min_visibility: float = 0.5) -> bool:
        return all(self.visibility(i) >= min_visibility for i in indices)


@dataclass(frozen=True)
class Frame:
    """One tick of the pipeline: the unit that flows through every stage."""

    t: float  # monotonic seconds at capture
    dt: float = 0.0  # seconds since the previous frame
    hands: dict[Handedness, HandSample] = field(default_factory=dict)
    pose: PoseSample | None = None
    index: int = 0

    @property
    def has_hands(self) -> bool:
        return bool(self.hands)

    @property
    def has_pose(self) -> bool:
        return self.pose is not None

    def hand(self, which: Handedness) -> HandSample | None:
        return self.hands.get(which)


def now() -> float:
    return time.monotonic()


class LandmarkStore:
    """Timestamped ring buffer of frames, plus tracking-loss bookkeeping.

    Sized in seconds rather than frames: at 30 fps a 1 s window is 30 samples, but a
    session that drops to 12 fps must still be able to see the last second of motion.
    """

    def __init__(self, window_s: float = 1.0, max_frames: int = 240) -> None:
        self.window_s = window_s
        self._frames: deque[Frame] = deque(maxlen=max_frames)
        self._last_t: float | None = None

    def push(self, frame: Frame) -> None:
        if self._last_t is not None:
            frame = Frame(
                t=frame.t,
                dt=max(0.0, frame.t - self._last_t),
                hands=frame.hands,
                pose=frame.pose,
                index=frame.index,
            )
        self._last_t = frame.t
        self._frames.append(frame)

    def recent(self, window_s: float | None = None) -> list[Frame]:
        if not self._frames:
            return []
        cutoff = self._frames[-1].t - (window_s if window_s is not None else self.window_s)
        return [f for f in self._frames if f.t >= cutoff]

    @property
    def last(self) -> Frame | None:
        return self._frames[-1] if self._frames else None

    def __len__(self) -> int:
        return len(self._frames)

    def clear(self) -> None:
        self._frames.clear()
        self._last_t = None

    # -- tracking-loss events -------------------------------------------------

    def seconds_since_hand(self, which: Handedness, now_s: float | None = None) -> float:
        """How long `which` has been missing. Infinity if it never appeared."""
        now_s = self.last.t if now_s is None else now_s
        for f in reversed(self._frames):
            if which in f.hands:
                return now_s - f.t
        return float("inf")

    def seconds_since_pose(self, now_s: float | None = None) -> float:
        now_s = self.last.t if now_s is None else now_s
        for f in reversed(self._frames):
            if f.pose is not None:
                return now_s - f.t
        return float("inf")

    def tracking(self) -> bool:
        f = self.last
        return f is not None and (f.has_hands or f.has_pose)
