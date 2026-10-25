"""MediaPipe HandLandmarker + PoseLandmarker in LIVE_STREAM mode.

Three mediapipe 1.0.x facts drive this file's shape (all asserted in
`tests/test_mediapipe_api.py`, all found the hard way):

1. `import mediapipe` must precede any `mediapipe.tasks` import.
2. LIVE_STREAM is `detect_async` + a result callback. `detect_for_video` raises.
3. The result callback receives **three** arguments and runs on a dedicated
   dispatcher thread, so it must do nothing but hand the result to a queue.

Mirroring lives in exactly one function, `resolve_handedness`, per the architecture
rule. Selfie view inverts MediaPipe's left/right, which is the classic source of
"my right hand controls the cursor's left".
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass

import numpy as np

import mediapipe  # noqa: F401  -- required before mediapipe.tasks in 1.0.x
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from ..config import Controls
from ..filters import OneEuroArray, apply_filter_bank, make_filter_bank
from ..landmarks import HandSample, Handedness, PoseSample
from ..logutil import get
from ..models import POSE_MODEL_FILES, model_path

log = get("tracking")

# Number of landmarks whose positions get filtered.
N_HAND, N_POSE = 21, 33


def resolve_handedness(label: str, mirrored: bool) -> Handedness:
    """The single place selfie-view handedness is decided.

    MediaPipe reports handedness for the *image* it was given. If we feed it a
    horizontally flipped (selfie) frame, its "Left" is the user's right hand. Flipping
    the label back is correct and is what every hand-cursor app has to do.

    `mirrored` means "the displayed image is flipped", which is what
    `controls.capture.mirror` means.
    """
    raw = label.strip().lower()
    if raw not in ("left", "right"):
        return Handedness.UNKNOWN
    if mirrored:
        raw = "right" if raw == "left" else "left"
    return Handedness(raw)


class _Result:
    """Internal envelope carrying a MediaPipe result plus its timestamp."""

    __slots__ = ("hands", "pose", "t", "index")

    def __init__(self, hands, pose, t: float, index: int) -> None:
        self.hands = hands
        self.pose = pose
        self.t = t
        self.index = index


class Tracker:
    """Hands + upper body from a webcam, with filtering and loss events.

    Call `submit(image)` from the pipeline thread as fast as frames arrive; read
    `read()` for the newest completed inference. The two are decoupled because
    LIVE_STREAM inference is asynchronous by design.
    """

    def __init__(
        self,
        controls: Controls,
        mirror: bool | None = None,
        smooth: bool = True,
        min_cutoff_hz: float = 1.4,
        beta: float = 0.02,
    ) -> None:
        self.controls = controls
        self.mirror = controls.capture.mirror if mirror is None else mirror
        self.smooth = smooth
        self._hand_filters = make_filter_bank(N_HAND, 3, min_cutoff_hz, beta) if smooth else None
        self._pose_filters = make_filter_bank(N_POSE, 3, min_cutoff_hz * 0.6, beta) if smooth else None

        self._results: queue.Queue[_Result | None] = queue.Queue(maxsize=8)
        self._last_ts_ms = -1
        self._index = 0
        self._closed = False
        self._last_result: _Result | None = None
        self._last_frame_t: float | None = None

        t = controls.tracking
        self._hands = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path("hand_landmarker"))),
                running_mode=vision.RunningMode.LIVE_STREAM,
                num_hands=t.num_hands,
                min_hand_detection_confidence=t.min_detection_confidence,
                min_hand_presence_confidence=t.min_presence_confidence,
                min_tracking_confidence=t.min_tracking_confidence,
                result_callback=self._on_hands,
            )
        )
        self._pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=BaseOptions(
                    model_asset_path=str(model_path(POSE_MODEL_FILES[t.pose_model]))
                ),
                running_mode=vision.RunningMode.LIVE_STREAM,
                num_poses=1,
                min_pose_detection_confidence=t.min_detection_confidence,
                min_pose_presence_confidence=t.min_presence_confidence,
                min_tracking_confidence=t.min_tracking_confidence,
                # mediapipe bug: non-contiguous masks abort the process. Never needed.
                output_segmentation_masks=False,
                result_callback=self._on_pose,
            )
        )
        log.info(
            "tracker ready (mirror=%s, smooth=%s, pose=%s)", self.mirror, smooth, t.pose_model
        )

    # -- callbacks (dispatcher threads; must stay trivial) -------------------

    def _on_hands(self, result, _image, timestamp_ms: int) -> None:
        self._absorb(result, timestamp_ms)

    def _on_pose(self, result, _image, timestamp_ms: int) -> None:
        self._absorb(result, timestamp_ms)

    def _absorb(self, result, timestamp_ms: int) -> None:
        if self._closed:
            return
        latest = self._last_result
        hands = latest.hands if latest else None
        pose = latest.pose if latest else None

        if hasattr(result, "hand_landmarks"):
            hands = result
        elif hasattr(result, "pose_landmarks"):
            pose = result
        else:
            return

        if hands is None and pose is None:
            return
        try:
            self._results.put_nowait(_Result(hands, pose, timestamp_ms / 1000.0, self._index))
        except queue.Full:
            # Inference is outrunning the consumer. Dropping the oldest pending result
            # keeps latency bounded; a backlog would make control lag grow forever.
            try:
                self._results.get_nowait()
                self._results.put_nowait(
                    _Result(hands, pose, timestamp_ms / 1000.0, self._index)
                )
            except (queue.Empty, queue.Full):
                pass

    # -- producer -------------------------------------------------------------

    def submit(self, image_bgr: np.ndarray) -> int | None:
        """Hand a BGR frame to MediaPipe. Returns the timestamp used, or None if skipped.

        Timestamps must strictly increase or mediapipe raises, so the monotonic guard
        lives here rather than at every call site.
        """
        if self._closed:
            return None
        height, width = image_bgr.shape[:2]
        ts_ms = int(time.monotonic() * 1000)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        # Mirror once, here, so the display, the recording and the landmark maths all
        # agree on handedness. Everything downstream sees an un-mirrored image space.
        image = image_bgr
        if self.mirror:
            image = np.ascontiguousarray(image_bgr[:, ::-1])
        rgb = np.ascontiguousarray(image[:, :, ::-1])
        mp_image = mediapipe.Image(image_format=mediapipe.ImageFormat.SRGB, data=rgb)
        self._hands.detect_async(mp_image, ts_ms)
        self._pose.detect_async(mp_image, ts_ms)
        self._index += 1
        return ts_ms

    # -- consumer -------------------------------------------------------------

    def read(self, timeout: float = 0.5) -> _Result | None:
        """Newest completed inference, or None if none is ready."""
        newest: _Result | None = None
        deadline = time.monotonic() + timeout
        while True:
            try:
                item = self._results.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                return newest
            if item is None:
                return newest
            newest = item  # drain, keep the last
            if time.monotonic() >= deadline:
                return newest

    # -- conversion -----------------------------------------------------------

    def to_frame(self, result: _Result, dt: float):
        """MediaPipe result -> the pipeline's Frame, with filtering applied."""
        from ..landmarks import Frame

        hands: dict[Handedness, HandSample] = {}
        if result.hands is not None:
            lms = result.hands.hand_landmarks or []
            handedness = result.hands.handedness or []
            worlds = getattr(result.hands, "hand_world_landmarks", None) or []
            for i, hand in enumerate(lms):
                arr = np.asarray([[p.x, p.y, p.z] for p in hand], dtype=np.float32)
                world = None
                if i < len(worlds):
                    world = np.asarray([[p.x, p.y, p.z] for p in worlds[i]], dtype=np.float32)
                score = 1.0
                label = "right"
                if i < len(handedness) and handedness[i]:
                    cat = handedness[i][0]
                    label = getattr(cat, "category_name", None) or getattr(cat, "display_name", "right")
                    score = float(getattr(cat, "score", 1.0) or 1.0)
                which = resolve_handedness(str(label), self.mirror)
                if self._hand_filters is not None and dt > 0:
                    arr = apply_filter_bank(self._hand_filters, arr, dt).astype(np.float32)
                hands[which] = HandSample(landmarks=arr, handedness=which, score=score, world=world)

        pose = None
        if result.pose is not None and result.pose.pose_landmarks:
            arr = np.asarray([[p.x, p.y, p.z] for p in result.pose.pose_landmarks[0]], dtype=np.float32)
            if self._pose_filters is not None and dt > 0:
                arr = apply_filter_bank(self._pose_filters, arr, dt).astype(np.float32)
            pose = PoseSample(landmarks=arr)

        return Frame(t=result.t, dt=dt, hands=hands, pose=pose, index=result.index)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for obj in (self._hands, self._pose):
            try:
                obj.close()
            except Exception as exc:  # noqa: BLE001 - shutdown must not raise
                log.debug("close failed: %s", exc)

    def __enter__(self) -> Tracker:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
