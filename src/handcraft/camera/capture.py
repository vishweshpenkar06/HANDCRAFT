"""Webcam capture: a background reader thread feeding a newest-frame-wins queue.

Design constraint from the architecture: **latency matters more than throughput**. A
bounded queue of depth 1 with overwrite semantics does that by construction -- if
inference falls behind, we drop the stale frame instead of building a backlog that
makes control lag grow without bound.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from ..landmarks import now
from ..logutil import get

log = get("camera")


class CameraUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class CapturedFrame:
    image: np.ndarray  # BGR, as OpenCV produces
    t: float  # monotonic capture timestamp
    index: int


class Camera:
    """Owns the cv2.VideoCapture and the reader thread.

    Not a context manager on the capture itself: `start()` is explicit so the
    tutorial can probe the camera, report on it, and keep it.
    """

    def __init__(
        self,
        device: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        queue_size: int = 1,
    ) -> None:
        self.device = device
        self.width = width
        self.height = height
        # Named target_fps, not fps: `fps` is the measured read-rate property below,
        # and assigning to it from __init__ raises AttributeError.
        self.target_fps = fps
        self._cap = None
        self._thread: threading.Thread | None = None
        self._running = threading.Event()
        self._lock = threading.Lock()
        self._queue: deque[CapturedFrame] = deque(maxlen=max(queue_size, 1))
        self._wake = threading.Event()
        self._index = 0
        self._frames = 0
        self._started_at = 0.0
        self.error: str | None = None

    # -- lifecycle ------------------------------------------------------------

    def open(self) -> None:
        import cv2

        cap = cv2.VideoCapture(self.device)
        if not cap.isOpened():
            cap.release()
            raise CameraUnavailable(
                f"camera device {self.device} did not open; close other camera apps and "
                f"set capture.device in config/controls.yaml"
            )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        # Autofocus hunting makes a resting hand look like it is moving.
        if hasattr(cv2, "CAP_PROP_AUTOFOCUS"):
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        self._cap = cap
        self._started_at = now()
        log.info(
            "camera %d open: %dx%d @ %.0ffps requested",
            self.device,
            self.width,
            self.height,
            self.target_fps,
        )

    def start(self) -> None:
        if self._cap is None:
            self.open()
        if self._thread is not None:
            return
        self._running.set()
        self._thread = threading.Thread(target=self._loop, name="handcraft-capture", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._running.clear()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
        self.close()

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> Camera:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    # -- reader thread --------------------------------------------------------

    def _loop(self) -> None:
        assert self._cap is not None
        consecutive_failures = 0
        while self._running.is_set():
            ok, image = self._cap.read()
            if not ok or image is None:
                consecutive_failures += 1
                # A webcam unplugged mid-session returns False forever; fail loudly
                # rather than spinning at 100% CPU pretending to work.
                if consecutive_failures > 30:
                    self.error = "camera stopped delivering frames (unplugged?)"
                    log.error(self.error)
                    self._running.clear()
                    break
                time.sleep(0.005)
                continue
            consecutive_failures = 0

            frame = CapturedFrame(image=image, t=now(), index=self._index)
            self._index += 1
            self._frames += 1
            with self._lock:
                # deque(maxlen=1) drops the oldest on append, which is exactly the
                # newest-frame-wins behaviour we want.
                self._queue.append(frame)
            self._wake.set()

    # -- consumer -------------------------------------------------------------

    def read(self, timeout: float = 1.0) -> CapturedFrame | None:
        """Newest frame, or None on timeout. Never blocks indefinitely.

        The frame is **consumed**. Returning the newest without popping makes `read()`
        hand back the same frame forever whenever inference keeps up, and the opt-in
        webcam test (which asserts the next read is newer) catches exactly that.
        """
        deadline = now() + timeout
        while True:
            with self._lock:
                if self._queue:
                    frame = self._queue.popleft()
                    return frame
            if not self._running.is_set() or now() >= deadline:
                return None
            self._wake.wait(timeout=0.05)
            self._wake.clear()

    @property
    def frames_read(self) -> int:
        return self._frames

    @property
    def fps(self) -> float:
        elapsed = now() - self._started_at
        return self._frames / elapsed if elapsed > 0.5 else 0.0


def open_once(device: int = 0, width: int = 640, height: int = 480) -> Camera:
    cam = Camera(device=device, width=width, height=height)
    cam.open()
    return cam
