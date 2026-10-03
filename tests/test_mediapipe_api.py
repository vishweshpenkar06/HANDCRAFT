"""Contract test for the mediapipe 1.0.1 Tasks API.

mediapipe 1.0.x is a ctypes rewrite of 0.10.x and several things changed in ways the
published examples do not show. Each assertion below cost a debugging cycle to
discover; together they are the reason Phase 3 was writable first try.

Skipped when the model bundles are absent, so `pytest` still works on a clean
checkout.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

import mediapipe  # noqa: F401 -- in 1.0.x the tasks subpackages only import after this
from handcraft import models

pytestmark = pytest.mark.skipif(
    models.missing(), reason="model bundles not downloaded; run `handcraft models`"
)

HAND = "HandLandmark"
POSE = "PoseLandmark"


@pytest.fixture(scope="module")
def vision():
    from mediapipe.tasks.python import vision as v

    return v


@pytest.fixture(scope="module")
def base_options():
    from mediapipe.tasks.python.core.base_options import BaseOptions

    return BaseOptions


@pytest.fixture(scope="module")
def gray_image():
    return mediapipe.Image(
        image_format=mediapipe.ImageFormat.SRGB,
        data=np.full((480, 640, 3), 128, dtype=np.uint8),
    )


def test_landmark_enums_live_in_their_own_submodules(vision):
    # `vision.HandLandmark` raises AttributeError: 1.0.x populates the package
    # namespace lazily, so the enums must be imported from the concrete module.
    from mediapipe.tasks.python.vision.hand_landmarker import (
        HandLandmark,
        HandLandmarksConnections,
    )
    from mediapipe.tasks.python.vision.pose_landmarker import (
        PoseLandmark,
        PoseLandmarksConnections,
    )

    assert len(list(HandLandmark)) == 21
    assert len(list(PoseLandmark)) == 33
    assert int(HandLandmark.WRIST) == 0
    assert int(HandLandmark.THUMB_TIP) == 4
    assert int(HandLandmark.INDEX_FINGER_TIP) == 8
    assert int(HandLandmark.MIDDLE_FINGER_MCP) == 9
    assert int(PoseLandmark.NOSE) == 0
    assert int(PoseLandmark.LEFT_SHOULDER) == 11
    assert int(PoseLandmark.LEFT_HIP) == 23
    assert len(list(HandLandmarksConnections.HAND_CONNECTIONS)) == 21
    # note: not POSE_CONNECTIONS, which does not exist
    assert len(list(PoseLandmarksConnections.POSE_LANDMARKS)) == 35


def test_running_mode_is_a_string_enum(vision):
    assert [(m.name, m.value) for m in vision.RunningMode] == [
        ("IMAGE", "IMAGE"),
        ("VIDEO", "VIDEO"),
        ("LIVE_STREAM", "LIVE_STREAM"),
    ]


def test_live_stream_needs_detect_async_not_detect_for_video(vision, base_options, gray_image):
    """The single biggest 1.0.x trap.

    `detect_for_video` and `detect` both raise ValueError in LIVE_STREAM mode.
    LIVE_STREAM is `detect_async` + a result callback, and nothing else.
    """
    results: list[tuple] = []
    events = threading.Event()

    def on_result(result, image, timestamp_ms):
        results.append((result, image, timestamp_ms))
        events.set()

    hands = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=base_options(model_asset_path=str(models.model_path("hand_landmarker"))),
            running_mode=vision.RunningMode.LIVE_STREAM,
            num_hands=2,
            result_callback=on_result,
        )
    )
    try:
        assert hands.detect_async(gray_image, 0) is None, "detect_async is fire-and-forget"
        with pytest.raises(ValueError, match="live stream"):
            hands.detect_for_video(gray_image, 1)
        with pytest.raises(ValueError, match="live stream"):
            hands.detect(gray_image)
        assert events.wait(20), "result callback never fired"
    finally:
        hands.close()


def test_result_callback_takes_three_arguments(vision, base_options, gray_image):
    """A one-argument callback raises TypeError *inside a dispatcher thread* and the
    error is only visible in the log, so the pipeline silently sees nothing."""
    seen: dict = {}

    def three_args(result, image, timestamp_ms):
        seen.update(result=result, image=image, ts=timestamp_ms)
        seen["thread"] = threading.current_thread().name

    poses = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=base_options(model_asset_path=str(models.model_path("pose_landmarker_lite"))),
            running_mode=vision.RunningMode.LIVE_STREAM,
            num_poses=1,
            # 1.0.x has an uncatchable ABSL abort on non-contiguous segmentation masks.
            output_segmentation_masks=False,
            result_callback=three_args,
        )
    )
    try:
        poses.detect_async(gray_image, 0)
        deadline = time.time() + 20
        while "result" not in seen and time.time() < deadline:
            time.sleep(0.02)
        assert "result" in seen, "callback not invoked"
        assert seen["ts"] == 0
        assert seen["thread"] != threading.current_thread().name, (
            "callbacks run on a dedicated dispatcher thread; never touch cv2/GUI from one"
        )
    finally:
        poses.close()


def test_result_attribute_names(vision, base_options, gray_image):
    """1.0.x exposes `hand_world_landmarks` / `pose_world_landmarks`.
    There is no `.landmarks` and no `.world_landmarks`."""
    seen: dict = {}
    event = threading.Event()

    hands = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=base_options(model_asset_path=str(models.model_path("hand_landmarker"))),
            running_mode=vision.RunningMode.LIVE_STREAM,
            result_callback=lambda r, i, t: (seen.update(r=r), event.set()),
        )
    )
    try:
        hands.detect_async(gray_image, 0)
        assert event.wait(20)
        r = seen["r"]
        for attr in ("hand_landmarks", "handedness", "hand_world_landmarks"):
            assert hasattr(r, attr), attr
        assert not hasattr(r, "landmarks")
        assert not hasattr(r, "world_landmarks")
    finally:
        hands.close()


def test_timestamps_must_strictly_increase(vision, base_options, gray_image):
    hands = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=base_options(model_asset_path=str(models.model_path("hand_landmarker"))),
            running_mode=vision.RunningMode.LIVE_STREAM,
            result_callback=lambda r, i, t: None,
        )
    )
    try:
        hands.detect_async(gray_image, 100)
        with pytest.raises(ValueError, match="monotonically increasing"):
            hands.detect_async(gray_image, 100)
    finally:
        hands.close()


def test_no_delegate_enum_is_exported(vision):
    """0.10.x had `base_options.Delegate`; 1.0.x does not, and the GPU delegate is
    documented as Ubuntu-only anyway, so we never pass `delegate`."""
    from mediapipe.tasks.python.core import base_options

    assert not hasattr(base_options, "Delegate")
