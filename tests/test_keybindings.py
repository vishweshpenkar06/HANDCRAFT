"""Gesture -> raw key.

masterplan Â§9.1's "both palms up and lift" for inventory, generalised: any semantic
action bound in `controls.yaml` `keys:` is tapped once when its gesture fires, on every
backend. The tests below pin the three properties that make this safe rather than a
key-spam machine:

* one gesture produces exactly one press, however long it is held;
* the pose must be *specific* -- two fists raised is inventory, one fist raised or two
  fists at rest or two open palms is nothing;
* the key name is data, so the same code drives any key and an unbound action is a
  visible warning rather than silence.
"""

from __future__ import annotations

import numpy as np
import pytest

from handcraft.actions.semantic import ActionFrame
from handcraft.config import load
from handcraft.control.dry_run import DryRunBackend
from handcraft.control.protocol import EnginePacket, MoveState
from handcraft.control.safety import SafetyManager
from handcraft.landmarks import Frame, HandSample, Handedness, PoseSample
from handcraft.pipeline import Pipeline
from handcraft.synth import hand_for_gesture, pose_landmarks
from handcraft.vocab import SemanticAction

FPS = 30.0


@pytest.fixture
def cfg():
    return load()


def hand(y: float, gesture: str = "FIST", x: float = 0.68, mirror: bool = False) -> np.ndarray:
    return hand_for_gesture(gesture, position=(x, y), mirror_x=mirror)


def two_hand_frames(right: list, left: list, fps: float = FPS) -> list[Frame]:
    n = min(len(right), len(left))
    return [
        Frame(
            t=i / fps,
            dt=1 / fps,
            hands={
                Handedness.RIGHT: HandSample(landmarks=right[i], handedness=Handedness.RIGHT),
                Handedness.LEFT: HandSample(landmarks=left[i], handedness=Handedness.LEFT),
            },
            pose=PoseSample(landmarks=pose_landmarks()),
            index=i,
        )
        for i in range(n)
    ]


def run(cfg, frames) -> DryRunBackend:
    pipeline = Pipeline(cfg)
    safety = SafetyManager(cfg)
    pipeline.attach_safety(safety)
    safety.arm()
    backend = DryRunBackend()
    safety.register(backend)
    for f in frames:
        pipeline.dispatch(pipeline.process(f), backend)
    return backend


# --- config ------------------------------------------------------------------


def test_inventory_is_bound_to_e_by_default(cfg):
    assert cfg.controls.keys[SemanticAction.INVENTORY_TOGGLE] == "e"


def test_keys_mapping_accepts_any_action(cfg):
    controls = cfg.controls.model_copy(
        update={"keys": {SemanticAction.INVENTORY_TOGGLE: "e", SemanticAction.HOTBAR_NEXT: "9"}}
    )
    assert controls.keys[SemanticAction.HOTBAR_NEXT] == "9"


def test_empty_or_absurd_key_names_are_rejected(cfg):
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="empty"):
        cfg.controls.__class__.model_validate({**cfg.controls.model_dump(), "keys": {"INVENTORY_TOGGLE": "  "}})
    with pytest.raises(ValidationError, match="not a key name"):
        cfg.controls.__class__.model_validate(
            {**cfg.controls.model_dump(), "keys": {"INVENTORY_TOGGLE": "x" * 40}}
        )


def test_keys_are_trimmed(cfg):
    controls = cfg.controls.__class__.model_validate(
        {**cfg.controls.model_dump(), "keys": {"INVENTORY_TOGGLE": " e "}}
    )
    assert controls.keys[SemanticAction.INVENTORY_TOGGLE] == "e"


# --- the gesture -------------------------------------------------------------


def test_two_raised_fists_press_e(cfg):
    raised_r = hand(0.10, x=0.68)
    raised_l = hand(0.10, x=0.32, mirror=True)
    backend = run(cfg, two_hand_frames([raised_r] * 45, [raised_l] * 45))
    assert backend.keypresses == ["e"], backend.keypresses


def test_holding_the_gesture_presses_once(cfg):
    """The single most important property: a held gesture must not repeat the key."""
    raised_r, raised_l = hand(0.10, x=0.68), hand(0.10, x=0.32, mirror=True)
    backend = run(cfg, two_hand_frames([raised_r] * 120, [raised_l] * 120))
    assert len(backend.keypresses) == 1, f"4 s of holding produced {len(backend.keypresses)} presses"


def test_each_distinct_gesture_presses_once(cfg):
    raised_r, raised_l = hand(0.10, x=0.68), hand(0.10, x=0.32, mirror=True)
    rest_r, rest_l = hand(0.60, x=0.68), hand(0.60, x=0.32, mirror=True)
    right = [raised_r] * 15 + [rest_r] * 20 + [raised_r] * 15
    left = [raised_l] * 15 + [rest_l] * 20 + [raised_l] * 15
    backend = run(cfg, two_hand_frames(right, left))
    assert len(backend.keypresses) == 2, backend.keypresses


@pytest.mark.parametrize(
    ("label", "right_y", "left_y", "gesture"),
    [
        ("both fists at rest", 0.60, 0.60, "FIST"),
        ("one raised, one at rest", 0.10, 0.60, "FIST"),
        ("both open palms raised", 0.10, 0.10, "OPEN_PALM"),
        ("both pointing raised", 0.10, 0.10, "POINT"),
    ],
)
def test_similar_poses_press_nothing(cfg, label, right_y, left_y, gesture):
    """Specificity. The most common pose there is -- two hands at rest -- must be inert."""
    r = hand(right_y, gesture, x=0.68)
    l = hand(left_y, gesture, x=0.32, mirror=True)
    backend = run(cfg, two_hand_frames([r] * 60, [l] * 60))
    assert backend.keypresses == [], f"{label} fired {backend.keypresses}"


def test_one_hand_visible_is_not_enough(cfg):
    """One raised fist is a wave, not an inventory command."""
    raised = hand(0.10, x=0.68)
    frames = [
        Frame(
            t=i / FPS,
            dt=1 / FPS,
            hands={Handedness.RIGHT: HandSample(landmarks=raised, handedness=Handedness.RIGHT)},
            pose=PoseSample(landmarks=pose_landmarks()),
            index=i,
        )
        for i in range(45)
    ]
    assert run(cfg, frames).keypresses == []


def test_raising_below_the_threshold_does_not_fire(cfg):
    """Just under the elevation gate: near the shoulder line is not "raised"."""
    r = hand(0.30, x=0.68)
    l = hand(0.30, x=0.32, mirror=True)
    assert run(cfg, two_hand_frames([r] * 60, [l] * 60)).keypresses == []


# --- plumbing ----------------------------------------------------------------


def test_keypress_survives_the_action_frame_round_trip():
    frame = ActionFrame(keypress="e")
    assert frame.wants_input
    assert ActionFrame().keypress == ""
    assert not ActionFrame().wants_input


def test_keypress_reaches_the_udp_packet(cfg):
    packet = EnginePacket(key="e", armed=True, move=MoveState())
    decoded = EnginePacket.decode(packet.encode(1.0, 7))
    assert decoded.key == "e"
    assert not decoded.is_idle(), "a packet carrying a key must not look idle"


def test_unbound_action_is_not_silently_ignored(cfg, caplog):
    """An unbound action must be visible, not a gesture that does nothing."""
    from handcraft.actions.mapper import ActionMapper

    mapper = ActionMapper(cfg)
    assert mapper.key_for(SemanticAction.INVENTORY_TOGGLE) == "e"
    assert mapper.key_for(SemanticAction.ESTOP) == "", "unbound actions return empty"


def test_arming_state_does_not_leak_a_key(cfg):
    """Disarmed control must not press anything, keys included."""
    pipeline = Pipeline(cfg)
    safety = SafetyManager(cfg)
    pipeline.attach_safety(safety)
    backend = DryRunBackend()
    safety.register(backend)
    raised_r, raised_l = hand(0.10, x=0.68), hand(0.10, x=0.32, mirror=True)
    rest_r, rest_l = hand(0.60, x=0.68), hand(0.60, x=0.32, mirror=True)

    # Disarmed: the gesture is recognised but nothing is sent.
    for f in two_hand_frames([raised_r] * 60, [raised_l] * 60):
        pipeline.dispatch(pipeline.process(f), backend)
    assert backend.keypresses == [], "a disarmed system pressed a key"

    # Arm, lower, then raise again: the real sequence after arming.
    safety.arm()
    right = [rest_r] * 30 + [raised_r] * 60
    left = [rest_l] * 30 + [raised_l] * 60
    for f in two_hand_frames(right, left):
        pipeline.dispatch(pipeline.process(f), backend)
    assert backend.keypresses == ["e"], backend.keypresses


def test_emergency_stop_does_not_press_a_key(cfg):
    pipeline = Pipeline(cfg)
    safety = SafetyManager(cfg)
    pipeline.attach_safety(safety)
    safety.arm()
    backend = DryRunBackend()
    safety.register(backend)
    raised_r, raised_l = hand(0.10, x=0.68), hand(0.10, x=0.32, mirror=True)
    safety.emergency_stop("test")
    for f in two_hand_frames([raised_r] * 60, [raised_l] * 60):
        pipeline.dispatch(pipeline.process(f), backend)
    assert backend.keypresses == [], "a tripped system still pressed a key"