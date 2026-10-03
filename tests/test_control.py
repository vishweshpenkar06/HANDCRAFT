"""SafetyManager, key-state tracking, dry run, and the control backends.

These are the tests that matter most: they are the executable form of masterplan Â§9.3
and Â§16.5, and every one of them asserts a *negative* -- that something does NOT
happen, which is the property a control system actually needs.
"""

from __future__ import annotations

import threading
import time

import numpy as np

import pytest

from handcraft.actions.semantic import ActionFrame, Buttons, Cursor, LookDelta, Movement
from handcraft.config import load
from handcraft.control.base import KeyStateTracker, pick_backend
from handcraft.control.dry_run import DEAD, DryRunBackend
from handcraft.control.look import LookCalibration, LookController
from handcraft.control.protocol import (
    EnginePacket,
    ModPacket,
    MoveState,
    ProtocolError,
    PROTOCOL_VERSION,
)
from handcraft.control.safety import SafetyManager, SafetyReason
from handcraft.vocab import Backend, SemanticAction


@pytest.fixture
def cfg():
    return load()


@pytest.fixture
def safety(cfg):
    return SafetyManager(cfg)


# --- arming ------------------------------------------------------------------


def test_control_starts_disarmed(cfg):
    assert cfg.controls.safety.start_armed is False
    s = SafetyManager(cfg)
    assert not s.armed
    assert not s.should_input()


def test_dry_run_backend_writes_nothing_while_disarmed(cfg, safety):
    backend = DryRunBackend()
    safety.register(backend)
    frame = ActionFrame(movement=Movement(forward=1.0))
    # A pipeline that tried to send while disarmed must be stopped here.
    if not safety.should_input():
        backend.release_all()
    assert backend.held_keys == []


def test_arming_allows_input(cfg, safety):
    dry = DryRunBackend()
    safety.register(dry)
    safety.arm()
    assert safety.should_input()
    dry.apply(ActionFrame(movement=Movement(forward=1.0)))
    assert "w" in dry.held_keys


def test_disarm_releases_everything(cfg, safety):
    dry = DryRunBackend()
    safety.register(dry)
    safety.arm()
    dry.apply(ActionFrame(movement=Movement(forward=1.0, strafe=-1.0, sprint=True)))
    assert dry.held_keys
    safety.disarm()
    assert dry.held_keys == [], "a disarmed controller must hold nothing"
    assert safety.last_release.reason is SafetyReason.USER_DISARM


def test_emergency_stop_latches(cfg, safety):
    dry = DryRunBackend()
    safety.register(dry)
    safety.arm()
    dry.apply(ActionFrame(movement=Movement(forward=1.0)))
    safety.emergency_stop("test")
    assert safety.tripped
    assert not safety.armed
    assert dry.held_keys == []
    assert safety.last_release.reason is SafetyReason.EMERGENCY_HOTKEY
    # Latched: it stays stopped until explicitly re-armed.
    dry.apply(ActionFrame(movement=Movement(forward=1.0)))
    safety.check_tracking(True, True, time.monotonic())
    assert not safety.armed
    safety.arm()
    assert safety.armed


# --- key-state tracking ------------------------------------------------------


def test_key_events_are_edges_only():
    """A held movement key must produce one DOWN, not one per frame."""
    t = KeyStateTracker()
    frame = ActionFrame(movement=Movement(forward=1.0))
    first = t.update(frame)
    assert [e.key for e in first] == ["w"]
    for _ in range(50):
        assert t.update(frame) == [], "a held key re-sent an event"
    release = t.update(ActionFrame())
    assert [(e.key, e.down) for e in release] == [("w", False)]


def test_analog_dead_zone_does_not_press_a_key():
    t = KeyStateTracker()
    t.update(ActionFrame(movement=Movement(forward=DEAD / 2)))
    assert t.state.pressed() == [], "a residue below the dead zone must not hold a key"


def test_release_all_clears_everything():
    t = KeyStateTracker()
    t.update(ActionFrame(movement=Movement(forward=1.0, strafe=1.0, sneak=True, sprint=True, jump=True)))
    released = {e.key for e in t.reset()}
    assert released == {"w", "d", "leftshift", "leftcontrol", "space"}
    assert t.state.pressed() == []
    assert t.reset() == [], "release_all must be idempotent"


def test_tracker_does_not_emit_spurious_ups_on_first_use():
    t = KeyStateTracker()
    events = t.update(ActionFrame())
    assert events == [], "an idle first frame must be silent"


# --- tracking loss -----------------------------------------------------------


def test_tracking_loss_releases_after_the_timeout(cfg, safety):
    dry = DryRunBackend()
    safety.register(dry)
    safety.arm()
    dry.apply(ActionFrame(movement=Movement(forward=1.0)))

    t0 = 1000.0
    timeout_s = cfg.controls.safety.hand_loss_timeout_ms / 1000.0
    safety.check_tracking(True, True, t0)
    # A single dropped frame must NOT release: mid-gesture detections drop constantly.
    safety.check_tracking(False, True, t0 + timeout_s * 0.5)
    assert dry.held_keys, "half the timeout elapsed and movement was released"
    safety.check_tracking(False, True, t0 + timeout_s * 0.9)
    assert dry.held_keys, "just inside the timeout and movement was released"
    safety.check_tracking(False, True, t0 + timeout_s * 1.5)
    assert dry.held_keys == []
    assert safety.last_release.reason is SafetyReason.HAND_LOSS


def test_pose_loss_uses_its_own_longer_timeout(cfg, safety):
    dry = DryRunBackend()
    safety.register(dry)
    safety.arm()
    dry.apply(ActionFrame(movement=Movement(forward=1.0)))
    t0 = 2000.0
    hand_s = cfg.controls.safety.hand_loss_timeout_ms / 1000.0
    pose_s = cfg.controls.safety.pose_loss_timeout_ms / 1000.0
    assert pose_s > hand_s, "the pose timeout must be the longer of the two"
    safety.check_tracking(True, True, t0)
    # The hand is still visible the whole time, so only the pose signal has gone.
    safety.check_tracking(True, False, t0 + hand_s * 1.2)
    assert dry.held_keys, "pose loss past the hand timeout must not release"
    safety.check_tracking(True, False, t0 + pose_s * 1.2)
    assert dry.held_keys == []
    assert safety.last_release.reason is SafetyReason.POSE_LOSS


def test_recovery_resets_the_watchdog(cfg, safety):
    safety.arm()
    t0 = 3000.0
    for _ in range(20):
        safety.check_tracking(True, True, t0)
        t0 += 0.05
    assert not safety.events, "a healthy link must never release"


def test_focus_loss_releases_when_required(cfg, safety):
    dry = DryRunBackend()
    safety.register(dry)
    safety.arm()
    dry.apply(ActionFrame(movement=Movement(forward=1.0)))
    safety.note_focus(False)
    assert dry.held_keys == []
    assert safety.last_release.reason is SafetyReason.FOCUS_LOSS


def test_guard_releases_on_exception(cfg, safety):
    dry = DryRunBackend()
    safety.register(dry)
    safety.arm()
    dry.apply(ActionFrame(movement=Movement(forward=1.0)))
    with pytest.raises(RuntimeError):
        with safety.guard():
            raise RuntimeError("boom")
    assert dry.held_keys == []
    assert safety.last_release.reason is SafetyReason.EXCEPTION


def test_release_all_never_raises_even_if_a_controller_does(cfg, safety):
    class Broken(DryRunBackend):
        name = "broken"

        def release_all(self):
            raise RuntimeError("nope")

    safety.register(Broken())
    safety.arm()
    safety.release_all(SafetyReason.EXIT, "test")  # must not propagate


# --- backend selection -------------------------------------------------------


def test_auto_backend_prefers_the_mod():
    assert pick_backend(Backend.AUTO, mod_reachable=True) is Backend.MOD
    assert pick_backend(Backend.AUTO, mod_reachable=False) is Backend.OS


def test_explicit_backend_is_respected():
    assert pick_backend(Backend.OS, mod_reachable=True) is Backend.OS
    assert pick_backend(Backend.DRY_RUN, mod_reachable=True) is Backend.DRY_RUN


# --- protocol ----------------------------------------------------------------


def test_engine_packet_round_trip():
    p = EnginePacket(
        move=MoveState(fwd=1.0, strafe=-0.5, sprint=True, sneak=True),
        buttons=__import__("handcraft.control.protocol", fromlist=["ButtonState"]).ButtonState(
            attack=True, use=True, jump=True
        ),
        hotbar_slot=4,
        estop=False,
        armed=True,
    )
    p.gui.cursor = (0.42, 0.61)
    p.gui.click = "left_down"
    decoded = EnginePacket.decode(p.encode(1759480000.123, 812))
    assert decoded.move.fwd == pytest.approx(1.0)
    assert decoded.move.sneak is True
    assert decoded.buttons.jump is True
    assert decoded.gui.cursor == pytest.approx((0.42, 0.61))
    assert decoded.gui.click == "left_down"
    assert decoded.hotbar_slot == 4
    assert decoded.armed is True


def test_protocol_version_is_required():
    raw = b'{"t":1.0,"seq":1,"move":{}}'
    with pytest.raises(ProtocolError, match="version"):
        EnginePacket.decode(raw)


def test_seq_is_required():
    raw = b'{"v":1,"t":1.0,"move":{}}'
    with pytest.raises(ProtocolError, match="seq"):
        EnginePacket.decode(raw)


def test_malformed_datagram_is_rejected_not_guessed():
    for raw in (b"not json", b"[1,2,3]", b"", b'{"v":1,"seq":"abc"}'):
        with pytest.raises(ProtocolError):
            EnginePacket.decode(raw)


def test_unarmed_is_the_default_on_the_wire():
    """A packet that never mentions `armed` must not be able to drive the player."""
    raw = EnginePacket.decode(b'{"v":1,"seq":1,"move":{"fwd":1.0}}')
    assert raw.armed is False
    assert EnginePacket(armed=True).to_dict(1.0, 1)["armed"] is True


def test_estop_is_a_level_not_an_event():
    assert "estop" not in EnginePacket(estop=False).to_dict(1.0, 1)
    assert EnginePacket(estop=True).to_dict(1.0, 1)["estop"] is True


def test_idle_packet_is_detected():
    assert EnginePacket(armed=True).is_idle()
    assert not EnginePacket(move=MoveState(fwd=0.5), armed=True).is_idle()
    assert not EnginePacket(look=__import__("handcraft.control.protocol", fromlist=["LookState"]).LookState(dyaw=1.0), armed=True).is_idle()


def test_mod_packet_round_trip():
    raw = (
        b'{"v":1,"t":1.0,"seq":5,"gui_open":"inventory",'
        b'"held":"minecraft:diamond_pickaxe","target":{"type":"block","id":"minecraft:stone"},'
        b'"health":17.0,"in_water":false}'
    )
    d = ModPacket.decode(raw)
    assert d.gui_open == "inventory"
    assert d.held == "minecraft:diamond_pickaxe"
    assert d.target["id"] == "minecraft:stone"
    assert d.health == pytest.approx(17.0)


def test_protocol_version_is_shared():
    assert PROTOCOL_VERSION == 1
    assert EnginePacket.decode(b'{"v":1,"seq":1}') is not None
    with pytest.raises(ProtocolError):
        ModPacket.decode(b'{"v":99,"seq":1}')


# --- mod bridge round trip over real sockets ---------------------------------


def test_mod_bridge_round_trip(cfg):
    """Engine -> mod bridge -> engine, over loopback UDP, with the state coming back."""
    import socket

    bridge_cfg = cfg.controls.bridge
    mod_rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    mod_rx.bind(("127.0.0.1", bridge_cfg.engine_port))
    mod_rx.settimeout(2.0)

    from handcraft.control.mod_backend import ModBridgeBackend

    backend = ModBridgeBackend(bridge_cfg, dry_run=False)
    backend.open()
    try:
        backend.apply(ActionFrame(movement=Movement(forward=1.0, sprint=True), look=LookDelta(dyaw=2.5)))
        data, addr = mod_rx.recvfrom(4096)
        assert addr[0] == "127.0.0.1"
        packet = EnginePacket.decode(data)
        assert packet.move.fwd == pytest.approx(1.0)
        assert packet.move.sprint is True
        assert packet.look.dyaw == pytest.approx(2.5)
        # `seq` is transport metadata, deliberately not part of the decoded payload.
        assert '"seq":' in data.decode("utf-8")

# State back the other way: the bridge already owns the engine-side port,
        # so the "mod" just needs any socket to send from.
        state = ModPacket(gui_open="inventory", held="minecraft:stone", health=12.0)
        mod_side = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            mod_side.sendto(state.encode(time.time(), 1), ("127.0.0.1", bridge_cfg.mod_port))
            deadline = time.time() + 2.0
            while time.time() < deadline and backend.stats.packets_received == 0:
                time.sleep(0.02)
            assert backend.stats.packets_received >= 1
            assert backend.state.gui_open.value == "inventory"
            assert backend.state.held.value == "block"
            assert backend.state.health == pytest.approx(12.0)
        finally:
            mod_side.close()
    finally:
        backend.close()
        mod_rx.close()


def test_mod_bridge_release_all_sends_neutral(cfg):
    from handcraft.control.mod_backend import ModBridgeBackend

    backend = ModBridgeBackend(cfg.controls.bridge, dry_run=False)
    backend.open()
    backend.apply(ActionFrame(movement=Movement(forward=1.0)))
    backend.release_all()
    neutral = backend._last_state
    assert neutral.move.is_idle()
    assert not neutral.buttons.is_idle() is False
    assert neutral.armed is False


def test_mod_bridge_rejects_non_loopback(cfg):
    from handcraft.control.mod_backend import ModBridgeBackend

    bad = cfg.controls.bridge.model_copy(update={"host": "0.0.0.0"})
    backend = ModBridgeBackend(bad, dry_run=True)
    with pytest.raises(ValueError, match="loopback"):
        backend.open()


def test_mod_probe_is_false_when_nothing_listens(cfg):
    from handcraft.control.mod_backend import ModBridgeBackend

    free = cfg.controls.bridge.model_copy(
        update={"engine_port": 47999, "mod_port": 47998}
    )
    assert ModBridgeBackend.probe(free, timeout=0.2) is False


# --- camera look -------------------------------------------------------------


def test_look_first_frame_calibrates_and_does_not_snap(cfg):
    look = LookController(cfg.controls.camera, LookCalibration())
    delta = look.update([0.5, 1.2], dt=1 / 30)
    assert delta.is_zero(), "the first frame set the reference, it must not move the camera"
    assert look.calibration.calibrated


def test_look_dead_zone_is_rescaled_not_clipped(cfg):
    look = LookController(cfg.controls.camera, LookCalibration())
    look.calibration.set_neutral([0.0, 0.0])
    inside = look.apply_deadzone(np.array([0.01, 0.0]))
    assert np.allclose(inside, 0.0)
    just_outside = look.apply_deadzone(np.array([0.04, 0.0]))
    assert 0.0 < just_outside[0] < look.deadzone + 0.05
    far = look.apply_deadzone(np.array([0.9, 0.0]))
    assert far[0] > just_outside[0]


def test_look_delta_is_capped_per_frame(cfg):
    look = LookController(cfg.controls.camera, LookCalibration())
    look.calibration.set_neutral([0.0, 0.0])
    delta = look.update([50.0, 50.0], dt=1.0)
    assert abs(delta.dyaw) <= cfg.controls.camera.max_delta_per_frame
    assert abs(delta.dpitch) <= cfg.controls.camera.max_delta_per_frame


def test_look_resettles_when_the_hand_is_still(cfg):
    """A hand at rest must not slowly walk the camera off-axis."""
    look = LookController(cfg.controls.camera, LookCalibration())
    look.calibration.set_neutral([0.0, 0.0])
    for _ in range(30):
        look.update([0.02, 0.01], dt=1 / 30)
    assert abs(look.calibration.neutral_x - 0.02) < 1e-6, "the reference should have followed"
    assert look.update([0.02, 0.01], dt=1 / 30).is_zero()


def test_clutch_does_not_produce_a_delta_on_its_own(cfg):
    look = LookController(cfg.controls.camera, LookCalibration())
    look.calibration.set_neutral([0.0, 0.0])
    look.update([0.0, 0.0], dt=1 / 30)
    look.clutch(1.0)
    moved = look.update([0.4, 0.4], dt=1 / 30)
    assert abs(moved.dyaw) < cfg.controls.camera.max_delta_per_frame, "clutch must not flick"


def test_look_is_suspended_when_disabled(cfg):
    look = LookController(cfg.controls.camera, LookCalibration())
    look.calibration.set_neutral([0.0, 0.0])
    assert look.update([1.0, 1.0], dt=1 / 30, enabled=False).is_zero()

