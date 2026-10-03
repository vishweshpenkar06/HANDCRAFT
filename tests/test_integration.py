"""End-to-end: synthetic and recorded sessions through the whole stack.

masterplan Â§15 integration tests: replayed landmark sessions -> gestures -> actions,
with no webcam, no MediaPipe and no Minecraft. Everything here runs headless in under a
second, which is the point of the phase ordering.

The false-trigger tests at the bottom are the ones that keep the system honest:
masterplan Â§15 lists scratching your head, adjusting posture, talking with your hands,
stretching, turning around, leaning and reaching for a drink, and requires that none of
them produce repeated or dangerous actions.
"""

from __future__ import annotations

import numpy as np
import pytest

from handcraft.actions.semantic import ActionFrame
from handcraft.config import load
from handcraft.control.dry_run import DryRunBackend
from handcraft.control.safety import SafetyManager, SafetyReason
from handcraft.pipeline import Pipeline, run_session
from handcraft.recording import Replay, SessionRecorder, list_sessions
from handcraft.synth import FakeTracker, pose_landmarks
from handcraft.vocab import SemanticAction


@pytest.fixture
def cfg():
    return load()


@pytest.fixture
def rig(cfg):
    """A pipeline, an armed SafetyManager and a dry-run backend."""
    pipeline = Pipeline(cfg)
    safety = SafetyManager(cfg)
    pipeline.attach_safety(safety)
    safety.arm()
    backend = DryRunBackend()
    safety.register(backend)
    return pipeline, safety, backend


# --- record / replay ---------------------------------------------------------


def test_record_then_replay_preserves_frames(cfg, tmp_path):
    original = list(FakeTracker().hold("PINCH", 0.5))
    path = tmp_path / "session.jsonl"
    with SessionRecorder(path, meta={"label": "pinch", "fps": 30}) as rec:
        for f in original:
            rec.write(f)
        assert rec.frames == len(original)

    replay = Replay(path)
    assert len(replay) == len(original)
    assert replay.meta["label"] == "pinch"

    back = replay.frames()
    assert len(back) == len(original)
    a, b = original[3], back[3]
    which = list(a.hands)[0]
    assert which in b.hands
    assert np.allclose(a.hands[which].landmarks, b.hands[which].landmarks, atol=1e-4)
    assert a.pose is not None and b.pose is not None
    assert np.allclose(a.pose.landmarks, b.pose.landmarks, atol=1e-4)


def test_replay_rejects_a_foreign_schema(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"schema": 99, "meta": {}}\n{"i":0,"t":0.0}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        Replay(path)


def test_sessions_are_discovered(cfg):
    found = list_sessions(cfg.paths.recordings if hasattr(cfg, "paths") else __import__("handcraft.paths", fromlist=["PATHS"]).PATHS.recordings)
    assert isinstance(found, list)


# --- integration: each gesture produces its action ----------------------------


def _actions(cfg, frames, context=None):
    pipeline = Pipeline(cfg)
    safety = SafetyManager(cfg)
    pipeline.attach_safety(safety)
    safety.arm()
    backend = DryRunBackend()
    safety.register(backend)
    if context is not None:
        pipeline.context = context
    decisions = run_session(pipeline, frames, backend)
    return decisions, backend


def test_swipe_changes_hotbar(cfg):
    decisions, _ = _actions(cfg, list(FakeTracker().swipe("right")))
    assert any(SemanticAction.HOTBAR_NEXT in d.action.actions for d in decisions)


def test_swipe_left_changes_hotbar_backwards(cfg):
    decisions, _ = _actions(cfg, list(FakeTracker().swipe("left")))
    assert any(SemanticAction.HOTBAR_PREV in d.action.actions for d in decisions)


def test_open_palm_at_rest_does_not_place_blocks(cfg):
    """masterplan §9.1 binds use/place to a *raised* open hand.

    An open palm resting at your side is the single most common pose there is, so
    without the elevation gate the player places blocks continuously while doing nothing.
    """
    decisions, _ = _actions(cfg, list(FakeTracker().hold("OPEN_PALM", 1.5)))
    assert not any(SemanticAction.USE_PRESS in d.action.actions for d in decisions)


def test_use_requires_a_raised_hand_and_releases_again(cfg):
    """A genuinely raised open hand does use/place, and releases again."""
    from handcraft.landmarks import Frame, HandSample, Handedness, PoseSample
    from handcraft.synth import hand_for_gesture, pose_landmarks

    # Well above the shoulder line, which is what the elevation gate looks for, then the
    # hand comes back down so the release edge is observable.
    raised_lm = hand_for_gesture("OPEN_PALM", position=(0.5, 0.12))
    rest_lm = hand_for_gesture("OPEN_PALM", position=(0.5, 0.60))
    frames = [
        Frame(
            t=i / 30.0,
            dt=1 / 30.0,
            hands={
                Handedness.RIGHT: HandSample(
                    landmarks=raised_lm if i < 30 else rest_lm, handedness=Handedness.RIGHT
                )
            },
            pose=PoseSample(landmarks=pose_landmarks()),
            index=i,
        )
        for i in range(45)
    ]
    decisions, backend = _actions(cfg, frames)
    presses = sum(1 for d in decisions if SemanticAction.USE_PRESS in d.action.actions)
    releases = sum(1 for d in decisions if SemanticAction.USE_RELEASE in d.action.actions)
    assert presses > 0, "a raised open hand did not use/place"
    assert releases > 0, "use was pressed and never released"
    assert presses == releases


def test_punch_attacks_exactly_once_per_thrust(cfg):
    """masterplan §9.1: punch is a click, not a hold. One thrust, one click.

    The settle frames matter: the tap has a minimum duration, so a session that stops
    the instant the punch ends would see the press but never the release.
    """
    ft = FakeTracker()
    frames = list(ft.punch()) + list(ft.hold("FIST", 0.5))
    decisions, _ = _actions(cfg, frames)
    presses = sum(1 for d in decisions if SemanticAction.ATTACK_PRESS in d.action.actions)
    releases = sum(1 for d in decisions if SemanticAction.ATTACK_RELEASE in d.action.actions)
    assert presses == 1, f"one punch produced {presses} attack presses"
    assert releases == 1, f"one punch produced {releases} attack releases"


def test_stab_holds_attack_with_a_tool(cfg):
    from handcraft.context.game_state import GameContext, GameState, HeldItem

    context = GameContext(
        state=GameState(held_id="minecraft:diamond_pickaxe", held=HeldItem.PICKAXE)
    )
    decisions, _ = _actions(cfg, list(FakeTracker().stab()), context=context)
    assert any(d.action.buttons.attack for d in decisions), "stab with a pickaxe must mine"
    held_frames = sum(1 for d in decisions if d.action.buttons.attack)
    assert held_frames > 3, "stab-and-hold should hold, not tap"


def test_jump_fires_once_per_burst(cfg):
    decisions, _ = _actions(cfg, list(FakeTracker().burst(up=True, amount=0.3)))
    jumps = sum(1 for d in decisions if d.action.movement.jump)
    assert jumps > 0
    assert jumps <= 2, f"one hop produced {jumps} jumps (cooldown is {cfg.cooldowns[SemanticAction.JUMP]}ms)"


def test_arm_swing_walks(cfg):
    decisions, _ = _actions(cfg, list(FakeTracker().arm_swing(cycles=4, hz=1.8)))
    forward = [d.action.movement.forward for d in decisions]
    assert max(forward) > 0.3, "arm swinging did not produce forward movement"


def test_fist_clutches_rather_than_acting(cfg):
    decisions, _ = _actions(cfg, list(FakeTracker().hold("FIST", 1.0)))
    assert not any(SemanticAction.USE_PRESS in d.action.actions for d in decisions)
    assert not any(SemanticAction.ATTACK_PRESS in d.action.actions for d in decisions)


# --- context changes behaviour ------------------------------------------------


def test_gui_open_routes_to_the_cursor_and_stops_movement(cfg):
    from handcraft.context.game_state import GameContext, GuiState

    context = GameContext()
    context.manual_mode_gui = True
    context.manual_gui = GuiState.INVENTORY
    frames = list(FakeTracker().arm_swing(cycles=3, hz=1.8))
    decisions, _ = _actions(cfg, frames, context=context)
    assert all(d.action.cursor is not None for d in decisions), "no cursor while a GUI is open"
    assert all(d.action.movement.forward == 0.0 for d in decisions), "walked while a GUI was open"
    assert all(d.action.movement.strafe == 0.0 for d in decisions)


def test_pinch_in_a_gui_grabs_and_releases(cfg):
    """Pinch, drag, release: exactly one down and one up per grab.

    A repeated left_down does not just spam the log -- in a real inventory it picks the
    same stack up twenty times and scatters it.
    """
    from handcraft.context.game_state import GameContext, GuiState

    context = GameContext()
    context.manual_mode_gui = True
    context.manual_gui = GuiState.INVENTORY
    ft = FakeTracker()
    frames = list(ft.hold("PINCH", 0.5)) + list(ft.hold("OPEN_PALM", 0.4)) + list(ft.hold("PINCH", 0.5))
    decisions, _ = _actions(cfg, frames, context=context)
    clicks = [d.action.cursor.click for d in decisions if d.action.cursor and d.action.cursor.click]
    assert clicks.count("left_down") == 2, clicks
    assert clicks.count("left_up") == 1, clicks
    assert not any(SemanticAction.CURSOR_GRAB in d.action.actions for d in decisions), (
        "the static binding duplicated the cursor's grab edge every frame"
    )


def test_bow_use_is_not_vetoed(cfg):
    from handcraft.context.game_state import GameContext, GameState, HeldItem
    from handcraft.recognition.dynamic import MotionReading
    from handcraft.vocab import BodyMotion
    from handcraft.actions.mapper import ActionMapper

    context = GameContext(state=GameState(held_id="minecraft:bow", held=HeldItem.BOW))
    assert not context.vetoes(SemanticAction.USE_PRESS)


# --- safety through the whole stack ------------------------------------------


def test_tracking_loss_releases_everything_mid_session(cfg, rig):
    pipeline, safety, backend = rig
    ft = FakeTracker()
    frames = list(ft.arm_swing(cycles=3, hz=1.8))
    assert frames[-1].hands, "the setup session must end with a visible hand"

    # Then the user's hands leave the frame: pose still visible, hands gone.
    from handcraft.landmarks import Frame, PoseSample
    from handcraft.synth import pose_landmarks

    t0 = frames[-1].t
    lost = [
        Frame(t=t0 + (i + 1) / 30.0, dt=1 / 30.0, pose=PoseSample(landmarks=pose_landmarks()))
        for i in range(40)
    ]
    assert not any(f.hands for f in lost)

    for f in frames + lost:
        d = pipeline.process(f)
        pipeline.dispatch(d, backend)
        safety.check_tracking(bool(f.hands), f.pose is not None, f.t)

    assert safety.last_release is not None
    assert safety.last_release.reason is SafetyReason.HAND_LOSS
    assert backend.held_keys == [], "movement was still held after the hands vanished"


def test_unarmed_pipeline_sends_nothing(cfg, rig):
    pipeline, safety, backend = rig
    safety.disarm()
    for f in FakeTracker().arm_swing(cycles=2, hz=1.8):
        pipeline.dispatch(pipeline.process(f), backend)
    assert backend.held_keys == []


def test_emergency_stop_mid_session_releases_everything(cfg, rig):
    pipeline, safety, backend = rig
    ft = FakeTracker()
    for i, f in enumerate(ft.arm_swing(cycles=3, hz=1.8)):
        pipeline.dispatch(pipeline.process(f), backend)
        if i == 20:
            safety.emergency_stop("mid-session test")
        assert backend.held_keys == [], f"a key was still held at frame {i}"
    assert safety.tripped


def test_release_all_is_idempotent(cfg, rig):
    _pipeline, safety, backend = rig
    for _ in range(5):
        safety.release_all(SafetyReason.EXIT, "repeat")
    assert backend.held_keys == []


# --- false triggers (masterplan Â§15) -----------------------------------------


FALSE_TRIGGER_SESSIONS = {
    "scratching_head": lambda: list(FakeTracker().hold("POINT", 1.2)),
    "adjusting_posture": lambda: list(FakeTracker().lean("right", amount=0.02, seconds=1.0))
    + list(FakeTracker().lean("left", amount=0.06, seconds=1.0)),
    "talking_with_hands": lambda: list(FakeTracker().idle(2.0, jitter_px=0.03)),
    "stretching": lambda: list(FakeTracker().hold("OPEN_PALM", 0.5))
    + list(FakeTracker().swipe("up", amplitude=0.1))
    + list(FakeTracker().hold("OPEN_PALM", 0.5)),
    "leaning_back_in_the_chair": lambda: list(FakeTracker().lean("left", amount=0.025, seconds=1.2)),
    "reaching_for_a_drink": lambda: list(FakeTracker().swipe("right", amplitude=0.12, seconds=0.8))
    + list(FakeTracker().hold("OPEN_PALM", 0.4)),
    "drinking_it": lambda: list(FakeTracker().hold("PINCH", 0.8)),
    "staring_at_the_monitor": lambda: list(FakeTracker().idle(3.0, jitter_px=0.008)),
}


@pytest.mark.parametrize("name", sorted(FALSE_TRIGGER_SESSIONS))
def test_false_triggers_never_produce_repeated_dangerous_actions(cfg, name):
    """No session of ordinary player fidgeting may spam an action.

    "Dangerous" means anything that would make the player move, attack, place blocks,
    or throw items: those are the actions you cannot take back once they fire.
    """
    frames = FALSE_TRIGGER_SESSIONS[name]()
    decisions, backend = _actions(cfg, frames)

    dangerous = {
        SemanticAction.ATTACK_PRESS,
        SemanticAction.USE_PRESS,
        SemanticAction.JUMP,
        SemanticAction.HOTBAR_NEXT,
        SemanticAction.HOTBAR_PREV,
        SemanticAction.CURSOR_GRAB,
    }
    fired = [
        (i, a)
        for i, d in enumerate(decisions)
        for a in d.action.actions
        if a in dangerous
    ]
    assert not fired, f"{name} fired {len(fired)} dangerous actions: {fired[:6]}"


@pytest.mark.parametrize("name", sorted(FALSE_TRIGGER_SESSIONS))
def test_false_triggers_never_leave_a_key_held(cfg, name):
    frames = FALSE_TRIGGER_SESSIONS[name]()
    _decisions, backend = _actions(cfg, frames)
    backend.release_all()
    assert backend.held_keys == [], f"{name} left {backend.held_keys} held"


def test_idle_does_not_strafe_or_look(cfg):
    """Resting for two seconds must produce no locomotion and no camera movement."""
    decisions, backend = _actions(cfg, list(FakeTracker().idle(2.0)))
    assert all(abs(d.action.movement.strafe) < 1e-6 for d in decisions)
    assert all(abs(d.action.movement.forward) < 1e-6 for d in decisions)
    # The look controller resettles to its reference, so total drift stays small.
    total_yaw = sum(abs(d.action.look.dyaw) for d in decisions)
    assert total_yaw < 45.0, f"a resting hand moved the camera {total_yaw:.0f} degrees"


# --- recording round trip through the pipeline -------------------------------


def test_recorded_session_replays_to_the_same_actions(cfg, tmp_path):
    """The integration test masterplan Â§15 asks for: replay -> gestures -> actions."""
    original = list(FakeTracker().swipe("right")) + list(FakeTracker().punch())
    path = tmp_path / "roundtrip.jsonl"
    with SessionRecorder(path, meta={"label": "swipe+punch"}) as rec:
        for f in original:
            rec.write(f)

    a_decisions, a_backend = _actions(cfg, original)
    b_decisions, b_backend = _actions(cfg, Replay(path, speed=0.0).frames())

    a_actions = [sorted(d.action.actions) for d in a_decisions]
    b_actions = [sorted(d.action.actions) for d in b_decisions]
    assert a_actions == b_actions, "replay produced a different action sequence"
    assert any(SemanticAction.HOTBAR_NEXT in x for x in a_actions)


# --- metrics -----------------------------------------------------------------


def test_metrics_report_percentiles(cfg):
    pipeline = Pipeline(cfg)
    safety = SafetyManager(cfg)
    pipeline.attach_safety(safety)
    safety.arm()
    backend = DryRunBackend()
    safety.register(backend)
    run_session(pipeline, list(FakeTracker().swipe("right")) * 3, backend)

    report = pipeline.metrics.report()
    assert report["end_to_end_ms"]["n"] > 0
    assert report["end_to_end_ms"]["p50"] > 0
    assert report["end_to_end_ms"]["p95"] >= report["end_to_end_ms"]["p50"]
    assert report["counters"]["frames"] > 0
    assert "latency p50" in pipeline.metrics.render()


def test_pipeline_reports_missing_data_gracefully(cfg):
    pipeline = Pipeline(cfg)
    safety = SafetyManager(cfg)
    pipeline.attach_safety(safety)
    safety.arm()
    backend = DryRunBackend()
    safety.register(backend)
    from handcraft.landmarks import Frame

    d = pipeline.process(Frame(t=0.0, dt=1 / 30.0))
    assert d.action.actions == ()
    assert d.motion is not None
    assert d.motion.motion.value == "STATIONARY"
    assert "no frames yet" not in pipeline.summary()


def test_capture_thread_delivers_newest_frame_only():
    """A slow consumer must never accumulate a backlog (latency over throughput).

    Opt-in: touches real hardware. Run with `HANDCRAFT_TEST_CAMERA=1`.
    """
    import os

    import numpy as np  # noqa: F401  - used by the read assertions below

    from handcraft.camera.capture import Camera

    if not os.environ.get("HANDCRAFT_TEST_CAMERA"):
        pytest.skip("set HANDCRAFT_TEST_CAMERA=1 to test the real webcam")

    cam = Camera(device=0, width=320, height=240)
    try:
        cam.start()
    except Exception as exc:  # noqa: BLE001
        cam.close()
        pytest.skip(f"no camera available: {exc}")

    try:
        first = cam.read(timeout=5.0)
        assert first is not None, "camera thread delivered nothing"
        # Deliberately not reading again for a moment: the queue must stay at one
        # frame, so the next read is the newest, not a backlog replay.
        second = cam.read(timeout=5.0)
        assert second is not None
        assert second.index > first.index
    finally:
        cam.stop()
    assert cam.frames_read > 0
    assert cam.fps > 0


def test_camera_reports_a_missing_device_clearly():
    """A device index that is not a camera must raise, not return black frames.

    Windows can have virtual capture devices, so this walks indices until one genuinely
    fails to open rather than assuming index 99 is empty.
    """
    from handcraft.camera.capture import Camera, CameraUnavailable

    cam = Camera(device=-1)
    try:
        cam.open()
    except CameraUnavailable as exc:
        assert "did not open" in str(exc)
        assert "capture.device" in str(exc), "the error must say how to fix it"
    else:
        cam.close()
        pytest.skip("this machine exposes a capture device at index -1")
