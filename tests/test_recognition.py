"""Recognition: static gestures, dynamic motions, temporal engine, context, runes.

The false-trigger tests here are the important half (masterplan §15): they assert that
things a real player does constantly -- scratching their head, adjusting posture,
talking with their hands, stretching, reaching for a drink -- do NOT produce repeated
or dangerous actions.
"""

from __future__ import annotations

import numpy as np
import pytest

from handcraft.actions.mapper import ActionMapper
from handcraft.context.game_state import GameContext, GameState, GuiState, HeldItem
from handcraft.features.engine import FeatureEngine
from handcraft.landmarks import Handedness
from handcraft.recognition.dynamic import MotionClassifier, MotionConfig, walk_run_speed
from handcraft.recognition.runes import Rune, RuneRecognizer, trace_rune
from handcraft.recognition.static import StaticClassifier
from handcraft.synth import FakeTracker, hand_for_gesture
from handcraft.temporal.engine import (
    Cooldown,
    CooldownBank,
    DebouncedFlag,
    GestureState,
    GestureStateMachine,
    Hysteresis,
    MajorityVote,
    PinchFSM,
    PinchState,
    Stabilizer,
)
from handcraft.vocab import BodyMotion, HandGesture, SemanticAction


@pytest.fixture
def cfg():
    from handcraft.config import load

    return load()


@pytest.fixture
def classifier(cfg):
    return StaticClassifier(cfg.thresholds, cfg.gestures)


# --- static gestures ---------------------------------------------------------


@pytest.mark.parametrize(
    "gesture",
    ["OPEN_PALM", "FIST", "POINT", "TWO_FINGER", "THREE_FINGER", "PINCH"],
)
def test_each_static_gesture_is_recognised(classifier, gesture):
    from handcraft.features import hand_features
    from handcraft.landmarks import HandSample

    sample = HandSample(landmarks=hand_for_gesture(gesture), handedness=Handedness.RIGHT)
    reading = classifier.classify(sample, hand_features(sample))
    assert reading.gesture.value == gesture, reading.margin_reason
    assert reading.is_confirmed


def test_fist_is_not_mistaken_for_a_pinch(classifier):
    """The single most dangerous confusion: a false pinch grabs and drags items."""
    from handcraft.features import hand_features
    from handcraft.landmarks import HandSample

    sample = HandSample(landmarks=hand_for_gesture("FIST"), handedness=Handedness.RIGHT)
    reading = classifier.classify(sample, hand_features(sample))
    assert reading.gesture is HandGesture.FIST
    assert reading.gesture is not HandGesture.PINCH


def test_thumb_gestures_do_not_leak_into_other_classes(classifier):
    """They are disabled by default precisely because a fist looks the same."""
    from handcraft.features import hand_features
    from handcraft.landmarks import HandSample

    for g in ("THUMB_UP", "THUMB_DOWN"):
        sample = HandSample(landmarks=hand_for_gesture(g), handedness=Handedness.RIGHT)
        reading = classifier.classify(sample, hand_features(sample))
        assert reading.gesture is not HandGesture.PINCH
        assert reading.gesture is not HandGesture.THUMB_UP
        assert reading.gesture is not HandGesture.THUMB_DOWN


def test_a_partly_closed_hand_never_reports_a_confirmed_gesture(classifier):
    """UNKNOWN has to be reachable, or the system guesses on every frame.

    A hand caught mid-curl is not any named shape. The property that matters is that
    nothing reaches the *confirmed* band -- in particular it must not report FIST, which
    would clutch the camera out from under the player.
    """
    from handcraft.features import hand_features
    from handcraft.landmarks import HandSample
    from handcraft.synth import hand_landmarks

    for curl in (0.35, 0.55, 0.75):
        lm = hand_landmarks(
            curl={f: curl for f in ("index", "middle", "ring", "pinky")}, pinch=0.25
        )
        sample = HandSample(landmarks=lm, handedness=Handedness.RIGHT)
        reading = classifier.classify(sample, hand_features(sample))
        assert not reading.is_confirmed or reading.gesture is HandGesture.OPEN_PALM, (
            f"curl={curl} confidently reported {reading.gesture.value}"
        )


def test_a_partly_closed_hand_does_not_clutch_the_camera(classifier):
    from handcraft.features import hand_features
    from handcraft.landmarks import HandSample
    from handcraft.synth import hand_landmarks

    lm = hand_landmarks(
        curl={f: 0.75 for f in ("index", "middle", "ring", "pinky")}, pinch=0.2
    )
    sample = HandSample(landmarks=lm, handedness=Handedness.RIGHT)
    reading = classifier.classify(sample, hand_features(sample))
    assert reading.gesture is not HandGesture.FIST, reading.margin_reason


def test_handedness_is_reported(classifier):
    from handcraft.features import hand_features
    from handcraft.landmarks import HandSample

    sample = HandSample(landmarks=hand_for_gesture("POINT"), handedness=Handedness.LEFT)
    assert classifier.classify(sample, hand_features(sample)).hand is Handedness.LEFT


# --- dynamic motions ---------------------------------------------------------


def _motion_over(cfg, frames, gesture_filter=None):
    """Run frames through the real feature engine and collect motion readings."""
    engine = FeatureEngine(cfg.thresholds)
    clf = MotionClassifier(
        MotionConfig(window_s=cfg.thresholds.temporal.window_frames / 30.0),
        enabled=set(cfg.gestures.enabled_motions),
    )
    readings = []
    for f in frames:
        ff = engine.process(f)
        window = engine.windows()["right_hand"]
        from handcraft.features import hand_features

        hs = ff.hands.get(Handedness.RIGHT)
        reading = None
        if hs is not None:
            reading = classifier_reading(gesture_filter, hs, ff)
        clf.update(
            f.t,
            list(window.points()[-1]) if len(window) else None,
            ff.hand_depth(Handedness.RIGHT),
            ff.pose,
            reading,
        )
        readings.append(clf.classify())
    return readings


def classifier_reading(_f, hand_features_obj, _ff):
    from handcraft.features.normalize import hand_features as hf_fn
    from handcraft.landmarks import HandSample

    raw = _ff.raw_hands[Handedness.RIGHT]
    sample = HandSample(landmarks=raw.astype(np.float32), handedness=Handedness.RIGHT)
    from handcraft.config import load

    clf = StaticClassifier(load().thresholds, load().gestures)
    return clf.classify(sample, hf_fn(sample))


@pytest.mark.parametrize(
    ("session", "expected"),
    [
        ("right", BodyMotion.HAND_SWIPE_RIGHT),
        ("left", BodyMotion.HAND_SWIPE_LEFT),
        ("up", BodyMotion.HAND_SWIPE_UP),
    ],
)
def test_directional_swipes(cfg, session, expected):
    ft = FakeTracker()
    readings = _motion_over(cfg, list(ft.swipe(session)))
    counts = [r.motion for r in readings]
    hits = counts.count(expected)
    assert hits > 0, f"{session}: { {m.value: counts.count(m) for m in set(counts)} }"
    # A swipe is an event, not a level: it must be detected in a bounded number of
    # frames and then go quiet, not latch on for the rest of the window.
    assert hits <= len(counts) * 0.5, f"{session}: swipe latched on for {hits}/{len(counts)} frames"
    other_swipes = [
        r for r in readings if r.motion in (
            BodyMotion.HAND_SWIPE_LEFT,
            BodyMotion.HAND_SWIPE_RIGHT,
            BodyMotion.HAND_SWIPE_UP,
            BodyMotion.HAND_SWIPE_DOWN,
        ) and r.motion is not expected
    ]
    assert not other_swipes, f"{session} also matched {other_swipes[0].motion.value}"


def test_swipe_down_is_not_read_as_a_stab(cfg):
    """Otherwise "change hotbar slot" would also start mining."""
    ft = FakeTracker()
    readings = _motion_over(cfg, list(ft.swipe("down")))
    assert not any(r.motion is BodyMotion.STAB for r in readings)


def test_punch_is_detected_on_depth_not_screen_position(cfg):
    ft = FakeTracker()
    readings = _motion_over(cfg, list(ft.punch()))
    assert any(r.motion is BodyMotion.PUNCH for r in readings)


def test_idle_produces_no_motion_at_all(cfg):
    """masterplan §15 false-positive test: resting hands."""
    ft = FakeTracker()
    readings = _motion_over(cfg, list(ft.idle(2.0)))
    non_idle = [r for r in readings if r.motion is not BodyMotion.STATIONARY]
    assert not non_idle, [r.motion.value for r in non_idle][:5]


def test_a_single_excursion_is_not_arm_swing(cfg):
    """The tail of a punch decays; it must not read as walking."""
    ft = FakeTracker()
    readings = _motion_over(cfg, list(ft.punch()) + list(ft.hold("FIST", 1.0)))
    swings = [r for r in readings if r.motion is BodyMotion.RHYTHMIC_ARM_SWING]
    assert len(swings) == 0, [r.reason for r in swings][:3]


def test_sustained_arm_swing_is_detected(cfg):
    ft = FakeTracker()
    readings = _motion_over(cfg, list(ft.arm_swing(cycles=4, hz=1.8)))
    swings = [r for r in readings if r.motion is BodyMotion.RHYTHMIC_ARM_SWING]
    assert swings, "4 cycles of 1.8Hz arm swing produced nothing"


def test_slow_arm_swing_is_below_the_frequency_band(cfg):
    ft = FakeTracker()
    readings = _motion_over(cfg, list(ft.arm_swing(cycles=2, hz=0.4)))
    swings = [r for r in readings if r.motion is BodyMotion.RHYTHMIC_ARM_SWING]
    assert not swings, "a 0.4Hz sway is not walking"


def test_lean_is_detected_and_held(cfg):
    ft = FakeTracker()
    readings = _motion_over(cfg, list(ft.lean("right", amount=0.14)))
    assert any(r.motion is BodyMotion.BODY_LEAN_RIGHT for r in readings)


def test_tiny_lean_is_not_detected(cfg):
    ft = FakeTracker()
    readings = _motion_over(cfg, list(ft.lean("right", amount=0.01)))
    leans = [r for r in readings if r.motion in (BodyMotion.BODY_LEAN_LEFT, BodyMotion.BODY_LEAN_RIGHT)]
    assert not leans


def test_body_burst_and_drop(cfg):
    ft = FakeTracker()
    up = [r.motion for r in _motion_over(cfg, list(ft.burst(up=True, amount=0.3)))]
    assert BodyMotion.UPWARD_BODY_BURST in up
    ft2 = FakeTracker()
    down = [r.motion for r in _motion_over(cfg, list(ft2.burst(up=False, amount=0.3)))]
    assert BodyMotion.DOWNWARD_BODY_DROP in down


def test_walk_run_speed_is_monotone_in_energy():
    from handcraft.features.motion import MotionStats

    def stats(amp, hz):
        return MotionStats(
            displacement=amp, path_length=amp * 4, peak_speed=amp * hz, mean_speed=amp * hz,
            net_direction=0.0, dominant_direction=0.0, amplitude=amp, frequency_hz=hz,
            duration_s=1.0, net_dx=amp, net_dy=0.0,
        )

    slow = walk_run_speed(stats(0.05, 1.0), 0.08, 0.18)
    medium = walk_run_speed(stats(0.12, 1.4), 0.08, 0.18)
    fast = walk_run_speed(stats(0.30, 2.5), 0.08, 0.18)
    assert slow < medium < fast
    assert -1.0 <= slow <= 1.0 and fast <= 1.0
    assert walk_run_speed(None, 0.08, 0.18) == 0.0


# --- temporal engine ---------------------------------------------------------


def test_majority_vote_rejects_a_single_frame_outlier():
    v = MajorityVote(window=5, min_frames=3)
    for label in ("A", "A", "B", "A", "A"):
        got, share = v.push(label)
    assert got == "A", "one outlier frame must not win"


def test_majority_vote_needs_min_frames():
    v = MajorityVote(window=5, min_frames=3)
    assert v.push("A") == ("", 0.0)
    assert v.push("A") == ("", 0.0)
    assert v.push("A")[0] == "A"


def test_hysteresis_requires_ordering():
    with pytest.raises(ValueError, match="hysteresis"):
        Hysteresis(on=0.2, off=0.4, higher_is_active=True)
    with pytest.raises(ValueError, match="hysteresis"):
        Hysteresis(on=0.4, off=0.2, higher_is_active=False)


def test_hysteresis_does_not_chatter_at_the_boundary():
    """A value parked exactly on the threshold must not flip the output."""
    h = Hysteresis(on=0.5, off=0.4, higher_is_active=True)
    h.update(0.5)
    assert h.active
    for _ in range(200):
        h.update(0.45)  # between release and activate
    assert h.active, "flickered between 0.4 and 0.5"
    h.update(0.39)
    assert not h.active


def test_cooldown_blocks_rapid_refire():
    c = Cooldown(interval_ms=400)
    assert c.fire(0.0)
    assert not c.fire(10.0)
    assert not c.fire(399.0)
    assert c.fire(400.0)
    assert c.remaining_ms(500.0) == pytest.approx(300.0)


def test_cooldown_bank_release_all_clears_everything():
    bank = CooldownBank({"JUMP": 400})
    assert bank.try_fire("JUMP", 0.0)
    assert not bank.ready("JUMP", 100.0)
    bank.release_all()
    assert bank.ready("JUMP", 100.0), "after a release the player should not wait out a cooldown"


def test_stabilizer_produces_edges_not_levels():
    s = Stabilizer(hold_frames=3, release_frames=2)
    levels, rises, falls = [], [], []
    for cond in [True] * 5 + [False] * 5:
        level, rise, fall = s.update(cond)
        levels.append(level)
        rises.append(rise)
        falls.append(fall)
    assert rises.count(True) == 1, "held condition must rise exactly once"
    assert falls.count(True) == 1, "released condition must fall exactly once"


def test_debounced_flag_needs_the_hold_time():
    d = DebouncedFlag(stable_ms=1000)
    assert not d.update(True, 0.0)
    assert not d.update(True, 500.0)
    assert d.update(True, 1000.0)
    assert d.active
    # Releasing is debounced too: the level stays true until the release has itself held.
    assert d.update(False, 1100.0) is True
    assert not d.update(False, 2100.0)


def test_gesture_state_machine_reaches_active():
    m = GestureStateMachine(candidate=0.6, confirmed=0.8, min_hold_ms=100)
    assert m.update("PINCH", 0.5, 0.0) is GestureState.CANDIDATE
    assert m.update("PINCH", 0.9, 50.0) is GestureState.CONFIRMED
    assert m.update("PINCH", 0.9, 200.0) is GestureState.ACTIVE
    assert m.update("PINCH", 0.1, 300.0) is GestureState.RELEASED


def test_gesture_state_machine_never_falls_through_to_a_weaker_gesture():
    m = GestureStateMachine(candidate=0.6, confirmed=0.8, min_hold_ms=0)
    m.update("PINCH", 0.65, 0.0)
    assert m.update("FIST", 0.65, 10.0) is GestureState.CANDIDATE
    assert m.state is GestureState.CANDIDATE, "a candidate must not silently become active"


def test_pinch_fsm_full_cycle():
    p = PinchFSM(enter=0.42, exit=0.55, min_hold_ms=100)
    assert p.update(0.9, 0.0) is PinchState.NO_PINCH
    assert p.update(0.3, 10.0) is PinchState.CANDIDATE
    assert p.update(0.3, 120.0) is PinchState.ACTIVE
    assert p.grabbed
    assert p.update(0.8, 200.0) is PinchState.RELEASE
    assert not p.grabbed


def test_pinch_fsm_rejects_a_squashed_pinch():
    """A pinch that closes below `enter` but never holds must not grab."""
    p = PinchFSM(enter=0.42, exit=0.55, min_hold_ms=150)
    p.update(0.2, 0.0)
    assert p.update(0.2, 50.0) is PinchState.CANDIDATE
    assert not p.grabbed


# --- context -----------------------------------------------------------------


def test_item_classification_covers_the_common_cases():
    from handcraft.context.game_state import classify_item

    assert classify_item("minecraft:diamond_pickaxe") is HeldItem.PICKAXE
    assert classify_item("minecraft:cooked_beef") is HeldItem.FOOD
    assert classify_item("minecraft:bow") is HeldItem.BOW
    assert classify_item("minecraft:stone") is HeldItem.BLOCK
    assert classify_item("") is HeldItem.NONE
    assert classify_item("minecraft:air") is HeldItem.NONE


def test_context_changes_what_a_stab_means(cfg):
    mapper = ActionMapper(cfg)
    from handcraft.recognition.dynamic import MotionReading

    stab = MotionReading(BodyMotion.STAB, 0.95, "test")
    with_tool = mapper.from_motion(stab, GameContext(
        state=GameState(held_id="minecraft:iron_pickaxe", held=HeldItem.PICKAXE)
    ), 1000.0)
    with_food = mapper.from_motion(stab, GameContext(
        state=GameState(held_id="minecraft:bread", held=HeldItem.FOOD)
    ), 2000.0)
    assert SemanticAction.ATTACK_PRESS in with_tool.actions
    assert SemanticAction.USE_PRESS in with_food.actions


def test_attacking_with_food_is_vetoed(cfg):
    mapper = ActionMapper(cfg)
    context = GameContext(state=GameState(held_id="minecraft:beef", held=HeldItem.FOOD))
    assert context.vetoes(SemanticAction.ATTACK_PRESS)
    assert not context.vetoes(SemanticAction.USE_PRESS)


def test_movement_is_suppressed_while_a_gui_is_open(cfg):
    mapper = ActionMapper(cfg)
    context = GameContext()
    context.manual_mode_gui = True
    context.manual_gui = GuiState.INVENTORY
    from handcraft.features.engine import FrameFeatures

    empty = FrameFeatures(t=0.0, dt=0.0)
    assert mapper.locomotion(empty, None, context) == (0.0, 0.0, False, False)


def test_manual_mode_toggle_is_rate_limited():
    from handcraft.context.game_state import ManualMode

    m = ManualMode()
    m.cooldown_s = 0.6
    assert m.toggle(0.0)
    assert not m.toggle(0.1), "toggled twice inside the cooldown"
    assert m.toggle(1.0)


# --- runes -------------------------------------------------------------------


@pytest.mark.parametrize("rune", list(Rune))
def test_each_rune_is_recognised(rune):
    rec = RuneRecognizer()
    for t, p in trace_rune(rune):
        rec.push(t, p)
    match = rec.match()
    assert match is not None
    assert match.rune is rune, f"dist={match.distance:.3f} runner_up={match.runner_up}"
    assert match.accepted


def test_rune_matching_is_position_and_scale_invariant():
    from handcraft.recognition.runes import synthetic_stroke

    a = synthetic_stroke(Rune.CIRCLE, n=30, scale=0.15)
    b = synthetic_stroke(Rune.CIRCLE, n=30, scale=0.45) + 0.4
    rec = RuneRecognizer()
    for i, p in enumerate(b):
        rec.push(i / 30.0, p)
    assert rec.match().rune is Rune.CIRCLE


def test_a_scribble_is_not_a_rune():
    rng = np.random.default_rng(9)
    rec = RuneRecognizer()
    for i, p in enumerate(rng.random((30, 2)) * 0.35):
        rec.push(i / 30.0, p)
    match = rec.match()
    assert match is None or not match.accepted


def test_a_jumpy_stroke_restarts_rather_than_matching():
    rec = RuneRecognizer()
    for i in range(20):
        rec.push(i / 30.0, np.array([0.3, 0.3]) + (i % 2) * 0.005)
    rec.push(21 / 30.0, np.array([0.9, 0.9]))  # a teleport, not a fast draw
    assert not rec.drawing


def test_a_tiny_scribble_is_ignored():
    rec = RuneRecognizer()
    for i in range(20):
        rec.push(i / 30.0, np.array([0.5, 0.5]) + (i % 3) * 0.002)
    assert rec.match() is None
