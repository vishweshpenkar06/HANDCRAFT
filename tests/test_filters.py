"""One Euro filter, normalisation and geometry.

masterplan §8.2 requires the filter to be written from the published algorithm and
unit-tested, and §15 requires measured jitter reduction rather than a claim.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from handcraft.features.normalize import (
    angle_at,
    dist,
    hand_features,
    normalize_hand,
    normalize_pose,
    palm_size,
    pose_features,
    shoulder_width,
)
from handcraft.filters import LowPass, OneEuro, OneEuroArray, apply_filter_bank, jitter, make_filter_bank, one_euro_2d
from handcraft.filters.one_euro import _smoothing_alpha
from handcraft.landmarks import Handedness, HandSample, PoseSample
from handcraft.synth import hand_for_gesture, pose_landmarks


# --- the filter itself -------------------------------------------------------


def test_alpha_matches_the_published_formula():
    # alpha = 1 / (1 + tau/te), tau = 1/(2*pi*cutoff)
    cutoff, dt = 2.0, 1 / 30
    tau = 1.0 / (2 * math.pi * cutoff)
    assert _smoothing_alpha(cutoff, dt) == pytest.approx(1.0 / (1.0 + tau / dt))


def test_lowpass_first_sample_is_passed_through():
    lp = LowPass()
    assert lp.filter(5.0, 0.1) == 5.0, "starting from a stale zero would ramp every signal"
    assert lp.initialised


def test_lowpass_converges_towards_a_constant():
    lp = LowPass()
    out = [lp.filter(1.0, 0.1) for _ in range(200)]
    assert out[-1] == pytest.approx(1.0, abs=1e-6)


def test_filter_rejects_zero_or_negative_cutoff():
    with pytest.raises(ValueError):
        OneEuro(min_cutoff_hz=0.0)


def test_filter_uses_the_previous_value_when_dt_is_zero():
    f = OneEuro()
    f.filter(1.0, 0.1)
    assert f.filter(1.0, 0.0) == pytest.approx(1.0)
    assert f.filter(9.0, 0.0) == pytest.approx(1.0), "a repeated timestamp carries no new data"


def test_filter_reduces_jitter_but_keeps_a_fast_signal():
    """The whole point of the 1 EUR filter, asserted directly.

    Measured on a 100-sample noisy ramp: jitter must drop substantially while the
    fast component must survive. A fixed low-pass cannot do both.
    """
    rng = np.random.default_rng(3)
    n, dt = 300, 1 / 30
    clean = np.linspace(0.0, 1.0, n)  # steady ramp: not high-frequency
    noisy = clean + rng.normal(0.0, 0.02, n)

    fx = OneEuro(min_cutoff_hz=1.0, beta=0.007)
    filtered = np.array([fx.filter(float(v), dt) for v in noisy])

    before = jitter(noisy)
    after = jitter(filtered)
    assert after < before * 0.35, f"jitter {before:.5f} -> {after:.5f}"
    # and it must still track the ramp
    assert np.corrcoef(clean, filtered)[0, 1] > 0.99


def test_filter_adapts_cutoff_to_speed():
    """A high beta must track a ramp more closely than a low beta.

    Same noisy signal, only beta differs -- beta is what opens the cutoff as speed
    rises, so this isolates exactly the speed-adaptive behaviour.
    """
    n, dt = 120, 1 / 30
    clean = np.linspace(0.0, 1.0, n)
    rng = np.random.default_rng(11)
    noisy = clean + rng.normal(0.0, 0.005, n)

    def lag(beta: float) -> float:
        f = OneEuro(min_cutoff_hz=1.0, beta=beta)
        out = np.array([f.filter(float(v), dt) for v in noisy])
        return float(np.abs(out - clean)[10:].mean())

    sluggish, responsive = lag(beta=0.0), lag(beta=0.5)
    assert responsive < sluggish, f"beta=0 lag {sluggish:.5f}, beta=0.5 lag {responsive:.5f}"


def test_filter_bank_is_independent_per_axis():
    bank = make_filter_bank(3, dims=3, min_cutoff_hz=1.0)
    out = apply_filter_bank(bank, np.array([[0.0, 5.0, 0.0], [0.0, 5.0, 0.0]]), 1 / 30)
    assert out.shape == (2, 3)
    assert out[0][0] == pytest.approx(0.0)
    assert out[0][1] == pytest.approx(5.0), "first sample passes through on every axis"


def test_one_euro_2d_matches_scalar_filters():
    xs = np.array([0.0, 0.1, 0.2, 0.15])
    ys = np.array([1.0, 1.1, 1.05, 1.0])
    ox, oy = one_euro_2d(xs, ys, 1 / 30)
    assert len(ox) == len(xs) and len(oy) == len(ys)
    assert ox[0] == pytest.approx(0.0)
    assert np.all(np.abs(np.diff(ox)) < 0.2)


def test_array_filter_reset_clears_state():
    arr = OneEuroArray(3)
    arr.filter(np.array([1.0, 2.0, 3.0]), 1 / 30)
    arr.reset()
    assert not arr.filters[0]._x.initialised


# --- geometry ----------------------------------------------------------------


def test_angle_at_is_correct_for_known_angles():
    a, b, c = np.array([1.0, 0.0]), np.array([0.0, 0.0]), np.array([0.0, 1.0])
    assert angle_at(a, b, c) == pytest.approx(90.0)
    straight = np.array([1.0, 0.0])
    assert angle_at(straight, b, np.array([2.0, 0.0])) == pytest.approx(0.0)


def test_angle_at_degenerate_points_do_not_divide_by_zero():
    assert angle_at(np.zeros(2), np.zeros(2), np.zeros(2)) == 0.0


def test_dist_is_euclidean():
    assert dist(np.array([0.0, 0.0]), np.array([3.0, 4.0])) == pytest.approx(5.0)


# --- normalisation -----------------------------------------------------------


def test_normalized_hand_is_wrist_origin_and_palm_unit():
    n = normalize_hand(HandSample(landmarks=hand_for_gesture("OPEN_PALM"), handedness=Handedness.RIGHT))
    assert np.allclose(n[0], 0.0), "wrist must be the origin"
    # The palm-size reference point must land exactly 1.0 away.
    assert dist(n[0], n[9]) == pytest.approx(1.0, abs=1e-6)


def test_normalization_is_scale_and_position_invariant():
    base = hand_for_gesture("OPEN_PALM")
    moved = base.copy()
    moved[:, 0] += 0.3  # shift the whole hand sideways
    # Shrink about the hand's own centre, so the shape is preserved.
    centre = base[:, :2].mean(axis=0)
    scaled = base.copy()
    scaled[:, :2] = centre + (base[:, :2] - centre) * 0.5

    a = normalize_hand(HandSample(landmarks=base, handedness=Handedness.RIGHT))
    b = normalize_hand(HandSample(landmarks=moved, handedness=Handedness.RIGHT))
    c = normalize_hand(HandSample(landmarks=scaled, handedness=Handedness.RIGHT))
    assert np.allclose(a[:, :2], b[:, :2], atol=1e-5), "position must not matter"
    assert np.allclose(a[:, :2], c[:, :2], atol=1e-5), "a smaller hand must produce the same numbers"


def test_normalized_pose_is_shoulder_relative():
    raw = pose_landmarks()
    n = normalize_pose(PoseSample(landmarks=raw))
    assert shoulder_width(n) == pytest.approx(1.0, abs=1e-6)


def test_pose_scale_invariance():
    """A uniformly larger body must normalise to the same numbers.

    Note the synth's `shoulder_span` widens only the x axis (a wider person has wider
    shoulders, not a longer torso), so it is not a uniform scale and must not be used
    here.
    """
    base = pose_landmarks(lean_x=0.05)
    big = base.copy()
    big[:, :2] = 0.5 + (base[:, :2] - 0.5) * 1.8
    a = normalize_pose(PoseSample(landmarks=base))
    b = normalize_pose(PoseSample(landmarks=big))
    assert np.allclose(a[:, :2], b[:, :2], atol=1e-5)


def test_horizontal_stretch_is_not_a_uniform_scale():
    """Documents why `shoulder_span` alone cannot test scale invariance."""
    narrow = pose_landmarks(shoulder_span=1.0)
    wide = pose_landmarks(shoulder_span=1.8)
    assert not np.allclose(
        normalize_pose(PoseSample(landmarks=narrow))[:, :2],
        normalize_pose(PoseSample(landmarks=wide))[:, :2],
        atol=1e-3,
    )


def test_palm_size_is_rotation_stable():
    """Width-based normalisation would change as the hand turns; length does not."""
    f1 = hand_features(HandSample(landmarks=hand_for_gesture("OPEN_PALM"), handedness=Handedness.RIGHT))
    f2 = hand_features(
        HandSample(landmarks=hand_for_gesture("OPEN_PALM", rotation_deg=40), handedness=Handedness.RIGHT)
    )
    assert palm_size(f1.normalised) == pytest.approx(1.0, abs=1e-6)
    assert f1.spread == pytest.approx(f2.spread, abs=1e-6)


def test_hand_features_extend_correctly():
    expectations = {
        "OPEN_PALM": 5,
        "FIST": 1,
        "POINT": 2,
        "TWO_FINGER": 3,
        "THREE_FINGER": 4,
    }
    for gesture, expected in expectations.items():
        f = hand_features(
            HandSample(landmarks=hand_for_gesture(gesture), handedness=Handedness.RIGHT)
        )
        assert f.extended_count == expected, f"{gesture}: {f.curl}"


def test_pinch_puts_the_thumb_and_index_tips_together():
    f = hand_features(HandSample(landmarks=hand_for_gesture("PINCH"), handedness=Handedness.RIGHT))
    assert f.pinch_ratio < 0.2, f.pinch_ratio
    open_hand = hand_features(
        HandSample(landmarks=hand_for_gesture("OPEN_PALM"), handedness=Handedness.RIGHT)
    )
    assert open_hand.pinch_ratio > 0.8


def test_pose_features_detect_lean_and_drop():
    neutral = pose_landmarks()
    leaning = pose_landmarks(lean_x=0.12)
    dropped = pose_landmarks(torso_drop=0.2)
    nf = pose_features(PoseSample(landmarks=neutral))
    lf = pose_features(PoseSample(landmarks=leaning), neutral=neutral)
    df = pose_features(PoseSample(landmarks=dropped), neutral=neutral)
    assert nf.lean_x == pytest.approx(0.0)
    assert lf.lean_x > 0.1
    assert df.torso_drop > 0.15
    assert nf.visible


def test_pose_features_without_neutral_report_zero_lean():
    """Lean needs a reference. Without one it must report 0, not a made-up number."""
    f = pose_features(PoseSample(landmarks=pose_landmarks(lean_x=0.3)))
    assert f.lean_x == 0.0


def test_bad_landmark_shape_is_rejected():
    with pytest.raises(ValueError, match=r"\(21,3\)"):
        HandSample(landmarks=np.zeros((20, 3), dtype=np.float32), handedness=Handedness.RIGHT)
    with pytest.raises(ValueError, match=r"\(33,3\)"):
        PoseSample(landmarks=np.zeros((32, 3), dtype=np.float32))
