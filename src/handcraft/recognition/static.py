"""Static gesture classification: rules first, confidence as a soft margin.

Design notes:

* **Priority-ordered, not argmax.** PINCH and OPEN_PALM are not mutually exclusive --
  a pinching hand also has extended fingers. A voting classifier would call that a
  draw; a priority list calls it a pinch, which is what the user meant.
* **Confidence is a margin, not a boolean.** A rule reports how decisively it matched,
  so the 0.60/0.80 bands in `thresholds.confidence` mean something and a marginal
  detection can be rejected instead of guessed at.
* **Unknown is a real answer.** Returning UNKNOWN above the bands is the whole reason
  false activations stay low.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..config import GestureConfig, Thresholds
from ..features import HandFeatures
from ..landmarks import Handedness, HandSample
from ..vocab import HandGesture

# Landmark indices the classifier needs, mirrored here so recognition does not
# depend on features.normalize's internals.
_THUMB_TIP = 4
_WRIST = 0
_INDEX_TIP = 8
_PINKY_MCP = 17
_INDEX_MCP = 5

# How far the thumb tip must clear the wrist vertically to read as up or down, in
# palm lengths. Below it the thumb is just tucked against the fist.
THUMB_VERTICAL_CLEARANCE = 0.35

# masterplan §9.1 puts the hotbar on a *left-hand swipe*, not on thumb gestures, and
# that is the right call for a webcam: FIST and THUMB_UP are nearly the same image.
# Thumbs-up/down stay defined so the vocabulary is complete and a user who wants them
# can enable them, but they are off by default. See config/gestures.yaml.
THUMB_UNRELIABLE = frozenset({HandGesture.THUMB_UP, HandGesture.THUMB_DOWN})


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def _margin(value: float, threshold: float, span: float, *, higher_is_match: bool = True) -> float:
    """Soft 0..1 score for "value is past threshold by some fraction of span".

    A hard `value < t` gives no way to say "barely" or "comfortably", which is exactly
    the distinction the confidence bands need.
    """
    if span <= 0:
        return 0.0
    delta = (value - threshold) if higher_is_match else (threshold - value)
    return _clamp01(delta / span)


@dataclass(frozen=True)
class HandReading:
    """Classifier output for one hand in one frame."""

    gesture: HandGesture
    confidence: float
    hand: Handedness
    margin_reason: str = ""

    @property
    def is_confirmed(self) -> bool:
        return self.gesture is not HandGesture.UNKNOWN and self.confidence >= 0.80


Rule = Callable[[HandFeatures, Thresholds], tuple[float, str]]


def _rule_pinch(f: HandFeatures, th: Thresholds) -> tuple[float, str]:
    """Pinch = thumb tip near index tip **with the index still extended**.

    The extension gate is not decoration. In a fist, and in a thumbs-up, the curled
    index tip naturally rests against the thumb tip, so a distance-only pinch test
    scores 1.00 on a closed hand -- which would make the grab cursor fire whenever the
    user made a fist for the camera clutch. A real pinch keeps the index out.
    """
    enter, exit_ = th.hand.pinch_enter, th.hand.pinch_exit
    distance = _margin(exit_ - f.pinch_ratio, 0.0, exit_ - enter)
    gate = _margin(f.curl["index"] - th.hand.curl_ratio, 0.0, 0.25)
    score = distance * gate
    return score, (
        f"pinch_ratio={f.pinch_ratio:.2f} index_curl={f.curl['index']:.2f} "
        f"gate={gate:.2f} decisive={f.decisiveness:.2f}"
    )


def _rule_fist(f: HandFeatures, th: Thresholds) -> tuple[float, str]:
    # A fist is "no fingers but the thumb out". Thumb is excluded because a fist and a
    # thumbs-up differ only in thumb position, which the thumb rules handle.
    # Scored directly rather than through _margin: the fist case is an exact zero,
    # and _margin scores an exact match with the threshold as 0.
    out = [n for n, ext in f.finger_extended.items() if ext and n != "thumb"]
    # decisiveness is what separates a closed fist from a hand caught mid-curl. Without
    # it, anything past 50% closure scores a full 1.0 and clutches the camera.
    score = _clamp01(1.0 - float(len(out))) * f.decisiveness
    return score, f"extended_without_thumb={len(out)} decisive={f.decisiveness:.2f}"


def _rule_point(f: HandFeatures, th: Thresholds) -> tuple[float, str]:
    """Index out, middle tucked.

    The absolute gate matters: a *relative* test alone ("index more extended than
    middle") is satisfied by any pair of random numbers, so a garbage hand shape scores
    1.00 on POINT. Requiring the index to be genuinely extended as well is what makes
    UNKNOWN reachable.
    """
    if not f.finger_extended["index"] or f.finger_extended["middle"]:
        return 0.0, f"index_ext={f.finger_extended['index']} middle_ext={f.finger_extended['middle']}"
    score = min(
        _margin(f.margin_of("index"), 0.0, 1.0),
        _margin(-f.margin_of("middle"), 0.0, 1.0),
    )
    return score, (
        f"index_margin={f.margin_of('index'):+.2f} middle_margin={f.margin_of('middle'):+.2f}"
    )


def _rule_two_finger(f: HandFeatures, th: Thresholds) -> tuple[float, str]:
    out = [n for n in ("index", "middle") if f.finger_extended[n]]
    tucked = [n for n in ("ring", "pinky") if not f.finger_extended[n]]
    if len(out) != 2:
        return 0.0, f"out={out}"
    score = min(
        1.0,
        float(len(tucked)) / 2.0,
        min(f.margin_of(n) for n in out),
        min(-f.margin_of(n) for n in tucked) if tucked else 0.0,
    )
    return score, f"out={out} tucked={len(tucked)}/2 decisive={f.decisiveness:.2f}"


def _rule_three_finger(f: HandFeatures, th: Thresholds) -> tuple[float, str]:
    out = [n for n in ("index", "middle", "ring") if f.finger_extended[n]]
    tucked = not f.finger_extended["pinky"]
    if len(out) != 3 or not tucked:
        return 0.0, f"out={len(out)}/3 pinky_tucked={tucked}"
    score = min(1.0, min(f.margin_of(n) for n in out), -f.margin_of("pinky"))
    return score, f"out={len(out)}/3 pinky_tucked={tucked} decisive={f.decisiveness:.2f}"


def _thumb_vertical(f: HandFeatures) -> float:
    """Thumb tip height relative to the wrist. Negative = above, positive = below."""
    return float(f.normalised[_THUMB_TIP][1])


def _rule_thumb_up(f: HandFeatures, th: Thresholds) -> tuple[float, str]:
    """Opt-in only (see THUMB_UNRELIABLE below).

    Kept because the vocabulary defines it, but the fist/thumb-up pair is genuinely
    ambiguous from a single webcam: in both, the fingers are curled and the thumb sits
    near the index tip. It must not sit above FIST in the priority list, or every fist
    becomes a thumb gesture.
    """
    others_out = [n for n in ("index", "middle", "ring", "pinky") if f.finger_extended[n]]
    if others_out:
        return 0.0, f"fingers extended ({','.join(others_out)})"
    v = _thumb_vertical(f)
    score = _margin(-v, THUMB_VERTICAL_CLEARANCE, 0.4)
    return score, f"thumb_y={v:+.2f} (opt-in, unreliable vs FIST)"


def _rule_thumb_down(f: HandFeatures, th: Thresholds) -> tuple[float, str]:
    others_out = [n for n in ("index", "middle", "ring", "pinky") if f.finger_extended[n]]
    if others_out:
        return 0.0, f"fingers extended ({','.join(others_out)})"
    v = _thumb_vertical(f)
    score = _margin(v, THUMB_VERTICAL_CLEARANCE, 0.4)
    return score, f"thumb_y={v:+.2f}"


def _rule_open_palm(f: HandFeatures, th: Thresholds) -> tuple[float, str]:
    out = [n for n in ("index", "middle", "ring", "pinky") if f.finger_extended[n]]
    # Spread matters as well as extension: a flat hand and four straight-but-together
    # fingers have the same extension flags, and only one of them is an open palm.
    spread_score = _margin(f.spread, 1.15, 0.35)
    count_score = len(out) / 4.0
    score = min(count_score, spread_score)
    if out:
        score = min(score, min(f.margin_of(n) for n in out))
    return score, f"out={len(out)}/4 spread={f.spread:.2f} decisive={f.decisiveness:.2f}"


RULES: dict[HandGesture, Rule] = {
    HandGesture.PINCH: _rule_pinch,
    HandGesture.FIST: _rule_fist,
    HandGesture.POINT: _rule_point,
    HandGesture.TWO_FINGER: _rule_two_finger,
    HandGesture.THREE_FINGER: _rule_three_finger,
    HandGesture.THUMB_UP: _rule_thumb_up,
    HandGesture.THUMB_DOWN: _rule_thumb_down,
    HandGesture.OPEN_PALM: _rule_open_palm,
}


class StaticClassifier:
    """Priority-ordered rule classifier over palm-normalised hand features."""

    def __init__(self, thresholds: Thresholds, gestures: GestureConfig) -> None:
        self.th = thresholds
        # THUMB_UP/THUMB_DOWN are ambiguous with FIST from one camera, so they only run
        # when the user lists them in gestures.yaml `experimental`.
        experimental = set(gestures.experimental_gestures)
        self.enabled = [
            g
            for g in gestures.priority
            if g in RULES and (g not in THUMB_UNRELIABLE or g in experimental)
        ]
        if not self.enabled:
            raise ValueError("gestures.yaml priority lists no known, enabled gesture")
        self.disabled = [g for g in gestures.priority if g in RULES and g not in self.enabled]
        self._candidate = thresholds.confidence.candidate
        self._confirmed = thresholds.confidence.confirmed

    @property
    def active_priority(self) -> list[HandGesture]:
        return self.enabled

    def classify(
        self,
        sample: HandSample,
        features: HandFeatures,
        hand: Handedness | None = None,
    ) -> HandReading:
        """Return the highest-priority gesture that clears the confidence bands.

        Priority, not score: the first rule to clear the *confirmed* band wins. If no
        rule is confirmed the result is UNKNOWN, never a fall-through to a weaker,
        less intentional gesture.
        """
        which = hand or sample.handedness
        best_reason = ""
        for gesture in self.enabled:
            score, reason = RULES[gesture](features, self.th)
            if score >= self._confirmed:
                return HandReading(gesture=gesture, confidence=score, hand=which, margin_reason=reason)
            if score >= self._candidate:
                best_reason = f"{gesture.value}: {reason}"
        if best_reason:
            return HandReading(
                gesture=HandGesture.UNKNOWN, confidence=0.0, hand=which, margin_reason=best_reason
            )
        return HandReading(gesture=HandGesture.UNKNOWN, confidence=0.0, hand=which)

    def scores(self, features: HandFeatures) -> dict[HandGesture, float]:
        """Every enabled rule's score. Used by the tutorial to give a specific hint."""
        return {g: RULES[g](features, self.th)[0] for g in self.enabled}

