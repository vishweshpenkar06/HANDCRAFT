"""Dynamic motion recognition over a rolling window.

The hard part is not detecting a swipe, it is *not* detecting a twitch. Every rule
here therefore demands a combination of magnitude, speed and shape rather than any one
alone, and every rule is gated on the gesture being STATIONARY before it and still
being STATIONARY after -- a motion that happens while the hand is already moving is
part of a longer movement, not a new gesture.

All thresholds are per second in body-scale units, so a 60 fps machine and a 15 fps
machine agree.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..config import GestureConfig
from ..features import MotionStats, PoseFeatures, RollingWindow
from ..vocab import BodyMotion

EPS = 1e-6

# Window seconds and the stillness gate, as multiples of the configured window.
STILL_SPEED = 0.18  # units/s below which the hand counts as still


@dataclass(frozen=True)
class MotionReading:
    """Classifier output for one frame."""

    motion: BodyMotion
    confidence: float
    reason: str = ""
    stats: MotionStats | None = None

    @property
    def is_confirmed(self) -> bool:
        return self.motion is not BodyMotion.STATIONARY and self.confidence >= 0.80


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def _rising(value: float, lo: float, hi: float) -> float:
    """0 at `lo`, 1 at `hi`, linear between."""
    if hi <= lo:
        return 1.0 if value >= hi else 0.0
    return _clamp01((value - lo) / (hi - lo))


@dataclass
class MotionConfig:
    """Motion thresholds. Loaded from YAML in `handcraft.config.load_motion`."""

    window_s: float = 1.0
    stationary_speed: float = STILL_SPEED
    swipe_displacement: float = 0.30
    swipe_peak_speed: float = 1.20
    swipe_max_duration_s: float = 0.60
    punch_depth: float = 0.16
    punch_speed: float = 1.00
    stab_drop: float = 0.22
    stab_speed: float = 1.00
    body_lean: float = 0.10
    body_burst: float = 0.18
    arm_swing_amplitude: float = 0.06
    arm_swing_min_hz: float = 0.8
    arm_swing_max_hz: float = 3.2


@dataclass
class MotionClassifier:
    """Stateful: owns one rolling window per tracked signal."""

    config: MotionConfig
    enabled: set[BodyMotion] = field(default_factory=lambda: set(BodyMotion))
    _hand: RollingWindow = field(init=False)
    _depth: RollingWindow = field(init=False)
    _lean_x: RollingWindow = field(init=False)
    _torso: RollingWindow = field(init=False)
    _last_pose: PoseFeatures | None = field(default=None, init=False)
    _last_gesture: object = field(default=None, init=False)

    def __post_init__(self) -> None:
        self._hand = RollingWindow(self.config.window_s)
        self._depth = RollingWindow(self.config.window_s)
        self._lean_x = RollingWindow(self.config.window_s)
        self._torso = RollingWindow(self.config.window_s)

    def reset(self) -> None:
        for w in (self._hand, self._depth, self._lean_x, self._torso):
            w.clear()
        self._last_pose = None
        self._last_gesture = None

    # -- per-frame update -----------------------------------------------------

    def update(
        self,
        t: float,
        hand_point: list[float] | None,
        depth: float | None,
        pose: PoseFeatures | None,
        gesture: object = None,
    ) -> None:
        if hand_point is not None:
            self._hand.push(t, hand_point)
        if depth is not None:
            self._depth.push(t, [depth])
        if pose is not None:
            self._lean_x.push(t, [pose.lean_x])
            self._torso.push(t, [pose.torso_drop])
            self._last_pose = pose
        self._last_gesture = gesture

    # -- classification -------------------------------------------------------

    def classify(self) -> MotionReading:
        cfg = self.config
        hand_stats = self._hand.stats()
        lean_stats = self._lean_x.stats()
        torso_stats = self._torso.stats()
        depth_stats = self._depth.stats()

        if hand_stats is None and lean_stats is None and torso_stats is None:
            return MotionReading(BodyMotion.STATIONARY, 0.0, "no window data")

        # --- stillness gate: is anything happening at all? ------------------
        fastest = max(
            (s.peak_speed for s in (hand_stats, lean_stats, torso_stats, depth_stats) if s),
            default=0.0,
        )
        if fastest < cfg.stationary_speed:
            return MotionReading(
                BodyMotion.STATIONARY,
                1.0 - fastest / max(cfg.stationary_speed, 1e-6),
                f"peak_speed={fastest:.3f} < {cfg.stationary_speed}",
                hand_stats,
            )

        # --- body motions FIRST: a whole-body movement is a more specific explanation
        # --- than the hand movement it causes. -----------------------------
        # A hop genuinely moves the hand in the image, and a lean genuinely displaces
        # the hand relative to the shoulders. Checked after the swipes, both are read as
        # swipes: jumping looks like a fast downward hand movement, which would make
        # every jump also change hotbar slot.
        if BodyMotion.UPWARD_BODY_BURST in self.enabled and torso_stats is not None:
            reading = self._burst(torso_stats, up=True)
            if reading is not None:
                return reading
        if BodyMotion.DOWNWARD_BODY_DROP in self.enabled and torso_stats is not None:
            reading = self._burst(torso_stats, up=False)
            if reading is not None:
                return reading
        if lean_stats is not None:
            for motion, sign, name in (
                (BodyMotion.BODY_LEAN_LEFT, -1.0, "left"),
                (BodyMotion.BODY_LEAN_RIGHT, 1.0, "right"),
            ):
                if motion in self.enabled:
                    reading = self._lean(lean_stats, sign, name)
                    if reading is not None:
                        return reading
            if BodyMotion.BODY_LEAN_FORWARD in self.enabled and self._last_pose is not None:
                reading = self._lean_forward(self._last_pose)
                if reading is not None:
                    return reading

        # --- hand motions -------------------------------------------------
        if hand_stats is not None:
            if BodyMotion.PUNCH in self.enabled:
                depth = self._depth.stats()
                reading = self._punch(depth)
                if reading is not None:
                    return reading
            # A swipe down and a stab are the same trajectory shape, so STAB is gated
            # on the hand actually being a POINT. Without the gate, "swipe down to
            # change hotbar slot" would also start mining.
            if BodyMotion.STAB in self.enabled and self._pointing():
                reading = self._stab(hand_stats)
                if reading is not None:
                    return reading
            for motion, axis in (
                (BodyMotion.HAND_SWIPE_LEFT, "left"),
                (BodyMotion.HAND_SWIPE_RIGHT, "right"),
                (BodyMotion.HAND_SWIPE_UP, "up"),
                (BodyMotion.HAND_SWIPE_DOWN, "down"),
            ):
                if motion in self.enabled:
                    reading = self._swipe(hand_stats, motion, axis)
                    if reading is not None:
                        return reading

        if BodyMotion.RHYTHMIC_ARM_SWING in self.enabled and hand_stats is not None:
            reading = self._arm_swing(hand_stats)
            if reading is not None:
                return reading

        return MotionReading(
            BodyMotion.STATIONARY,
            0.0,
            f"movement present but no rule matched (peak {fastest:.2f})",
            hand_stats,
        )

    # -- individual rules -----------------------------------------------------

    def _pointing(self) -> bool:
        """"Is the hand a POINT right now?" Used to gate STAB.

        Accepts either a `HandReading` (which carries `.gesture`) or a bare gesture
        value, because the classifier is handed whichever the caller has.
        """
        g = self._last_gesture
        if g is None:
            return False
        name = getattr(getattr(g, "gesture", None), "value", None) or getattr(g, "value", None)
        return name == "POINT"

    def _tail_still(self, seconds: float = 0.35) -> bool:
        """Has the hand come to rest within the last `seconds` of the window?

        A deliberate swipe ends with the hand stopping. An arm swing never does. This is
        the "and still stationary afterwards" half of the stillness gate described in
        this module's docstring, and it is what stops the first half-cycle of every
        stride from being read as a swipe.
        """
        w = self._hand
        if len(w) < 3:
            return False
        pts = w.points()
        times = w.times()
        cutoff = times[-1] - seconds
        tail = pts[times >= cutoff]
        if len(tail) < 3:
            return False
        # Both axes. Checking only y would call a horizontal arm-swing "still" forever,
        # because its y range is zero by construction.
        spread = float(max(np.ptp(tail[:, 0]), np.ptp(tail[:, 1])))
        return spread < self.config.stationary_speed * seconds * 1.5
    def _punch(self, depth: MotionStats | None) -> MotionReading | None:
        """A forward thrust. Detected on z depth, not screen position.

        A punch toward the camera barely moves the hand in the image plane, so a
        screen-space rule misses it entirely; the hand grows and its z rises instead.
        """
        if depth is None:
            return None
        cfg = self.config
        forward = depth.net_dx
        speed = depth.peak_speed
        if forward < cfg.punch_depth * 0.5:
            return None
        score = min(
            _rising(forward, cfg.punch_depth * 0.5, cfg.punch_depth),
            _rising(speed, cfg.punch_speed * 0.4, cfg.punch_speed),
        )
        return MotionReading(
            BodyMotion.PUNCH,
            score,
            f"depth+={forward:.3f} peak={speed:.2f}",
            depth,
        )

    def _stab(self, hand: MotionStats) -> MotionReading | None:
        cfg = self.config
        if hand.net_dy < cfg.stab_drop * 0.5:
            return None
        # Deliberately generous. The window is one second wide and fills with the settle
        # that follows every stab, so a tight duration gate rejects the stab exactly
        # when it is most confident -- by the time the hand has stopped, the measured
        # window duration is dominated by stillness, not by the thrust.
        if hand.duration_s > cfg.swipe_max_duration_s * 4.0:
            return None
        score = min(
            _rising(hand.net_dy, cfg.stab_drop * 0.5, cfg.stab_drop),
            _rising(hand.straightness, 0.4, 0.8),
            _rising(hand.peak_speed, cfg.stab_speed * 0.4, cfg.stab_speed),
        )
        return MotionReading(
            BodyMotion.STAB, score, f"dy+={hand.net_dy:.3f} straight={hand.straightness:.2f}", hand
        )

    def _swipe(self, hand: MotionStats, motion: BodyMotion, axis: str) -> MotionReading | None:
        cfg = self.config
        # Direction gate on the net displacement.
        dx, dy = hand.net_dx, hand.net_dy
        signed = {"left": -dx, "right": dx, "up": -dy, "down": dy}[axis]
        if signed < cfg.swipe_displacement * 0.45:
            return None
        # A single sweep has no direction reversals; a walking arm-swing has several.
        # This is the direct test for "is this oscillation?", and unlike a round-trip
        # ratio it works from the first few samples rather than needing a full window.
        if hand.frequency_hz > 0.0:
            return None
        # ...and a swipe ends with the hand at rest. A stride's leading half has no
        # reversals yet, so the check above cannot see it; this one can.
        if not self._tail_still():
            return None
        # A swipe is quick. A slow drift across the frame is not a swipe.
        if hand.duration_s > cfg.swipe_max_duration_s * 2.5:
            return None
        score = min(
            _rising(signed, cfg.swipe_displacement * 0.45, cfg.swipe_displacement),
            # The band is [0.45x, 1.0x] of swipe_peak_speed. Deliberately *not* a simple
            # above/below test at the configured value: a hard threshold sits exactly
            # where the measurement noise is, and a reach is only ~6x slower than a
            # swipe, so the gate has to span that gap.
            _rising(hand.peak_speed, cfg.swipe_peak_speed * 0.45, cfg.swipe_peak_speed),
            _rising(hand.straightness, 0.45, 0.8),
            _clamp01(1.0 - (hand.duration_s - cfg.swipe_max_duration_s) / max(cfg.swipe_max_duration_s, 1e-6)),
        )
        return MotionReading(
            motion,
            score,
            f"{axis}={signed:.3f} peak={hand.peak_speed:.2f} "
            f"straight={hand.straightness:.2f} dur={hand.duration_s:.2f}s",
            hand,
        )

    def _lean(self, lean: MotionStats, sign: float, name: str) -> MotionReading | None:
        """Leaning is a held posture, not a flick.

        Judged on the net offset over the window with a generous speed gate: a real lean
        can be *reached* quickly (which is the point), so rejecting fast transitions
        rejects most genuine leans. What distinguishes a flick from a lean is that a
        flick returns to centre, which shows up as a low net offset -- so the offset is
        the primary term and speed only vetoes an absurd flick.
        """
        cfg = self.config
        value = lean.net_dx * sign
        if value < cfg.body_lean * 0.6:
            return None
        if lean.peak_speed > cfg.swipe_peak_speed * 6:
            return None
        return MotionReading(
            (BodyMotion.BODY_LEAN_LEFT if sign < 0 else BodyMotion.BODY_LEAN_RIGHT),
            _rising(value, cfg.body_lean * 0.6, cfg.body_lean),
            f"lean_{name}={value:.3f}",
            lean,
        )

    def _lean_forward(self, pose: PoseFeatures) -> MotionReading | None:
        cfg = self.config
        value = pose.lean_forward
        if abs(value) < cfg.body_lean * 0.5:
            return None
        return MotionReading(
            BodyMotion.BODY_LEAN_FORWARD,
            _rising(abs(value), cfg.body_lean * 0.5, cfg.body_lean),
            f"lean_forward={value:.3f}",
        )

    def _burst(self, torso: MotionStats, up: bool) -> MotionReading | None:
        cfg = self.config
        # y grows downward, so an upward hop is a *negative* net_dy.
        signed = -torso.net_dy if up else torso.net_dy
        if signed < cfg.body_burst * 0.5:
            return None
        return MotionReading(
            BodyMotion.UPWARD_BODY_BURST if up else BodyMotion.DOWNWARD_BODY_DROP,
            _rising(signed, cfg.body_burst * 0.5, cfg.body_burst),
            f"torso_{'up' if up else 'down'}={signed:.3f}",
            torso,
        )

    def _arm_swing(self, hand: MotionStats) -> MotionReading | None:
        cfg = self.config
        if hand.amplitude < cfg.arm_swing_amplitude:
            return None
        if not (cfg.arm_swing_min_hz <= hand.frequency_hz <= cfg.arm_swing_max_hz):
            return None
        # Round trips, not just frequency. A single excursion that decays (the tail of
        # a punch, a reach-and-stop) has path length ~= displacement and can easily
        # report a plausible 1-3 Hz from noise, so frequency alone produces phantom
        # walking. Genuine swinging goes out and comes back: path >= 2.5x displacement.
        round_trips = hand.path_length / max(hand.displacement, EPS)
        if round_trips < 2.5:
            return None
        return MotionReading(
            BodyMotion.RHYTHMIC_ARM_SWING,
            min(
                _rising(hand.amplitude, cfg.arm_swing_amplitude, cfg.arm_swing_amplitude * 3.0),
                _rising(hand.frequency_hz, cfg.arm_swing_min_hz, cfg.arm_swing_min_hz * 2.0),
                _clamp01((round_trips - 2.5) / 1.5),
            ),
            f"amplitude={hand.amplitude:.3f} freq={hand.frequency_hz:.2f}Hz "
            f"round_trips={round_trips:.2f}",
            hand,
        )


def walk_run_speed(stats: MotionStats | None, walk_threshold: float, run_threshold: float) -> float:
    """Map arm-swing cadence onto a forward speed in [-1, 1].

    Interpolates rather than thresholding so the speed is analogue: a swing just past
    the walk threshold gives a slow walk, and a hard one gives a run. masterplan Â§9.1
    makes both boundaries user-calibrated, which is why they are parameters.
    """
    if stats is None or stats.amplitude < 1e-6:
        return 0.0
    # Cadence and amplitude both contribute: sprinting is fast *and* wide.
    energy = stats.amplitude * max(stats.frequency_hz, 0.0)
    lo = walk_threshold * 1.0
    hi = max(run_threshold, lo + 1e-6)
    return _clamp01((energy - lo) / (hi - lo)) * 2.0 - 1.0 if energy > lo else 0.0


def dominant_axis(dx: float, dy: float) -> str:
    return "horizontal" if abs(dx) >= abs(dy) else "vertical"


def radians_to_degrees(rad: float) -> float:
    return math.degrees(rad)
