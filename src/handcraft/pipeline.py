"""The pipeline: Frame -> features -> recognition -> actions -> controller.

One object, one method per stage, all of them testable with a synthetic tracker. This
is the integration point that the integration tests exercise, and the thing that makes
"replay a session through the whole stack" a single call.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .actions.mapper import ActionMapper
from .actions.semantic import ActionFrame, Buttons, Cursor, LookDelta, Movement
from .config import Config
from .context.game_state import GameContext
from .control.base import MinecraftController
from .control.cursor import InventoryCursor
from .control.look import LookCalibration, LookController
from .control.safety import SafetyManager
from .features.engine import FeatureEngine
from .landmarks import Frame, Handedness, LandmarkStore
from .recognition.dynamic import MotionConfig, MotionClassifier
from .recognition.static import StaticClassifier
from .utils.perf import Metrics, Stopwatch
from .vocab import BodyMotion, HandGesture, SemanticAction

# Motions that already command something else. While one of these is confirmed, the
# hand is "busy" and must not also steer the camera.
LOOK_BLOCKING_MOTIONS = frozenset(
    {
        BodyMotion.PUNCH,
        BodyMotion.STAB,
        BodyMotion.RHYTHMIC_ARM_SWING,
        BodyMotion.HAND_SWIPE_LEFT,
        BodyMotion.HAND_SWIPE_RIGHT,
        BodyMotion.HAND_SWIPE_UP,
        BodyMotion.HAND_SWIPE_DOWN,
    }
)


@dataclass
class PipelineDecision:
    """Everything the pipeline decided this tick. The overlay and the log read this."""

    action: ActionFrame = field(default_factory=ActionFrame)
    static: dict[Handedness, object] = field(default_factory=dict)
    motion: object = None
    features: object = None
    reasons: list[str] = field(default_factory=list)
    latency_ms: float = 0.0


class Pipeline:
    """Owns the per-tick transformation. Stateless apart from the stages it wraps."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.metrics = Metrics()
        self.store = LandmarkStore(window_s=config.thresholds.temporal.window_frames / 30.0)
        self.features = FeatureEngine(config.thresholds)
        self.static = StaticClassifier(config.thresholds, config.gestures)
        th = config.thresholds
        self.motion = MotionClassifier(
            MotionConfig(
                window_s=th.temporal.window_frames / 30.0,
                stationary_speed=th.motion.stationary_speed,
                swipe_displacement=th.motion.swipe_displacement,
                swipe_peak_speed=th.motion.swipe_peak_speed,
                swipe_max_duration_s=th.motion.swipe_max_duration_s,
                punch_depth=th.motion.punch_depth,
                punch_speed=th.motion.punch_speed,
                stab_drop=th.motion.stab_drop,
                stab_speed=th.motion.stab_speed,
                body_lean=th.motion.body_lean,
                body_burst=th.motion.body_burst,
                arm_swing_amplitude=th.motion.arm_swing_amplitude,
                arm_swing_min_hz=th.motion.arm_swing_min_hz,
                arm_swing_max_hz=th.motion.arm_swing_max_hz,
            ),
            enabled=set(config.gestures.enabled_motions),
        )
        self.mapper = ActionMapper(config)
        self.context = GameContext()
        self.look_calibration = LookCalibration()
        self.look = LookController(config.controls.camera, self.look_calibration)
        self.cursor = InventoryCursor(th)
        self.safety: SafetyManager | None = None
        self._last_t = 0.0
        self._look_suspended = False
        self._hold_attack = False
        self._hold_use = False
        self._use_blocked = False
        self._attack_was = False
        self._attack_tap_until: float | None = None
        self._last_punch_t = -99.0
        # One thrust must not become several taps, and a tap must be long enough for
        # Minecraft to register a swing at all.
        self.punch_min_gap_s = 0.35
        self.punch_tap_s = 0.15

    def attach_safety(self, safety: SafetyManager) -> None:
        self.safety = safety

    def reset(self) -> None:
        self.store.clear()
        self.features.reset()
        self.motion.reset()
        self.mapper.reset()
        self.cursor.reset()
        self.look.reset()
        self._last_t = 0.0
        self._hold_attack = self._hold_use = False

    # -- one tick -------------------------------------------------------------

    def process(self, frame: Frame, frame_width: float = 1.0) -> PipelineDecision:
        sw = Stopwatch()
        now_ms = frame.t * 1000.0
        dt = frame.dt if frame.dt > 0 else (frame.t - self._last_t if self._last_t else 0.0)
        if dt <= 0:
            dt = 1.0 / self.config.controls.capture.fps
        self._last_t = frame.t

        self.store.push(frame)
        f = self.features.process(frame, frame_width=frame_width)
        sw.mark("capture_age")

        # --- static gestures ------------------------------------------------
        readings = {}
        for which, hf in f.hands.items():
            sample = frame.hands.get(which)
            if sample is None:
                continue
            readings[which] = self.static.classify(sample, hf, which)
        sw.mark("inference")

        primary = f.primary
        primary_reading = readings.get(primary)

        # --- motion ---------------------------------------------------------
        hand_point = f.hand_position(primary)
        window = self.features.active_hand_window
        self.motion.update(
            frame.t,
            list(window.points()[-1]) if len(window) else None,
            f.hand_depth(primary),
            f.pose,
            primary_reading,
        )
        motion = self.motion.classify()
        sw.mark("features")

        # --- actions --------------------------------------------------------
        actions: list[SemanticAction] = []
        reasons: list[str] = []

        if primary_reading is not None:
            mapped = self.mapper.from_static(primary_reading, self.context, now_ms, f)
            actions.extend(mapped.actions)
            reasons.extend(mapped.reasons)
        mapped = self.mapper.from_motion(motion, self.context, now_ms)
        actions.extend(mapped.actions)
        reasons.extend(mapped.reasons)

        both_palms = (
            len(readings) >= 2
            and all(
                r.gesture is HandGesture.OPEN_PALM and r.confidence >= self.config.thresholds.confidence.confirmed
                for r in readings.values()
            )
        )
        toggle = self.mapper.arm_toggle(both_palms, now_ms)
        if toggle is not None:
            actions.append(toggle)
            reasons.append("both palms held -> arm/disarm")

        # Two raised fists opens/closes the inventory. Gesture in, raw key out: the
        # binding lives in controls.yaml so the same code drives any key.
        if self.mapper.inventory_intent(readings, f, now_ms):
            actions.append(SemanticAction.INVENTORY_TOGGLE)
            reasons.append(
                f"both fists raised -> {self.mapper.key_for(SemanticAction.INVENTORY_TOGGLE) or SemanticAction.INVENTORY_TOGGLE.value}"
            )

        # Any action with a `keys:` binding becomes one key tap this tick. That is the
        # general escape hatch: a new gesture-to-key binding needs no backend change.
        keypress = ""
        for action in dict.fromkeys(actions):
            bound = self.mapper.key_for(action)
            if bound:
                keypress = bound
                break

        if SemanticAction.ESTOP in actions:
            return PipelineDecision(
                action=ActionFrame(estop=True, actions=tuple(actions)),
                static=readings,
                motion=motion,
                features=f,
                reasons=reasons,
                latency_ms=sw.total_ms,
            )

        # --- analog control -------------------------------------------------
        # With no hand in frame there is nothing to drive locomotion. Without this the
        # motion windows still hold the last arm swing, so the player keeps walking
        # after their hands leave the camera -- the SafetyManager releases, and the very
        # next frame presses W again.
        hand_tracked = primary in f.hands
        forward, strafe, sprint, sneak = (
            self.mapper.locomotion(f, motion, self.context) if hand_tracked else (0.0, 0.0, False, False)
        )

        gui_open = self.context.gui_open.blocks_movement
        look = LookDelta()
        cursor = None
        if gui_open:
            tip = f.hands[primary].tip if primary in f.hands else None
            pinch_ratio = f.hands[primary].pinch_ratio if primary in f.hands else None
            cursor = self.cursor.update(tip, pinch_ratio, now_ms, dt)
            # With a screen open the cursor and its pinch FSM own grab/drag/release
            # completely. Leaving the static PINCH -> CURSOR_GRAB binding in the action
            # list as well would emit it on every frame of the pinch, because a grab is
            # a level and the binding is not edge-detected.
            actions = [a for a in actions if a not in (SemanticAction.CURSOR_GRAB, SemanticAction.CURSOR_RELEASE)]
            reasons.append(f"gui open ({self.context.gui_open.value}) -> cursor")
        else:
            if primary in f.hands and primary_reading is not None:
                if primary_reading.gesture is HandGesture.FIST:
                    self.look.clutch(0.6)
                # One gesture, one control. Any motion that already means something
                # else (attack, hotbar, locomotion) must not also steer the camera: a
                # punch and an arm swing both move the hand enormously, and the
                # rate-based look controller would faithfully turn the camera 25 degrees
                # per frame at exactly the moment the player is aiming a swing or
                # starting to walk.
                busy = motion.motion in LOOK_BLOCKING_MOTIONS and motion.confidence >= 0.80
                point = f.hand_position(primary)
                if point is not None:
                    look = self.look.update(
                        point, dt, enabled=not self.look_suspended and not busy
                    )
                    if busy:
                        reasons.append(f"{motion.motion.value} -> look suppressed")

        # --- held buttons ---------------------------------------------------
        # masterplan Â§9.1: "punch = click; stab and hold = hold attack".
        #
        # So they are genuinely different things and must not share one code path. A
        # punch is a momentary tap: exactly one press edge and one release edge per
        # detected thrust, however many frames the thrust spans. A stab is a level:
        # held down until the hand moves away. Treating the punch as a level (or
        # appending a release whenever motion goes quiet) re-fires the edge on every
        # frame of the gesture, which is the "spamming attack" failure.
        stab_holding = hand_tracked and motion.motion is BodyMotion.STAB and motion.confidence >= 0.80
        if stab_holding:
            self._hold_attack = True
        elif motion.motion is not BodyMotion.STAB:
            self._hold_attack = False
        elif gui_open:
            self._hold_attack = False

        edges: list[SemanticAction] = []
        now_t = frame.t
        if (
            self._attack_tap_until is None
            and hand_tracked
            and motion.motion is BodyMotion.PUNCH
            and motion.confidence >= 0.80
        ):
            if now_t - self._last_punch_t >= self.punch_min_gap_s:
                self._last_punch_t = now_t
                self._attack_tap_until = now_t + self.punch_tap_s
        if self._attack_tap_until is not None and now_t >= self._attack_tap_until:
            self._attack_tap_until = None

        attack_now = self._hold_attack or self._attack_tap_until is not None
        if gui_open:
            # With a screen open the cursor owns clicks; a punch must not also swing at
            # the world behind the inventory (and cancel the drag in progress).
            attack_now = False
            self._hold_attack = False
            self._attack_tap_until = None
        if attack_now and not self._attack_was:
            edges.append(SemanticAction.ATTACK_PRESS)
        elif not attack_now and self._attack_was:
            edges.append(SemanticAction.ATTACK_RELEASE)

        use_wanted = hand_tracked and self.mapper.use_intent(primary_reading, self.context, f)
        if use_wanted and not self._hold_use:
            # Cooldown gates the press edge only; the level above is independent.
            if self.mapper.cooldowns.try_fire(SemanticAction.USE_PRESS, now_ms):
                edges.append(SemanticAction.USE_PRESS)
                self._use_blocked = True
            else:
                self._use_blocked = False
        elif not use_wanted and self._hold_use:
            edges.append(SemanticAction.USE_RELEASE)
        if use_wanted and self._hold_use and not self._use_blocked:
            # The gesture is still held but the cooldown swallowed the edge. Emit it as
            # soon as the cooldown expires, or a long hold silently does nothing.
            if self.mapper.cooldowns.try_fire(SemanticAction.USE_PRESS, now_ms):
                edges.append(SemanticAction.USE_PRESS)

        self._attack_was = attack_now
        self._hold_use = use_wanted

        # Only the edges belong in the action list; the rest are levels on the frame.
        edges = tuple(dict.fromkeys(edges))
        others = tuple(
            a
            for a in dict.fromkeys(actions)
            if a
            not in (
                SemanticAction.ATTACK_PRESS,
                SemanticAction.ATTACK_RELEASE,
                SemanticAction.USE_PRESS,
                SemanticAction.USE_RELEASE,
                SemanticAction.JUMP,
            )
        )

        action_frame = ActionFrame(
            movement=Movement(
                forward=forward,
                strafe=strafe,
                sprint=sprint,
                sneak=sneak,
                jump=SemanticAction.JUMP in actions,
            ),
            look=look,
            buttons=Buttons(attack=attack_now, use=self._hold_use),
            cursor=cursor,
            actions=others + edges,
            keypress=keypress,
        )
        sw.mark("action")

        self.metrics.record_tick(sw)
        self.metrics.count("frames")
        for a in action_frame.actions:
            self.metrics.count(f"action:{a.value}")

        return PipelineDecision(
            action=action_frame,
            static=readings,
            motion=motion,
            features=f,
            reasons=reasons,
            latency_ms=sw.total_ms,
        )

    # -- controller dispatch --------------------------------------------------

    def dispatch(
        self, decision: PipelineDecision, controller: MinecraftController
    ) -> None:
        """The one place input is allowed to leave the process."""
        sw = Stopwatch()
        if self.safety is not None:
            # Arming is a command, not input: handle it before the gate, or a disarmed
            # system could never be armed by the gesture that is supposed to arm it.
            actions = decision.action.actions
            if SemanticAction.ESTOP in actions:
                self.safety.emergency_stop("estop action")
            if SemanticAction.ARM_TOGGLE in actions:
                self.safety.toggle()
            if not self.safety.should_input():
                controller.release_all()
                sw.mark("send")
                self.metrics.record_tick(sw)
                return
            # Backend B has its own dead-man switch; it must be told we are armed again
            # after any release-all, or it stays deaf for the rest of the session.
            engage = getattr(controller, "engage", None)
            if engage is not None:
                engage(True)
        controller.apply(decision.action)
        sw.mark("send")
        self.metrics.record_tick(sw)

    # -- state used by calibration -------------------------------------------

    @property
    def look_suspended(self) -> bool:
        return self._look_suspended

    @look_suspended.setter
    def look_suspended(self, value: bool) -> None:
        self._look_suspended = bool(value)

    def neutral_pose(self):
        f = self.store.last
        return None if f is None or f.pose is None else np.asarray(f.pose.landmarks, dtype=np.float64)

    def summary(self) -> str:
        if self.store.last is None:
            return "no frames yet"
        f = self.store.last
        parts = [f"hands={sorted(h.value for h in f.hands) or '-'}"]
        if f.pose is not None:
            parts.append("pose=yes")
        d = self.store
        parts.append(f"right_missing={d.seconds_since_hand(Handedness.RIGHT):.2f}s")
        return "  ".join(parts)


def run_session(pipeline: Pipeline, frames, controller: MinecraftController, frame_width: float = 1.0):
    """Feed a session through the whole stack. Used by replay, tests and the demo."""
    decisions = []
    for frame in frames:
        d = pipeline.process(frame, frame_width=frame_width)
        pipeline.dispatch(d, controller)
        decisions.append(d)
    return decisions
