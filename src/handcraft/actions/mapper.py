"""Gesture + context -> semantic action.

This is the only place that decides what a gesture *means*. Keeping the decision in
one function (rather than scattering it through the recognisers) is what makes
masterplan Â§9.2's context-aware behaviour testable: swap the context, and the same
gesture produces a different action.

Two hard rules from the spec:
* recognition emits semantic actions only, never key names;
* the mapping is YAML-driven (`controls.yaml`), never hard-coded.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..config import Config, Controls
from ..context.game_state import GameContext, GuiState, HeldItem
from ..features.engine import FrameFeatures
from ..landmarks import Handedness
from ..recognition.dynamic import MotionReading, walk_run_speed
from ..recognition.static import HandReading
from ..temporal.engine import CooldownBank, DebouncedFlag, Stabilizer
from ..vocab import BodyMotion, HandGesture, SemanticAction


@dataclass
class MappingResult:
    actions: tuple[SemanticAction, ...]
    reasons: tuple[str, ...] = ()


# How far above the shoulder line, in shoulder widths, a hand must be to count as
# "raised" for use/place. masterplan §9.1: "raised right hand held N frames".
RAISED_HAND_Y = -0.5

# Actions whose press edge the pipeline owns end-to-end, cooldown included.
#
# The mapper must not fire these: it would consume the cooldown and then the pipeline
# would find it already spent, so the edge never fires at all. `use_intent` exposes the
# level; the pipeline turns it into an edge.
PIPELINE_OWNED = frozenset({SemanticAction.USE_PRESS})

SWIPE_MOTIONS = frozenset(
    {
        BodyMotion.HAND_SWIPE_LEFT,
        BodyMotion.HAND_SWIPE_RIGHT,
        BodyMotion.HAND_SWIPE_UP,
        BodyMotion.HAND_SWIPE_DOWN,
    }
)


class ActionMapper:
    """Turns confirmed gestures into semantic actions, respecting context."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.controls: Controls = config.controls
        self.cooldowns = CooldownBank(
            {a.value: ms for a, ms in config.cooldowns.items()}
        )
        # Movement keys are level-driven and need stability, not edges.
        self._forward = Stabilizer(hold_frames=2, release_frames=4)
        self._sprint = Stabilizer(hold_frames=4, release_frames=6)
        self._sneak = HysteresisSneak(config)
        self._jump_flag = DebouncedFlag(stable_ms=80)
        self._arm_flag = DebouncedFlag(stable_ms=1000)
        # Two raised fists is a deliberate, slightly awkward pose, so it does not need a
        # long hold -- but it must still be debounced and cooled down, or a held double
        # fist opens and closes the inventory every cooldown window.
        self._inventory_flag = DebouncedFlag(stable_ms=250)
        self.inventory_cooldown_ms = 700
        # One swipe, one action. The classifier keeps reporting the same swipe for as
        # long as the trajectory satisfies it (~0.7s including the settle), so a plain
        # per-action cooldown would still fire three hotbar changes for one gesture.
        self._last_swipe_at: dict[str, float] = {}
        self.swipe_refractory_s = 1.0

    def _swipe_ready(self, motion: BodyMotion, now_s: float) -> bool:
        last = self._last_swipe_at.get(motion.value)
        if last is not None and now_s - last < self.swipe_refractory_s:
            return False
        self._last_swipe_at[motion.value] = now_s
        return True

    # -- discrete gesture bindings -------------------------------------------

    def _bindings_for(
        self, gesture: HandGesture, hand: str, context: GameContext, features=None
    ) -> list[SemanticAction]:
        """Bindings that apply to this gesture, in YAML order.

        `context` can veto a binding: masterplan Â§9.2 says the meaning of a gesture
        depends on what the player is holding and whether a GUI is open.
        """
        out = []
        for b in self.controls.gestures:
            if b.gesture is not gesture or not b.enabled:
                continue
            if b.hand not in (hand, "either", "both"):
                continue
            if context.vetoes(b.action):
                continue
            if b.action is SemanticAction.USE_PRESS and not self._hand_raised(features):
                # masterplan Â§9.1 binds "use/place" to a *raised* open hand, not to an
                # open hand at rest. Without the elevation gate, resting with your palm
                # open places blocks continuously -- which is exactly what the
                # false-trigger suite for "stretching" and "staring at the monitor"
                # catches.
                continue
            if b.action in (SemanticAction.CURSOR_GRAB, SemanticAction.CURSOR_RELEASE):
                # Grabbing only means something inside a GUI. With no screen open there
                # is nothing to grab, and firing anyway turns an idle pinch into a
                # phantom drag.
                if not context.gui_open.blocks_movement:
                    continue
            out.append(b.action)
        return out

    @staticmethod
    def _hand_raised(features) -> bool:
        """Is a hand above the shoulder line? Body-relative, threshold in shoulder widths.

        Must use the *body-relative* hand position, not the wrist-relative normalised
        landmarks: in those the wrist is the origin by construction, so its y is always
        exactly 0 and every hand measures as "not raised".
        """
        if features is None or features.pose is None or not features.pose.visible:
            return False
        for which in (Handedness.RIGHT, Handedness.LEFT):
            position = features.hand_position(which)
            if position is None:
                continue
            # y grows downward in image space, so above the shoulders is negative.
            if position[1] < RAISED_HAND_Y:
                return True
        return False

    def from_static(
        self,
        reading: HandReading,
        context: GameContext,
        now_ms: float,
        features=None,
    ) -> MappingResult:
        actions: list[SemanticAction] = []
        reasons: list[str] = []

        if reading.gesture is HandGesture.UNKNOWN or reading.confidence <= 0:
            return MappingResult((), ())

        for action in self._bindings_for(reading.gesture, str(reading.hand), context, features):
            if action in PIPELINE_OWNED:
                reasons.append(f"{reading.gesture.value}: {action.value} (pipeline-owned edge)")
                continue
            if self.cooldowns.ready(action, now_ms):
                if self.cooldowns.try_fire(action, now_ms):
                    actions.append(action)
                    reasons.append(f"{reading.gesture.value}@{reading.confidence:.2f}")
            else:
                reasons.append(f"{action.value} cooling down")

        # A pinch that ends must always release, whatever the cooldown thinks. If this
        # is skipped the player is left holding a dragged stack they cannot let go of.
        if context.gui_open is not GuiState.CLOSED and reading.gesture is not HandGesture.PINCH:
            if SemanticAction.CURSOR_RELEASE in actions:
                actions.remove(SemanticAction.CURSOR_RELEASE)
        return MappingResult(tuple(actions), tuple(reasons))

    def key_for(self, action: SemanticAction) -> str:
        """Raw key name bound to `action` in `controls.yaml`, or "" if unbound."""
        return self.controls.keys.get(action, "")

    def both_hands_raised(
        self, readings: dict, features=None, require: HandGesture = HandGesture.FIST
    ) -> bool:
        """Both hands showing `require` and both above the shoulder line.

        This is masterplan §9.1's "both palms up and lift" -- the inventory gesture. Two
        conditions, because one alone is useless: two open palms resting at your sides is
        the most common pose there is, and one raised hand plus one at rest is just a
        wave.
        """
        wanted = Handedness.RIGHT in readings and Handedness.LEFT in readings
        if not wanted:
            return False
        for which in (Handedness.RIGHT, Handedness.LEFT):
            reading = readings[which]
            if reading.gesture is not require or reading.confidence < 0.80:
                return False
            position = features.hand_position(which) if features is not None else None
            if position is None or position[1] >= RAISED_HAND_Y:
                return False
        return True

    def inventory_intent(self, readings: dict, features, now_ms: float) -> bool:
        """Rising edge of "both fists raised" -- the inventory open/close gesture."""
        pose = self.both_hands_raised(readings, features, HandGesture.FIST)
        if not self._inventory_flag.update_edge(pose, now_ms):
            return False
        if not self.cooldowns.try_fire(SemanticAction.INVENTORY_TOGGLE, now_ms):
            return False
        return True

    def use_intent(
        self, reading: HandReading | None, context: GameContext, features=None
    ) -> bool:
        """Is "use/place" wanted right now? Deliberately cooldown-free.

        The cooldown limits how often an *event* fires; it must not limit whether a
        *level* is true. Deriving the level from the cooldown-gated action list means a
        held gesture turns on and off with the cooldown window, and the pipeline emits a
        fresh press edge every time it comes back.
        """
        if reading is None or reading.gesture is HandGesture.UNKNOWN:
            return False
        if context.gui_open.blocks_movement:
            return False
        for b in self.controls.gestures:
            if b.action is not SemanticAction.USE_PRESS or not b.enabled:
                continue
            if b.gesture is not reading.gesture:
                continue
            if b.hand not in (str(reading.hand), "either", "both"):
                continue
            if context.vetoes(b.action):
                return False
            if self._hand_raised(features):
                return True
        return False

    def from_motion(
        self, reading: MotionReading, context: GameContext, now_ms: float
    ) -> MappingResult:
        if reading.motion is BodyMotion.STATIONARY or reading.confidence <= 0:
            return MappingResult((), ())

        actions: list[SemanticAction] = []
        reasons: list[str] = []
        now_s = now_ms / 1000.0

        # A gesture already busy commanding something else must not also act. A swipe
        # that is changing hotbar slot is not also an attack.
        if reading.motion in SWIPE_MOTIONS and not self._swipe_ready(reading.motion, now_s):
            return MappingResult((), ("swipe refractory",))

        # Punch is context-sensitive: with a tool it mines, empty-handed it swings.
        if reading.motion is BodyMotion.PUNCH:
            if context.held is HeldItem.PICKAXE:
                actions.append(SemanticAction.ATTACK_PRESS)
                reasons.append("punch with pickaxe -> hold attack")
            else:
                actions.append(SemanticAction.ATTACK_PRESS)
                reasons.append("punch -> attack")
        elif reading.motion is BodyMotion.STAB:
            if context.held in (HeldItem.PICKAXE, HeldItem.AXE, HeldItem.SHOVEL):
                actions.append(SemanticAction.ATTACK_PRESS)
                reasons.append("stab with tool -> hold attack")
            else:
                actions.append(SemanticAction.USE_PRESS)
                reasons.append("stab -> use")
        elif reading.motion is BodyMotion.UPWARD_BODY_BURST:
            if self.cooldowns.try_fire(SemanticAction.JUMP, now_ms):
                actions.append(SemanticAction.JUMP)
                reasons.append("body burst -> jump")
        elif reading.motion is BodyMotion.DOWNWARD_BODY_DROP:
            if self.cooldowns.try_fire(SemanticAction.JUMP, now_ms):
                actions.append(SemanticAction.JUMP)
                reasons.append("body drop -> jump (alternate)")
        elif reading.motion is BodyMotion.HAND_SWIPE_LEFT:
            if self.cooldowns.try_fire(SemanticAction.HOTBAR_PREV, now_ms):
                actions.append(SemanticAction.HOTBAR_PREV)
                reasons.append("swipe left -> previous slot")
        elif reading.motion is BodyMotion.HAND_SWIPE_RIGHT:
            if self.cooldowns.try_fire(SemanticAction.HOTBAR_NEXT, now_ms):
                actions.append(SemanticAction.HOTBAR_NEXT)
                reasons.append("swipe right -> next slot")

        return MappingResult(tuple(actions), tuple(reasons))

    # -- continuous (analog) control -----------------------------------------

    def locomotion(
        self, features: FrameFeatures, reading: MotionReading, context: GameContext
    ) -> tuple[float, float, bool, bool]:
        """(forward, strafe, sprint, sneak) for this tick.

        While a GUI is open, locomotion is suppressed: masterplan Â§9.2 says the hand
        drives the cursor instead, and a player moving while trying to click an item
        is a bug, not a feature.
        """
        if context.gui_open is not GuiState.CLOSED:
            return 0.0, 0.0, False, False

        forward = 0.0
        if reading.motion is BodyMotion.RHYTHMIC_ARM_SWING:
            forward = walk_run_speed(
                reading.stats,
                self.config.thresholds.motion.walk_threshold,
                self.config.thresholds.motion.run_threshold,
            )

        strafe = 0.0
        if reading.motion is BodyMotion.BODY_LEAN_LEFT:
            strafe = -1.0
        elif reading.motion is BodyMotion.BODY_LEAN_RIGHT:
            strafe = 1.0
        elif reading.motion is BodyMotion.BODY_LEAN_FORWARD:
            forward = max(forward, 0.85)

        _, _, sprint = self._sprint.update(
            reading.motion is BodyMotion.RHYTHMIC_ARM_SWING and forward > 0.45
        )
        sneak = self._sneak.update(features)
        return forward, strafe, sprint, sneak

    def arm_toggle(self, both_palms: bool, now_ms: float) -> SemanticAction | None:
        """Hold both open palms for a second to arm or disarm."""
        if self._arm_flag.update_edge(both_palms, now_ms):
            return SemanticAction.ARM_TOGGLE
        return None

    def reset(self) -> None:
        """Forget every level, edge and cooldown.

        Called when the pipeline resets (new session, after a stop): leaving the
        stabilisers latched would make the next frame fire a release edge for a key
        that was never pressed in this session.
        """
        self.cooldowns.release_all()
        self._forward.reset()
        self._sprint.reset()
        self._sneak.reset()
        for flag in (self._jump_flag, self._arm_flag, self._inventory_flag):
            flag.release()
        self._last_swipe_at.clear()


class HysteresisSneak:
    """Crouch from torso height, with a wider release band than activate band.

    Without the gap, a user hovering at exactly crouch height flickers between
    sneaking and standing, which in Minecraft means sprinting into a wall every few
    seconds.
    """

    def __init__(self, config: Config) -> None:
        crouch = config.thresholds.crouch
        self.activate = crouch.crouch_activate
        self.release = crouch.crouch_release
        self._active = False

    def update(self, features: FrameFeatures) -> bool:
        if features.pose is None or not features.pose.visible:
            return self._active
        drop = features.pose.torso_drop
        if not self._active and drop >= self.activate:
            self._active = True
        elif self._active and drop <= self.release:
            self._active = False
        return self._active

    @property
    def active(self) -> bool:
        return self._active

    def reset(self) -> None:
        self._active = False
