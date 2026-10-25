"""Game state: the back-channel from the mod, and what the context does with it.

Backend B (the Fabric bridge) streams this over UDP. Backend A cannot, so it runs the
same class fed by a manual mode toggle -- which is why `GameContext` is a plain value
rather than a socket reader. masterplan §9.2 requires both paths to work.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from enum import StrEnum

from ..vocab import SemanticAction


class GuiState(StrEnum):
    CLOSED = "closed"
    INVENTORY = "inventory"
    CHEST = "chest"
    CRAFTING = "crafting"
    PAUSED = "paused"
    CHAT = "chat"
    UNKNOWN = "unknown"

    @property
    def blocks_movement(self) -> bool:
        return self is not GuiState.CLOSED


class HeldItem(StrEnum):
    """Coarse item class. Fine enough for the context rules, coarse enough to be
    robust to Minecraft's constantly-changing item ids."""

    NONE = "none"
    PICKAXE = "pickaxe"
    AXE = "axe"
    SHOVEL = "shovel"
    SWORD = "sword"
    FOOD = "food"
    BOW = "bow"
    BLOCK = "block"
    TOOL_OTHER = "tool_other"
    OTHER = "other"


# Substring matching, not an id table: Minecraft renames ids every version, and a
# context rule that breaks on a Minecraft update is worse than one that is slightly
# loose. "minecraft:diamond_pickaxe" contains "pickaxe"; a renamed item still does.
_ITEM_HINTS: tuple[tuple[str, HeldItem], ...] = (
    ("pickaxe", HeldItem.PICKAXE),
    ("axe", HeldItem.AXE),
    ("shovel", HeldItem.SHOVEL),
    ("sword", HeldItem.SWORD),
    ("bow", HeldItem.BOW),
    ("_cooked", HeldItem.FOOD),
    ("bread", HeldItem.FOOD),
    ("apple", HeldItem.FOOD),
    ("beef", HeldItem.FOOD),
    ("porkchop", HeldItem.FOOD),
    ("carrot", HeldItem.FOOD),
    ("melon", HeldItem.FOOD),
    ("block", HeldItem.BLOCK),
)

_MINING = frozenset({HeldItem.PICKAXE, HeldItem.AXE, HeldItem.SHOVEL})
_USABLE = frozenset({HeldItem.FOOD, HeldItem.BOW, HeldItem.BLOCK})


def classify_item(item_id: str | None) -> HeldItem:
    if not item_id:
        return HeldItem.NONE
    text = item_id.lower()
    if text in ("none", "minecraft:air", "air"):
        return HeldItem.NONE
    for hint, kind in _ITEM_HINTS:
        if hint in text:
            return kind
    if any(w in text for w in ("_shovel", "_hoe")):
        return HeldItem.TOOL_OTHER
    # Fallback is BLOCK, not OTHER. In Minecraft the overwhelming majority of held
    # items are blocks, and their ids ("minecraft:stone", "minecraft:dirt") contain no
    # marker word at all. Defaulting to OTHER here would make every context rule for
    # "am I holding a block?" wrong for the common case, and placing blocks is the single
    # most-used interaction.
    return HeldItem.BLOCK


def _target_position(pos: object) -> tuple[float, float, float]:
    """Target coordinates from either shape the mod may send.

    The Fabric mod serialises `target.pos` as `{x, y, z}`; older payloads and tests
    use `[x, y, z]`. An entity target has no position at all, so anything malformed
    degrades to the origin rather than raising in the receive thread.
    """
    if isinstance(pos, dict):
        vals = (pos.get("x"), pos.get("y"), pos.get("z"))
    elif isinstance(pos, (list, tuple)):
        vals = tuple(pos)[:3]
    else:
        return (0.0, 0.0, 0.0)
    try:
        out = tuple(float(v) for v in vals)
    except (TypeError, ValueError):
        return (0.0, 0.0, 0.0)
    return (out + (0.0, 0.0, 0.0))[:3]  # type: ignore[return-value]


@dataclass(frozen=True)
class Target:
    kind: str = ""  # "block" | "entity" | ""
    id: str = ""
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    distance: float = 0.0


@dataclass(frozen=True)
class GameState:
    """Raw state as reported by the mod. Immutable so a reader can never see a
    half-updated world."""

    gui_open: GuiState = GuiState.CLOSED
    held_id: str = ""
    held: HeldItem = HeldItem.NONE
    target: Target = field(default_factory=Target)
    health: float = 20.0
    in_water: bool = False
    on_ground: bool = True
    t: float = 0.0
    fresh: bool = False  # set by the receiver; False means the link is stale

    @staticmethod
    def from_packet(payload: dict) -> GameState:
        gui = str(payload.get("gui_open") or "closed").lower()
        try:
            gui_state = GuiState(gui)
        except ValueError:
            gui_state = GuiState.UNKNOWN
        held_id = str(payload.get("held") or "")
        tgt = payload.get("target") or {}
        x, y, z = _target_position(tgt.get("pos"))
        return GameState(
            gui_open=gui_state,
            held_id=held_id,
            held=classify_item(held_id),
            target=Target(
                kind=str(tgt.get("type") or ""),
                id=str(tgt.get("id") or ""),
                x=x,
                y=y,
                z=z,
            ),
            health=float(payload.get("health", 20.0)),
            in_water=bool(payload.get("in_water", False)),
            t=float(payload.get("t", time.time())),
            fresh=True,
        )

    def stale_after(self, seconds: float, now: float | None = None) -> GameState:
        now = time.time() if now is None else now
        return replace(self, fresh=now - self.t <= seconds)


@dataclass
class GameContext:
    """What a gesture means *right now*.

    Deliberately mutable and separate from GameState: the state is a value received
    from another process, the context is our own interpretation of it, and tests need
    to swap the context without touching the state.
    """

    state: GameState = field(default_factory=GameState)
    manual_gui: GuiState = GuiState.CLOSED
    manual_mode_gui: bool = False
    look_suspended: bool = False

    # -- derived views -------------------------------------------------------

    @property
    def gui_open(self) -> GuiState:
        """Backend B reports the real GUI; Backend A can only use the manual toggle."""
        if self.manual_mode_gui:
            return self.manual_gui
        return self.state.gui_open

    @property
    def held(self) -> HeldItem:
        return self.state.held

    @property
    def mining_tool(self) -> bool:
        return self.held in _MINING

    @property
    def aiming(self) -> bool:
        return self.state.target.kind in ("block", "entity")

    def vetoes(self, action: SemanticAction) -> bool:
        """Should this action be suppressed right now?

        Three rules, each from masterplan §9.2:
        * with a GUI open, look is suspended and use-attack become cursor work;
        * a bow is *drawn* by pulling back, not by attacking;
        * attacking with food in hand wastes the food.
        """
        if self.gui_open.blocks_movement:
            if action in (SemanticAction.USE_PRESS, SemanticAction.INVENTORY_TOGGLE):
                return False  # still allowed; the GUI decides what they mean
        if self.held is HeldItem.BOW and action is SemanticAction.USE_PRESS:
            return False  # bow draw is a use, handled by the context rule
        if self.held is HeldItem.FOOD and action is SemanticAction.ATTACK_PRESS:
            return True  # swinging at a tree while holding dinner
        return False

    def describe(self) -> str:
        return (
            f"gui={self.gui_open.value} held={self.held.value} "
            f"target={self.state.target.kind or '-'}:{self.state.target.id.split(':')[-1] or '-'} "
            f"hp={self.state.health:.0f} {'live' if self.state.fresh else 'stale'}"
        )


class ManualMode:
    """Backend A's stand-in for the mod's state channel.

    A toggle gesture flips between gameplay and GUI mode, because without the mod
    there is no way to know a screen opened.
    """

    def __init__(self) -> None:
        self.in_gui = False
        self._last_toggle = float("-inf")
        self.cooldown_s = 0.6

    def toggle(self, now: float) -> bool:
        if now - self._last_toggle < self.cooldown_s:
            return False
        self._last_toggle = now
        self.in_gui = not self.in_gui
        return True

    def apply(self, context: GameContext) -> GameContext:
        return replace(
            context, manual_gui=GuiState.INVENTORY if self.in_gui else GuiState.CLOSED
        )


@dataclass
class FatigueTracker:
    """masterplan §11.3: relax thresholds as the arm tires, and suggest breaks.

    Two honest caveats, both encoded rather than hidden:
    * this measures *sustained arm elevation*, which correlates with fatigue but is
      not a fatigue measurement;
    * relaxing a dead zone makes the cursor driftier, so the relaxation is capped.
    """

    raise_threshold: float = 0.9
    relax_per_minute: float = 0.02
    max_relax: float = 0.08
    break_after_s: float = 600.0
    min_deadzone: float = 0.02

    _raised_since: float | None = field(default=None, init=False)
    _total_raised_s: float = field(default=0.0, init=False)
    _current: float = field(default=0.0, init=False)

    def update(self, now: float, dt: float, arm_height: float | None) -> None:
        if arm_height is None:
            self._raised_since = None
            return
        if arm_height >= self.raise_threshold:
            if self._raised_since is None:
                self._raised_since = now
            self._total_raised_s += dt
        else:
            self._raised_since = None
        minutes = self._total_raised_s / 60.0
        self._current = min(self.max_relax, self.relax_per_minute * minutes)

    @property
    def relaxation(self) -> float:
        return self._current

    def adjusted_deadzone(self, base: float) -> float:
        return max(self.min_deadzone, base - self._current)

    @property
    def needs_break(self) -> bool:
        return self._total_raised_s >= self.break_after_s

    @property
    def raised_seconds(self) -> float:
        return self._total_raised_s

    def reset(self) -> None:
        self._raised_since = None
        self._total_raised_s = 0.0
        self._current = 0.0
