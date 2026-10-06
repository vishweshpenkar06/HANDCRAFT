"""Semantic actions: the only thing recognition is allowed to emit.

The architecture rule is that recognition never touches the OS or the network, so
this layer produces plain data. `control/` is the only package allowed to turn these
into real input, and the type system makes that boundary obvious.

An `ActionFrame` is the complete desired input state for one tick. Controllers
translate it into key states; because it is a *state* and not a stream of events,
sending it is idempotent, which is what makes "only send on change" easy rather than
something each backend has to reinvent.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from ..vocab import SemanticAction


@dataclass(frozen=True)
class Movement:
    """Desired locomotion. Values are -1..1 analog; the controller quantises."""

    forward: float = 0.0
    strafe: float = 0.0
    sprint: bool = False
    sneak: bool = False
    jump: bool = False

    def is_idle(self) -> bool:
        return (
            abs(self.forward) < 1e-3
            and abs(self.strafe) < 1e-3
            and not self.sprint
            and not self.sneak
            and not self.jump
        )


@dataclass(frozen=True)
class LookDelta:
    """Relative camera rotation for this tick, in degrees."""

    dyaw: float = 0.0
    dpitch: float = 0.0

    def is_zero(self) -> bool:
        return abs(self.dyaw) < 1e-3 and abs(self.dpitch) < 1e-3


@dataclass(frozen=True)
class Buttons:
    attack: bool = False
    use: bool = False

    def is_idle(self) -> bool:
        return not self.attack and not self.use


@dataclass(frozen=True)
class Cursor:
    """Virtual mouse position as a fraction of the GUI, plus a click edge.

    `click` is an edge, not a level: a left click must fire once per pinch, not hold
    the button down for as long as the pinch lasts.
    """

    x: float = 0.5
    y: float = 0.5
    click: str = ""  # "" | "left_down" | "left_up" | "right_down"
    grabbed: bool = False

    def moved_to(self, x: float, y: float) -> Cursor:
        return replace(self, x=max(0.0, min(1.0, x)), y=max(0.0, min(1.0, y)))


@dataclass(frozen=True)
class ActionFrame:
    """Everything the controller needs for one tick. Immutable."""

    movement: Movement = field(default_factory=Movement)
    look: LookDelta = field(default_factory=LookDelta)
    buttons: Buttons = field(default_factory=Buttons)
    cursor: Cursor | None = None
    hotbar_slot: int | None = None
    actions: tuple[SemanticAction, ...] = ()
    # A raw key to tap once this tick, resolved from `controls.yaml` `keys:`. Empty on
    # almost every frame: it is an *edge*, so a held gesture produces one press, not one
    # per frame. This is what lets any gesture drive any key with no new code.
    keypress: str = ""
    estop: bool = False

    @property
    def wants_input(self) -> bool:
        """Is anything requested at all? Used by backends to skip idle frames."""
        return bool(
            self.actions
            or not self.movement.is_idle()
            or not self.look.is_zero()
            or not self.buttons.is_idle()
            or (self.cursor is not None and (self.cursor.click or self.cursor.grabbed))
            or self.hotbar_slot is not None
            or self.keypress
            or self.estop
        )

    def with_keypress(self, key: str) -> ActionFrame:
        return replace(self, keypress=key)

    def with_movement(self, **kw) -> ActionFrame:
        return replace(self, movement=replace(self.movement, **kw))

    def with_look(self, **kw) -> ActionFrame:
        return replace(self, look=replace(self.look, **kw))

    def with_buttons(self, **kw) -> ActionFrame:
        return replace(self, buttons=replace(self.buttons, **kw))

    def with_cursor(self, cursor: Cursor | None) -> ActionFrame:
        return replace(self, cursor=cursor)

    def merged(self, *others: ActionFrame) -> ActionFrame:
        """Combine frames; later frames win on scalars, actions concatenate."""
        out = self
        for other in others:
            if other.movement is not out.movement:
                out = out.with_movement(
                    forward=other.movement.forward,
                    strafe=other.movement.strafe,
                    sprint=other.movement.sprint,
                    sneak=other.movement.sneak,
                    jump=other.movement.jump,
                )
            if not other.look.is_zero():
                out = out.with_look(dyaw=other.look.dyaw, dpitch=other.look.dpitch)
            if not other.buttons.is_idle():
                out = out.with_buttons(attack=other.buttons.attack, use=other.buttons.use)
            if other.cursor is not None:
                out = out.with_cursor(other.cursor)
            if other.hotbar_slot is not None:
                out = replace(out, hotbar_slot=other.hotbar_slot)
            if other.actions:
                out = replace(out, actions=out.actions + other.actions)
        return out


NEUTRAL = ActionFrame()


@dataclass
class Event:
    """A discrete thing that happened, for the log and the overlay."""

    t: float
    action: SemanticAction
    source: str = ""
    confidence: float = 0.0
    latency_ms: float = 0.0
