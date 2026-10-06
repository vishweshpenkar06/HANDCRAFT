"""Temporal reasoning: the layer that stops a gesture from firing 30 times a second.

Three mechanisms, each solving a different failure:

* **MajorityVote** -- a label must win a rolling window before it is accepted. Kills
  single-frame misdetections, which is the majority of false triggers.
* **Hysteresis** -- crossing into a state needs one threshold and staying there needs
  another. Without it, a value sitting exactly on a threshold chatters, and a chattering
  movement key means the player walks into a wall.
* **Cooldown** -- an action cannot re-fire for a configured period. Bounds the *rate*
  of an action regardless of how stable the gesture is.

Plus `DebouncedFlag` for momentary actions (jump, interact) and `StabilityTracker`
for hold-type actions, and the `GestureState` state machine from masterplan Â§8.6.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum


class GestureState(StrEnum):
    UNKNOWN = "unknown"
    CANDIDATE = "candidate"
    CONFIRMED = "confirmed"
    ACTIVE = "active"
    RELEASED = "released"


class PinchState(StrEnum):
    NO_PINCH = "no_pinch"
    CANDIDATE = "candidate"
    ACTIVE = "active"
    RELEASE = "release"


@dataclass
class MajorityVote:
    """Rolling-window majority with a stability requirement.

    Returns the winning label once it has held the window for `min_frames`.
    """

    window: int = 5
    min_frames: int = 3
    _history: deque[str] = field(default_factory=deque, init=False)

    def __post_init__(self) -> None:
        self._history = deque(maxlen=max(self.window, 1))

    def push(self, label: str) -> tuple[str, float]:
        self._history.append(label)
        if len(self._history) < self.min_frames:
            return "", 0.0
        counts: dict[str, int] = {}
        for item in self._history:
            counts[item] = counts.get(item, 0) + 1
        label, count = max(counts.items(), key=lambda kv: kv[1])
        share = count / len(self._history)
        return (label, share) if count >= self.min_frames else ("", 0.0)

    def reset(self) -> None:
        self._history.clear()


@dataclass
class Hysteresis:
    """Two thresholds for one value: activate at `on`, release at `off`.

    `on` must be further from rest than `off`, so a value parked at the boundary does
    not flip. Validated in __post_init__ rather than trusted.
    """

    on: float
    off: float
    higher_is_active: bool = True
    _state: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if self.higher_is_active and self.off > self.on:
            raise ValueError(f"hysteresis: off ({self.off}) must be <= on ({self.on})")
        if not self.higher_is_active and self.off < self.on:
            raise ValueError(f"hysteresis: off ({self.off}) must be >= on ({self.on})")

    @property
    def active(self) -> bool:
        return self._state

    def update(self, value: float) -> bool:
        if self.higher_is_active:
            if value >= self.on:
                self._state = True
            elif value <= self.off:
                self._state = False
        else:
            if value <= self.on:
                self._state = True
            elif value >= self.off:
                self._state = False
        return self._state

    def reset(self) -> None:
        self._state = False


@dataclass
class Cooldown:
    """Rate limiter. One instance per action, shared by every producer of that action."""

    interval_ms: int = 0
    _last_fire_ms: float | None = field(default=None, init=False)

    def ready(self, now_ms: float) -> bool:
        if self.interval_ms <= 0:
            return True
        if self._last_fire_ms is None:
            return True
        return (now_ms - self._last_fire_ms) >= self.interval_ms

    def fire(self, now_ms: float) -> bool:
        """Record a firing. Returns False (and does not record) if still cooling."""
        if not self.ready(now_ms):
            return False
        self._last_fire_ms = now_ms
        return True

    def remaining_ms(self, now_ms: float) -> float:
        if self._last_fire_ms is None or self.interval_ms <= 0:
            return 0.0
        return max(0.0, self.interval_ms - (now_ms - self._last_fire_ms))

    def reset(self) -> None:
        self._last_fire_ms = None


class CooldownBank:
    """All cooldowns in one place, so an action's rate limit is defined once."""

    def __init__(self, intervals: dict[str, int] | None = None) -> None:
        self._cooldowns: dict[str, Cooldown] = {
            name: Cooldown(ms) for name, ms in (intervals or {}).items()
        }

    def __getitem__(self, action: object) -> Cooldown:
        key = getattr(action, "value", str(action))
        if key not in self._cooldowns:
            self._cooldowns[key] = Cooldown(0)
        return self._cooldowns[key]

    def try_fire(self, action: object, now_ms: float) -> bool:
        return self[action].fire(now_ms)

    def ready(self, action: object, now_ms: float) -> bool:
        return self[action].ready(now_ms)

    def release_all(self) -> None:
        """Forget every firing time.

        Called by the SafetyManager on release-all: after an emergency stop the player
        is not expecting to have to wait out the remaining cooldown on jump.
        """
        for c in self._cooldowns.values():
            c.reset()


@dataclass
class DebouncedFlag:
    """Turns a condition into clean rising/falling edges.

    `active` goes True once the condition has held for `stable_ms`, and False once it
    has failed for `stable_ms`. This is the "hold both palms for a second" mechanic and
    every press/release pair.
    """

    stable_ms: int = 120
    _active: bool = field(default=False, init=False)
    _since_ms: float | None = field(default=None, init=False)
    _last_condition: bool = field(default=False, init=False)

    def update(self, condition: bool, now_ms: float) -> bool:
        """Advance the flag and return its **level**.

        The level, not an edge: it stays True for as long as the condition holds.
        `update_edge` is what you want for a one-shot action.
        """
        if condition != self._last_condition:
            self._last_condition = condition
            self._since_ms = now_ms
        if self._since_ms is None:
            self._since_ms = now_ms
        held_ms = now_ms - self._since_ms
        if not self._active and condition and held_ms >= self.stable_ms:
            self._active = True
        elif self._active and not condition and held_ms >= self.stable_ms:
            self._active = False
        return self._active

    def update_edge(self, condition: bool, now_ms: float) -> bool:
        """Return True only on the rising edge: once per hold, not once per frame.

        Using `update` for a one-shot action is a real bug: it returns the level, so a
        gesture held for two seconds re-fires every cooldown window. Holding both fists
        open and close the inventory repeatedly.
        """
        was_active = self._active
        level = self.update(condition, now_ms)
        return level and not was_active

    @property
    def active(self) -> bool:
        return self._active

    def release(self) -> None:
        self._active = False
        self._since_ms = None


@dataclass
class Stabilizer:
    """Converts a per-frame boolean into stable level + edges.

    Level output is what a movement key needs (`forward` held or not); the edges are
    what a discrete action needs (fire once on the rising edge, once on the falling).
    """

    hold_frames: int = 3
    release_frames: int = 3
    _on_count: int = 0
    _off_count: int = 0
    _level: bool = False
    _prev_level: bool = False

    def update(self, condition: bool) -> tuple[bool, bool, bool]:
        """Return (level, rising_edge, falling_edge)."""
        if condition:
            self._on_count += 1
            self._off_count = 0
        else:
            self._off_count += 1
            self._on_count = 0

        if not self._level and self._on_count >= self.hold_frames:
            self._level = True
        elif self._level and self._off_count >= self.release_frames:
            self._level = False

        rising = self._level and not self._prev_level
        falling = not self._level and self._prev_level
        self._prev_level = self._level
        return self._level, rising, falling

    @property
    def level(self) -> bool:
        return self._level

    def reset(self) -> None:
        self._on_count = self._off_count = 0
        self._level = self._prev_level = False


@dataclass
class PinchFSM:
    """masterplan Â§8.6's pinch state machine.

    Separate from Stabilizer because a pinch needs a *distance* input with its own
    enter/exit thresholds and its own release edge, and because the cursor's behaviour
    depends on the state, not just the boolean.
    """

    enter: float
    exit: float
    min_hold_ms: int = 120
    _state: PinchState = field(default=PinchState.NO_PINCH, init=False)
    _since_ms: float | None = field(default=None, init=False)

    def update(self, pinch_ratio: float, now_ms: float) -> PinchState:
        if self._state is PinchState.NO_PINCH:
            if pinch_ratio <= self.enter:
                self._since_ms = now_ms
                self._state = PinchState.CANDIDATE
        elif self._state is PinchState.CANDIDATE:
            if pinch_ratio > self.exit:
                self._state = PinchState.NO_PINCH
                self._since_ms = None
            else:
                # `self._since_ms or now_ms` looks like a safe default and is a trap:
                # a session starting at t=0 sets _since_ms = 0.0, which is falsy, so the
                # elapsed time is always measured from *now* and the pinch never becomes
                # ACTIVE. No click is ever emitted and nothing says why.
                since = now_ms if self._since_ms is None else self._since_ms
                if now_ms - since >= self.min_hold_ms:
                    self._state = PinchState.ACTIVE
        elif self._state is PinchState.ACTIVE:
            if pinch_ratio >= self.exit:
                self._state = PinchState.RELEASE
        else:  # RELEASE
            if pinch_ratio <= self.enter:
                self._state = PinchState.NO_PINCH
                self._since_ms = None
        return self._state

    @property
    def state(self) -> PinchState:
        return self._state

    @property
    def grabbed(self) -> bool:
        return self._state is PinchState.ACTIVE

    def reset(self) -> None:
        self._state = PinchState.NO_PINCH
        self._since_ms = None


@dataclass
class GestureStateMachine:
    """UNKNOWN -> CANDIDATE -> CONFIRMED -> ACTIVE -> RELEASED, per masterplan Â§8.6."""

    candidate: float = 0.60
    confirmed: float = 0.80
    min_hold_ms: int = 120
    _state: GestureState = field(default=GestureState.UNKNOWN, init=False)
    _label: str = field(default="", init=False)
    _since_ms: float | None = field(default=None, init=False)

    def update(self, label: str, confidence: float, now_ms: float) -> GestureState:
        if label != self._label:
            self._label = label
            self._since_ms = now_ms
            self._state = GestureState.CANDIDATE if label else GestureState.UNKNOWN
            return self._state

        held = now_ms - (self._since_ms if self._since_ms is not None else now_ms)
        if self._state is GestureState.CANDIDATE:
            if confidence < self.candidate:
                self._state = GestureState.UNKNOWN
                self._since_ms = None
            elif confidence >= self.confirmed:
                self._state = GestureState.CONFIRMED
        elif self._state is GestureState.CONFIRMED:
            if confidence < self.candidate:
                self._state = GestureState.UNKNOWN
                self._since_ms = None
            elif held >= self.min_hold_ms:
                self._state = GestureState.ACTIVE
        elif self._state is GestureState.ACTIVE:
            if confidence < self.candidate:
                self._state = GestureState.RELEASED
        elif self._state is GestureState.RELEASED:
            if confidence >= self.confirmed:
                self._state = GestureState.ACTIVE
            else:
                self._state = GestureState.UNKNOWN
                self._since_ms = None
        return self._state

    @property
    def state(self) -> GestureState:
        return self._state

    @property
    def label(self) -> str:
        return self._label

    @property
    def is_active(self) -> bool:
        return self._state is GestureState.ACTIVE

    def reset(self) -> None:
        self._state = GestureState.UNKNOWN
        self._label = ""
        self._since_ms = None


class Smoother:
    """Exponential moving average with an alpha, for scalar outputs.

    Named separately from the 1 EUR filter because an EMA has no speed adaptation: it
    is the right tool for a bounded scalar like a cursor fraction, where lag is
    acceptable and jitter is not.
    """

    __slots__ = ("alpha", "_value", "_primed")

    def __init__(self, alpha: float = 0.35) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self._value = 0.0
        self._primed = False

    def update(self, value: float) -> float:
        if not self._primed:
            self._value = value
            self._primed = True
        else:
            self._value = self.alpha * value + (1.0 - self.alpha) * self._value
        return self._value

    @property
    def value(self) -> float:
        return self._value

    def reset(self) -> None:
        self._primed = False
        self._value = 0.0
