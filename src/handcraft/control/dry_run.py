"""Key-state tracking and the dry-run backend.

Two ideas carry most of the safety weight:

**Edge-only sending.** `KeyStateTracker` diffs consecutive `ActionFrame`s and yields
only the changes. A held movement key produces one `DOWN`, not thirty per second.
This is what stops a gesture from becoming a key-repeat storm, and it is shared by
both real backends rather than reimplemented in each.

**Dry run as the default.** `DryRunBackend` records what *would* have been sent. It is
the backend the tutorial runs on and the one every test uses, so the safety path is
exercised on every single run rather than only in Minecraft.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

from ..actions.semantic import ActionFrame
from ..vocab import SemanticAction

# Minecraft's default movement bindings. Configurable per backend; kept here as the
# single mapping from semantic action to key name so neither backend invents its own.
DEFAULT_KEYS: dict[str, str] = {
    "forward": "w",
    "back": "s",
    "left": "a",
    "right": "d",
    "jump": "space",
    "sneak": "leftshift",
    "sprint": "leftcontrol",
}

# A movement value at or below this counts as "not moving", so a tiny analog residue
# does not hold the key down.
DEAD = 0.15


@dataclass
class KeyEvent:
    key: str
    down: bool
    t: float = field(default_factory=time.time)
    reason: str = ""


@dataclass
class KeyState:
    """Current desired key levels."""

    keys: dict[str, bool] = field(default_factory=dict)
    _known: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        self.keys = dict.fromkeys(self._known, False)

    def prime(self, keys) -> None:
        """Declare the full key set so unseen keys read as up, not as a change."""
        self._known = frozenset(keys)
        for key in self._known:
            self.keys.setdefault(key, False)

    def set(self, key: str, down: bool) -> bool:
        """Returns True only on a real transition. Unknown keys start as up."""
        if self.keys.get(key, False) == down:
            return False
        self.keys[key] = down
        return True

    def pressed(self) -> list[str]:
        return [k for k, v in self.keys.items() if v]

    def snapshot(self) -> dict[str, bool]:
        return dict(self.keys)


class KeyStateTracker:
    """Diffs ActionFrames into edge-only key events plus one-shot actions."""

    def __init__(self, keys: dict[str, str] | None = None) -> None:
        self.keys = dict(keys or DEFAULT_KEYS)
        self.state = KeyState()
        self.state.prime(self.keys.values())
        self.events: deque[KeyEvent] = deque(maxlen=256)

    def reset(self) -> list[KeyEvent]:
        """Release everything held. Returns the events it had to send."""
        released = []
        for key, down in list(self.state.keys.items()):
            if down:
                released.append(KeyEvent(key=key, down=False, reason="release_all"))
        self.state = KeyState()
        self.state.prime(self.keys.values())
        self.events.extend(released)
        return released

    def update(self, frame: ActionFrame) -> list[KeyEvent]:
        out: list[KeyEvent] = []
        m = frame.movement

        desired = {
            self.keys["forward"]: m.forward > DEAD,
            self.keys["back"]: m.forward < -DEAD,
            self.keys["left"]: m.strafe < -DEAD,
            self.keys["right"]: m.strafe > DEAD,
            self.keys["jump"]: m.jump,
            self.keys["sneak"]: m.sneak,
            self.keys["sprint"]: m.sprint,
        }
        for key, down in desired.items():
            if self.state.set(key, down):
                ev = KeyEvent(key=key, down=down, reason="movement")
                out.append(ev)

        for action in frame.actions:
            if action in (SemanticAction.JUMP, SemanticAction.ATTACK_PRESS, SemanticAction.USE_PRESS):
                ev = KeyEvent(key=action.value.lower(), down=True, reason=action.value)
                out.append(ev)
            elif action in (SemanticAction.ATTACK_RELEASE, SemanticAction.USE_RELEASE):
                out.append(KeyEvent(key=action.value.lower(), down=False, reason=action.value))

        self.events.extend(out)
        return out


class DryRunBackend:
    """Records what would be sent. The default, and the tutorial's backend."""

    name = "dry_run"

    def __init__(self, log_fn: Callable[[str], None] | None = None, keep: int = 500) -> None:
        self.tracker = KeyStateTracker()
        self.log_fn = log_fn or (lambda _msg: None)
        self.applied: deque[ActionFrame] = deque(maxlen=keep)
        self.look_deltas: list[tuple[float, float]] = []
        self.clicks: list[str] = []
        self.hotbar: list[int] = []
        self.keypresses: list[str] = []
        self.releases = 0
        self._t0 = time.perf_counter()

    def apply(self, frame: ActionFrame) -> None:
        self.applied.append(frame)
        for ev in self.tracker.update(frame):
            self.log_fn(f"{'DOWN' if ev.down else 'UP  '} {ev.key:<10} {ev.reason}")
        if not frame.look.is_zero():
            self.look_deltas.append((frame.look.dyaw, frame.look.dpitch))
            self.log_fn(f"LOOK  dyaw={frame.look.dyaw:+.1f} dpitch={frame.look.dpitch:+.1f}")
        if frame.cursor is not None and frame.cursor.click:
            self.clicks.append(frame.cursor.click)
            self.log_fn(f"CLICK {frame.cursor.click} at ({frame.cursor.x:.2f},{frame.cursor.y:.2f})")
        if frame.hotbar_slot is not None:
            self.hotbar.append(frame.hotbar_slot)
            self.log_fn(f"HOTBAR slot {frame.hotbar_slot}")
        if frame.keypress:
            self.keypresses.append(frame.keypress)
            self.log_fn(f"KEY    {frame.keypress}")
        for action in frame.actions:
            if action not in (
                SemanticAction.JUMP,
                SemanticAction.ATTACK_PRESS,
                SemanticAction.USE_PRESS,
                SemanticAction.ATTACK_RELEASE,
                SemanticAction.USE_RELEASE,
            ):
                self.log_fn(f"ACTION {action.value}")

    def release_all(self) -> None:
        for ev in self.tracker.reset():
            self.log_fn(f"{'DOWN' if ev.down else 'UP  '} {ev.key:<10} release_all")
        self.releases += 1

    @property
    def latency_ms(self) -> float:
        return (time.perf_counter() - self._t0) * 1000.0 / max(len(self.applied), 1)

    def close(self) -> None:
        self.release_all()

    # -- assertions for tests and the tutorial -------------------------------

    @property
    def held_keys(self) -> list[str]:
        return sorted(self.tracker.state.pressed())

    def held_at(self, index: int) -> list[str]:
        if index >= len(self.applied):
            return []
        return sorted(
            k
            for k, v in self.tracker.state.keys.items()
            if v and k in _keys_of(self.applied[index])
        )

    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for ev in self.tracker.events:
            counts[ev.key] = counts.get(ev.key, 0) + 1
        return counts


def _keys_of(frame: ActionFrame) -> set[str]:
    m = frame.movement
    return {
        k
        for k, on in (
            ("w", m.forward > DEAD),
            ("s", m.forward < -DEAD),
            ("a", m.strafe < -DEAD),
            ("d", m.strafe > DEAD),
            ("space", m.jump),
            ("leftshift", m.sneak),
            ("leftcontrol", m.sprint),
        )
        if on
    }
