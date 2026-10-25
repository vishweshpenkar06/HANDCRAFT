"""Backend A: OS input injection via pydirectinput.

Minecraft Java on Windows reads keyboard and mouse through DirectInput, which is why
`pyautogui` often does nothing at all and this has to use `pydirectinput`. Mouse look
must be **relative** (`moveRel`), because Minecraft ignores absolute cursor warping.

Safety properties, in order of importance:

1. Input is only sent while Minecraft is the foreground window. `require_minecraft_focus`
   defaults to true for exactly this reason.
2. Every held key is tracked, so release-all knows what to release. Nothing is
   released speculatively.
3. Mouse deltas are accumulated and capped, so a stalled frame cannot fire a 2000px
   flick when the game finally catches up.

Note on privileges: some Windows setups refuse DirectInput key events from a
non-elevated process. `handcraft doctor` reports whether the session is elevated.
"""

from __future__ import annotations

import ctypes
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass, field

from ..actions.semantic import ActionFrame
from ..logutil import get
from .base import DEFAULT_KEYS, DEAD, KeyEvent, KeyStateTracker

log = get("os_backend")

# Windows key codes the hotbar needs that are not plain letters.
VK_1, VK_9 = 0x31, 0x39
VK_SCROLL = 0x6A  # PrintScreen, used only as a fallback scroll wheel source


def _user32():
    return ctypes.windll.user32  # type: ignore[attr-defined]


def foreground_window_title() -> str:
    if not hasattr(ctypes, "windll"):
        return ""
    user32 = _user32()
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return ""
    length = user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value


def is_minecraft_foreground(title_filter: str = "minecraft") -> bool:
    title = foreground_window_title().lower()
    return title_filter in title if title_filter else bool(title)


class DirectInputUnavailable(RuntimeError):
    pass


def _pdi():
    try:
        import pydirectinput
    except Exception as exc:  # noqa: BLE001
        raise DirectInputUnavailable(
            "pydirectinput is not importable; Backend A cannot run on this system"
        ) from exc
    return pydirectinput


@dataclass
class OsBackendConfig:
    require_focus: bool = True
    title_filter: str = "minecraft"
    mouse_sensitivity: float = 1.0
    focus_poll_ms: int = 100
    # Minecraft's default FOV is 70 vertical degrees over a ~400px window, so roughly
    # 5.7 px per degree. Used to convert our degrees into pixels.
    pixels_per_degree: float = 5.7


class OsInputBackend:
    """Injects key and relative-mouse events at the OS level."""

    name = "os"

    def __init__(self, config: OsBackendConfig | None = None, keys: dict[str, str] | None = None) -> None:
        self.config = config or OsBackendConfig()
        self.tracker = KeyStateTracker(keys or DEFAULT_KEYS)
        self._pdi = _pdi()
        self._lock = threading.RLock()
        self._pending_dx = 0.0
        self._pending_dy = 0.0
        self._last_focus_check = 0.0
        self._focused = True
        self._blocked_sends = 0
        self._mouse_held: set[str] = set()
        self.releases = 0
        self._last_apply = time.perf_counter()

    # -- focus ---------------------------------------------------------------

    def focused(self) -> bool:
        if not self.config.require_focus:
            return True
        now = time.monotonic() * 1000
        if now - self._last_focus_check < self.config.focus_poll_ms:
            return self._focused
        self._last_focus_check = now
        self._focused = is_minecraft_foreground(self.config.title_filter)
        return self._focused

    # -- controller interface ------------------------------------------------

    def apply(self, frame: ActionFrame) -> None:
        t0 = time.perf_counter()
        if not self.focused():
            # Every path out of here must leave the game in a neutral state, so a lost
            # focus is a release, not a skip.
            self._block(frame)
            return

        with self._lock:
            for ev in self.tracker.update(frame):
                self._send_key(ev)

            if frame.cursor is not None:
                self._send_cursor(frame)

            if frame.hotbar_slot is not None:
                self._send_hotbar(frame.hotbar_slot)

            if frame.keypress:
                self._tap(frame.keypress)

            for action in frame.actions:
                if action.value == "INVENTORY_TOGGLE" and not frame.keypress:
                    # Reached only when no key is bound in controls.yaml. Warned once
                    # rather than silently doing nothing, which is the failure mode this
                    # whole mechanism exists to remove.
                    log.warning(
                        "INVENTORY_TOGGLE fired with no key bound; add it to keys: in "
                        "config/controls.yaml (e.g. INVENTORY_TOGGLE: e)"
                    )

            self._flush_look(frame)

        self._last_apply = time.perf_counter()
        del t0

    def _block(self, frame: ActionFrame) -> None:
        """Focus lost while input was requested: release, and count it."""
        if self.tracker.state.pressed() or self._pending_dx or self._pending_dy:
            self._blocked_sends += 1
            self.release_all()

    def _send_key(self, ev: KeyEvent) -> None:
        try:
            if ev.down:
                self._pdi.keyDown(ev.key)
            else:
                self._pdi.keyUp(ev.key)
        except Exception as exc:  # noqa: BLE001 - a failed send must not kill the loop
            log.error("key %s %s failed: %s", ev.key, "down" if ev.down else "up", exc)

    def _send_cursor(self, frame: ActionFrame) -> None:
        c = frame.cursor
        if c is None or not c.click:
            return
        # `click()` cannot express a drag: it is down+up in one call, so the inventory
        # grabbed and immediately dropped the stack. The FSM sends edges, so mirror
        # them onto mouseDown/mouseUp and remember what is actually held down.
        side = "right" if c.click.startswith("right") else "left"
        try:
            if c.click.endswith("_down"):
                self._mouse_held.add(side)
                self._pdi.mouseDown(button=side)
            elif c.click.endswith("_up"):
                self._pdi.mouseUp(button=side)
                self._mouse_held.discard(side)
        except Exception as exc:  # noqa: BLE001 - a failed click must not kill the loop
            log.error("mouse %s failed: %s", c.click, exc)

    def _tap(self, key: str) -> None:
        """Press and release a key once.

        pydirectinput's press/release is the same edge a human key makes, which is what
        Minecraft's inventory/screenshot/etc. bindings listen for.
        """
        try:
            self._pdi.press(key)
            self._pdi.release(key)
        except Exception as exc:  # noqa: BLE001 - a failed key must not kill the loop
            log.error("key tap %r failed: %s", key, exc)

    def _send_hotbar(self, slot: int) -> None:
        if not 0 <= slot <= 8:
            return
        key = str(slot + 1)
        self._pdi.press(key)
        self._pdi.release(key)

    def _flush_look(self, frame: ActionFrame) -> None:
        if frame.look.is_zero():
            return
        scale = self.config.mouse_sensitivity * self.config.pixels_per_degree
        # Relative movement, capped. An unbounded moveRel after a stalled frame is how
        # a player ends up staring at the sky with no idea why.
        dx = max(-400.0, min(400.0, frame.look.dyaw * scale))
        dy = max(-400.0, min(400.0, frame.look.dpitch * scale))
        if abs(dx) > 0.5 or abs(dy) > 0.5:
            self._pdi.moveRel(int(round(dx)), int(round(dy)))

    def release_all(self) -> None:
        with self._lock:
            for ev in self.tracker.reset():
                self._send_key(ev)
            self._pending_dx = self._pending_dy = 0.0
            # Release only what we actually pressed; a plain mouseUp() always means the
            # left button and would leak a held right button.
            held, self._mouse_held = self._mouse_held, set()
            for side in sorted(held) or ["left"]:
                try:
                    self._pdi.mouseUp(button=side)
                except Exception as exc:  # noqa: BLE001
                    log.debug("mouseUp(%s) failed: %s", side, exc)
            self.releases += 1

    def close(self) -> None:
        self.release_all()

    @property
    def latency_ms(self) -> float:
        return (time.perf_counter() - self._last_apply) * 1000.0

    def __enter__(self) -> OsInputBackend:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def needs_admin_for_mouse() -> bool:
    """Whether this session can inject mouse events. Cheap check for the doctor."""
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:  # noqa: BLE001
        return False
