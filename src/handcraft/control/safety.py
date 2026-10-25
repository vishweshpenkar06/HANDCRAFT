"""Controller interface, backend selection, and the SafetyManager that owns release-all.

masterplan Â§5 and Â§16.5: one SafetyManager, and it exists *before* any real Minecraft
test. Everything that could leave a key stuck goes through it:

* the emergency hotkey
* tracking loss (movement released, cursor frozen, buttons released)
* window focus loss (Backend A only -- the mod bridge does not care about focus)
* any unhandled exception in the pipeline
* atexit, and SIGINT/SIGTERM

`arm()` is deliberately a separate call. Control starts disarmed, so a bug that starts
the pipeline cannot start sending input.
"""

from __future__ import annotations

import atexit
import signal
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum

from ..actions.semantic import ActionFrame
from ..config import Config
from ..logutil import get
from ..vocab import Backend, SemanticAction

log = get("safety")


class SafetyReason(StrEnum):
    EMERGENCY_HOTKEY = "emergency_hotkey"
    TRACKING_LOSS = "tracking_loss"
    POSE_LOSS = "pose_loss"
    HAND_LOSS = "hand_loss"
    FOCUS_LOSS = "focus_loss"
    CAMERA_FAILURE = "camera_failure"
    EXCEPTION = "exception"
    EXIT = "exit"
    MOD_DEADMAN = "mod_deadman"
    USER_DISARM = "user_disarm"
    CONTEXT_SWITCH = "context_switch"


class ArmState(StrEnum):
    DISARMED = "disarmed"
    ARMED = "armed"
    TRIPPED = "tripped"


class MinecraftController(ABC):
    """The one interface `control/` implements and nothing above it knows about."""

    name: str = "abstract"

    @abstractmethod
    def apply(self, frame: ActionFrame) -> None:
        """Send one tick's desired state. Must be idempotent."""

    @abstractmethod
    def release_all(self) -> None:
        """Release every held input. Must be safe to call repeatedly."""

    def engage(self, armed: bool) -> None:
        """Arm or disarm the backend itself, if it has its own dead-man switch.

        Backend A has none -- it is gated by `SafetyManager.should_input` alone -- so
        the default is a no-op. Backend B must be told explicitly, or the mod keeps
        ignoring input after the first release-all.
        """

    def close(self) -> None:
        self.release_all()

    @property
    def latency_ms(self) -> float:
        return 0.0

    def __enter__(self):
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


@dataclass
class SafetyEvent:
    t: float
    reason: SafetyReason
    detail: str = ""


class SafetyManager:
    """Owns the armed state and the single release-all path.

    `should_input()` is the gate every backend calls before sending anything. Making
    it a method on one object -- rather than a flag each backend reads -- means there
    is exactly one place where "are we allowed to send input" is answered.
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self._armed = config.controls.safety.start_armed
        self._lock = threading.RLock()
        self._hand_ok_since: float | None = None
        self._pose_ok_since: float | None = None
        self._controllers: list[MinecraftController] = []
        self._trip_latched = False
        self._installed = False
        self._hotkey_listener = None
        self.events: list[SafetyEvent] = []
        self.on_event = None  # optional callback for the overlay

    # -- registration --------------------------------------------------------

    def register(self, controller: MinecraftController) -> None:
        self._controllers.append(controller)

    def install(self) -> None:
        """Register process-exit handlers and the global hotkey. Idempotent."""
        if self._installed:
            return
        atexit.register(self.release_all, SafetyReason.EXIT, "atexit")

        def _on_signal(sig, _frame) -> None:
            # Release first, then let the signal do what it normally does. Swallowing
            # it here (the old behaviour) made Ctrl+C a no-op for the whole process.
            self.release_all(SafetyReason.EXIT, f"signal {sig}")
            raise KeyboardInterrupt

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _on_signal)
            except (ValueError, OSError):
                # Not the main thread, or the platform lacks the signal.
                pass
        self._install_hotkey()
        self._installed = True
        log.info("safety manager installed (armed=%s)", self._armed)

    def _install_hotkey(self) -> None:
        try:
            from pynput import keyboard
        except Exception as exc:  # noqa: BLE001 - headless/CI has no keyboard
            log.warning("no global hotkey available: %s", exc)
            return

        combo = self.config.controls.safety.emergency_hotkey.upper()

        def on_press(key) -> None:
            name = getattr(key, "name", None) or getattr(key, "char", None)
            if name and name.upper() == combo:
                self.emergency_stop("hotkey")

        try:
            self._hotkey_listener = keyboard.Listener(on_press=on_press, daemon=True)
            self._hotkey_listener.start()
            log.info("emergency hotkey armed: %s", combo)
        except Exception as exc:  # noqa: BLE001
            log.warning("hotkey listener failed to start: %s", exc)

    # -- arming --------------------------------------------------------------

    @property
    def armed(self) -> bool:
        return self._armed and not self._trip_latched

    @property
    def state(self) -> ArmState:
        if self._trip_latched:
            return ArmState.TRIPPED
        return ArmState.ARMED if self._armed else ArmState.DISARMED

    def arm(self) -> None:
        with self._lock:
            self._armed = True
            self._trip_latched = False
        log.info("ARMED")

    def disarm(self, reason: SafetyReason = SafetyReason.USER_DISARM, detail: str = "") -> None:
        with self._lock:
            self._armed = False
        self.release_all(reason, detail)
        log.info("DISARMED (%s %s)", reason.value, detail)

    def toggle(self) -> bool:
        if self.armed:
            self.disarm()
            return False
        self.arm()
        return True

    def emergency_stop(self, detail: str = "") -> None:
        """Latched stop: release everything and stay stopped until re-armed."""
        with self._lock:
            self._trip_latched = True
            self._armed = False
        self.release_all(SafetyReason.EMERGENCY_HOTKEY, detail)
        log.warning("EMERGENCY STOP (%s) -- re-arm with both palms held for 1s", detail)

    @property
    def tripped(self) -> bool:
        return self._trip_latched

    # -- the single release path ---------------------------------------------

    def release_all(self, reason: SafetyReason = SafetyReason.EXIT, detail: str = "") -> None:
        with self._lock:
            event = SafetyEvent(t=time.time(), reason=SafetyReason(reason), detail=detail)
            self.events.append(event)
            self._hand_ok_since = None
            self._pose_ok_since = None
            controllers = list(self._controllers)

        for c in controllers:
            try:
                c.release_all()
            except Exception as exc:  # noqa: BLE001 - release must never raise
                log.error("release_all failed on %s: %s", c.name, exc)
        if self.on_event is not None:
            try:
                self.on_event(event)
            except Exception:  # noqa: BLE001
                pass

    @property
    def last_release(self) -> SafetyEvent | None:
        return self.events[-1] if self.events else None

    # -- the gate ------------------------------------------------------------

    def should_input(self) -> bool:
        return self.armed

    def check_tracking(self, hand_ok: bool, pose_ok: bool, now: float | None = None) -> None:
        """Tracking-loss watchdog.

        Hand and pose are watched **separately**. They have different timeouts on
        purpose (a lost pose is normal while crouching below the frame; a lost hand is
        not), and a single shared timer would either release on a pose dropout or never
        release on hand loss while the pose is still visible -- which is the common case
        for "hand out of frame, torso still there".

        Only *sustained* loss trips either, measured from that signal's last good frame,
        so a single dropped detection mid-gesture does not release movement.
        """
        now = now if now is not None else time.monotonic()
        safety = self.config.controls.safety
        with self._lock:
            if hand_ok:
                self._hand_ok_since = now
            elif self._hand_ok_since is not None:
                lost_ms = (now - self._hand_ok_since) * 1000.0
                if lost_ms > safety.hand_loss_timeout_ms:
                    self._hand_ok_since = None
                    self.release_all(SafetyReason.HAND_LOSS, f"{lost_ms:.0f}ms")

            if pose_ok:
                self._pose_ok_since = now
            elif self._pose_ok_since is not None:
                lost_ms = (now - self._pose_ok_since) * 1000.0
                if lost_ms > safety.pose_loss_timeout_ms:
                    self._pose_ok_since = None
                    self.release_all(SafetyReason.POSE_LOSS, f"{lost_ms:.0f}ms")

    def note_focus(self, focused: bool) -> None:
        """Backend A: only send input while Minecraft is the foreground window."""
        if not self.config.controls.safety.require_minecraft_focus:
            return
        if not focused:
            self.release_all(SafetyReason.FOCUS_LOSS, "minecraft not foreground")

    def note_camera_failure(self, detail: str) -> None:
        self.release_all(SafetyReason.CAMERA_FAILURE, detail)

    def guard(self):
        """Context manager: release everything if the block raises.

        Keeps an exception anywhere upstream from turning into a stuck key.
        """
        return _Guard(self)


class _Guard:
    def __init__(self, safety: SafetyManager) -> None:
        self.safety = safety

    def __enter__(self) -> SafetyManager:
        return self.safety

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is not None:
            self.safety.release_all(
                SafetyReason.EXCEPTION, f"{exc_type.__name__}: {exc}"
            )
        return False


@dataclass
class SafetyStats:
    releases: int = 0
    last_reason: str = ""
    armed: bool = False
    tripped: bool = False
    counters: dict[str, int] = field(default_factory=dict)

    @staticmethod
    def from_manager(m: SafetyManager) -> SafetyStats:
        counts: dict[str, int] = {}
        for e in m.events:
            counts[e.reason.value] = counts.get(e.reason.value, 0) + 1
        return SafetyStats(
            releases=len(m.events),
            last_reason=m.events[-1].reason.value if m.events else "",
            armed=m.armed,
            tripped=m.tripped,
            counters=counts,
        )


def pick_backend(requested: Backend, mod_reachable: bool) -> Backend:
    """Resolve `backend: auto`.

    ponytail: the caller has already probed reachability, so this stays a pure
    decision with no I/O in it.
    """
    if requested is not Backend.AUTO:
        return requested
    return Backend.MOD if mod_reachable else Backend.OS


def estop_frame() -> ActionFrame:
    return ActionFrame(estop=True, actions=(SemanticAction.ESTOP,))
