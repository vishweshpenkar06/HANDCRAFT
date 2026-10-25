"""Backend B: the HandCraft Bridge, over UDP to the Fabric mod.

Why this is the preferred backend:

* no admin rights, so no UAC prompt and no "run as administrator" for the player;
* no window-focus problem -- the mod applies input inside the game process;
* **precise camera control**: yaw/pitch are applied in degrees in-game, not by warping
  the OS cursor, so look does not fight the player's real mouse;
* the game reports its state back, which is what makes context-aware gestures
  (masterplan Â§9.2) possible at all.

Loopback only, and a dead-man switch in both directions. If this process stops, the
mod releases everything within `deadman_ms`.
"""

from __future__ import annotations

import socket
import threading
import time
from dataclasses import dataclass, field

from ..actions.semantic import ActionFrame
from ..config import Controls
from ..context.game_state import GameState
from ..logutil import get
from .base import DEAD, KeyStateTracker
from .protocol import EnginePacket, ModPacket, ProtocolError

log = get("mod_backend")

LOOPBACK = "127.0.0.1"


@dataclass
class BridgeStats:
    packets_sent: int = 0
    packets_received: int = 0
    bad_packets: int = 0
    out_of_order: int = 0
    bytes_sent: int = 0
    bytes_received: int = 0
    last_rx: float = 0.0
    last_tx: float = 0.0


class ModBridgeBackend:
    """Sends input to the mod and receives game state."""

    name = "mod"

    def __init__(self, config: Controls.Bridge, dry_run: bool = False) -> None:
        self.config = config
        self.dry_run = dry_run
        self.tracker = KeyStateTracker()
        self.stats = BridgeStats()
        self.state = GameState()
        self.estop = False
        self.armed = False
        self._seq = 0
        self._lock = threading.RLock()
        self._last_state = EnginePacket()
        self._rx: socket.socket | None = None
        self._tx: socket.socket | None = None
        self._rx_thread: threading.Thread | None = None
        self._running = threading.Event()
        self._min_interval = 1.0 / max(config.send_hz, 1)
        self._last_sent = 0.0
        self._last_apply = time.perf_counter()
        self.on_state = None  # optional callback

    # -- lifecycle ------------------------------------------------------------

    def open(self) -> None:
        """Bind the receive socket and start the listener thread.

        The receiver binds a *specific* loopback port rather than using sendto-only,
        so the mod can find us and so we can prove we are talking to loopback.
        """
        self._rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._rx.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._rx.bind((self.config.host, self.config.mod_port))
        self._rx.settimeout(0.2)

        self._tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        # Enforce loopback at the socket, not just by convention.
        if self.config.host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError(f"bridge host must be loopback, refusing {self.config.host!r}")

        self._running.set()
        self._rx_thread = threading.Thread(target=self._rx_loop, name="handcraft-bridge-rx", daemon=True)
        self._rx_thread.start()
        log.info("bridge listening on %s:%d, sending to %s:%d",
                 self.config.host, self.config.mod_port, self.config.host, self.config.engine_port)

    def close(self) -> None:
        self.release_all()
        self._running.clear()
        if self._rx_thread is not None:
            self._rx_thread.join(timeout=1.0)
            self._rx_thread = None
        for sock in (self._rx, self._tx):
            if sock is not None:
                sock.close()
        self._rx = self._tx = None

    def __enter__(self) -> ModBridgeBackend:
        self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- receive --------------------------------------------------------------

    def _rx_loop(self) -> None:
        assert self._rx is not None
        while self._running.is_set():
            try:
                raw, addr = self._rx.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            if addr[0] not in (LOOPBACK, "::1", "127.0.0.1"):
                log.warning("ignoring non-loopback datagram from %s", addr[0])
                continue
            self.stats.packets_received += 1
            self.stats.bytes_received += len(raw)
            self.stats.last_rx = time.time()
            try:
                packet = ModPacket.decode(raw)
            except ProtocolError as exc:
                self.stats.bad_packets += 1
                log.debug("bad state packet: %s", exc)
                continue
            except Exception as exc:  # noqa: BLE001
                # A decode bug must not kill the listener thread: doing so silently
                # disables the whole state back-channel with no visible error.
                self.stats.bad_packets += 1
                log.warning("state packet decode failed: %s", exc)
                continue
            try:
                self.state = GameState.from_packet(
                    {
                        "gui_open": packet.gui_open,
                        "held": packet.held,
                        "target": packet.target,
                        "health": packet.health,
                        "in_water": packet.in_water,
                        "t": packet.t or time.time(),
                    }
                )
            except Exception as exc:  # noqa: BLE001
                # Same rule as decoding: a malformed state must not kill the listener,
                # or the mod silently stops reporting for the rest of the session.
                self.stats.bad_packets += 1
                log.warning("state parse failed: %s", exc)
                continue
            if self.on_state is not None:
                try:
                    self.on_state(self.state)
                except Exception:  # noqa: BLE001
                    pass

    @property
    def mod_alive(self) -> bool:
        if self.stats.last_rx == 0.0:
            return False
        return (time.time() - self.stats.last_rx) < max(self.config.deadman_ms / 1000.0 * 4, 1.0)

    # -- send -----------------------------------------------------------------

    def _to_packet(self, frame: ActionFrame) -> EnginePacket:
        p = EnginePacket(estop=self.estop, armed=self.armed)
        p.move.fwd = frame.movement.forward
        p.move.strafe = frame.movement.strafe
        p.move.sprint = frame.movement.sprint
        p.move.sneak = frame.movement.sneak
        p.look.dyaw = frame.look.dyaw
        p.look.dpitch = frame.look.dpitch
        p.buttons.attack = frame.buttons.attack
        p.buttons.use = frame.buttons.use
        p.buttons.jump = frame.movement.jump
        if frame.cursor is not None:
            p.gui.cursor = (frame.cursor.x, frame.cursor.y)
            p.gui.click = frame.cursor.click
        if frame.keypress:
            p.key = frame.keypress
        return p

    def apply(self, frame: ActionFrame) -> None:
        packet = self._to_packet(frame)
        if frame.hotbar_slot is not None:
            packet.hotbar_slot = frame.hotbar_slot
        self._send(packet)
        self._last_apply = time.perf_counter()

    def _send(self, packet: EnginePacket) -> None:
        if self.dry_run or self._tx is None:
            self._last_state = packet
            return

        now = time.time()
        # Send on change, or at a low heartbeat so the mod's dead-man switch does not
        # fire while the player holds still.
        unchanged = packet == self._last_state
        if unchanged and (now - self._last_sent) < self._min_interval * 4:
            return

        self._seq = (self._seq + 1) & 0x7FFF_FFFF
        try:
            raw = packet.encode(now, self._seq)
            self._tx.sendto(raw, (self.config.host, self.config.engine_port))
            self.stats.packets_sent += 1
            self.stats.bytes_sent += len(raw)
            self.stats.last_tx = now
            self._last_sent = now
            self._last_state = packet
        except (OSError, ProtocolError) as exc:
            log.warning("send failed: %s", exc)

    def release_all(self) -> None:
        """Send an explicit all-zero packet, then keep sending it while estopped."""
        neutral = EnginePacket(estop=self.estop, armed=False)
        self.armed = False
        self.tracker.reset()
        for _ in range(2):
            self._send(neutral)
        self._last_state = neutral

    def engage(self, armed: bool) -> None:
        """Arm or disarm. An unarmed bridge tells the mod to ignore input entirely."""
        if armed == self.armed:
            return
        self.armed = armed
        self._send(EnginePacket(armed=armed, estop=self.estop))

    def trigger_estop(self) -> None:
        self.estop = True
        self.release_all()

    def clear_estop(self) -> None:
        self.estop = False

    @property
    def latency_ms(self) -> float:
        return (time.perf_counter() - self._last_apply) * 1000.0

    # -- reachability probe for `backend: auto` ------------------------------

    @staticmethod
    def probe(config: Controls.Bridge, timeout: float = 0.35) -> bool:
        """Is a HandCraft mod listening? Send a probe and wait briefly for a reply.

        Bounded by `timeout` because `backend: auto` runs at startup and must not hang.
        """
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            rx.settimeout(timeout)
            rx.bind((LOOPBACK, config.mod_port))
            tx.sendto(
                EnginePacket(armed=False).encode(time.time(), 0),
                (LOOPBACK, config.engine_port),
            )
            data, _addr = rx.recvfrom(4096)
            return ModPacket.decode(data).seq >= 0
        except (socket.timeout, OSError, ProtocolError):
            return False
        finally:
            tx.close()
            rx.close()


def movement_from_packets(fwd: float, strafe: float) -> tuple[bool, bool]:
    return abs(fwd) > DEAD, abs(strafe) > DEAD
