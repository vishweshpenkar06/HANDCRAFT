"""The HandCraft UDP protocol.

One JSON object per datagram, in both directions, with a required `v` (version) and
`seq` (monotonic counter). Loopback only.

Design decisions worth stating, because they are the ones that keep a control system
safe:

* **`seq` is required and checked.** Out-of-order or replayed datagrams are dropped.
  UDP makes no ordering promise, and a delayed "walk forward" arriving after a "stop"
  is exactly the kind of bug that is unreproducible and infuriating.
* **The payload is a full state, not a diff.** An idempotent message can be applied
  any number of times, which makes "only send on change" a send-rate optimisation
  rather than a correctness requirement.
* **`estop` is a level, not an event.** It is set on every datagram until cleared, so
  losing one packet cannot un-estop the bridge.
* **Version mismatch is a hard failure**, not a best-effort parse. Silently
  misinterpreting fields is worse than refusing to connect.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

PROTOCOL_VERSION = 1
MAX_DATAGRAM = 8192


class ProtocolError(ValueError):
    pass


@dataclass
class MoveState:
    fwd: float = 0.0
    strafe: float = 0.0
    sprint: bool = False
    sneak: bool = False

    def is_idle(self) -> bool:
        return abs(self.fwd) < 1e-3 and abs(self.strafe) < 1e-3 and not self.sprint and not self.sneak


@dataclass
class LookState:
    dyaw: float = 0.0
    dpitch: float = 0.0

    def is_zero(self) -> bool:
        return abs(self.dyaw) < 1e-3 and abs(self.dpitch) < 1e-3


@dataclass
class ButtonState:
    attack: bool = False
    use: bool = False
    jump: bool = False

    def is_idle(self) -> bool:
        return not (self.attack or self.use or self.jump)


@dataclass
class GuiStateOut:
    cursor: tuple[float, float] | None = None
    click: str = ""

    def is_idle(self) -> bool:
        return self.click == ""


@dataclass
class EnginePacket:
    """Engine -> mod. The complete desired input state for one tick."""

    move: MoveState = field(default_factory=MoveState)
    look: LookState = field(default_factory=LookState)
    buttons: ButtonState = field(default_factory=ButtonState)
    gui: GuiStateOut = field(default_factory=GuiStateOut)
    hotbar_slot: int | None = None
    # Raw key to tap once (one datagram, one press+release in the mod). Carried as a name
    # rather than a scan code so the protocol stays independent of key layouts, and the
    # mod resolves it against its own `options` bindings.
    key: str = ""
    estop: bool = False
    armed: bool = False

    def to_dict(self, t: float, seq: int) -> dict[str, Any]:
        out: dict[str, Any] = {
            "v": PROTOCOL_VERSION,
            "t": round(t, 3),
            "seq": seq,
            "move": {
                "fwd": round(self.move.fwd, 4),
                "strafe": round(self.move.strafe, 4),
                "sprint": self.move.sprint,
                "sneak": self.move.sneak,
            },
            "look": {"dyaw": round(self.look.dyaw, 4), "dpitch": round(self.look.dpitch, 4)},
            "buttons": {
                "attack": self.buttons.attack,
                "use": self.buttons.use,
                "jump": self.buttons.jump,
            },
        }
        if self.gui.click or self.gui.cursor is not None:
            out["gui"] = {}
            if self.gui.cursor is not None:
                out["gui"]["cursor"] = [round(self.gui.cursor[0], 4), round(self.gui.cursor[1], 4)]
            if self.gui.click:
                out["gui"]["click"] = self.gui.click
        if self.hotbar_slot is not None:
            out["hotbar"] = {"slot": int(self.hotbar_slot)}
        if self.key:
            out["key"] = self.key
        if self.estop:
            out["estop"] = True
        # `armed` is always emitted. The mod refuses input unless it sees `armed:true`,
        # and a field that is only sent when false would make an armed engine look
        # unarmed forever. This is the one boolean that is never omitted.
        out["armed"] = self.armed
        return out

    def encode(self, t: float, seq: int) -> bytes:
        payload = json.dumps(self.to_dict(t, seq), separators=(",", ":")).encode("utf-8")
        if len(payload) > MAX_DATAGRAM:
            raise ProtocolError(f"packet too large: {len(payload)} bytes")
        return payload

    @staticmethod
    def from_dict(d: dict[str, Any]) -> EnginePacket:
        if not isinstance(d, dict):
            raise ProtocolError("packet must be a JSON object")
        version = d.get("v")
        if version != PROTOCOL_VERSION:
            raise ProtocolError(f"protocol version {version!r} != {PROTOCOL_VERSION}")
        if "seq" not in d:
            raise ProtocolError("missing seq")
        if not isinstance(d["seq"], int) or isinstance(d["seq"], bool):
            raise ProtocolError(f"seq must be an integer, got {d['seq']!r}")

        move = d.get("move") or {}
        look = d.get("look") or {}
        buttons = d.get("buttons") or {}
        gui = d.get("gui") or {}
        cursor = gui.get("cursor")
        hotbar = d.get("hotbar") or {}

        return EnginePacket(
            move=MoveState(
                fwd=float(move.get("fwd", 0.0)),
                strafe=float(move.get("strafe", 0.0)),
                sprint=bool(move.get("sprint", False)),
                sneak=bool(move.get("sneak", False)),
            ),
            look=LookState(dyaw=float(look.get("dyaw", 0.0)), dpitch=float(look.get("dpitch", 0.0))),
            buttons=ButtonState(
                attack=bool(buttons.get("attack", False)),
                use=bool(buttons.get("use", False)),
                jump=bool(buttons.get("jump", False)),
            ),
            gui=GuiStateOut(
                cursor=(float(cursor[0]), float(cursor[1])) if cursor and len(cursor) == 2 else None,
                click=str(gui.get("click") or ""),
            ),
            hotbar_slot=int(hotbar["slot"]) if "slot" in hotbar else None,
            key=str(d.get("key") or ""),
            estop=bool(d.get("estop", False)),
            # armed defaults to FALSE, matching the mod's own default. An engine that
            # omits the field has not asserted it is armed, and a packet from a process
            # that never armed itself must not be able to drive the player.
            armed=bool(d.get("armed", False)),
        )

    @staticmethod
    def decode(raw: bytes) -> EnginePacket:
        try:
            d = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProtocolError(f"malformed datagram: {exc}") from exc
        return EnginePacket.from_dict(d)

    def is_idle(self) -> bool:
        return (
            self.move.is_idle()
            and self.look.is_zero()
            and self.buttons.is_idle()
            and self.gui.is_idle()
            and self.hotbar_slot is None
            and self.key == ""
        )


@dataclass
class ModPacket:
    """Mod -> engine. Game state, so gestures can mean context-appropriate things."""

    gui_open: str = "closed"
    held: str = ""
    target: dict[str, Any] = field(default_factory=dict)
    health: float = 20.0
    in_water: bool = False
    on_ground: bool = True
    yaw: float = 0.0
    pitch: float = 0.0
    t: float = 0.0
    seq: int = 0

    def to_dict(self, t: float, seq: int) -> dict[str, Any]:
        out: dict[str, Any] = {
            "v": PROTOCOL_VERSION,
            "t": round(t, 3),
            "seq": seq,
            "gui_open": self.gui_open,
            "held": self.held,
            "target": self.target,
            "health": self.health,
            "in_water": self.in_water,
            "on_ground": self.on_ground,
        }
        return out

    def encode(self, t: float, seq: int) -> bytes:
        return json.dumps(self.to_dict(t, seq), separators=(",", ":")).encode("utf-8")

    @staticmethod
    def from_dict(d: dict[str, Any]) -> ModPacket:
        if not isinstance(d, dict):
            raise ProtocolError("packet must be a JSON object")
        if d.get("v") != PROTOCOL_VERSION:
            raise ProtocolError(f"protocol version {d.get('v')!r} != {PROTOCOL_VERSION}")
        return ModPacket(
            gui_open=str(d.get("gui_open") or "closed"),
            held=str(d.get("held") or ""),
            target=d.get("target") if isinstance(d.get("target"), dict) else {},
            health=float(d.get("health", 20.0)),
            in_water=bool(d.get("in_water", False)),
            on_ground=bool(d.get("on_ground", True)),
            yaw=float(d.get("yaw", 0.0)),
            pitch=float(d.get("pitch", 0.0)),
            t=float(d.get("t", 0.0)),
            seq=int(d.get("seq", 0)),
        )

    @staticmethod
    def decode(raw: bytes) -> ModPacket:
        try:
            d = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProtocolError(f"malformed datagram: {exc}") from exc
        return ModPacket.from_dict(d)


def as_dict(packet: EnginePacket) -> dict[str, Any]:
    return asdict(packet)
