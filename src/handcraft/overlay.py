"""Debug overlay and the JSONL session log.

Rendered with OpenCV only. Two rules keep it cheap enough to leave on during a real
session: draw at the native frame size without a second copy, and cap the text to what
a player can actually read in the corner of a 640x480 window.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .actions.semantic import ActionFrame
from .context.game_state import GameContext
from .control.safety import SafetyManager
from .landmarks import FINGERS, Handedness, PoseSample
from .pipeline import PipelineDecision
from .recognition.runes import Rune
from .utils.perf import Metrics

# BGR
GREEN = (80, 220, 80)
YELLOW = (60, 200, 240)
RED = (60, 60, 235)
WHITE = (240, 240, 240)
DIM = (140, 140, 140)
PANEL = (28, 22, 18)

HAND_COLOURS = {Handedness.LEFT: (240, 160, 60), Handedness.RIGHT: (60, 200, 240)}

_POSE_EDGES = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24))


@dataclass
class OverlayState:
    """Everything the overlay draws. Filled by the pipeline each tick."""

    fps: float = 0.0
    tracking: str = "no data"
    left: str = "-"
    right: str = "-"
    body: str = "-"
    look: str = "-"
    action: str = "NONE"
    backend: str = "dry_run"
    armed: str = "DISARMED"
    keys: str = "-"
    latency: str = "-"
    context: str = "-"
    rune: str = "-"
    extra: list[str] = field(default_factory=list)


class Overlay:
    """Draws the skeleton and a status panel onto the frame."""

    def __init__(self, width: int = 640, height: int = 480, show_skeleton: bool = True) -> None:
        self.width = width
        self.height = height
        self.show_skeleton = show_skeleton
        self.state = OverlayState()

    # -- skeleton ------------------------------------------------------------

    def draw_hand(self, image: np.ndarray, landmarks: np.ndarray, colour: tuple) -> None:
        import cv2

        h, w = image.shape[:2]
        pts = [(int(p[0] * w), int(p[1] * h)) for p in landmarks]
        for name in ("index", "middle", "ring", "pinky"):
            tip, pip, mcp = FINGERS[name]
            cv2.line(image, pts[mcp], pts[pip], colour, 2, cv2.LINE_AA)
            cv2.line(image, pts[pip], pts[tip], colour, 2, cv2.LINE_AA)
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                     (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
                     (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)):
            cv2.line(image, pts[a], pts[b], colour, 2, cv2.LINE_AA)
        for x, y in pts:
            cv2.circle(image, (x, y), 3, colour, -1, cv2.LINE_AA)

    def draw_pose(self, image: np.ndarray, pose: PoseSample) -> None:
        import cv2

        h, w = image.shape[:2]
        pts = [(int(p[0] * w), int(p[1] * h)) for p in pose.landmarks]
        for a, b in _POSE_EDGES:
            if pose.visibility(a) > 0.4 and pose.visibility(b) > 0.4:
                cv2.line(image, pts[a], pts[b], DIM, 2, cv2.LINE_AA)
        for i in (11, 12, 15, 16, 23, 24):
            if pose.visibility(i) > 0.4:
                cv2.circle(image, pts[i], 4, YELLOW, -1, cv2.LINE_AA)

    # -- panel ---------------------------------------------------------------

    def draw_panel(self, image: np.ndarray, s: OverlayState) -> np.ndarray:
        import cv2

        lines = [
            f"HandCraft  {s.fps:5.1f} fps   {s.backend}",
            f"tracking: {s.tracking}",
            f"L: {s.left}",
            f"R: {s.right}",
            f"body: {s.body}",
            f"look : {s.look}",
            f"act  : {s.action}",
            f"keys : {s.keys}",
            f"lat  : {s.latency}",
            f"ctx  : {s.context}",
        ]
        if s.rune not in ("-", ""):
            lines.append(f"rune : {s.rune}")
        lines.extend(s.extra)

        pad, lh = 8, 18
        width = 300
        height = pad * 2 + lh * len(lines)
        x0 = max(0, image.shape[1] - width - pad)
        y0 = pad
        overlay = image.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + width, y0 + height), PANEL, -1)
        cv2.addWeighted(overlay, 0.72, image, 0.28, 0, image)
        cv2.rectangle(image, (x0, y0), (x0 + width, y0 + height), DIM, 1)

        for i, line in enumerate(lines):
            colour = WHITE
            if line.startswith(("act", "arm")):
                colour = GREEN if s.armed == "ARMED" else YELLOW
            if line.startswith("keys") and s.keys != "-":
                colour = GREEN
            if "DISARM" in line or "TRIPPED" in line:
                colour = RED
            cv2.putText(
                image, line, (x0 + pad, y0 + pad + lh * (i + 1) - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, colour, 1, cv2.LINE_AA,
            )
        return image

    def draw_progress(self, image: np.ndarray, fraction: float, label: str) -> np.ndarray:
        import cv2

        h, w = image.shape[:2]
        bar_w, bar_h = w - 40, 8
        x, y = 20, h - 28
        cv2.rectangle(image, (x, y), (x + bar_w, y + bar_h), DIM, -1)
        cv2.rectangle(
            image, (x, y), (x + int(bar_w * max(0.0, min(1.0, fraction))), y + bar_h), GREEN, -1
        )
        cv2.putText(image, label, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
        return image

    def draw_target_ring(
        self, image: np.ndarray, cx: float, cy: float, radius: float, fraction: float
    ) -> np.ndarray:
        import cv2

        h, w = image.shape[:2]
        centre = (int(cx * w), int(cy * h))
        r = int(radius * min(w, h))
        cv2.circle(image, centre, r, DIM, 3, cv2.LINE_AA)
        cv2.ellipse(
            image, centre, (r, r), 0, -90, int(-90 + 360 * max(0.0, min(1.0, fraction))), GREEN, 5, cv2.LINE_AA
        )
        return image

    # -- wiring --------------------------------------------------------------

    def render(
        self,
        image: np.ndarray,
        decision: PipelineDecision,
        metrics: Metrics,
        safety: SafetyManager,
        context: GameContext,
        backend_name: str,
    ) -> np.ndarray:
        img = image
        s = self.state
        f = decision.features

        if self.show_skeleton and f is not None:
            for which, raw in (f.raw_hands or {}).items():
                self.draw_hand(img, raw, HAND_COLOURS.get(which, WHITE))
            if f.raw_pose is not None and decision.features.pose is not None:
                pass  # pose drawn from the Frame by the caller when available

        s.fps = metrics.capture_fps.quantile(50) or metrics.track_fps.quantile(50)
        s.tracking = "hands+pose" if f and (f.raw_hands or f.raw_pose) else "none"
        for which, reading in (decision.static or {}).items():
            text = f"{reading.gesture.value} {reading.confidence:.2f}"
            setattr(s, str(which), text)
        if decision.motion is not None:
            s.body = f"{decision.motion.motion.value} {decision.motion.confidence:.2f}"
        if decision.action.look.dyaw or decision.action.look.dpitch:
            s.look = f"{decision.action.look.dyaw:+.2f}/{decision.action.look.dpitch:+.2f} deg"
        else:
            s.look = "still"
        s.action = ",".join(a.value for a in decision.action.actions) or "NONE"
        s.backend = backend_name
        s.armed = str(safety.state).upper()
        e2e = metrics.total.summary()
        s.latency = f"p50 {e2e['p50']:.1f} p95 {e2e['p95']:.1f} ms"
        s.context = context.describe()[:38]
        return self.draw_panel(img, s)

    def draw(self, image: np.ndarray) -> np.ndarray:
        return self.draw_panel(image, self.state)


def draw_skeleton(
    image: np.ndarray,
    overlay: Overlay,
    hands: dict[Handedness, object],
    pose: PoseSample | None,
) -> np.ndarray:
    for which, sample in hands.items():
        overlay.draw_hand(image, sample.landmarks, HAND_COLOURS.get(which, WHITE))
    if pose is not None:
        overlay.draw_pose(image, pose)
    return image


def log_decision(writer, decision: PipelineDecision, backend: str) -> None:
    """One JSONL row per tick that did something."""
    if not decision.action.wants_input:
        return
    writer.write(
        t=decision.features.t if decision.features else 0.0,
        gesture=next(
            (r.gesture.value for r in decision.static.values() if r.gesture.value != "UNKNOWN"), ""
        ),
        motion=decision.motion.motion.value if decision.motion else "",
        confidence=round(max((r.confidence for r in decision.static.values()), default=0.0), 3),
        action=",".join(a.value for a in decision.action.actions),
        latency_ms=round(decision.latency_ms, 3),
        backend=backend,
        reasons="|".join(decision.reasons)[:200],
    )


class Beep:
    """Optional audio feedback. Silently absent when sounddevice is missing."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._stream = None
        if not enabled:
            return
        try:
            import sounddevice as sd

            self._sd = sd
            self._stream = sd.OutputStream(samplerate=44100, channels=1, dtype="float32")
            self._stream.start()
        except Exception:  # noqa: BLE001 - audio is a nicety, never a requirement
            self.enabled = False

    def tone(self, freq: float = 880.0, ms: int = 90, volume: float = 0.12) -> None:
        if not self.enabled or self._stream is None:
            return
        import numpy as np

        n = int(44100 * ms / 1000)
        t = np.linspace(0, ms / 1000, n, endpoint=False)
        wave = (volume * np.sin(2 * np.pi * freq * t)).astype(np.float32)
        try:
            self._stream.write(wave.reshape(-1, 1))
        except Exception:  # noqa: BLE001
            self.enabled = False

    def success(self) -> None:
        self.tone(1046.0, 90)

    def fail(self) -> None:
        self.tone(220.0, 160)

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:  # noqa: BLE001
                pass
            self._stream = None


def now_ms() -> float:
    return time.monotonic() * 1000.0


RUNE_LABELS = {r.value: r for r in Rune}
