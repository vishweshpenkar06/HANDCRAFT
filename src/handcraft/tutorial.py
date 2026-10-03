"""HandCraft Academy: the first-run tutorial.

masterplan §10, in full: seven steps, 60-120 seconds, rendered in the OpenCV window
with no extra GUI dependency, every step skippable and retryable, and **no Minecraft
input sent at any point** (the tutorial drives a dry-run backend).

The scoring is the part that matters for research value: per-gesture reliability,
latency percentiles and tracking stability, written to a scorecard and used to decide
which gestures get flagged as unreliable.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .config import Config, TutorialConfig, TutorialStep
from .context.game_state import GameContext, GuiState
from .control.dry_run import DryRunBackend
from .landmarks import Handedness
from .paths import PATHS
from .pipeline import Pipeline, PipelineDecision
from .vocab import BodyMotion, HandGesture, SemanticAction


@dataclass
class GestureAttempt:
    """One practice attempt at one gesture."""

    name: str
    passed: bool = False
    attempts: int = 0
    frames_held: int = 0
    times: list[float] = field(default_factory=list)
    best_confidence: float = 0.0
    skipped: bool = False
    hint_shown: bool = False

    @property
    def reliability(self) -> float:
        """Fraction of attempts that succeeded. The number the scorecard reports."""
        return self.attempted_pass_ratio

    @property
    def attempted_pass_ratio(self) -> float:
        if self.attempts == 0:
            return 0.0
        return min(1.0, 1.0 / self.attempts) if self.passed else 0.0

    @property
    def latency_p50(self) -> float:
        return _pct(self.times, 50)

    @property
    def latency_p95(self) -> float:
        return _pct(self.times, 95)


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(q / 100 * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


@dataclass
class StepResult:
    step_id: str
    passed: bool
    skipped: bool = False
    detail: str = ""


@dataclass
class Scorecard:
    """masterplan §10.7's output."""

    gestures: dict[str, dict] = field(default_factory=dict)
    checks: dict[str, bool] = field(default_factory=dict)
    tracking_stability: float = 0.0
    latency_p50: float = 0.0
    latency_p95: float = 0.0
    flags: list[str] = field(default_factory=list)
    recommendations: dict[str, float] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(
            {
                "gestures": self.gestures,
                "checks": self.checks,
                "tracking_stability": round(self.tracking_stability, 4),
                "latency_ms": {"p50": self.latency_p50, "p95": self.latency_p95},
                "flags": self.flags,
                "recommendations": self.recommendations,
            },
            indent=2,
            sort_keys=True,
        )

    def render(self) -> str:
        lines = ["", "HandCraft Academy -- scorecard", "=" * 52]
        for name, g in sorted(self.gestures.items()):
            mark = "ok  " if g["passed"] else "FLAG"
            lines.append(
                f"  [{mark}] {name:<24} reliability {g['reliability'] * 100:5.1f}%  "
                f"p50 {g['latency_p50']:6.1f}ms  p95 {g['latency_p95']:6.1f}ms"
            )
        lines.append("-" * 52)
        lines.append(f"  tracking stability   {self.tracking_stability * 100:5.1f}%")
        lines.append(f"  latency              p50 {self.latency_p50:6.1f} ms   p95 {self.latency_p95:6.1f} ms")
        if self.flags:
            lines.append("  flagged: " + ", ".join(self.flags))
        for key, value in sorted(self.recommendations.items()):
            lines.append(f"  recommend: {key} = {value}")
        lines.append("=" * 52)
        return "\n".join(lines)


class TutorialRunner:
    """Drives the seven steps. UI callbacks keep it testable without a window."""

    def __init__(
        self,
        config: Config,
        pipeline: Pipeline,
        draw: Callable | None = None,
        on_step: Callable[[TutorialStep, float], None] | None = None,
        profile_name: str = "default",
    ) -> None:
        self.config = config
        self.tut: TutorialConfig = config.tutorial
        self.pipeline = pipeline
        self.draw = draw or (lambda frame, panel: frame)
        self.on_step = on_step or (lambda step, remaining: None)
        self.backend = DryRunBackend()
        self.profile_name = profile_name
        self.attempts: dict[str, GestureAttempt] = {}
        self.results: list[StepResult] = []
        self._attempt_started: float | None = None
        self._seen_frames = 0
        self._tracking_frames = 0
        self.latencies: list[float] = []

    # -- per-gesture practice ------------------------------------------------

    def _attempt(self, name: str) -> GestureAttempt:
        return self.attempts.setdefault(name, GestureAttempt(name=name))

    def observe(self, decision: PipelineDecision, now: float) -> str:
        """Feed one pipeline decision in. Returns the gesture name if one is active."""
        self._seen_frames += 1
        self.latencies.append(decision.latency_ms)
        f = decision.features
        if f is not None and (f.has_hands_pose() if hasattr(f, "has_hands_pose") else bool(f.raw_hands or f.raw_pose)):
            self._tracking_frames += 1

        active: str | None = None
        for which, reading in decision.static.items():
            if reading.gesture is HandGesture.UNKNOWN:
                continue
            active = reading.gesture.value
            break
        if active is None and decision.motion is not None:
            motion = decision.motion.motion
            if motion is not BodyMotion.STATIONARY:
                active = motion.value

        if active is None:
            self._attempt_started = None
            return ""

        att = self._attempt(active)
        if self._attempt_started is None:
            self._attempt_started = now
        att.frames_held += 1
        att.best_confidence = max(att.best_confidence, _confidence_of(decision))
        return active

    def score_target(self, target: str, active: str | None, now: float) -> tuple[bool, float]:
        """Has the target been held stably long enough? Returns (passed, held_ms)."""
        if active != target:
            self._attempt_started = None
            return False, 0.0
        att = self._attempt(target)
        held_ms = att.frames_held * (1000.0 / self.config.controls.capture.fps)
        passed = att.frames_held >= self.tut.hold_frames_to_pass
        if passed:
            att.passed = True
            att.times.append(held_ms)
        return passed, held_ms

    def mark_attempt(self, target: str) -> None:
        att = self._attempt(target)
        if not att.passed:
            att.attempts += 1
        att.frames_held = 0
        self._attempt_started = None

    def hint_for(self, target: str) -> str:
        """A specific hint, from the classifier's own reasoning where possible."""
        hints = {
            HandGesture.OPEN_PALM.value: "Spread all five fingers and face your palm at the camera.",
            HandGesture.FIST.value: "Curl all four fingers into your palm, keep the thumb out.",
            HandGesture.PINCH.value: "Touch the thumb tip to the index tip and hold.",
            HandGesture.POINT.value: "Extend only the index finger.",
            HandGesture.TWO_FINGER.value: "Extend index and middle, tuck the other two.",
            HandGesture.THREE_FINGER.value: "Extend index, middle and ring.",
            HandGesture.THUMB_UP.value: "Fist the fingers and raise the thumb. (Unreliable vs a fist on one camera.)",
            HandGesture.FIST.value + ":clutch": "Hold the fist a moment to re-centre the camera.",
            BodyMotion.HAND_SWIPE_RIGHT.value: "Move your whole hand quickly to the right, then stop.",
            BodyMotion.HAND_SWIPE_LEFT.value: "Move your whole hand quickly to the left, then stop.",
            BodyMotion.PUNCH.value: "Thrust your closed fist toward the camera.",
            BodyMotion.STAB.value: "Point, then drive the fingertip downward.",
            BodyMotion.UPWARD_BODY_BURST.value: "Hop upward in place.",
            BodyMotion.DOWNWARD_BODY_DROP.value: "Sink down into a crouch.",
            BodyMotion.BODY_LEAN_LEFT.value: "Lean your upper body to the left and hold.",
            BodyMotion.RHYTHMIC_ARM_SWING.value: "Swing your arm side to side like walking.",
        }
        return hints.get(target, "Hold still and check the preview on the right.")

    # -- step sequencing -----------------------------------------------------

    def steps(self) -> list[TutorialStep]:
        return self.tut.steps

    def practice_order(self) -> list[str]:
        """Gesture list for the practice step, de-duplicated but order-preserving."""
        step = next((s for s in self.tut.steps if s.id == "gesture_practice"), None)
        if step is None:
            return []
        out: list[str] = []
        for g in step.gestures:
            name = getattr(g, "value", str(g))
            if name not in out:
                out.append(name)
        return out

    def total_budget_s(self) -> float:
        return float(sum(s.seconds for s in self.tut.steps))

    # -- scorecard -----------------------------------------------------------

    def build_scorecard(
        self,
        checks: dict[str, bool] | None = None,
        recommendations: dict[str, float] | None = None,
        profile_saved: bool = False,
    ) -> Scorecard:
        card = Scorecard()
        for name, att in self.attempts.items():
            card.gestures[name] = {
                "passed": att.passed,
                "skipped": att.skipped,
                "reliability": round(att.reliability, 4),
                "latency_p50": att.latency_p50,
                "latency_p95": att.latency_p95,
                "best_confidence": round(att.best_confidence, 3),
            }
            if not att.passed:
                card.flags.append(name)
        card.checks = dict(checks or {})
        card.tracking_stability = self._tracking_frames / max(self._seen_frames, 1)
        card.latency_p50 = _pct(self.latencies, 50)
        card.latency_p95 = _pct(self.latencies, 95)
        card.recommendations = dict(recommendations or {})
        if card.tracking_stability < 0.8:
            card.flags.append("tracking_instability")
        return card

    def save_scorecard(self, path: Path | None = None) -> Path:
        target = Path(path or (PATHS.profiles / f"{self.profile_name}.scorecard.json"))
        target.parent.mkdir(parents=True, exist_ok=True)
        card = self.build_scorecard()
        target.write_text(card.to_json(), encoding="utf-8")
        return target

    def results_summary(self) -> str:
        done = sum(1 for r in self.results if r.passed and not r.skipped)
        skipped = sum(1 for r in self.results if r.skipped)
        return f"{done} passed, {skipped} skipped, {len(self.results)} total"


def _confidence_of(decision: PipelineDecision) -> float:
    for reading in decision.static.values():
        if reading.gesture is not HandGesture.UNKNOWN:
            return float(reading.confidence)
    if decision.motion is not None:
        return float(getattr(decision.motion, "confidence", 0.0))
    return 0.0


class MockInventory:
    """masterplan §10.5's practice grid. Purely local; no game is involved."""

    def __init__(self, cols: int = 9, rows: int = 3) -> None:
        self.cols = cols
        self.rows = rows
        self.held: tuple[int, int] | None = None
        self.dropped_at: tuple[int, int] | None = None
        self.grabs = 0

    def cell_at(self, x: float, y: float) -> tuple[int, int] | None:
        col = int(x * self.cols)
        row = int(y * self.rows)
        if 0 <= col < self.cols and 0 <= row < self.rows:
            return col, row
        return None

    def grab(self, x: float, y: float) -> bool:
        cell = self.cell_at(x, y)
        if cell is None:
            return False
        self.held = cell
        self.grabs += 1
        return True

    def drag(self, x: float, y: float) -> bool:
        return self.held is not None and self.cell_at(x, y) is not None

    def release(self, x: float, y: float) -> bool:
        cell = self.cell_at(x, y)
        if self.held is None or cell is None:
            return False
        self.dropped_at = cell
        self.held = None
        return True

    @property
    def completed(self) -> bool:
        return self.grabs >= 1 and self.dropped_at is not None

    def render_state(self) -> str:
        where = f"{self.dropped_at[0]},{self.dropped_at[1]}" if self.dropped_at else "none"
        return f"grabs={self.grabs} holding={self.held} dropped_at={where}"


class TutorialContext:
    """Forces the GUI-open context so the inventory step exercises the cursor path."""

    def __init__(self) -> None:
        self.context = GameContext()
        self.context.manual_mode_gui = True
        self.context.manual_gui = GuiState.INVENTORY

    def __enter__(self) -> GameContext:
        return self.context

    def __exit__(self, *exc: object) -> None:
        return None


PRACTICE_MESSAGES = {
    "camera_check": "Look at the camera. Shoulders and hands in frame.",
    "hand_detection": "Show your right hand, then your left.",
    "neutral_calibration": "Relax your arms. Then reach up, left and right.",
    "gesture_practice": "Follow the target.",
    "inventory_practice": "Pinch to grab an item, move, open to drop.",
    "safety_demo": "Hold both open palms for one second to arm.",
    "scorecard": "Saving your profile.",
}

SAFETY_NOTE = "Press the emergency hotkey at any time. It releases everything."
