"""Typed configuration.

Every tunable number in HandCraft is in YAML and validated by pydantic. Nothing in
the pipeline reads a literal threshold. Two rules keep this honest:

* ``extra="forbid"`` everywhere, so a typo in a key name is a load error, not a
  setting that silently does nothing.
* Numbers live in ``thresholds.yaml`` (body-scale units only). ``controls.yaml``
  holds names, policy and safety. Calibration profiles overlay ``thresholds.yaml``
  with per-user scalars, so the same YAML serves every body.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .paths import PATHS
from .vocab import Backend, BodyMotion, HandGesture, SemanticAction

Strict = ConfigDict(extra="forbid", validate_assignment=True)


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"missing config file: {path}")
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping, got {type(data).__name__}")
    return data


class Thresholds(BaseModel):
    """All distances are normalised: hands by palm size, pose by shoulder width."""

    model_config = Strict

    class Confidence(BaseModel):
        model_config = Strict
        candidate: float = Field(0.60, ge=0.0, le=1.0)
        confirmed: float = Field(0.80, ge=0.0, le=1.0)

        @field_validator("confirmed")
        @classmethod
        def _ordered(cls, v: float, info: Any) -> float:
            cand = info.data.get("candidate")
            if cand is not None and v <= cand:
                raise ValueError("confidence.confirmed must be > confidence.candidate")
            return v

    class Hand(BaseModel):
        model_config = Strict
        pinch_enter: float = Field(0.42, gt=0.0, le=3.0)
        pinch_exit: float = Field(0.55, gt=0.0, le=3.0)
        curl_ratio: float = Field(0.62, gt=0.0, le=2.0)

        @field_validator("pinch_exit")
        @classmethod
        def _ordered(cls, v: float, info: Any) -> float:
            enter = info.data.get("pinch_enter")
            if enter is not None and v <= enter:
                raise ValueError("hand.pinch_exit must be > hand.pinch_enter (hysteresis)")
            return v

    class Pose(BaseModel):
        model_config = Strict
        # Fraction of frame width. Below `shoulder_width_min` the user is too close
        # for reliable landmarks; above `max` they are too far to see their hands.
        shoulder_width_min: float = Field(0.16, gt=0.0, lt=1.0)
        shoulder_width_max: float = Field(0.80, gt=0.0, lt=1.0)

        @field_validator("shoulder_width_max")
        @classmethod
        def _ordered(cls, v: float, info: Any) -> float:
            lo = info.data.get("shoulder_width_min")
            if lo is not None and v <= lo:
                raise ValueError("pose.shoulder_width_max must be > pose.shoulder_width_min")
            return v

    class Temporal(BaseModel):
        model_config = Strict
        stability_frames: int = Field(3, ge=1, le=60)
        min_hold_ms: int = Field(120, ge=0, le=5000)
        window_frames: int = Field(30, ge=4, le=300)

    class Motion(BaseModel):
        """Dynamic-motion thresholds. Speeds are units per SECOND, so a 60 fps machine
        and a 15 fps machine produce comparable numbers."""

        model_config = Strict
        # Below this peak speed nothing is happening. This is the single most
        # important false-trigger guard in the system.
        stationary_speed: float = Field(0.18, gt=0.0)
        swipe_displacement: float = Field(0.30, gt=0.0)
        swipe_peak_speed: float = Field(1.20, gt=0.0)
        swipe_max_duration_s: float = Field(0.60, gt=0.0, le=5.0)
        punch_depth: float = Field(0.16, gt=0.0)
        punch_speed: float = Field(1.00, gt=0.0)
        stab_drop: float = Field(0.22, gt=0.0)
        stab_speed: float = Field(1.00, gt=0.0)
        body_lean: float = Field(0.10, gt=0.0)
        body_burst: float = Field(0.18, gt=0.0)
        arm_swing_amplitude: float = Field(0.06, gt=0.0)
        arm_swing_min_hz: float = Field(0.8, gt=0.0)
        arm_swing_max_hz: float = Field(3.2, gt=0.0)
        # Walk/run are calibrated per user: `walk_threshold` and `run_threshold` are
        # arm-swing energy (amplitude x frequency) cut points.
        walk_threshold: float = Field(0.08, gt=0.0)
        run_threshold: float = Field(0.18, gt=0.0)

        @field_validator("run_threshold")
        @classmethod
        def _ordered(cls, v: float, info: Any) -> float:
            lo = info.data.get("walk_threshold")
            if lo is not None and v <= lo:
                raise ValueError("motion.run_threshold must be > motion.walk_threshold")
            return v

        @field_validator("arm_swing_max_hz")
        @classmethod
        def _hz_ordered(cls, v: float, info: Any) -> float:
            lo = info.data.get("arm_swing_min_hz")
            if lo is not None and v <= lo:
                raise ValueError("motion.arm_swing_max_hz must be > motion.arm_swing_min_hz")
            return v

    class Crouch(BaseModel):
        model_config = Strict
        # Shoulder drop below neutral, in shoulder widths. release < activate is the
        # hysteresis gap that stops a hover-at-threshold from flickering.
        crouch_activate: float = Field(0.22, gt=0.0)
        crouch_release: float = Field(0.15, ge=0.0)

        @field_validator("crouch_release")
        @classmethod
        def _ordered(cls, v: float, info: Any) -> float:
            hi = info.data.get("crouch_activate")
            if hi is not None and v >= hi:
                raise ValueError("pose.crouch_release must be < pose.crouch_activate (hysteresis)")
            return v

    confidence: Confidence = Field(default_factory=Confidence)
    hand: Hand = Field(default_factory=Hand)
    pose: Pose = Field(default_factory=Pose)
    temporal: Temporal = Field(default_factory=Temporal)
    motion: Motion = Field(default_factory=Motion)
    crouch: Crouch = Field(default_factory=Crouch)


class GestureBinding(BaseModel):
    model_config = Strict

    gesture: HandGesture
    hand: Literal["left", "right", "either", "both"] = "right"
    action: SemanticAction
    # Discrete bindings may be disabled wholesale without deleting the mapping.
    enabled: bool = True


class ContinuousBinding(BaseModel):
    """Analogue control driven every frame, not by gesture edges."""

    model_config = Strict
    source: str
    action: SemanticAction
    gain: float = Field(1.0, gt=0.0)


class Controls(BaseModel):
    model_config = Strict

    backend: Backend = Backend.AUTO

    class Movement(BaseModel):
        model_config = Strict
        source: BodyMotion = BodyMotion.RHYTHMIC_ARM_SWING
        strafe_source: BodyMotion = BodyMotion.BODY_LEAN_LEFT
        run_gesture: Literal["none", "arm_swing", "lean_forward"] = "arm_swing"
        analog_speed: float = Field(1.0, gt=0.0)
        # The numeric walk/run cut points live in thresholds.yaml under `motion`, so
        # calibration has exactly one place to write to (see DECISIONS.md D8).

    movement: Movement = Field(default_factory=Movement)

    class Camera(BaseModel):
        model_config = Strict
        mode: Literal["rate", "absolute"] = "rate"
        sensitivity_x: float = Field(1.0, gt=0.0)
        sensitivity_y: float = Field(1.0, gt=0.0)
        deadzone: float = Field(0.03, ge=0.0, lt=0.5)
        max_delta_per_frame: int = Field(25, ge=1, le=500)
        clutch_recenter_gain: float = Field(0.25, gt=0.0, le=1.0)

    class Safety(BaseModel):
        model_config = Strict
        emergency_hotkey: str = "F10"
        tracking_loss_timeout_ms: int = Field(300, ge=50, le=5000)
        pose_loss_timeout_ms: int = Field(600, ge=50, le=5000)
        hand_loss_timeout_ms: int = Field(300, ge=50, le=5000)
        require_minecraft_focus: bool = True
        focus_poll_ms: int = Field(100, ge=10, le=1000)
        start_armed: bool = False

    class Capture(BaseModel):
        model_config = Strict
        device: int = 0
        width: int = Field(640, ge=160, le=3840)
        height: int = Field(480, ge=120, le=2160)
        fps: int = Field(30, ge=1, le=120)
        mirror: bool = True
        target_brightness: int = Field(110, ge=0, le=255)

    class Tracking(BaseModel):
        model_config = Strict
        num_hands: int = Field(2, ge=1, le=8)
        min_detection_confidence: float = Field(0.5, ge=0.0, le=1.0)
        min_presence_confidence: float = Field(0.5, ge=0.0, le=1.0)
        min_tracking_confidence: float = Field(0.5, ge=0.0, le=1.0)
        pose_model: Literal["lite", "full", "heavy"] = "lite"

    class Bridge(BaseModel):
        model_config = Strict
        host: str = "127.0.0.1"
        engine_port: int = Field(47800, ge=1, le=65535)
        mod_port: int = Field(47801, ge=1, le=65535)
        deadman_ms: int = Field(250, ge=50, le=2000)
        send_hz: int = Field(60, ge=1, le=240)

    class Logging(BaseModel):
        model_config = Strict
        jsonl: bool = True
        path: str = "logs/handcraft.jsonl"
        level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    movement: Movement = Field(default_factory=Movement)
    camera: Camera = Field(default_factory=Camera)
    safety: Safety = Field(default_factory=Safety)
    capture: Capture = Field(default_factory=Capture)
    tracking: Tracking = Field(default_factory=Tracking)
    bridge: Bridge = Field(default_factory=Bridge)
    logging: Logging = Field(default_factory=Logging)
    gestures: list[GestureBinding] = Field(default_factory=list)
    continuous: list[ContinuousBinding] = Field(default_factory=list)
    cooldowns_ms: dict[SemanticAction, int] = Field(default_factory=dict)
    # Semantic action -> raw key name. This is the escape hatch that makes any gesture
    # able to press any key without new code: bind an action to a key here and every
    # backend (dry run, OS injection, mod bridge) will press it.
    keys: dict[SemanticAction, str] = Field(default_factory=dict)

    @field_validator("keys")
    @classmethod
    def _valid_keys(cls, v: dict[SemanticAction, str]) -> dict[SemanticAction, str]:
        for action, key in v.items():
            if not key or not key.strip():
                raise ValueError(f"keys[{action.value}] is empty; give it a key name")
            if len(key.strip()) > 24:
                raise ValueError(f"keys[{action.value}] is not a key name: {key!r}")
        return {a: k.strip() for a, k in v.items()}

    @field_validator("cooldowns_ms")
    @classmethod
    def _non_negative(cls, v: dict[SemanticAction, int]) -> dict[SemanticAction, int]:
        if any(ms < 0 for ms in v.values()):
            raise ValueError("cooldowns_ms values must be >= 0")
        return v


class GestureConfig(BaseModel):
    """Recognition-side parameters. Grows as the classifier lands (Phase 6+)."""

    model_config = Strict

    priority: list[HandGesture] = Field(
        default_factory=lambda: [
            HandGesture.PINCH,
            HandGesture.FIST,
            HandGesture.POINT,
            HandGesture.THUMB_UP,
            HandGesture.THUMB_DOWN,
            HandGesture.TWO_FINGER,
            HandGesture.THREE_FINGER,
            HandGesture.OPEN_PALM,
        ]
    )
    enabled_motions: list[BodyMotion] = Field(
        default_factory=lambda: [
            BodyMotion.HAND_SWIPE_LEFT,
            BodyMotion.HAND_SWIPE_RIGHT,
            BodyMotion.HAND_SWIPE_UP,
            BodyMotion.HAND_SWIPE_DOWN,
            BodyMotion.PUNCH,
            BodyMotion.STAB,
            BodyMotion.BODY_LEAN_LEFT,
            BodyMotion.BODY_LEAN_RIGHT,
            BodyMotion.BODY_LEAN_FORWARD,
            BodyMotion.UPWARD_BODY_BURST,
            BodyMotion.DOWNWARD_BODY_DROP,
            BodyMotion.RHYTHMIC_ARM_SWING,
        ]
    )
    # Personal gestures trained on-device in Phase 17. Empty by default.
    custom_gestures: list[str] = Field(default_factory=list)
    # Gestures that are ambiguous from a single webcam and therefore off unless asked
    # for by name. THUMB_UP/THUMB_DOWN look almost identical to a FIST, and a false
    # FIST means the camera clutches mid-turn, which is far worse than a missed
    # hotbar gesture.
    experimental_gestures: list[HandGesture] = Field(default_factory=list)


class TutorialStep(BaseModel):
    model_config = Strict

    id: str
    title: str
    seconds: int = Field(10, ge=1, le=600)
    gestures: list[HandGesture | BodyMotion] = Field(default_factory=list)
    checks: list[str] = Field(default_factory=list)
    hint: str = ""


class TutorialConfig(BaseModel):
    model_config = Strict

    steps: list[TutorialStep]
    total_budget_s: int = Field(120, ge=30, le=600)
    skip_key: str = "s"
    retry_key: str = "r"
    gesture_timeout_s: int = Field(8, ge=2, le=60)
    hold_frames_to_pass: int = Field(8, ge=1, le=120)
    pass_confidence: float = Field(0.80, ge=0.0, le=1.0)
    beeps: bool = True


class Config:
    """The four YAMLs plus an optional calibration overlay."""

    def __init__(
        self,
        thresholds: Thresholds,
        controls: Controls,
        gestures: GestureConfig,
        tutorial: TutorialConfig,
        profile_name: str | None = None,
    ) -> None:
        self.thresholds = thresholds
        self.controls = controls
        self.gestures = gestures
        self.tutorial = tutorial
        self.profile_name = profile_name

    @property
    def cooldowns(self) -> dict[SemanticAction, int]:
        """Defaults for the actions the masterplan names, overridable by YAML."""
        base = {
            SemanticAction.JUMP: 400,
            SemanticAction.USE_PRESS: 350,
            SemanticAction.ATTACK_PRESS: 150,
            SemanticAction.HOTBAR_NEXT: 300,
            SemanticAction.HOTBAR_PREV: 300,
        }
        base.update(self.controls.cooldowns_ms)
        return base


def _validate(model: type[BaseModel], data: dict[str, Any], source: Path) -> BaseModel:
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"{source}:\n{exc}") from exc


def load(
    config_dir: Path | None = None,
    profile: str | None = None,
) -> Config:
    """Load and validate all four YAMLs.

    A calibration profile is a flat YAML of overrides applied to ``thresholds.yaml``
    only -- bodies differ in scale, not in which rules exist.
    """
    cdir = config_dir or PATHS.config
    thresholds = _validate(Thresholds, _read_yaml(cdir / "thresholds.yaml"), cdir / "thresholds.yaml")
    controls = _validate(Controls, _read_yaml(cdir / "controls.yaml"), cdir / "controls.yaml")
    gestures = _validate(GestureConfig, _read_yaml(cdir / "gestures.yaml"), cdir / "gestures.yaml")
    tutorial = _validate(TutorialConfig, _read_yaml(cdir / "tutorial.yaml"), cdir / "tutorial.yaml")

    if profile:
        thresholds = _apply_profile(thresholds, cdir / "profiles" / f"{profile}.yaml")

    return Config(thresholds, controls, gestures, tutorial, profile_name=profile)


def _apply_profile(thresholds: Thresholds, path: Path) -> Thresholds:
    """Overlay a profile's dotted-path overrides onto the base thresholds."""
    data = _read_yaml(path)
    merged = thresholds.model_dump()
    for dotted, value in data.items():
        target: dict[str, Any] = merged
        parts = dotted.split(".")
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = value
    return _validate(Thresholds, merged, path)
