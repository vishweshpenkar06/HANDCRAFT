"""Config loading and validation."""

from __future__ import annotations

import textwrap

import pytest
import yaml
from pydantic import ValidationError

from handcraft.config import Controls, GestureConfig, Thresholds, TutorialConfig, load
from handcraft.vocab import Backend, BodyMotion, HandGesture, SemanticAction


def _write(tmp_path, name: str, data: str):
    p = tmp_path / name
    p.write_text(textwrap.dedent(data), encoding="utf-8")
    return p


def test_repo_config_files_load():
    cfg = load()
    assert isinstance(cfg.controls.backend, Backend)
    assert cfg.controls.safety.emergency_hotkey == "F10"
    assert cfg.controls.safety.start_armed is False
    assert cfg.thresholds.hand.pinch_exit > cfg.thresholds.hand.pinch_enter
    assert cfg.thresholds.confidence.confirmed > cfg.thresholds.confidence.candidate


def test_emergency_hotkey_is_never_esc():
    # ESC is Minecraft's pause menu; using it would trap the player in-game.
    assert load().controls.safety.emergency_hotkey.upper() != "ESC"


def test_gesture_bindings_reference_real_actions():
    cfg = load()
    assert cfg.controls.gestures, "controls.yaml should ship default bindings"
    for b in cfg.controls.gestures:
        assert isinstance(b.action, SemanticAction)
        assert isinstance(b.gesture, HandGesture)
    assert {b.gesture for b in cfg.controls.gestures} <= set(cfg.gestures.priority)


def test_tutorial_steps_cover_the_seven_stages():
    ids = [s.id for s in load().tutorial.steps]
    assert ids == [
        "camera_check",
        "hand_detection",
        "neutral_calibration",
        "gesture_practice",
        "inventory_practice",
        "safety_demo",
        "scorecard",
    ]


def test_tutorial_fits_the_two_minute_budget():
    tut = load().tutorial
    assert sum(s.seconds for s in tut.steps) <= tut.total_budget_s <= 120


def test_missing_file_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="thresholds.yaml"):
        load(config_dir=tmp_path)


def test_unknown_key_is_rejected():
    with pytest.raises(ValidationError, match="extra_forbidden"):
        Thresholds.model_validate({"handd": {}})


def test_hysteresis_is_enforced():
    with pytest.raises(ValidationError, match="pinch_exit"):
        Thresholds.model_validate({"hand": {"pinch_enter": 0.5, "pinch_exit": 0.4}})
    with pytest.raises(ValidationError, match="confirmed"):
        Thresholds.model_validate({"confidence": {"candidate": 0.9, "confirmed": 0.5}})
    with pytest.raises(ValidationError, match="shoulder_width_max"):
        Thresholds.model_validate({"pose": {"shoulder_width_min": 0.7, "shoulder_width_max": 0.3}})


def test_negative_cooldown_is_rejected():
    with pytest.raises(ValidationError):
        Controls.model_validate({"cooldowns_ms": {"JUMP": -1}})


def test_backend_choices():
    assert Backend("mod") is Backend.MOD
    with pytest.raises(ValidationError):
        Controls.model_validate({"backend": "nintendo"})


def test_calibration_profile_overlays_thresholds(tmp_path):
    cfgdir = tmp_path / "config"
    (cfgdir / "profiles").mkdir(parents=True)
    _write(
        cfgdir,
        "thresholds.yaml",
        """
        hand: {pinch_enter: 0.42, pinch_exit: 0.55, curl_ratio: 0.62}
        pose: {shoulder_width_min: 0.16, shoulder_width_max: 0.80}
        """,
    )
    _write(cfgdir, "controls.yaml", "backend: os\n")
    _write(cfgdir, "gestures.yaml", "priority: [FIST]\n")
    _write(
        cfgdir,
        "tutorial.yaml",
        "steps: [{id: x, title: X}]\ntotal_budget_s: 60\n",
    )
    _write(cfgdir / "profiles", "mansi.yaml", "hand.pinch_enter: 0.33\nhand.pinch_exit: 0.44\n")

    real = load()
    cfg = load(config_dir=cfgdir, profile="mansi")
    assert cfg.thresholds.hand.pinch_enter == 0.33
    assert cfg.thresholds.hand.pinch_exit == 0.44
    assert cfg.thresholds.hand.curl_ratio == 0.62, "untouched keys must survive the overlay"
    assert cfg.thresholds.pose.shoulder_width_min == real.thresholds.pose.shoulder_width_min
    assert cfg.profile_name == "mansi"


def test_profile_cannot_smuggle_unknown_keys(tmp_path):
    cfgdir = tmp_path / "config"
    cfgdir.mkdir()
    (cfgdir / "thresholds.yaml").write_text("{}", encoding="utf-8")
    (cfgdir / "controls.yaml").write_text("{}", encoding="utf-8")
    (cfgdir / "gestures.yaml").write_text("{}", encoding="utf-8")
    (cfgdir / "tutorial.yaml").write_text(
        "steps: [{id: x, title: X}]\ntotal_budget_s: 60\n", encoding="utf-8"
    )
    (cfgdir / "profiles").mkdir()
    _write(cfgdir / "profiles", "bad.yaml", "hand.tpyo: 0.3\n")
    with pytest.raises(ValueError, match="extra_forbidden"):
        load(config_dir=cfgdir, profile="bad")


def test_cooldown_defaults_merge_with_yaml():
    c = load()
    merged = c.cooldowns
    assert merged[SemanticAction.JUMP] == 400
    assert all(isinstance(k, SemanticAction) for k in merged)


def test_vocab_enums_are_str_enums():
    # YAML uses the bare names, so the enums must serialise as plain strings.
    assert HandGesture.PINCH == "PINCH"
    assert BodyMotion.PUNCH == "PUNCH"
    assert SemanticAction.NONE == "NONE"


def test_gesture_and_tutorial_models_reject_junk():
    with pytest.raises(ValidationError):
        GestureConfig.model_validate({"priority": ["HIGH_FIVE"]})
    with pytest.raises(ValidationError):
        TutorialConfig.model_validate({"steps": [{"id": "a", "title": "A", "seconds": 0}]})
