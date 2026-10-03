"""CLI surface and the doctor's report model."""

from __future__ import annotations

import pytest

from handcraft import cli, doctor


def test_help_lists_the_commands():
    text = cli.build_parser().format_help()
    for cmd in ("doctor", "models", "run", "calibrate", "tutorial", "record", "replay", "bench"):
        assert cmd in text


def test_doctor_runs_headless(monkeypatch):
    # Hermetic: the machine's real camera/Fabric/model state must not decide this test.
    monkeypatch.setattr(doctor, "check_camera", lambda index=0: [doctor.Check("camera", True, "stub")])
    monkeypatch.setattr(doctor, "check_models", lambda: doctor.Check("models", True, "stub"))
    monkeypatch.setattr(doctor, "check_minecraft", lambda: [doctor.Check("minecraft java", True, "stub")])
    report = doctor.run()
    assert report.checks
    assert not report.failed, [c.name for c in report.failed]
    rendered = report.render()
    assert "[PASS]" in rendered
    assert "pass," in rendered


def test_doctor_flags_a_broken_fabric_profile(monkeypatch, tmp_path):
    root = tmp_path / ".minecraft" / "versions" / "Fabric 1.21.8" / "natives"
    root.mkdir(parents=True)
    monkeypatch.setenv("APPDATA", str(tmp_path))
    checks = doctor.check_minecraft()
    fabric = next(c for c in checks if c.name == "fabric profile")
    assert not fabric.ok
    assert "no version JSON" in fabric.detail


def test_doctor_accepts_a_complete_fabric_profile(monkeypatch, tmp_path):
    vdir = tmp_path / ".minecraft" / "versions" / "Fabric 1.21.8"
    vdir.mkdir(parents=True)
    (vdir / "Fabric 1.21.8.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("APPDATA", str(tmp_path))
    fabric = next(c for c in doctor.check_minecraft() if c.name == "fabric profile")
    assert fabric.ok


def test_doctor_reports_missing_minecraft(monkeypatch, tmp_path):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    checks = doctor.check_minecraft()
    assert not checks[0].ok
    assert "no launcher data" in checks[0].detail


def test_unimplemented_commands_exit_nonzero():
    for cmd in ("run", "calibrate", "tutorial", "record", "replay", "bench", "features"):
        assert cli.main([cmd]) == 2, cmd


def test_doctor_exit_code_reflects_failures(monkeypatch):
    monkeypatch.setattr(
        doctor, "run", lambda probe_camera=True: doctor.Report([doctor.Check("x", False, "broken")])
    )
    assert cli.main(["doctor", "--no-camera"]) == 1
    monkeypatch.setattr(
        doctor, "run", lambda probe_camera=True: doctor.Report([doctor.Check("x", True, "ok")])
    )
    assert cli.main(["doctor", "--no-camera"]) == 0


def test_models_list_downloads_nothing(monkeypatch, capsys):
    called = []
    monkeypatch.setattr("handcraft.models.ensure", lambda **k: called.append(k))
    assert cli.main(["models", "--list"]) == 0
    assert "hand_landmarker.task" in capsys.readouterr().out
    assert not called


def test_models_skips_when_present(monkeypatch, tmp_path, capsys):
    from handcraft import models

    for spec in models.MODELS.values():
        (tmp_path / spec.filename).write_bytes(b"\0" * spec.size_bytes)
    monkeypatch.setattr("handcraft.models.missing", lambda: [])
    assert cli.main(["models"]) == 0
    assert "already present" in capsys.readouterr().out
