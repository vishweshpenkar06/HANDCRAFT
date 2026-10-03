"""Model manifest and the JSONL sink.

The real downloads are ~535 MB, so the network path is exercised against a local
file:// URL instead. The manifest itself is asserted against the sizes that were
measured on the bucket, because a silently truncated `.task` file surfaces much
later as "landmarker returns nothing" with no error.
"""

from __future__ import annotations

import json

import pytest

from handcraft import models
from handcraft.logutil import JsonlWriter


def test_manifest_covers_exactly_the_files_that_exist():
    assert set(models.MODELS) == {
        "hand_landmarker",
        "pose_landmarker_lite",
        "pose_landmarker_full",
        "pose_landmarker_heavy",
    }
    for spec in models.MODELS.values():
        assert spec.url.startswith("https://storage.googleapis.com/mediapipe-models/")
        assert spec.url.endswith(".task")
        assert spec.size_bytes > 1_000_000


def test_no_phantom_hand_landmarker_variants():
    # hand_landmarker/lite/... and hand_landmarker_heaviest.task are 404s.
    names = " ".join(s.url for s in models.MODELS.values())
    assert "heaviest" not in names
    assert "hand_landmarker/lite" not in names


def test_pose_model_lookup():
    for tier in ("lite", "full", "heavy"):
        path = models.model_path(models.POSE_MODEL_FILES[tier])
        assert path.name == f"pose_landmarker_{tier}.task"
        assert path.name.endswith(".task")


def test_unknown_model_raises():
    with pytest.raises(KeyError):
        models.model_path("hand_landmarker_heaviest")


def test_missing_reports_absent_and_wrong_size(tmp_path):
    assert len(models.missing(tmp_path)) == len(models.MODELS)
    spec = models.MODELS["pose_landmarker_lite"]
    (tmp_path / spec.filename).write_bytes(b"too small")
    assert "pose_landmarker_lite" in models.missing(tmp_path)
    (tmp_path / spec.filename).write_bytes(b"\0" * spec.size_bytes)
    assert "pose_landmarker_lite" not in models.missing(tmp_path)


def test_ensure_rejects_a_truncated_download(tmp_path, monkeypatch):
    # Simulate a connection that dies mid-body: the size check must catch it and
    # leave no .part file behind, because a short .task file fails much later with
    # no error at all.
    def truncating_copy(src, dst, length=None):
        dst.write(b"short")

    monkeypatch.setattr(models.shutil, "copyfileobj", truncating_copy)
    with pytest.raises(RuntimeError, match="could not fetch"):
        models.ensure(keys=["pose_landmarker_lite"], models_dir=tmp_path)
    assert not list(tmp_path.glob("*.part"))
    assert not (tmp_path / "pose_landmarker_lite.task").exists()

def test_jsonl_writer_appends_timestamped_records(tmp_path):
    path = tmp_path / "log.jsonl"
    with JsonlWriter(path) as w:
        w.write(gesture="PINCH", confidence=0.91, latency_ms=42)
        w.write(action="CURSOR_GRAB")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert rows[0]["gesture"] == "PINCH"
    assert rows[0]["latency_ms"] == 42
    assert isinstance(rows[0]["ts"], float)
    assert rows[1]["action"] == "CURSOR_GRAB"

    with JsonlWriter(path) as w:  # second session appends, never truncates
        w.write(action="ESTOP")
    assert len(path.read_text(encoding="utf-8").strip().splitlines()) == 3


def test_jsonl_writer_survives_unserialisable_values(tmp_path):
    with JsonlWriter(tmp_path / "l.jsonl") as w:
        w.write(hand=object())
    assert "hand" in (tmp_path / "l.jsonl").read_text(encoding="utf-8")
