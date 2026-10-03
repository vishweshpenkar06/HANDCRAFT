"""MediaPipe model bundles.

Downloaded, never committed (see .gitignore). Only four files actually exist on
the bucket -- the "lite"/"heaviest" hand-landmarker variants documented in older
guides are 404s, so referencing them wastes a user's afternoon.

Sizes read from Content-Length on 2026-10-03. Do not trust a guessed size: the
download path verifies it and refuses to install a truncated bundle.
"""

from __future__ import annotations

import shutil
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .logutil import get
from .paths import PATHS

log = get("models")

_BASE = "https://storage.googleapis.com/mediapipe-models"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    relative_url: str
    size_bytes: int

    @property
    def url(self) -> str:
        return f"{_BASE}/{self.relative_url}"

    @property
    def filename(self) -> str:
        # The .task suffix is not decoration: MediaPipe resolves model assets by
        # path and the tasks loader expects the bundle extension.
        return f"{self.name}.task"


MODELS: dict[str, ModelSpec] = {
    "hand_landmarker": ModelSpec(
        "hand_landmarker",
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        7_819_105,
    ),
    "pose_landmarker_lite": ModelSpec(
        "pose_landmarker_lite",
        "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        5_777_746,
    ),
    "pose_landmarker_full": ModelSpec(
        "pose_landmarker_full",
        "pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
        9_398_198,
    ),
    "pose_landmarker_heavy": ModelSpec(
        "pose_landmarker_heavy",
        "pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
        30_664_242,
    ),
}

POSE_MODEL_FILES = {
    "lite": "pose_landmarker_lite",
    "full": "pose_landmarker_full",
    "heavy": "pose_landmarker_heavy",
}


def model_path(key: str, models_dir: Path | None = None) -> Path:
    if key not in MODELS:
        raise KeyError(f"unknown model {key!r}; have {sorted(MODELS)}")
    return (models_dir or PATHS.models) / MODELS[key].filename


def _download(url: str, dest: Path, expected: int) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    log.info("downloading %s", url)
    with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    got = tmp.stat().st_size
    if got != expected:
        tmp.unlink(missing_ok=True)
        raise IOError(f"{dest.name}: expected {expected} bytes, got {got}")
    tmp.replace(dest)


def ensure(keys: list[str] | None = None, models_dir: Path | None = None) -> dict[str, Path]:
    """Download any missing bundles. Returns key -> local path."""
    mdir = models_dir or PATHS.models
    mdir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for key, spec in MODELS.items():
        if keys is not None and key not in keys:
            continue
        dest = mdir / spec.filename
        if dest.exists() and dest.stat().st_size == spec.size_bytes:
            log.debug("%s already present", spec.name)
            out[key] = dest
            continue
        try:
            _download(spec.url, dest, spec.size_bytes)
        except (urllib.error.URLError, IOError) as exc:
            raise RuntimeError(f"could not fetch {spec.name}: {exc}") from exc
        log.info("%s ok (%d bytes)", spec.name, spec.size_bytes)
        out[key] = dest
    return out


def missing(models_dir: Path | None = None) -> list[str]:
    mdir = models_dir or PATHS.models
    return [
        key
        for key, spec in MODELS.items()
        if not (mdir / spec.filename).exists()
        or (mdir / spec.filename).stat().st_size != spec.size_bytes
    ]
