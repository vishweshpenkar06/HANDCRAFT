# Changelog

All notable changes to HandCraft. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Phase 0 — Environment

- Repository skeleton, `pyproject.toml`, `.gitignore` (excludes `vendor_refs/`, `models/*.task`).
- `uv` virtualenv on **Python 3.12.5** (3.12 is the highest version mediapipe 1.0.1 publishes
  classifiers for; 3.13 installs but is unclassified).
- Pinned `mediapipe==1.0.1` and `opencv-contrib-python` (5.0.0.93). `opencv-python` is
  **not** a dependency: mediapipe hard-requires the contrib build and two packages
  writing to `cv2` breaks the import.
- Four YAML configs with pydantic v2 validation, `extra="forbid"`, and enforced
  hysteresis ordering. Unknown keys are load errors.
- Calibration profiles are flat dotted-path overlays of `thresholds.yaml`.
- `handcraft doctor` — 16 checks, pass/fail/warn table, read-only.
- `handcraft models` — downloads the **4** model bundles that actually exist (53.7 MB
  total) with a byte-size guard against truncated downloads.
- 39 tests, including `tests/test_mediapipe_api.py`, which pins the mediapipe 1.0.1
  API contract discovered by probing a live install.

### Verified environment

| Item | Value |
|---|---|
| Python | 3.12.5 (`uv venv --python 3.12`) |
| mediapipe | 1.0.1 |
| opencv-contrib-python | 5.0.0.93 |
| numpy | 2.5.3 |
| Webcam | `USB2.0 HD UVC WebCam` — opens, 640x480 |
| Minecraft | 1.21.8 / 1.21.11 present; **Fabric 1.21.8 profile is broken** (no version JSON) |
| JDK | 25 installed; Backend B needs 21 |

### Measured

- Model download: 4 bundles, 53.66 MB, ~11 s.
- `pytest`: 39 passed, 2.2 s.
