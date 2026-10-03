"""`handcraft doctor` -- everything the masterplan's setup checklist needs, as one
pass/fail table. Read-only: it opens the camera briefly, downloads nothing, and
starts nothing that can send input.
"""

from __future__ import annotations

import ctypes
import importlib
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from . import models as model_store
from .config import load as load_config
from .logutil import get
from .paths import PATHS

log = get("doctor")

MIN_FPS = 15.0
TARGET_FPS = 30.0


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""
    # Optional checks never fail the run; they exist to be read.
    optional: bool = False

    @property
    def status(self) -> str:
        if self.ok:
            return "PASS"
        return "WARN" if self.optional else "FAIL"


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)

    def add(self, *checks: Check) -> None:
        self.checks.extend(checks)

    @property
    def failed(self) -> list[Check]:
        return [c for c in self.checks if not c.ok and not c.optional]

    @property
    def warned(self) -> list[Check]:
        return [c for c in self.checks if not c.ok and c.optional]

    def render(self) -> str:
        width = max((len(c.name) for c in self.checks), default=10)
        lines = ["", "HandCraft doctor", "=" * (width + 34)]
        for c in self.checks:
            lines.append(f"  [{c.status}] {c.name.ljust(width)}  {c.detail}")
        lines.append("=" * (width + 34))
        lines.append(
            f"  {len(self.checks) - len(self.failed) - len(self.warned)} pass, "
            f"{len(self.failed)} fail, {len(self.warned)} warn"
        )
        return "\n".join(lines)


# --- individual checks -------------------------------------------------------

# import name -> distribution name, where the two differ
_DIST_NAMES = {
    "cv2": "opencv-contrib-python",
    "yaml": "pyyaml",
    "pydirectinput": "pydirectinput",
    "pynput": "pynput",
}


def _dist_version(module: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(_DIST_NAMES.get(module, module))
    except PackageNotFoundError:
        return None


def check_python() -> Check:
    v = sys.version_info
    ok = v.major == 3 and v.minor == 12
    return Check(
        "python",
        ok,
        f"{v.major}.{v.minor}.{v.micro} on {platform.machine()} "
        f"({platform.system()}) -- need 3.12.x (mediapipe 1.0.1 classifiers stop at 3.12)",
    )


def check_packages() -> list[Check]:
    out = []
    for mod, why in (
        ("mediapipe", "Tasks API: HandLandmarker + PoseLandmarker"),
        ("cv2", "capture and the overlay window (openCV-contrib-python)"),
        ("numpy", "landmark arrays"),
        ("pydantic", "config validation"),
        ("yaml", "config files"),
        ("pydirectinput", "Backend A: OS key/mouse injection"),
        ("pynput", "global emergency hotkey"),
        ("psutil", "CPU/RAM metrics"),
    ):
        try:
            m = importlib.import_module(mod)
            # Several of these ship no __version__; the installed distribution does.
            ver = getattr(m, "__version__", None) or _dist_version(mod)
            out.append(Check(f"import {mod}", True, ver or "installed"))
        except Exception as exc:  # noqa: BLE001 - doctor reports anything
            out.append(Check(f"import {mod}", False, f"{type(exc).__name__}: {exc} -- {why}"))
    # mediapipe 1.0.x only exposes its subpackages after the top level is imported.
    try:
        importlib.import_module("mediapipe")
        from mediapipe.tasks.python import vision  # noqa: F401

        out.append(Check("mediapipe tasks API", True, "HandLandmarker/PoseLandmarker importable"))
    except Exception as exc:  # noqa: BLE001
        out.append(Check("mediapipe tasks API", False, f"{type(exc).__name__}: {exc}"))
    return out


def check_config() -> Check:
    try:
        cfg = load_config()
    except Exception as exc:  # noqa: BLE001
        return Check("config", False, f"{type(exc).__name__}: {exc}")
    return Check(
        "config",
        True,
        f"4 files valid; {len(cfg.controls.gestures)} gesture bindings, "
        f"{len(cfg.gestures.priority)} gesture classes",
    )


def check_models() -> Check:
    gone = model_store.missing()
    if not gone:
        total = sum(model_store.MODELS[k].size_bytes for k in model_store.MODELS)
        return Check("models", True, f"all 4 bundles present ({total / 1e6:.0f} MB)")
    return Check("models", False, f"missing {', '.join(gone)} -- run `handcraft models`")


def check_camera(index: int = 0) -> list[Check]:
    try:
        import cv2
    except Exception:
        return [Check("camera", False, "opencv not importable, cannot probe")]

    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        return [
            Check(
                "camera",
                False,
                f"device {index} did not open. Close other camera apps, then set "
                f"capture.device in config/controls.yaml",
            )
        ]

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    # UVC cameras hand back one or two black frames while the sensor and exposure
    # settle. Probing frame 0 reports a pitch-black room on a perfectly good webcam.
    frame = None
    for _ in range(8):
        ok, candidate = cap.read()
        if ok and candidate is not None:
            frame = candidate
        elif frame is None and ok:
            frame = candidate
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    out = [Check("camera", True, f"device {index} opens, {width}x{height} @ {fps:.0f}fps reported")]
    if frame is None:
        out.append(Check("camera read", False, "opened but delivered no frames"))
        return out
    if fps and fps < MIN_FPS:
        out.append(Check("camera fps", False, f"{fps:.1f} < {MIN_FPS} minimum", optional=True))
    elif fps:
        out.append(Check("camera fps", True, f"{fps:.1f} fps (target {TARGET_FPS:.0f})"))
    mean_brightness = float(frame.mean())
    level = "ok" if 40 <= mean_brightness <= 200 else "too dark" if mean_brightness < 40 else "too bright"
    out.append(
        Check(
            "camera brightness",
            40 <= mean_brightness <= 200,
            f"mean {mean_brightness:.0f}/255 ({level})"
            + (" -- the lens cap is on, or the room needs a light" if mean_brightness <= 1 else ""),
            optional=True,
        )
    )
    return out


def check_minecraft() -> list[Check]:
    out: list[Check] = []
    root = Path(os.environ.get("APPDATA", "")) / ".minecraft" / "versions"
    if not root.exists():
        return [
            Check(
                "minecraft java",
                False,
                f"no launcher data at {root}. Install Minecraft Java Edition and create a "
                f"Creative Superflat world",
            )
        ]
    versions = sorted(p.name for p in root.iterdir() if p.is_dir())
    out.append(Check("minecraft java", True, f"{len(versions)} versions: {', '.join(versions[:6])}"))

    fabric = [v for v in versions if v.lower().startswith("fabric")]
    if not fabric:
        out.append(Check("fabric profile", False, "no Fabric profile -- needed for Backend B", optional=True))
        return out
    broken = [v for v in fabric if not (root / v / f"{v}.json").exists()]
    if broken:
        out.append(
            Check(
                "fabric profile",
                False,
                f"{', '.join(broken)} has no version JSON, so the launcher cannot start it. "
                f"Re-create the profile with the official Fabric installer for 1.21.8",
            )
        )
    else:
        out.append(Check("fabric profile", True, f"usable: {', '.join(fabric)}"))
    return out


def check_jdk() -> Check:
    candidates = [
        os.environ.get("JAVA_HOME"),
        r"C:\Program Files\Eclipse Adoptium\jdk-21",
        r"C:\Program Files\Java\jdk-21",
    ]
    for cand in candidates:
        if cand and Path(cand, "bin", "java.exe").exists():
            return Check("jdk 21", True, cand)
    java = shutil.which("java")
    if java:
        try:
            ver = subprocess.run(
                [java, "-version"], capture_output=True, text=True, timeout=10
            ).stderr.splitlines()[0]
        except Exception:  # noqa: BLE001
            ver = "version unknown"
        major = ver.split('"')[1].split(".")[0] if '"' in ver else "?"
        ok = major == "21"
        return Check(
            "jdk 21",
            ok,
            f"{ver} at {java}" + ("" if ok else " -- Backend B needs 21 (JDK 25 targets MC 26.x)"),
            optional=True,
        )
    return Check("jdk 21", False, "no JDK found; Backend B needs Temurin 21", optional=True)


def check_privileges() -> Check:
    if platform.system() != "Windows":
        return Check("admin rights", True, "not Windows, n/a", optional=True)
    try:
        is_admin = bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:  # noqa: BLE001
        return Check("admin rights", False, "could not query", optional=True)
    return Check(
        "admin rights",
        True,
        "elevated" if is_admin else "not elevated -- Backend A mouse injection usually needs admin",
        optional=not is_admin,
    )


def check_vendor_refs() -> Check:
    path = PATHS.root / "vendor_refs"
    n = len(list(path.iterdir())) if path.exists() else 0
    return Check(
        "vendor_refs",
        n > 0,
        f"{n} reference clones (Phase 1)" if n else "not cloned yet -- Phase 1 does this",
        optional=True,
    )


def run(probe_camera: bool = True) -> Report:
    report = Report()
    report.add(check_python())
    report.add(*check_packages())
    report.add(check_config())
    report.add(check_models())
    if probe_camera:
        report.add(*check_camera())
    report.add(*check_minecraft())
    report.add(check_jdk())
    report.add(check_privileges())
    report.add(check_vendor_refs())
    return report
