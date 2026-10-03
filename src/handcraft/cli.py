"""`handcraft` command line.

One entry point instead of a dozen scripts in tools/. Subcommands that have not been
written yet say so and exit non-zero, rather than pretending to work.

app.py is wiring only (masterplan §16.1); this module only parses arguments.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__


def _config(args: argparse.Namespace):
    from .config import load

    return load(profile=args.profile)


def _doctor(args: argparse.Namespace) -> int:
    from .doctor import run

    report = run(probe_camera=not args.no_camera)
    print(report.render())
    return 1 if report.failed else 0


def _models(args: argparse.Namespace) -> int:
    from .models import MODELS, ensure, missing

    if args.list:
        for spec in MODELS.values():
            print(f"{spec.filename:28} {spec.size_bytes / 1e6:6.1f} MB  {spec.url}")
        return 0
    gone = missing()
    if not gone and not args.force:
        print(f"all {len(MODELS)} model bundles already present in {args.dir or 'models/'}")
        return 0
    keys = None if args.force else gone
    ensure(keys=keys, models_dir=args.dir)
    print(f"downloaded {len(keys or MODELS)} bundle(s)")
    return 0


def _run(args: argparse.Namespace) -> int:
    from .app import run_live

    return run_live(_config(args), dry_run=args.dry_run, record=args.record)


def _record(args: argparse.Namespace) -> int:
    from .app import record_session

    path = record_session(_config(args), args.label, args.seconds, args.device)
    print(f"saved {path}")
    return 0


def _replay(args: argparse.Namespace) -> int:
    from .app import replay_session

    if not args.path.exists():
        available = []
        from .paths import PATHS

        for item in __import__("handcraft.recording", fromlist=["list_sessions"]).list_sessions(
            PATHS.recordings
        ):
            available.append(item["name"])
        print(f"no such session: {args.path}", file=sys.stderr)
        if available:
            print("recorded sessions:", ", ".join(available), file=sys.stderr)
        return 1
    replay_session(_config(args), args.path, args.speed)
    return 0


def _calibrate(args: argparse.Namespace) -> int:
    from .app import calibrate

    return calibrate(_config(args), args.name, args.seconds)


def _tutorial(args: argparse.Namespace) -> int:
    try:
        import cv2  # noqa: F401
    except ImportError:
        print("the tutorial needs opencv", file=sys.stderr)
        return 1
    from .app import run_live

    # The tutorial runs on the dry-run backend: no Minecraft input, ever.
    print("HandCraft Academy needs a webcam and a display. Press 's' to skip, 'q' to quit.")
    return run_live(_config(args), dry_run=True)


def _bench(args: argparse.Namespace) -> int:
    from .app import benchmark

    return benchmark(_config(args), args.seconds)


def _features(args: argparse.Namespace) -> int:
    print(
        "The 30-second personal gesture trainer lands with the Phase 17 signature\n"
        "features. Rune casting (`handcraft run --runes`) is available now via the\n"
        "RuneRecognizer in handcraft.recognition.runes.",
        file=sys.stderr,
    )
    return 2


_NOT_YET = ("features",)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="handcraft", description=__doc__)
    p.add_argument("--version", action="version", version=f"handcraft {__version__}")
    p.add_argument("--profile", help="calibration profile name from config/profiles/")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("doctor", help="check the environment and print a pass/fail table")
    d.add_argument("--no-camera", action="store_true", help="skip opening the webcam")
    d.set_defaults(func=_doctor)

    m = sub.add_parser("models", help="download the MediaPipe model bundles")
    m.add_argument("--force", action="store_true", help="re-download even if present")
    m.add_argument("--list", action="store_true", help="print URLs and sizes, download nothing")
    m.add_argument("--dir", type=Path, help="target directory (default models/)")
    m.set_defaults(func=_models)

    r = sub.add_parser("run", help="start the live pipeline")
    r.add_argument("--dry-run", action="store_true", help="never touch the game (safe default for a first run)")
    r.add_argument("--record", metavar="LABEL", help="also write the session to data/recordings")
    r.set_defaults(func=_run)

    rec = sub.add_parser("record", help="record a landmark session to JSONL")
    rec.add_argument("label", help="session label, used to name the file")
    rec.add_argument("--seconds", type=float, default=10.0)
    rec.add_argument("--device", type=int, default=None)
    rec.set_defaults(func=_record)

    rep = sub.add_parser("replay", help="replay a recorded session through the pipeline")
    rep.add_argument("path", type=Path, nargs="?", default=Path("data/recordings/latest.jsonl"))
    rep.add_argument("--speed", type=float, default=1.0, help="0 = as fast as possible")
    rep.set_defaults(func=_replay)

    c = sub.add_parser("calibrate", help="record a calibration profile")
    c.add_argument("name", help="profile name")
    c.add_argument("--seconds", type=float, default=8.0)
    c.set_defaults(func=_calibrate)

    t = sub.add_parser("tutorial", help="run HandCraft Academy (never sends game input)")
    t.set_defaults(func=_tutorial)

    b = sub.add_parser("bench", help="measure capture/inference/action latency on the camera")
    b.add_argument("--seconds", type=float, default=10.0)
    b.set_defaults(func=_bench)

    f = sub.add_parser("features", help="train a personal gesture")
    f.set_defaults(func=_features)

    return p


def main(argv: list[str] | None = None) -> int:
    from .logutil import setup

    setup()
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
