"""`handcraft` command line.

One entry point instead of a dozen scripts in tools/. Subcommands that land in
later phases say so and exit non-zero, rather than pretending to work.
"""

from __future__ import annotations

import argparse
import sys

from . import __version__


def _doctor(args: argparse.Namespace) -> int:
    from .doctor import run

    report = run(probe_camera=not args.no_camera)
    print(report.render())
    return 1 if report.failed else 0


def _models(args: argparse.Namespace) -> int:
    from .models import MODELS, ensure, missing

    if args.list:
        for spec in MODELS.values():
            print(f"{spec.name:24} {spec.size_bytes / 1e6:6.1f} MB  {spec.url}")
        return 0

    gone = missing()
    if not gone and not args.force:
        print(f"all {len(MODELS)} model bundles already present in models/")
        return 0

    keys = None if args.force else gone
    ensure(keys=keys)
    print(f"downloaded {len(keys or MODELS)} bundle(s) into models/")
    return 0


# Phases that have not been written yet. Each entry is (command, phase).
_NOT_YET = {
    "run": "Phase 2 (capture) onward",
    "calibrate": "Phase 10",
    "tutorial": "Phase 10",
    "record": "Phase 5",
    "replay": "Phase 5",
    "bench": "Phase 16",
    "features": "custom-gesture trainer, Phase 17",
}


def _pending(command: str) -> int:
    print(f"`handcraft {command}` lands in {_NOT_YET[command]}.", file=sys.stderr)
    print("Available now: `handcraft doctor`, `handcraft models`.", file=sys.stderr)
    return 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="handcraft", description=__doc__)
    p.add_argument("--version", action="version", version=f"handcraft {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("doctor", help="check the environment and print a pass/fail table")
    d.add_argument("--no-camera", action="store_true", help="skip opening the webcam")
    d.set_defaults(func=_doctor)

    m = sub.add_parser("models", help="download the MediaPipe model bundles")
    m.add_argument("--force", action="store_true", help="re-download even if present")
    m.add_argument("--list", action="store_true", help="print the URLs and sizes, download nothing")
    m.set_defaults(func=_models)

    for name, help_text in (
        ("run", "start the live pipeline"),
        ("calibrate", "record a calibration profile"),
        ("tutorial", "run HandCraft Academy"),
        ("record", "record a landmark session to JSONL"),
        ("replay", "replay a recorded session through the pipeline"),
        ("bench", "measure capture/inference/action latency"),
    ):
        sp = sub.add_parser(name, help=help_text)
        sp.set_defaults(func=lambda _a, c=name: _pending(c))

    f = sub.add_parser("features", help="train a personal gesture (30-second trainer)")
    f.set_defaults(func=lambda _a: _pending("features"))

    return p


def main(argv: list[str] | None = None) -> int:
    from .logutil import setup

    setup()
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
