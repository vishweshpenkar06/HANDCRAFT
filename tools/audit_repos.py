"""Clone the masterplan's reference repositories into vendor_refs/ (git-ignored).

Re-implements the file-name and license-detection half of masterplan §3 so the audit
is reproducible instead of a one-off manual step. Read-only against the network apart
from the clones themselves.

Usage:
    python tools/audit_repos.py            # clone what is missing, then audit
    python tools/audit_repos.py --no-clone # audit using whatever is already cloned
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

VENDOR = Path(__file__).resolve().parents[1] / "vendor_refs"

# (slug, url, why the masterplan wanted it)
REFERENCES: list[tuple[str, str, str]] = [
    ("minecraftCVcontroller", "minjunminji/minecraftCVcontroller", "closest existing project"),
    ("Minecraft-CV", "prisha7217/Minecraft-CV", "priority classifier + 3-frame stability"),
    ("Minecraft_Gesture_Control", "Sal-Faris/Minecraft_Gesture_Control", "head pose + hands"),
    ("Hand-Gesture-Minecraft-Controller", "Aruniaaa/Hand-Gesture-Minecraft-Controller", "MediaPipe baseline"),
    ("auracontrol", "zorochan32/auracontrol", "hand + voice control"),
    ("Eyetracker", "Elias2012-dev/Eyetracker", "webcam -> UDP -> Fabric"),
    ("Despotes", "NDBlockConnect/Despotes", "in-process control channel + op log"),
    ("MidnightControls", "TeamMidnightDust/MidnightControls", "input->action abstraction"),
    ("hand_gestures", "Minfey/hand_gestures", "many gestures, hold/cooldown"),
    ("Gamebody", "everythingishacked/Gamebody", "CSV full-body key mapping"),
    ("Pose2Input-MK9", "ra101/Pose2Input-MK9", "geometric pose rules, idle skip"),
    ("InScroll", "BOSS294/InScroll", "calibration UX"),
    ("HandCam-Control", "fikriaf/HandCam-Control", "event-bus structure"),
    ("OneEuroFilter-casiez", "casiez/OneEuroFilter", "canonical 1 euro filter"),
    ("OneEuroFilter-jaantollander", "jaantollander/oneeurofilter", "readable 1 euro filter"),
    ("mindcraft", "mindcraft-bots/mindcraft", "LLM mineflayer agent"),
    ("minecraft-mcp-server", "yuniko-software/minecraft-mcp-server", "MCP mineflayer bot"),
    ("fabric-example-mod", "FabricMC/fabric-example-mod", "official mod template"),
]

# SPDX ids that permit adaptation with attribution.
PERMISSIVE = {"MIT", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0", "ISC", "Unlicense", "0BSD"}
# Copyleft: learn the idea, write our own code.
COPYLEFT = {"GPL-2.0", "GPL-3.0", "AGPL-3.0", "LGPL-2.1", "LGPL-3.0"}


@dataclass
class Finding:
    slug: str
    url: str
    purpose: str
    cloned: bool = False
    empty: bool = False
    license_files: list[str] = field(default_factory=list)
    spdx_guess: str = "NONE"
    decision: str = "REIMPLEMENT"
    last_commit: str = "?"
    stars: str = "?"
    files: int = 0
    note: str = ""

    @property
    def row(self) -> str:
        return (
            f"| [{self.slug}]({self.url}) | {self.spdx_guess} | {self.last_commit} | "
            f"{self.stars} | {'yes' if self.cloned else 'no'} | {self.files} | "
            f"{self.decision} | {self.note} |"
        )


HEADER = (
    "| repo | license | last commit | stars | cloned | files | decision | note |\n"
    "|---|---|---|---|---|---|---|---|"
)


def _run(args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args, cwd=cwd, capture_output=True, text=True, timeout=900, check=False
    )


def clone(slug: str, url: str, depth: int = 1) -> bool:
    dest = VENDOR / slug
    if dest.exists():
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = _run(["git", "clone", "--depth", str(depth), f"https://github.com/{url}.git", str(dest)])
    if r.returncode != 0:
        print(f"  clone failed: {slug}: {r.stderr.strip().splitlines()[-1:]}")
        dest.mkdir(parents=True, exist_ok=True)
        return False
    return True


def detect_license(path: Path) -> tuple[str, list[str]]:
    """Return (spdx_guess, license_file_names) by reading the LICENSE file itself.

    masterplan §3.2 requires the LICENSE *file*; a README badge proves nothing, and a
    repo with no license file is "all rights reserved", which is the case most likely
    to be got wrong.
    """
    found: list[str] = []
    text = ""
    for name in ("LICENSE", "LICENSE.txt", "LICENSE.md", "LICENCE", "COPYING", "LICENSE-MIT"):
        p = path / name
        if p.exists() and p.is_file():
            found.append(name)
            text += p.read_text(encoding="utf-8", errors="replace")[:8000]

    if not found:
        for p in sorted(path.rglob("*")):
            if p.is_file() and p.stat().st_size < 200_000:
                try:
                    body = p.read_text(encoding="utf-8", errors="replace")[:8000]
                except OSError:
                    continue
                if re.search(r"\bMIT License\b", body) and "Permission is hereby granted" in body:
                    found.append(f"{p.relative_to(path)} (embedded)")
                    text += body
                    break

    head = text[:6000]
    if "Apache License" in text and "Version 2.0" in text:
        return "Apache-2.0", found
    if "GNU AFFERO" in text:
        return "AGPL-3.0", found
    if "GNU GENERAL PUBLIC LICENSE" in text and "Version 3" in text:
        return "GPL-3.0", found
    if "GNU LESSER GENERAL PUBLIC" in text:
        return "LGPL", found
    if "GNU GENERAL PUBLIC LICENSE" in text:
        return "GPL", found
    if "Permission is hereby granted, free of charge" in head:
        return "MIT", found
    if "Redistribution and use in source and binary forms" in head:
        return "BSD", found
    if not found:
        return "NONE", found
    return "UNKNOWN", found


def git_facts(path: Path) -> tuple[str, int]:
    if not (path / ".git").exists():
        return "?", 0
    last = _run(["git", "log", "-1", "--format=%cs %h"], cwd=path)
    when = last.stdout.strip() or "?"
    files = sum(1 for p in path.rglob("*") if p.is_file() and ".git/" not in str(p).replace("\\", "/"))
    return when, files


def audit(slug: str, url: str, purpose: str, allow_clone: bool) -> Finding:
    dest = VENDOR / slug
    finding = Finding(slug=slug, url=f"https://github.com/{url}", purpose=purpose)
    if not dest.exists() and allow_clone:
        finding.cloned = clone(slug, url)
    elif dest.exists():
        finding.cloned = True

    if finding.cloned and dest.exists():
        finding.spdx_guess, finding.license_files = detect_license(dest)
        finding.last_commit, finding.files = git_facts(dest)
        finding.empty = finding.files == 0

    if not finding.cloned:
        finding.decision = "UNAVAILABLE"
        finding.note = "clone failed; repo may be deleted, private or renamed"
    elif finding.empty:
        finding.decision = "REFERENCE-ONLY"
        finding.note = "cloned but contains no files; cannot be a reference"
    elif finding.spdx_guess in PERMISSIVE:
        finding.decision = "ADAPT"
        finding.note = f"{finding.spdx_guess}; keep the copyright header, record in THIRD_PARTY.md"
    elif finding.spdx_guess in COPYLEFT:
        finding.decision = "REIMPLEMENT"
        finding.note = f"{finding.spdx_guess} copyleft; do not copy code"
    else:
        finding.decision = "REIMPLEMENT"
        finding.note = "no LICENSE file => all rights reserved"
    return finding


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-clone", action="store_true", help="audit only what is already cloned")
    ap.add_argument("--json", action="store_true", help="emit JSON instead of a markdown table")
    ap.add_argument("--out", type=Path, help="write the markdown table here")
    args = ap.parse_args()

    VENDOR.mkdir(parents=True, exist_ok=True)
    print(f"auditing {len(REFERENCES)} references into {VENDOR}\n")

    findings = []
    for slug, url, purpose in REFERENCES:
        f = audit(slug, url, purpose, allow_clone=not args.no_clone)
        findings.append(f)
        print(f"  {f.decision:<15} {f.spdx_guess:<12} {slug}")

    counts: dict[str, int] = {}
    for f in findings:
        counts[f.decision] = counts.get(f.decision, 0) + 1

    if args.json:
        print(json.dumps([vars(f) for f in findings], indent=2, default=str))
        return 0

    table = "\n".join([HEADER, *(f.row for f in findings)])
    summary = "\n\n" + "  ".join(f"{k}: {v}" for k, v in sorted(counts.items()))
    body = table + "\n\n### Counts\n\n  " + summary.strip() + "\n"

    if args.out:
        args.out.write_text(body, encoding="utf-8")
        print(f"\nwrote {args.out}")
    else:
        print("\n" + body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
