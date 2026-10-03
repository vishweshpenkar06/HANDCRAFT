"""Record and replay landmark sessions.

The whole point: every test after Phase 5 runs with no webcam, no MediaPipe and no
Minecraft. A recorded session is JSONL -- one frame per line, landmarks only, small
enough to commit or attach to a bug report.

Recording landmarks rather than video is a deliberate trade: 30x smaller, exactly
reproducible, and no privacy problem with a video of someone's room. It cannot be
used to re-run inference, which is what Phase 4's filter benchmark needs instead --
that one works on synthetic trajectories.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from .landmarks import Frame, HandSample, Handedness, PoseSample, now

SCHEMA = 1


def _frame_to_row(frame: Frame) -> dict[str, Any]:
    hands: dict[str, Any] = {}
    for which, h in frame.hands.items():
        hands[str(which)] = {
            "lm": np.round(h.landmarks, 5).tolist(),
            "score": round(float(h.score), 4),
        }
    row: dict[str, Any] = {"i": frame.index, "t": round(frame.t, 5), "dt": round(frame.dt, 5)}
    if hands:
        row["hands"] = hands
    if frame.pose is not None:
        row["pose"] = {"lm": np.round(frame.pose.landmarks, 5).tolist()}
    return row


def _row_to_frame(row: dict[str, Any]) -> Frame:
    hands: dict[Handedness, HandSample] = {}
    for which, payload in (row.get("hands") or {}).items():
        lm = np.asarray(payload["lm"], dtype=np.float32).reshape(21, 3)
        hands[Handedness(which)] = HandSample(
            landmarks=lm,
            handedness=Handedness(which),
            score=float(payload.get("score", 1.0)),
        )
    pose = None
    if "pose" in row:
        pose = PoseSample(landmarks=np.asarray(row["pose"]["lm"], dtype=np.float32).reshape(33, 3))
    return Frame(
        t=float(row["t"]),
        dt=float(row.get("dt", 0.0)),
        hands=hands,
        pose=pose,
        index=int(row.get("i", 0)),
    )


class SessionRecorder:
    """Writes frames as JSONL, one per line, flushed as it goes.

    Line-buffered so a crash or an emergency stop still leaves a usable file.
    """

    def __init__(self, path: Path, meta: dict[str, Any] | None = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w", encoding="utf-8", buffering=1)
        self._fh.write(json.dumps({"schema": SCHEMA, "meta": meta or {}}) + "\n")
        self.frames = 0

    def write(self, frame: Frame) -> None:
        self._fh.write(json.dumps(_frame_to_row(frame), separators=(",", ":")) + "\n")
        self.frames += 1

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> SessionRecorder:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class Replay:
    """Iterates a recorded session at its original or a chosen rate."""

    def __init__(self, path: Path, speed: float = 1.0, loop: bool = False) -> None:
        self.path = Path(path)
        self.speed = max(0.05, speed)
        self.loop = loop
        self.meta: dict[str, Any] = {}
        self._rows: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        with self.path.open(encoding="utf-8") as fh:
            for lineno, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if lineno == 0 and row.get("schema"):
                    if int(row["schema"]) != SCHEMA:
                        raise ValueError(
                            f"{self.path}: schema {row['schema']} != {SCHEMA}; re-record it"
                        )
                    self.meta = row.get("meta") or {}
                    continue
                self._rows.append(row)

    def __len__(self) -> int:
        return len(self._rows)

    def frames(self) -> list[Frame]:
        return [_row_to_frame(r) for r in self._rows]

    def __iter__(self) -> Iterator[Frame]:
        if not self._rows:
            return iter(())
        while True:
            prev: float | None = None
            for row in self._rows:
                frame = _row_to_frame(row)
                if prev is not None:
                    # Replay in real time so time-based filters and cooldowns behave
                    # exactly as they did live; speed scales the wall-clock wait only.
                    import time

                    time.sleep(min(max(frame.dt, 0.0) / self.speed, 0.25))
                prev = frame.t
                yield frame
            if not self.loop:
                return

    def labels(self) -> list[str]:
        return self.meta.get("labels", [])


def list_sessions(recordings_dir: Path) -> list[dict[str, Any]]:
    if not recordings_dir.exists():
        return []
    out = []
    for p in sorted(recordings_dir.glob("*.jsonl")):
        try:
            with p.open(encoding="utf-8") as fh:
                head = fh.readline()
            meta = json.loads(head).get("meta", {}) if head.strip() else {}
        except (OSError, json.JSONDecodeError):
            continue
        out.append({"name": p.stem, "path": p, "meta": meta, "size": p.stat().st_size})
    return out


@dataclass
class Recording:
    path: Path
    frames: int
    meta: dict[str, Any]

    @property
    def duration_s(self) -> float:
        return float(self.meta.get("duration_s", 0.0))

    @property
    def label(self) -> str:
        return str(self.meta.get("label", "unlabelled"))


def session_path(recordings_dir: Path, label: str, index: int) -> Path:
    stamp = now()
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)[:40] or "session"
    return Path(recordings_dir) / f"{safe}_{stamp:.0f}_{index:03d}.jsonl"
