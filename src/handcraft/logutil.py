"""Logging: human-readable console + machine-readable JSONL.

The JSONL sink is the project's only telemetry channel (overlay, metrics and the
mod's op log all speak it). One writer, appended line-buffered, so a crashed run
still leaves a readable tail.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
from pathlib import Path
from typing import Any

_LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)-18s %(message)s"

_configured = False
_jsonl_lock = threading.Lock()


def setup(level: str = "INFO", log_file: Path | None = None) -> None:
    """Idempotent root-logger setup. Safe to call from CLI and from tests."""
    global _configured
    root = logging.getLogger()
    if _configured:
        root.setLevel(level.upper())
        return

    root.setLevel(level.upper())
    for h in list(root.handlers):
        root.removeHandler(h)

    stream = logging.StreamHandler(sys.stderr)
    stream.setFormatter(logging.Formatter(_LOG_FORMAT))
    root.addHandler(stream)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(logging.Formatter(_LOG_FORMAT))
        root.addHandler(fh)

    logging.getLogger("handcraft").setLevel(level.upper())
    _configured = True


def get(name: str) -> logging.Logger:
    return logging.getLogger(f"handcraft.{name}")


class JsonlWriter:
    """Append-only JSONL sink.

    ponytail: stdlib `json` + a file handle is the whole requirement. Swap for a
    queue + background thread if disk I/O ever shows up in the latency profile.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = path.open("a", encoding="utf-8", buffering=1)

    def write(self, **fields: Any) -> None:
        record = {"ts": time.time(), **fields}
        line = json.dumps(record, separators=(",", ":"), default=str)
        with _jsonl_lock:
            self._fh.write(line + "\n")

    def close(self) -> None:
        with _jsonl_lock:
            if not self._fh.closed:
                self._fh.close()

    def __enter__(self) -> JsonlWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
