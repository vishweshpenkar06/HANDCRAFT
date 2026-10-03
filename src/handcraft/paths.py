"""Canonical filesystem locations.

One place, so nothing else does path arithmetic. `HANDCRAFT_ROOT` can be set to run
against a different config tree (used by tests and by the tutorial's practice arena).
"""

from __future__ import annotations

import os
from pathlib import Path

# src/handcraft/paths.py -> src/handcraft -> src -> repo root
REPO_ROOT = Path(__file__).resolve().parents[2]


def _root() -> Path:
    env = os.environ.get("HANDCRAFT_ROOT")
    return Path(env).resolve() if env else REPO_ROOT


class Paths:
    """Resolved lazily so a test can point HANDCRAFT_ROOT somewhere else."""

    @property
    def root(self) -> Path:
        return _root()

    @property
    def config(self) -> Path:
        return self.root / "config"

    @property
    def profiles(self) -> Path:
        return self.config / "profiles"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def recordings(self) -> Path:
        return self.data / "recordings"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    def ensure(self) -> None:
        for p in (self.config, self.profiles, self.models, self.data, self.recordings, self.logs):
            p.mkdir(parents=True, exist_ok=True)


PATHS = Paths()
