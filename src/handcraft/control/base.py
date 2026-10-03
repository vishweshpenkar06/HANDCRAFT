"""Controller interface and backend selection.

`control/` is the only package allowed to touch the OS or the network. Everything above
it imports `MinecraftController` from here and cannot tell which backend it has.
"""

from .dry_run import DEAD, DEFAULT_KEYS, DryRunBackend, KeyEvent, KeyState, KeyStateTracker
from .safety import (
    ArmState,
    MinecraftController,
    SafetyEvent,
    SafetyManager,
    SafetyReason,
    pick_backend,
)

__all__ = [
    "DEAD",
    "DEFAULT_KEYS",
    "ArmState",
    "DryRunBackend",
    "KeyEvent",
    "KeyState",
    "KeyStateTracker",
    "MinecraftController",
    "SafetyEvent",
    "SafetyManager",
    "SafetyReason",
    "pick_backend",
]
