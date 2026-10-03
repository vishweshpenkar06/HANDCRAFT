"""The project's vocabulary: every name that appears in YAML or on the wire.

One module so `controls.yaml`, `gestures.yaml` and the recognition code cannot
drift apart. Config validation imports these enums, which means a typo in a YAML
file is a load-time error instead of a gesture that silently never fires.
"""

from __future__ import annotations

from enum import StrEnum


class HandGesture(StrEnum):
    """Static hand shapes. Priority order is defined in ``gestures.yaml``."""

    OPEN_PALM = "OPEN_PALM"
    FIST = "FIST"
    PINCH = "PINCH"
    POINT = "POINT"
    TWO_FINGER = "TWO_FINGER"
    THREE_FINGER = "THREE_FINGER"
    THUMB_UP = "THUMB_UP"
    THUMB_DOWN = "THUMB_DOWN"
    UNKNOWN = "UNKNOWN"


class BodyMotion(StrEnum):
    """Dynamic motions over a rolling window."""

    HAND_SWIPE_LEFT = "HAND_SWIPE_LEFT"
    HAND_SWIPE_RIGHT = "HAND_SWIPE_RIGHT"
    HAND_SWIPE_UP = "HAND_SWIPE_UP"
    HAND_SWIPE_DOWN = "HAND_SWIPE_DOWN"
    PUNCH = "PUNCH"
    STAB = "STAB"
    BODY_LEAN_LEFT = "BODY_LEAN_LEFT"
    BODY_LEAN_RIGHT = "BODY_LEAN_RIGHT"
    BODY_LEAN_FORWARD = "BODY_LEAN_FORWARD"
    UPWARD_BODY_BURST = "UPWARD_BODY_BURST"
    DOWNWARD_BODY_DROP = "DOWNWARD_BODY_DROP"
    RHYTHMIC_ARM_SWING = "RHYTHMIC_ARM_SWING"
    STATIONARY = "STATIONARY"
    RUNE = "RUNE"
    CUSTOM = "CUSTOM"


class SemanticAction(StrEnum):
    """What recognition emits. Only ``control/`` turns these into real input."""

    # locomotion
    MOVE_FORWARD = "MOVE_FORWARD"
    MOVE_BACK = "MOVE_BACK"
    STRAFE_LEFT = "STRAFE_LEFT"
    STRAFE_RIGHT = "STRAFE_RIGHT"
    SPRINT = "SPRINT"
    JUMP = "JUMP"
    SNEAK = "SNEAK"
    # camera
    LOOK_DELTA = "LOOK_DELTA"
    LOOK_CLUTCH = "LOOK_CLUTCH"
    # cursor
    CURSOR_MOVE = "CURSOR_MOVE"
    CURSOR_GRAB = "CURSOR_GRAB"
    CURSOR_RELEASE = "CURSOR_RELEASE"
    CURSOR_CLICK = "CURSOR_CLICK"
    # interaction
    ATTACK_PRESS = "ATTACK_PRESS"
    ATTACK_RELEASE = "ATTACK_RELEASE"
    USE_PRESS = "USE_PRESS"
    USE_RELEASE = "USE_RELEASE"
    # ui
    HOTBAR_NEXT = "HOTBAR_NEXT"
    HOTBAR_PREV = "HOTBAR_PREV"
    HOTBAR_SET = "HOTBAR_SET"
    INVENTORY_TOGGLE = "INVENTORY_TOGGLE"
    MODE_TOGGLE = "MODE_TOGGLE"
    # meta
    ARM_TOGGLE = "ARM_TOGGLE"
    ESTOP = "ESTOP"
    RUNE_CAST = "RUNE_CAST"
    NONE = "NONE"


class Backend(StrEnum):
    AUTO = "auto"
    OS = "os"
    MOD = "mod"
    DRY_RUN = "dry_run"
