"""The virtual inventory cursor: index fingertip drives the mouse, pinch grabs.

masterplan Â§9.1 and Â§13: while a GUI is open, the right index fingertip positions the
cursor and **pinch = grab, move = drag, release = drop**.

Two things make this feel right rather than fiddly:

* **Relative cursor motion with a clutch.** The fingertip moves the cursor by its
  *delta*, not by its absolute position. Absolute positioning means the cursor jumps
  to wherever the hand happens to be when the screen opens, which is unusable in a
  2-D inventory grid.
* **Grab is a level, click is an edge.** Holding a stack follows the hand (drag);
  releasing drops it. A per-frame click would scatter items across the grid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..actions.semantic import Cursor
from ..config import Controls, Thresholds
from ..temporal.engine import PinchFSM, PinchState, Smoother


@dataclass
class CursorCalibration:
    """Where the hand rests when the cursor should stay put."""

    neutral_x: float = 0.0
    neutral_y: float = 0.0
    span: float = 0.30  # shoulder widths of hand travel across the whole screen
    gain: float = 3.0  # screen fractions per shoulder width of hand movement


@dataclass
class InventoryCursor:
    """Owns cursor position and the grab/drag/release state machine."""

    thresholds: Thresholds
    calibration: CursorCalibration = field(default_factory=CursorCalibration)
    x: float = 0.5
    y: float = 0.5
    enabled: bool = True
    _pinch: PinchFSM = field(init=False)
    _sx: Smoother = field(init=False)
    _sy: Smoother = field(init=False)
    _prev_tip: np.ndarray | None = field(default=None, init=False)
    _was_active: bool = field(default=False, init=False)
    _pending_click: str = field(default="", init=False)

    def __post_init__(self) -> None:
        self._pinch = PinchFSM(
            enter=self.thresholds.hand.pinch_enter,
            exit=self.thresholds.hand.pinch_exit,
            min_hold_ms=self.thresholds.temporal.min_hold_ms,
        )
        # Heavier smoothing than the camera: a cursor that jitters makes precise
        # item placement impossible, and a cursor can afford more lag than a camera.
        self._sx = Smoother(0.35)
        self._sy = Smoother(0.35)

    def reset(self) -> None:
        self._pinch.reset()
        self._prev_tip = None
        self._pending_click = ""
        self._was_active = False
        self.x, self.y = 0.5, 0.5

    def release(self) -> None:
        self._pinch.reset()
        self._prev_tip = None
        self._pending_click = ""
        self._was_active = False

    # -- per-frame -----------------------------------------------------------

    def update(
        self,
        tip: np.ndarray | None,
        pinch_ratio: float | None,
        now_ms: float,
        dt: float,
    ) -> Cursor:
        """Advance the cursor by one frame and return the desired cursor state."""
        if not self.enabled:
            return Cursor(x=self.x, y=self.y)

        if tip is None:
            # Hand lost: freeze the cursor, and let go of anything held so the player
            # is never left dragging a stack they cannot see.
            self._prev_tip = None
            if self._pinch.grabbed:
                self._pinch.reset()
                self._pending_click = "left_up"
            return Cursor(x=self.x, y=self.y, click=self._take_click(), grabbed=False)

        tip = np.asarray(tip, dtype=np.float64)[:2]

        if self._prev_tip is not None and dt > 0:
            delta = tip - self._prev_tip
            neutral = np.array([self.calibration.neutral_x, self.calibration.neutral_y])
            relative = delta - (neutral * 0.0)  # delta is already relative to the hand
            gain = self.calibration.gain * (dt / (1.0 / 30.0))
            self.x = float(np.clip(self._sx.update(self.x + relative[0] * gain), 0.0, 1.0))
            self.y = float(np.clip(self._sy.update(self.y + relative[1] * gain), 0.0, 1.0))
        self._prev_tip = tip

        if pinch_ratio is not None:
            state = self._pinch.update(pinch_ratio, now_ms)
            # Edges only. The pinch state is a *level*: it stays ACTIVE for as long as
            # the fingers are together, so emitting on every frame sends twenty
            # left_downs for one grab and the inventory ends up scattering the stack.
            now_active = state is PinchState.ACTIVE
            if now_active and not self._was_active:
                self._pending_click = "left_down"
            elif not now_active and self._was_active:
                self._pending_click = "left_up"
            self._was_active = now_active

        return Cursor(x=self.x, y=self.y, click=self._take_click(), grabbed=self._pinch.grabbed)

    def _take_click(self) -> str:
        click, self._pending_click = self._pending_click, ""
        return click

    # -- helpers -------------------------------------------------------------

    def centre_hand(self, tip: np.ndarray) -> None:
        """Re-reference so the current hand position does not move the cursor."""
        self.calibration.neutral_x = float(tip[0])
        self.calibration.neutral_y = float(tip[1])
        self._prev_tip = None

    def goto(self, x: float, y: float) -> None:
        """Jump to a normalised position. Used by the tutorial's mock inventory."""
        self.x = float(np.clip(x, 0.0, 1.0))
        self.y = float(np.clip(y, 0.0, 1.0))

    def grid_step(self, cols: int, rows: int, col: int, row: int) -> tuple[float, float]:
        """Centre of a grid cell, for snapping a dragged stack to a slot."""
        return ((col + 0.5) / cols, (row + 0.5) / rows)

    @property
    def state(self) -> PinchState:
        return self._pinch.state

    @property
    def grabbed(self) -> bool:
        return self._pinch.grabbed


def dragging_distance(start: tuple[float, float], end: tuple[float, float]) -> float:
    return math.hypot(end[0] - start[0], end[1] - start[1])
