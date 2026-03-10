from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

from .grid import GridDefinition, normalize_points

try:
    from pynput import mouse  # type: ignore
except ImportError:  # pragma: no cover - optional dependency at runtime
    mouse = None


class CalibrationError(RuntimeError):
    """Raised when calibration fails (timeout or missing dependency)."""


@dataclass
class CalibrationEvent:
    step: int
    point: Optional[Tuple[int, int]] = None
    message: str = ""


class ScreenCalibrator:
    """Capture two global mouse clicks to delimit the chessboard region."""

    def __init__(self, callback: Optional[Callable[[CalibrationEvent], None]] = None) -> None:
        self._callback = callback

    def calibrate(self, timeout: float = 45.0) -> GridDefinition:
        if mouse is None:
            raise CalibrationError(
                "pynput is required for calibration; install it via `pip install pynput`."
            )

        points: List[Tuple[int, int]] = []
        event = threading.Event()

        def emit(step: int, point: Optional[Tuple[int, int]], message: str) -> None:
            if self._callback:
                self._callback(CalibrationEvent(step=step, point=point, message=message))

        def on_click(x: float, y: float, button: mouse.Button, pressed: bool) -> bool:
            if not pressed:
                return True
            if button != mouse.Button.left:
                return True
            point = (int(x), int(y))
            points.append(point)
            emit(len(points), point, f"Captured point {len(points)} at {point}")
            if len(points) >= 2:
                event.set()
                return False
            return True

        emit(0, None, "Waiting for top-left click")
        listener = mouse.Listener(on_click=on_click)
        listener.start()
        start = time.time()

        while not event.is_set():
            if timeout and time.time() - start > timeout:
                listener.stop()
                listener.join()
                raise CalibrationError("Calibration timed out before two clicks were captured")
            time.sleep(0.05)

        listener.stop()
        listener.join()

        if len(points) < 2:
            raise CalibrationError("Calibration interrupted before completion")

        emit(2, points[-1], "Captured bottom-right click")
        return normalize_points(points[0], points[1])
