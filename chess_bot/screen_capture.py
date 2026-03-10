from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import threading

try:
    import mss  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    mss = None

try:
    from PIL import ImageGrab  # type: ignore
except ImportError:  # pragma: no cover
    ImageGrab = None


BoundingBox = Tuple[int, int, int, int]


@dataclass
class ScreenCapture:
    """Utility for capturing screen regions as numpy arrays."""

    monitor_index: int = 0

    def __post_init__(self) -> None:
        self._thread_local: threading.local = threading.local()

    def _get_mss(self) -> Optional["mss.mss"]:
        if mss is None:
            return None
        capture = getattr(self._thread_local, "mss_instance", None)
        if capture is None:
            capture = mss.mss()
            setattr(self._thread_local, "mss_instance", capture)
        return capture

    def grab(self, box: BoundingBox) -> np.ndarray:
        left, top, right, bottom = box
        width = max(1, right - left)
        height = max(1, bottom - top)
        capture = self._get_mss()
        if capture is not None:
            region = {"left": left, "top": top, "width": width, "height": height}
            raw = capture.grab(region)
            img = np.array(raw)[:, :, :3]  # drop alpha
            return img
        if ImageGrab is None:
            raise RuntimeError("Neither mss nor Pillow ImageGrab is available for screen capture")
        image = ImageGrab.grab(bbox=box)
        return np.array(image)

    def mean_color(self, box: BoundingBox) -> np.ndarray:
        img = self.grab(box)
        return img.reshape(-1, img.shape[-1]).mean(axis=0)

    def sample_patch(self, center: Tuple[int, int], size: int = 16) -> np.ndarray:
        half = size // 2
        left = center[0] - half
        top = center[1] - half
        box = (left, top, left + size, top + size)
        return self.grab(box)

    def composite_grid(self, boxes: Sequence[BoundingBox]) -> np.ndarray:
        patches = [self.grab(box) for box in boxes]
        return np.stack(patches, axis=0)
