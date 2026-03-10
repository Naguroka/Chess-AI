from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class GridDefinition:
    """Mapping between the calibration rectangle and logical chessboard squares."""

    top_left: Tuple[int, int]
    bottom_right: Tuple[int, int]

    def __post_init__(self) -> None:
        x1, y1 = self.top_left
        x2, y2 = self.bottom_right
        if x2 <= x1 or y2 <= y1:
            raise ValueError("bottom_right must be strictly below/right of top_left")

    @property
    def width(self) -> float:
        return float(self.bottom_right[0] - self.top_left[0])

    @property
    def height(self) -> float:
        return float(self.bottom_right[1] - self.top_left[1])

    @property
    def cell_width(self) -> float:
        return self.width / 8.0

    @property
    def cell_height(self) -> float:
        return self.height / 8.0

    def square_bounds(self, file_index: int, rank_index: int) -> Tuple[float, float, float, float]:
        if not (0 <= file_index < 8 and 0 <= rank_index < 8):
            raise ValueError("file_index and rank_index must be in range 0-7")
        x1 = self.top_left[0] + self.cell_width * file_index
        y1 = self.top_left[1] + self.cell_height * rank_index
        return (x1, y1, x1 + self.cell_width, y1 + self.cell_height)

    def square_center(self, file_index: int, rank_index: int, vertical_offset: float = 0.0) -> Tuple[float, float]:
        left, top, right, bottom = self.square_bounds(file_index, rank_index)
        cx = (left + right) / 2.0
        cy = (top + bottom) / 2.0 + vertical_offset
        return (cx, cy)

    def bounding_box(self, margin: int = 0) -> Tuple[int, int, int, int]:
        left = int(self.top_left[0]) - margin
        top = int(self.top_left[1]) - margin
        right = int(self.bottom_right[0]) + margin
        bottom = int(self.bottom_right[1]) + margin
        return (left, top, right, bottom)

    def sample_box(
        self,
        file_index: int,
        rank_index: int,
        size: int = 16,
        vertical_offset: float = 4.0,
    ) -> Tuple[int, int, int, int]:
        """Return a square sample region centered inside the given cell.

        The region is clamped to stay inside the calibrated rectangle even if the
        rectangle is slightly skewed by human selection error.
        """

        left, top, right, bottom = self.square_bounds(file_index, rank_index)
        min_side = min(self.cell_width, self.cell_height)
        box_size = min(size, int(max(4.0, min_side - 2.0)))
        cx, cy = self.square_center(file_index, rank_index, vertical_offset=vertical_offset)
        half = box_size / 2.0
        sx1 = int(max(self.top_left[0], cx - half))
        sy1 = int(max(self.top_left[1], cy - half))
        sx2 = int(min(self.bottom_right[0], cx + half))
        sy2 = int(min(self.bottom_right[1], cy + half))
        return (sx1, sy1, sx2, sy2)

    def clamp_point(self, x: float, y: float) -> Tuple[int, int]:
        cx = int(min(max(self.top_left[0], x), self.bottom_right[0]))
        cy = int(min(max(self.top_left[1], y), self.bottom_right[1]))
        return cx, cy

    def snap_within(self, x: float, y: float) -> Tuple[int, int]:
        """Return the nearest square indices for a given screen point."""
        cx, cy = self.clamp_point(x, y)
        file_index = int((cx - self.top_left[0]) / self.cell_width)
        rank_index = int((cy - self.top_left[1]) / self.cell_height)
        file_index = min(max(file_index, 0), 7)
        rank_index = min(max(rank_index, 0), 7)
        return file_index, rank_index

    def screen_point_for_square(
        self,
        file_index: int,
        rank_index: int,
        *,
        vertical_offset: float = 0.0,
    ) -> Tuple[int, int]:
        cx, cy = self.square_center(file_index, rank_index, vertical_offset)
        return int(round(cx)), int(round(cy))


def normalize_points(p1: Tuple[int, int], p2: Tuple[int, int]) -> GridDefinition:
    """Build a GridDefinition from two arbitrary corner clicks."""
    x1, y1 = p1
    x2, y2 = p2
    top_left = (min(x1, x2), min(y1, y2))
    bottom_right = (max(x1, x2), max(y1, y2))
    return GridDefinition(top_left=top_left, bottom_right=bottom_right)
