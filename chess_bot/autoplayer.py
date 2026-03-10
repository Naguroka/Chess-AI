from __future__ import annotations

import time
from typing import Optional, Tuple

try:
    import pyautogui  # type: ignore
except ImportError:  # pragma: no cover
    pyautogui = None

from .grid import GridDefinition
from .state_tracker import BoardMapper


class AutoPlayer:
    """Click on the calibrated grid to execute moves."""

    def __init__(
        self,
        grid: GridDefinition,
        mapper: BoardMapper,
        *,
        click_delay: float = 0.15,
        dry_run: bool = False,
    ) -> None:
        self.grid = grid
        self.mapper = mapper
        self.click_delay = click_delay
        self.dry_run = dry_run

    def _square_to_screen(self, square: str) -> Tuple[int, int]:
        file_index, rank_index = self.mapper.indices_for_square(square)
        return self.grid.screen_point_for_square(file_index, rank_index, vertical_offset=0.0)

    def click_square(self, square: str, *, move_pointer: bool = True) -> None:
        x, y = self._square_to_screen(square)
        if self.dry_run or pyautogui is None:
            print(f"[AutoPlayer dry-run] Would click at {square} -> ({x}, {y})")
            return
        if move_pointer:
            pyautogui.moveTo(x, y)
        pyautogui.click(x, y)
        time.sleep(self.click_delay)

    def perform_move(self, source: str, target: str) -> None:
        if self.dry_run or pyautogui is None:
            self.click_square(source, move_pointer=False)
            self.click_square(target, move_pointer=False)
            return
        original_pos = pyautogui.position()
        self.click_square(source, move_pointer=True)
        self.click_square(target, move_pointer=True)
        pyautogui.moveTo(original_pos)
