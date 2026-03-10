from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .grid import GridDefinition
from .screen_capture import BoundingBox, ScreenCapture


class Occupancy(Enum):
    EMPTY = "empty"
    WHITE = "white"
    BLACK = "black"

    @property
    def is_piece(self) -> bool:
        return self in {Occupancy.WHITE, Occupancy.BLACK}


@dataclass
class SquareDetection:
    file_index: int
    rank_index: int
    occupancy: Occupancy
    confidence: float
    mean_intensity: float
    std_intensity: float


class PieceDetector:
    """Colour-majority detector that samples the whole board each frame."""

    def __init__(
        self,
        grid: GridDefinition,
        capture: Optional[ScreenCapture] = None,
        *,
        sample_size: int = 16,
        vertical_offset: float = 4.0,
    ) -> None:
        self.grid = grid
        self.capture = capture or ScreenCapture()
        self.sample_size = sample_size
        self.vertical_offset = vertical_offset
        self._empty_stats: List[float] = []

        self._board_box: Tuple[int, int, int, int] = grid.bounding_box()
        self._relative_boxes: List[List[Tuple[int, int, int, int]]] = []
        self.board_light_ref: Optional[np.ndarray] = None
        self.board_dark_ref: Optional[np.ndarray] = None
        self._prepare_sample_boxes()
        self._initialise_board_colors()

    def _prepare_sample_boxes(self) -> None:
        left, top, _, _ = self._board_box
        sample_boxes: List[List[Tuple[int, int, int, int]]] = []
        for rank in range(8):
            rank_boxes: List[Tuple[int, int, int, int]] = []
            for file in range(8):
                sx1, sy1, sx2, sy2 = self.grid.sample_box(
                    file,
                    rank,
                    size=self.sample_size,
                    vertical_offset=self.vertical_offset,
                )
                rank_boxes.append((sx1 - left, sy1 - top, sx2 - left, sy2 - top))
            sample_boxes.append(rank_boxes)
        self._relative_boxes = sample_boxes

    def _initialise_board_colors(self) -> None:
        try:
            board_image = self._capture_board()
        except Exception:
            return
        refs: List[Tuple[float, np.ndarray]] = []
        sample_coords = [(0, 4), (0, 3)]
        for file_idx, rank_idx in sample_coords:
            patch = self._extract_patch(board_image, file_idx, rank_idx)
            if patch.size == 0:
                continue
            gray = self._to_intensity(patch)
            if float(np.std(gray)) > 25.0:
                continue
            rgb = patch.reshape(-1, patch.shape[-1]).mean(axis=0).astype(np.float32)
            intensity = float(np.mean(gray))
            refs.append((intensity, rgb))
        if not refs:
            return
        refs.sort(key=lambda item: item[0])
        darkest = refs[0][1]
        brightest = refs[-1][1]
        self.board_dark_ref = darkest
        self.board_light_ref = brightest

    def _board_color_distance(self, rgb: np.ndarray) -> float:
        distances: list[float] = []
        if self.board_light_ref is not None:
            distances.append(float(np.linalg.norm(rgb - self.board_light_ref)))
        if self.board_dark_ref is not None:
            distances.append(float(np.linalg.norm(rgb - self.board_dark_ref)))
        return min(distances) if distances else float("inf")

    def _capture_board(self) -> np.ndarray:
        return self.capture.grab(self._board_box)

    @staticmethod
    def _to_intensity(patch: np.ndarray) -> np.ndarray:
        patch_f = patch.astype(np.float32)
        intensity = 0.2126 * patch_f[:, :, 2] + 0.7152 * patch_f[:, :, 1] + 0.0722 * patch_f[:, :, 0]
        return intensity

    def _classify_patch(self, patch: np.ndarray) -> Tuple[Occupancy, float, float, float]:
        if patch.size == 0:
            return Occupancy.EMPTY, 0.0, 0.0, 0.0
        gray = self._to_intensity(patch)
        mean = float(np.mean(gray))
        std = float(np.std(gray))
        rgb_mean = patch.reshape(-1, patch.shape[-1]).mean(axis=0).astype(np.float32)

        if (self.board_light_ref is not None or self.board_dark_ref is not None):
            board_dist = self._board_color_distance(rgb_mean)
            if board_dist <= 28.0 and std < 25.0:
                self._empty_stats.append(mean)
                return Occupancy.EMPTY, max(0.0, 1.0 - board_dist / 40.0), mean, std

        white_hi = float(np.mean(gray >= 215.0))
        white_mid = float(np.mean(gray >= 190.0))
        black_hi = float(np.mean(gray <= 70.0))
        black_mid = float(np.mean(gray <= 105.0))
        piece_ratio = max(white_mid, black_mid)

        if std < 8.0 and piece_ratio < 0.30:
            self._empty_stats.append(mean)
            return Occupancy.EMPTY, 1.0 - piece_ratio, mean, std

        if self._empty_stats:
            baseline = float(np.median(self._empty_stats))
            if abs(mean - baseline) < 20.0 and std < 16.0 and piece_ratio < 0.40:
                return Occupancy.EMPTY, 1.0 - piece_ratio, mean, std

        if piece_ratio < 0.18 and std < 18.0:
            self._empty_stats.append(mean)
            return Occupancy.EMPTY, 1.0 - piece_ratio, mean, std

        white_score = 0.6 * white_mid + 0.4 * white_hi
        black_score = 0.6 * black_mid + 0.4 * black_hi

        if white_score <= 0.22 and black_score <= 0.22:
            self._empty_stats.append(mean)
            return Occupancy.EMPTY, 1.0 - max(white_score, black_score), mean, std

        if white_score >= black_score:
            confidence = min(1.0, white_score + 0.25 * max(0.0, std - 12.0) / 20.0)
            return Occupancy.WHITE, confidence, mean, std
        confidence = min(1.0, black_score + 0.25 * max(0.0, std - 12.0) / 20.0)
        return Occupancy.BLACK, confidence, mean, std

    def _extract_patch(self, board_image: np.ndarray, file_index: int, rank_index: int) -> np.ndarray:
        left, top, right, bottom = self._board_box
        rel_left, rel_top, rel_right, rel_bottom = self._relative_boxes[rank_index][file_index]
        x1 = max(0, rel_left)
        y1 = max(0, rel_top)
        x2 = min(board_image.shape[1], rel_right)
        y2 = min(board_image.shape[0], rel_bottom)
        if x2 <= x1 or y2 <= y1:
            return np.empty((0, 0, 3), dtype=board_image.dtype)
        return board_image[y1:y2, x1:x2]

    def scan_board(self) -> List[SquareDetection]:
        image = self._capture_board()
        detections: List[SquareDetection] = []
        for rank in range(8):
            for file in range(8):
                patch = self._extract_patch(image, file, rank)
                occupancy, confidence, mean, std = self._classify_patch(patch)
                detections.append(
                    SquareDetection(
                        file_index=file,
                        rank_index=rank,
                        occupancy=occupancy,
                        confidence=confidence,
                        mean_intensity=mean,
                        std_intensity=std,
                    )
                )
        return detections

    def scan_selected(self, squares: Iterable[tuple[int, int]]) -> List[SquareDetection]:
        selected = set(squares)
        all_detections = self.scan_board()
        return [det for det in all_detections if (det.file_index, det.rank_index) in selected]

    def batch_from_boxes(self, boxes: Sequence[BoundingBox]) -> np.ndarray:
        return self.capture.composite_grid(boxes)
