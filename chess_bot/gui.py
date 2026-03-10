from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import customtkinter as ctk
import tkinter as tk
from PIL import Image, ImageTk

from .grid import GridDefinition
from .state_tracker import BoardMapper, Piece, PieceColor

PIECES_FOLDER = Path(__file__).resolve().parent.parent / "pieces"


def load_piece_images(square_size: int = 64) -> Dict[str, ImageTk.PhotoImage]:
    images: Dict[str, ImageTk.PhotoImage] = {}
    if not PIECES_FOLDER.exists():
        return images
    for color in ("w", "b"):
        for piece in ("p", "n", "b", "r", "q", "k"):
            path = PIECES_FOLDER / f"{color}{piece}.png"
            if not path.exists():
                continue
            img = Image.open(path).convert("RGBA")
            img = img.resize((square_size, square_size), Image.LANCZOS)
            images[f"{color}{piece}"] = ImageTk.PhotoImage(img)
    return images


class ChessBoardView(ctk.CTkFrame):
    def __init__(
        self,
        master: ctk.CTkBaseClass,
        *,
        square_pixels: int = 72,
        show_grid: bool = False,
        show_labels: bool = True,
    ) -> None:
        super().__init__(master)
        self.square_pixels = square_pixels
        self.canvas = tk.Canvas(
            self,
            width=8 * square_pixels,
            height=8 * square_pixels,
            highlightthickness=0,
            bg="#1f1f1f",
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.mapper: Optional[BoardMapper] = None
        self.grid_definition: Optional[GridDefinition] = None
        self.piece_images = load_piece_images(square_pixels)
        self.square_rects: Dict[str, int] = {}
        self.piece_items: Dict[str, int] = {}
        self.label_items: Dict[str, int] = {}
        self.show_grid = show_grid
        self.show_labels = show_labels
        self._draw_checker_pattern()

    def configure_mapper(self, mapper: BoardMapper) -> None:
        self.mapper = mapper
        self._draw_checker_pattern()

    def set_grid_definition(self, grid: Optional[GridDefinition]) -> None:
        self.grid_definition = grid
        self._update_grid_overlay()

    def toggle_grid(self) -> None:
        self.set_grid_visibility(not self.show_grid)

    def set_grid_visibility(self, visible: bool) -> None:
        if self.show_grid == visible:
            return
        self.show_grid = visible
        self._update_grid_overlay()

    def toggle_labels(self) -> None:
        self.show_labels = not self.show_labels
        self._refresh_labels_visibility()

    def _draw_checker_pattern(self) -> None:
        self.canvas.delete("square")
        for rank_idx in range(8):
            for file_idx in range(8):
                square = None
                if self.mapper:
                    square = self.mapper.square_for_indices(file_idx, rank_idx)
                self._draw_square(file_idx, rank_idx, square)
        self._update_grid_overlay()

    def _draw_square(
        self,
        file_idx: int,
        rank_idx: int,
        square: Optional[str] = None,
    ) -> None:
        size = self.square_pixels
        x1 = file_idx * size
        y1 = rank_idx * size
        x2 = x1 + size
        y2 = y1 + size
        color = "#e0c38c" if (file_idx + rank_idx) % 2 == 0 else "#9b6b3f"
        rect_id = self.canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline="", tags="square")
        if square:
            self.square_rects[square] = rect_id

    def _update_grid_overlay(self) -> None:
        self.canvas.delete("grid-overlay")
        self.canvas.delete("sample-overlay")
        self.canvas.delete("calibration-outline")
        if not self.show_grid:
            return

        size = self.square_pixels
        total = size * 8
        for i in range(9):
            coord = i * size
            self.canvas.create_line(0, coord, total, coord, fill="#3b3b3b", width=1, tags="grid-overlay")
            self.canvas.create_line(coord, 0, coord, total, fill="#3b3b3b", width=1, tags="grid-overlay")

        if not self.grid_definition:
            return

        grid = self.grid_definition
        width = max(grid.width, 1.0)
        height = max(grid.height, 1.0)

        self.canvas.create_rectangle(
            2,
            2,
            total - 2,
            total - 2,
            outline="#4ddc87",
            width=2,
            dash=(6, 4),
            tags="calibration-outline",
        )

        for file_idx in range(8):
            for rank_idx in range(8):
                sx1, sy1, sx2, sy2 = grid.sample_box(file_idx, rank_idx)
                nx1 = (sx1 - grid.top_left[0]) / width
                nx2 = (sx2 - grid.top_left[0]) / width
                ny1 = (sy1 - grid.top_left[1]) / height
                ny2 = (sy2 - grid.top_left[1]) / height

                vx1 = max(0.0, min(1.0, nx1)) * total
                vx2 = max(0.0, min(1.0, nx2)) * total
                vy1 = max(0.0, min(1.0, ny1)) * total
                vy2 = max(0.0, min(1.0, ny2)) * total

                self.canvas.create_rectangle(
                    vx1,
                    vy1,
                    vx2,
                    vy2,
                    outline="#4ddc87",
                    width=1,
                    tags="sample-overlay",
                )

                cx, cy = grid.square_center(file_idx, rank_idx, vertical_offset=4.0)
                ncx = (cx - grid.top_left[0]) / width
                ncy = (cy - grid.top_left[1]) / height
                vx = max(0.0, min(1.0, ncx)) * total
                vy = max(0.0, min(1.0, ncy)) * total
                radius = size * 0.06
                self.canvas.create_oval(
                    vx - radius,
                    vy - radius,
                    vx + radius,
                    vy + radius,
                    fill="#61ffa7",
                    outline="",
                    tags="sample-overlay",
                )

    def _refresh_labels_visibility(self) -> None:
        for item_id in self.label_items.values():
            if self.show_labels:
                self.canvas.itemconfigure(item_id, state=tk.NORMAL)
            else:
                self.canvas.itemconfigure(item_id, state=tk.HIDDEN)

    def update_positions(self, pieces: Dict[str, Piece]) -> None:
        if not self.mapper:
            return
        for item_id in self.piece_items.values():
            self.canvas.delete(item_id)
        self.piece_items.clear()
        for item_id in self.label_items.values():
            self.canvas.delete(item_id)
        self.label_items.clear()

        for square, piece in pieces.items():
            file_idx, rank_idx = self.mapper.indices_for_square(square)
            self._draw_piece(square, piece, file_idx, rank_idx)
        self._refresh_labels_visibility()
        self._update_grid_overlay()

    def _draw_piece(self, square: str, piece: Piece, file_idx: int, rank_idx: int) -> None:
        size = self.square_pixels
        x = file_idx * size + size // 2
        y = rank_idx * size + size // 2
        key = f"{'w' if piece.color == PieceColor.WHITE else 'b'}{piece.kind.value}"
        image = self.piece_images.get(key)
        if image:
            item_id = self.canvas.create_image(x, y, image=image)
            self.piece_items[square] = item_id
        label = piece.kind.name[0]
        label_color = "#ffffff" if piece.color == PieceColor.WHITE else "#1a1a1a"
        label_bg = "#1a1a1a" if piece.color == PieceColor.WHITE else "#f3f3f3"
        text_id = self.canvas.create_text(
            x,
            y,
            text=label,
            fill=label_color,
            font=("Segoe UI", int(size * 0.35), "bold"),
        )
        rect_id = self.canvas.create_text(
            x,
            y + size * 0.28,
            text=f"{square}",
            fill="#f0f0f0" if piece.color == PieceColor.BLACK else "#202020",
            font=("Segoe UI", int(size * 0.18), "normal"),
        )
        self.label_items[square] = text_id
        self.label_items[f"{square}_coord"] = rect_id


class ChessBotGUI(ctk.CTk):
    def __init__(
        self,
        *,
        on_calibrate: Callable[[], None],
        on_reset: Callable[[], None],
        on_toggle_grid: Callable[[bool], None],
        on_toggle_labels: Callable[[bool], None],
        on_self_play_toggle: Callable[[bool], None],
    ) -> None:
        super().__init__()
        self.title("Chess AI Calibration & Monitor")
        self.geometry("960x640")
        self.resizable(False, False)

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        self.board_view = ChessBoardView(self, square_pixels=72)
        self.board_view.grid(row=0, column=0, padx=20, pady=20)

        control_frame = ctk.CTkFrame(self)
        control_frame.grid(row=0, column=1, sticky="nsew", padx=20, pady=20)
        control_frame.grid_rowconfigure(tuple(range(0, 8)), weight=0)
        control_frame.grid_columnconfigure(0, weight=1)

        self.status_var = tk.StringVar(value="Awaiting calibration...")
        self.grid_state_var = tk.StringVar(value="Not calibrated")

        self._on_calibrate = on_calibrate
        self._on_reset = on_reset
        self._on_toggle_grid = on_toggle_grid
        self._on_toggle_labels = on_toggle_labels
        self._on_self_play_toggle = on_self_play_toggle

        ctk.CTkLabel(control_frame, text="Chess AI Control", font=("Segoe UI", 22, "bold")).grid(
            row=0, column=0, pady=(10, 20)
        )

        ctk.CTkButton(
            control_frame,
            text="Calibrate Grid",
            command=self._handle_calibrate,
        ).grid(row=1, column=0, pady=8, sticky="ew")

        self.toggle_grid_button = ctk.CTkButton(
            control_frame,
            text="Show Calibration Overlay",
            command=self._handle_toggle_grid,
        )
        self.toggle_grid_button.grid(row=2, column=0, pady=8, sticky="ew")

        self.toggle_labels_button = ctk.CTkButton(
            control_frame,
            text="Hide Piece Labels",
            command=self._handle_toggle_labels,
        )
        self.toggle_labels_button.grid(row=3, column=0, pady=8, sticky="ew")

        ctk.CTkButton(
            control_frame,
            text="Reset Board State",
            command=self._handle_reset,
        ).grid(row=4, column=0, pady=8, sticky="ew")

        self.self_play_button = ctk.CTkButton(
            control_frame,
            text="Start Self-Play",
            command=self._handle_self_play,
        )
        self.self_play_button.grid(row=5, column=0, pady=8, sticky="ew")

        self.status_label = ctk.CTkLabel(
            control_frame,
            textvariable=self.status_var,
            justify=tk.LEFT,
            anchor="w",
            wraplength=260,
        )
        self.status_label.grid(row=6, column=0, sticky="ew", pady=(15, 4))

        self.grid_state_label = ctk.CTkLabel(
            control_frame,
            textvariable=self.grid_state_var,
            justify=tk.LEFT,
            anchor="w",
            wraplength=260,
        )
        self.grid_state_label.grid(row=7, column=0, sticky="ew")

        self._grid_visible = False
        self._labels_visible = True
        self._self_play_active = False

    def set_mapper(self, mapper: BoardMapper) -> None:
        self.board_view.configure_mapper(mapper)

    def set_grid_definition(self, grid: Optional[GridDefinition]) -> None:
        self.board_view.set_grid_definition(grid)

    def update_board(self, pieces: Dict[str, Piece]) -> None:
        self.board_view.update_positions(pieces)

    def set_status(self, message: str) -> None:
        self.status_var.set(message)

    def set_grid_state(self, message: str) -> None:
        self.grid_state_var.set(message)

    def set_grid_overlay_state(self, visible: bool) -> None:
        self._grid_visible = visible
        self.board_view.set_grid_visibility(visible)
        self.toggle_grid_button.configure(
            text="Hide Calibration Overlay" if visible else "Show Calibration Overlay"
        )

    def set_self_play_enabled(self, enabled: bool) -> None:
        state = tk.NORMAL if enabled else tk.DISABLED
        self.self_play_button.configure(state=state)

    def set_self_play_active(self, active: bool) -> None:
        self._self_play_active = active
        self.self_play_button.configure(
            text="Stop Self-Play" if active else "Start Self-Play"
        )

    def _handle_calibrate(self) -> None:
        threading.Thread(target=self._on_calibrate, daemon=True).start()

    def _handle_reset(self) -> None:
        self._on_reset()

    def _handle_self_play(self) -> None:
        target_state = not self._self_play_active
        self._on_self_play_toggle(target_state)

    def _handle_toggle_grid(self) -> None:
        self._grid_visible = not self._grid_visible
        self.board_view.toggle_grid()
        self._on_toggle_grid(self._grid_visible)
        self.toggle_grid_button.configure(
            text="Hide Calibration Overlay" if self._grid_visible else "Show Calibration Overlay"
        )

    def _handle_toggle_labels(self) -> None:
        self._labels_visible = not self._labels_visible
        self.board_view.toggle_labels()
        self._on_toggle_labels(self._labels_visible)
        self.toggle_labels_button.configure(
            text="Hide Piece Labels" if self._labels_visible else "Show Piece Labels"
        )
