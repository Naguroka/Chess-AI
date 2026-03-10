from __future__ import annotations

import sys
import tkinter as tk
from typing import Optional

from .grid import GridDefinition

try:
    import ctypes
except ImportError:  # pragma: no cover
    ctypes = None


SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79
GWL_EXSTYLE = -20
WS_EX_TRANSPARENT = 0x00000020
WS_EX_LAYERED = 0x00080000
LWA_ALPHA = 0x00000002


class CalibrationOverlay:
    """Transparent click-through overlay that mirrors the calibrated board region."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.window: Optional[tk.Toplevel] = None
        self.canvas: Optional[tk.Canvas] = None
        self.grid: Optional[GridDefinition] = None
        self.visible = False
        self._transparent_color = "#00FF00"

        geometry = self._determine_screen_geometry()
        self._screen_origin_x, self._screen_origin_y, self._screen_width, self._screen_height = geometry

    def set_grid(self, grid: Optional[GridDefinition]) -> None:
        self.grid = grid
        if grid is None:
            self.hide()
        elif self.visible:
            self.show(grid)

    def show(self, grid: Optional[GridDefinition] = None) -> None:
        if grid is not None:
            self.grid = grid
        if self.grid is None:
            return
        if self.window is None or not self._window_exists(self.window):
            self._create_window()
        if self.window is None or not self._window_exists(self.window):
            return
        self.visible = True
        self._render()
        try:
            self.window.deiconify()
            self.window.lift()
            self.window.update_idletasks()
        except tk.TclError:
            pass

    def hide(self) -> None:
        self.visible = False
        if self.window and self._window_exists(self.window):
            try:
                self.window.withdraw()
            except tk.TclError:
                pass

    def destroy(self) -> None:
        if self.window and self._window_exists(self.window):
            try:
                self.window.destroy()
            except tk.TclError:
                pass
        self.window = None
        self.canvas = None
        self.visible = False

    # Internal helpers -------------------------------------------------

    def _create_window(self) -> None:
        if self.window is not None:
            return
        try:
            window = tk.Toplevel(self.root)
        except tk.TclError:
            return
        window.withdraw()
        window.overrideredirect(True)
        window.attributes("-topmost", True)
        if sys.platform.startswith("win"):
            window.attributes("-transparentcolor", self._transparent_color)
        else:
            window.attributes("-alpha", 0.35)
        window.geometry(
            f"{self._screen_width}x{self._screen_height}+{self._screen_origin_x}+{self._screen_origin_y}"
        )
        canvas = tk.Canvas(
            window,
            bg=self._transparent_color if sys.platform.startswith("win") else "",
            highlightthickness=0,
            bd=0,
        )
        canvas.pack(fill=tk.BOTH, expand=True)
        window.update_idletasks()
        self._apply_clickthrough(window)
        self.window = window
        self.canvas = canvas

    def _render(self) -> None:
        if not self.grid:
            return
        if self.canvas is None or not self._canvas_exists(self.canvas):
            self._create_window()
        if self.canvas is None or not self._canvas_exists(self.canvas):
            return
        self.canvas.delete("all")
        grid = self.grid
        offset_x = self._screen_origin_x
        offset_y = self._screen_origin_y

        line_color = "#2df5a4"
        sample_color = "#61ffa7"

        x1 = grid.top_left[0] - offset_x
        y1 = grid.top_left[1] - offset_y
        x2 = grid.bottom_right[0] - offset_x
        y2 = grid.bottom_right[1] - offset_y

        self.canvas.create_rectangle(x1, y1, x2, y2, outline=line_color, width=2)

        for i in range(9):
            vx = grid.top_left[0] + grid.cell_width * i - offset_x
            vy = grid.top_left[1] + grid.cell_height * i - offset_y
            self.canvas.create_line(vx, y1, vx, y2, fill=line_color, width=1)
            self.canvas.create_line(x1, vy, x2, vy, fill=line_color, width=1)

        for file_idx in range(8):
            for rank_idx in range(8):
                sx1, sy1, sx2, sy2 = grid.sample_box(file_idx, rank_idx)
                self.canvas.create_rectangle(
                    sx1 - offset_x,
                    sy1 - offset_y,
                    sx2 - offset_x,
                    sy2 - offset_y,
                    outline=sample_color,
                    width=1,
                )
                cx, cy = grid.square_center(file_idx, rank_idx, vertical_offset=4.0)
                radius = 3
                self.canvas.create_oval(
                    cx - radius - offset_x,
                    cy - radius - offset_y,
                    cx + radius - offset_x,
                    cy + radius - offset_y,
                    fill=sample_color,
                    outline="",
                )

    def _determine_screen_geometry(self) -> tuple[int, int, int, int]:
        if sys.platform.startswith("win") and ctypes is not None:
            user32 = ctypes.windll.user32
            try:
                user32.SetProcessDPIAware()
            except Exception:
                pass
            origin_x = user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
            origin_y = user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
            width = user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)
            height = user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)
            if width <= 0 or height <= 0:
                width = self.root.winfo_screenwidth()
                height = self.root.winfo_screenheight()
                origin_x = 0
                origin_y = 0
        else:
            origin_x = 0
            origin_y = 0
            width = self.root.winfo_screenwidth()
            height = self.root.winfo_screenheight()
        return origin_x, origin_y, width, height

    def _apply_clickthrough(self, window: tk.Toplevel) -> None:
        if not sys.platform.startswith("win") or ctypes is None:
            return
        try:
            hwnd = window.winfo_id()
            current = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            ctypes.windll.user32.SetWindowLongW(
                hwnd,
                GWL_EXSTYLE,
                current | WS_EX_LAYERED | WS_EX_TRANSPARENT,
            )
            ctypes.windll.user32.SetLayeredWindowAttributes(hwnd, 0, 230, LWA_ALPHA)
        except Exception:
            pass

    @staticmethod
    def _window_exists(window: tk.Toplevel) -> bool:
        try:
            return bool(window.winfo_exists())
        except tk.TclError:
            return False

    @staticmethod
    def _canvas_exists(canvas: tk.Canvas) -> bool:
        try:
            return bool(canvas.winfo_exists())
        except tk.TclError:
            return False
