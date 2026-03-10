from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .grid import GridDefinition
from .piece_detection import Occupancy, SquareDetection

try:
    import chess  # type: ignore
except ImportError:  # pragma: no cover
    chess = None

FILES = "abcdefgh"


class PieceColor(Enum):
    WHITE = "white"
    BLACK = "black"

    @classmethod
    def from_occupancy(cls, occupancy: Occupancy) -> "PieceColor":
        if occupancy == Occupancy.WHITE:
            return cls.WHITE
        if occupancy == Occupancy.BLACK:
            return cls.BLACK
        raise ValueError("Cannot derive piece color from empty occupancy")

    def opponent(self) -> "PieceColor":
        return PieceColor.WHITE if self == PieceColor.BLACK else PieceColor.BLACK


class PieceType(Enum):
    PAWN = "p"
    KNIGHT = "n"
    BISHOP = "b"
    ROOK = "r"
    QUEEN = "q"
    KING = "k"


FEN_SYMBOLS = {
    PieceType.PAWN: "p",
    PieceType.KNIGHT: "n",
    PieceType.BISHOP: "b",
    PieceType.ROOK: "r",
    PieceType.QUEEN: "q",
    PieceType.KING: "k",
}


@dataclass
class Piece:
    color: PieceColor
    kind: PieceType
    has_moved: bool = False

    def copy(self) -> "Piece":
        return Piece(color=self.color, kind=self.kind, has_moved=self.has_moved)


def piece_to_fen_symbol(piece: Piece) -> str:
    symbol = FEN_SYMBOLS[piece.kind]
    return symbol.upper() if piece.color == PieceColor.WHITE else symbol


@dataclass
class BoardMove:
    piece: Piece
    source: str
    target: str
    captured: Optional[Piece] = None
    promotion: Optional[PieceType] = None
    is_castling: bool = False
    is_en_passant: bool = False


@dataclass
class BoardUpdate:
    move: Optional[BoardMove]
    updated_squares: Dict[str, Optional[Piece]]
    detections: List[SquareDetection]


def initial_piece_setup() -> Dict[str, Piece]:
    pieces: Dict[str, Piece] = {}
    back_rank = [
        PieceType.ROOK,
        PieceType.KNIGHT,
        PieceType.BISHOP,
        PieceType.QUEEN,
        PieceType.KING,
        PieceType.BISHOP,
        PieceType.KNIGHT,
        PieceType.ROOK,
    ]
    for idx, piece_type in enumerate(back_rank):
        file_letter = FILES[idx]
        pieces[f"{file_letter}1"] = Piece(PieceColor.WHITE, piece_type)
        pieces[f"{file_letter}8"] = Piece(PieceColor.BLACK, piece_type)
    for file_letter in FILES:
        pieces[f"{file_letter}2"] = Piece(PieceColor.WHITE, PieceType.PAWN)
        pieces[f"{file_letter}7"] = Piece(PieceColor.BLACK, PieceType.PAWN)
    return pieces


@dataclass
class BoardMapper:
    """Translate between board indices (from detector) and algebraic notation."""

    bottom_color: PieceColor

    def square_for_indices(self, file_index: int, rank_index: int) -> str:
        if self.bottom_color == PieceColor.WHITE:
            file_letter = FILES[file_index]
            rank_number = 8 - rank_index
        else:
            file_letter = FILES[7 - file_index]
            rank_number = rank_index + 1
        return f"{file_letter}{rank_number}"

    def indices_for_square(self, square: str) -> Tuple[int, int]:
        file_letter = square[0]
        rank_number = int(square[1])
        file_index = FILES.index(file_letter)
        if self.bottom_color == PieceColor.WHITE:
            return file_index, 8 - rank_number
        return 7 - file_index, rank_number - 1

    def all_squares(self) -> Iterable[str]:
        for rank in range(8, 0, -1):
            for file in FILES:
                yield f"{file}{rank}"


@dataclass
class BoardState:
    mapper: BoardMapper
    pieces: Dict[str, Piece] = field(default_factory=dict)
    turn: PieceColor = PieceColor.WHITE
    move_history: List[BoardMove] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.pieces:
            self.pieces = initial_piece_setup()

    def reset(self) -> None:
        self.pieces = initial_piece_setup()
        self.turn = PieceColor.WHITE
        self.move_history.clear()

    def piece_at(self, square: str) -> Optional[Piece]:
        piece = self.pieces.get(square)
        return piece.copy() if piece else None

    def set_piece(self, square: str, piece: Optional[Piece]) -> None:
        if piece is None:
            self.pieces.pop(square, None)
        else:
            self.pieces[square] = piece

    def snapshot(self) -> Dict[str, Piece]:
        return {sq: piece.copy() for sq, piece in self.pieces.items()}

    def apply_move(self, move: BoardMove) -> None:
        moving_piece = move.piece.copy()
        moving_piece.has_moved = True
        self.set_piece(move.source, None)
        if move.captured:
            self.set_piece(move.target, None)
        if move.promotion:
            moving_piece.kind = move.promotion
        self.set_piece(move.target, moving_piece)
        if move.is_castling:
            rook_source, rook_target = self._castling_rook_squares(move)
            if rook_source and rook_target:
                rook_piece = self.pieces.pop(rook_source, None)
                if rook_piece:
                    rook_piece.has_moved = True
                    self.pieces[rook_target] = rook_piece
        self.move_history.append(move)
        self.turn = self.turn.opponent()

    def _castling_fen(self) -> str:
        rights = ""
        king_white = self.pieces.get("e1")
        if king_white and king_white.kind == PieceType.KING and not king_white.has_moved:
            rook_h1 = self.pieces.get("h1")
            if rook_h1 and rook_h1.kind == PieceType.ROOK and not rook_h1.has_moved:
                rights += "K"
            rook_a1 = self.pieces.get("a1")
            if rook_a1 and rook_a1.kind == PieceType.ROOK and not rook_a1.has_moved:
                rights += "Q"
        king_black = self.pieces.get("e8")
        if king_black and king_black.kind == PieceType.KING and not king_black.has_moved:
            rook_h8 = self.pieces.get("h8")
            if rook_h8 and rook_h8.kind == PieceType.ROOK and not rook_h8.has_moved:
                rights += "k"
            rook_a8 = self.pieces.get("a8")
            if rook_a8 and rook_a8.kind == PieceType.ROOK and not rook_a8.has_moved:
                rights += "q"
        return rights or "-"

    def to_fen(self) -> str:
        rows = []
        for rank in range(8, 0, -1):
            row = ""
            empty = 0
            for file in FILES:
                square = f"{file}{rank}"
                piece = self.pieces.get(square)
                if piece is None:
                    empty += 1
                else:
                    if empty:
                        row += str(empty)
                        empty = 0
                    row += piece_to_fen_symbol(piece)
            if empty:
                row += str(empty)
            rows.append(row)
        board_part = "/".join(rows)
        turn = "w" if self.turn == PieceColor.WHITE else "b"
        castling = self._castling_fen()
        en_passant = "-"
        halfmove = "0"
        fullmove = str(len(self.move_history) // 2 + 1)
        return f"{board_part} {turn} {castling} {en_passant} {halfmove} {fullmove}"

    def to_chess_board(self):
        if chess is None:
            raise RuntimeError("python-chess is required to export board state")
        return chess.Board(self.to_fen())

    def reconcile(self, detections: Sequence[SquareDetection]) -> BoardUpdate:
        obs_map: Dict[str, SquareDetection] = {
            self.mapper.square_for_indices(det.file_index, det.rank_index): det for det in detections
        }

        missing: List[str] = []
        new_entries: List[Tuple[str, PieceColor]] = []

        for square, det in obs_map.items():
            piece = self.pieces.get(square)
            if det.occupancy == Occupancy.EMPTY:
                if piece is not None:
                    missing.append(square)
                continue
            det_color = PieceColor.from_occupancy(det.occupancy)
            if piece is None:
                new_entries.append((square, det_color))
                continue
            if piece.color != det_color:
                missing.append(square)
                new_entries.append((square, det_color))

        move = self._infer_move(missing, new_entries)
        updated_squares: Dict[str, Optional[Piece]] = {}

        if move:
            self.apply_move(move)
            updated_squares[move.source] = None
            updated_squares[move.target] = self.pieces.get(move.target)
            if move.captured:
                updated_squares[move.target] = self.pieces.get(move.target)
            if move.is_castling:
                # Update rook square as well
                rook_source, rook_target = self._castling_rook_squares(move)
                if rook_source and rook_target:
                    updated_squares[rook_source] = None
                    updated_squares[rook_target] = self.pieces.get(rook_target)
        else:
            # No confident move inferred; maintain current internal state
            # Detection noise is ignored to preserve continuity.
            pass

        return BoardUpdate(move=move, updated_squares=updated_squares, detections=list(detections))

    def _castling_rook_squares(self, move: BoardMove) -> Tuple[Optional[str], Optional[str]]:
        if move.is_castling:
            if move.target in {"g1", "g8"}:
                return ("h1" if move.target == "g1" else "h8", "f1" if move.target == "g1" else "f8")
            if move.target in {"c1", "c8"}:
                return ("a1" if move.target == "c1" else "a8", "d1" if move.target == "c1" else "d8")
        return (None, None)

    def _infer_move(
        self,
        missing: Sequence[str],
        new_entries: Sequence[Tuple[str, PieceColor]],
    ) -> Optional[BoardMove]:
        if not missing and not new_entries:
            return None
        if len(missing) == 1 and len(new_entries) == 1:
            source = missing[0]
            target, color = new_entries[0]
            moving_piece = self.pieces.get(source)
            if not moving_piece:
                return None
            if moving_piece.color != color:
                return None
            captured = self.pieces.get(target)
            promotion = None
            if moving_piece.kind == PieceType.PAWN:
                rank = int(target[1])
                if (moving_piece.color == PieceColor.WHITE and rank == 8) or (
                    moving_piece.color == PieceColor.BLACK and rank == 1
                ):
                    promotion = PieceType.QUEEN
            return BoardMove(
                piece=moving_piece,
                source=source,
                target=target,
                captured=captured,
                promotion=promotion,
            )
        if len(missing) == 2 and len(new_entries) == 2:
            # Possible castling scenario
            missing_pieces = [self.pieces.get(square) for square in missing]
            if any(piece is None for piece in missing_pieces):
                return None
            colors = {piece.color for piece in missing_pieces if piece}
            if len(colors) != 1:
                return None
            color = colors.pop()
            king_square = None
            rook_square = None
            for square in missing:
                piece = self.pieces.get(square)
                if piece and piece.kind == PieceType.KING:
                    king_square = square
                elif piece and piece.kind == PieceType.ROOK:
                    rook_square = square
            if not king_square or not rook_square:
                return None
            targets = {sq for sq, c in new_entries if c == color}
            if color == PieceColor.WHITE and targets == {"g1", "f1"} and {king_square, rook_square} == {"e1", "h1"}:
                king_target = "g1"
            elif color == PieceColor.WHITE and targets == {"c1", "d1"} and {king_square, rook_square} == {"e1", "a1"}:
                king_target = "c1"
            elif color == PieceColor.BLACK and targets == {"g8", "f8"} and {king_square, rook_square} == {"e8", "h8"}:
                king_target = "g8"
            elif color == PieceColor.BLACK and targets == {"c8", "d8"} and {king_square, rook_square} == {"e8", "a8"}:
                king_target = "c8"
            else:
                return None
            return BoardMove(
                piece=self.pieces[king_square],
                source=king_square,
                target=king_target,
                captured=None,
                promotion=None,
                is_castling=True,
            )
        if len(missing) == 2 and len(new_entries) == 1:
            target, color = new_entries[0]
            source_square: Optional[str] = None
            captured_square: Optional[str] = None
            captured_piece: Optional[Piece] = None
            moving_piece: Optional[Piece] = None
            for square in missing:
                piece = self.pieces.get(square)
                if not piece:
                    continue
                if piece.color == color and source_square is None:
                    source_square = square
                    moving_piece = piece
                elif piece.color != color and captured_square is None:
                    captured_square = square
                    captured_piece = piece
            if source_square and moving_piece:
                if captured_square == target or (captured_square is None and self.pieces.get(target) and self.pieces.get(target).color != color):
                    captured_piece = self.pieces.get(target) if captured_piece is None else captured_piece
                    return BoardMove(
                        piece=moving_piece,
                        source=source_square,
                        target=target,
                        captured=captured_piece,
                    )
                if captured_square and captured_piece:
                    if (
                        moving_piece.kind == PieceType.PAWN
                        and captured_piece.kind == PieceType.PAWN
                        and captured_square != target
                    ):
                        return BoardMove(
                            piece=moving_piece,
                            source=source_square,
                            target=target,
                            captured=captured_piece,
                            is_en_passant=True,
                        )
        # Fallback: cannot infer move reliably
        return None


def infer_bottom_color(detections: Sequence[SquareDetection]) -> PieceColor:
    bottom_ranks = [det for det in detections if det.rank_index >= 4]
    score = 0
    for det in bottom_ranks:
        if det.occupancy == Occupancy.WHITE:
            score += 1
        elif det.occupancy == Occupancy.BLACK:
            score -= 1
    return PieceColor.WHITE if score >= 0 else PieceColor.BLACK
