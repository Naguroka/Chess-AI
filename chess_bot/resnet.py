from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import chess  # type: ignore
except ImportError:  # pragma: no cover
    chess = None


if chess is not None:
    PROMOTION_PIECES = [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]
else:
    PROMOTION_PIECES = [5, 4, 3, 2]
POLICY_BASE = 64 * 64
POLICY_SIZE = POLICY_BASE + 64 * 64 * len(PROMOTION_PIECES)


def move_to_policy_index(move: "chess.Move") -> int:
    if move.promotion:
        promo_index = PROMOTION_PIECES.index(move.promotion)
        offset = move.from_square * 64 * len(PROMOTION_PIECES)
        offset += move.to_square * len(PROMOTION_PIECES)
        return POLICY_BASE + offset + promo_index
    return move.from_square * 64 + move.to_square


def policy_index_to_move(index: int, board: "chess.Board") -> Optional["chess.Move"]:
    if index < POLICY_BASE:
        source = index // 64
        target = index % 64
        move = chess.Move(source, target)
    else:
        idx = index - POLICY_BASE
        span = 64 * len(PROMOTION_PIECES)
        source = idx // span
        rem = idx % span
        target = rem // len(PROMOTION_PIECES)
        promo_index = rem % len(PROMOTION_PIECES)
        move = chess.Move(source, target, promotion=PROMOTION_PIECES[promo_index])
    if move in board.legal_moves:
        return move
    return None


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += residual
        return F.relu(out)


class ResNetChessModel(nn.Module):
    def __init__(
        self,
        input_planes: int = 18,
        channels: int = 128,
        num_blocks: int = 6,
    ) -> None:
        super().__init__()
        self.input_conv = nn.Conv2d(input_planes, channels, kernel_size=3, padding=1, bias=False)
        self.input_bn = nn.BatchNorm2d(channels)
        self.residual_layers = nn.Sequential(*[ResidualBlock(channels) for _ in range(num_blocks)])

        # Policy head
        self.policy_conv = nn.Conv2d(channels, 32, kernel_size=1, bias=False)
        self.policy_bn = nn.BatchNorm2d(32)
        self.policy_fc = nn.Linear(32 * 8 * 8, POLICY_SIZE)

        # Value head
        self.value_conv = nn.Conv2d(channels, 16, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(16)
        self.value_fc1 = nn.Linear(16 * 8 * 8, 128)
        self.value_fc2 = nn.Linear(128, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.constant_(module.bias, 0.0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = F.relu(self.input_bn(self.input_conv(x)))
        out = self.residual_layers(out)

        policy = F.relu(self.policy_bn(self.policy_conv(out)))
        policy = policy.view(policy.size(0), -1)
        policy = self.policy_fc(policy)

        value = F.relu(self.value_bn(self.value_conv(out)))
        value = value.view(value.size(0), -1)
        value = F.relu(self.value_fc1(value))
        value = torch.tanh(self.value_fc2(value))

        return policy, value

    def predict(self, board_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        self.eval()
        with torch.no_grad():
            logits, value = self.forward(board_tensor)
            policy = F.softmax(logits, dim=-1)
        return policy, value


@dataclass
class BoardEncoder:
    device: torch.device = torch.device("cpu")

    def encode(self, board: "chess.Board") -> torch.Tensor:
        planes = np.zeros((18, 8, 8), dtype=np.float32)
        if chess is None:
            raise RuntimeError("python-chess is required for board encoding")

        # Piece planes
        for color in (chess.WHITE, chess.BLACK):
            color_offset = 0 if color == chess.WHITE else 6
            for piece_type in range(1, 7):
                plane_index = color_offset + piece_type - 1
                for square in board.pieces(piece_type, color):
                    rank = 7 - chess.square_rank(square)
                    file = chess.square_file(square)
                    planes[plane_index, rank, file] = 1.0

        # Castling rights
        castling_planes = {
            chess.WHITE: [board.has_kingside_castling_rights(chess.WHITE), board.has_queenside_castling_rights(chess.WHITE)],
            chess.BLACK: [board.has_kingside_castling_rights(chess.BLACK), board.has_queenside_castling_rights(chess.BLACK)],
        }
        base = 12
        for idx, (color, rights) in enumerate(castling_planes.items()):
            for offset, available in enumerate(rights):
                planes[base + idx * 2 + offset, :, :] = 1.0 if available else 0.0

        # En passant plane (one-hot file)
        if board.ep_square is not None:
            ep_file = chess.square_file(board.ep_square)
            planes[16, :, ep_file] = 1.0

        # Side to move plane
        planes[17, :, :] = 1.0 if board.turn == chess.WHITE else 0.0

        tensor = torch.from_numpy(planes).unsqueeze(0).to(self.device)
        return tensor

    def batch(self, boards: Iterable["chess.Board"]) -> torch.Tensor:
        tensors = [self.encode(board) for board in boards]
        return torch.cat(tensors, dim=0)
