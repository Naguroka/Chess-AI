from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn.functional as F

try:
    import chess  # type: ignore
except ImportError:  # pragma: no cover
    chess = None

from .dataset import ChessExperience
from .resnet import BoardEncoder, ResNetChessModel, move_to_policy_index


@dataclass
class SelfPlayConfig:
    temperature: float = 1.0
    max_moves: int = 256
    resign_threshold: float = -0.9
    require_mate_score: int = 20


class SelfPlayEngine:
    def __init__(
        self,
        model: ResNetChessModel,
        encoder: BoardEncoder,
        device: Optional[torch.device] = None,
        config: Optional[SelfPlayConfig] = None,
    ) -> None:
        if chess is None:
            raise RuntimeError("python-chess is required for self-play")
        self.model = model.to(device or torch.device("cpu"))
        self.encoder = encoder
        self.device = device or torch.device("cpu")
        self.config = config or SelfPlayConfig()

    def play_game(self) -> List[ChessExperience]:
        board = chess.Board()
        move_count = 0
        transitions: List[tuple[torch.Tensor, torch.Tensor, bool]] = []

        self.model.eval()

        while not board.is_game_over() and move_count < self.config.max_moves:
            move_count += 1
            board_tensor = self.encoder.encode(board).to(self.device)
            with torch.no_grad():
                logits, value = self.model(board_tensor)
            logits = logits.squeeze(0)

            legal_moves = list(board.legal_moves)
            if not legal_moves:
                break

            legal_indices = []
            for move in legal_moves:
                try:
                    index = move_to_policy_index(move)
                except ValueError:
                    continue
                legal_indices.append((index, move))

            if not legal_indices:
                break

            indices = torch.tensor([idx for idx, _ in legal_indices], dtype=torch.long, device=self.device)
            legal_logits = logits[indices]
            if self.config.temperature > 0:
                probs = F.softmax(legal_logits / self.config.temperature, dim=0)
            else:
                probs = torch.zeros_like(legal_logits)
                probs[torch.argmax(legal_logits)] = 1.0

            policy_target = torch.zeros(logits.shape[0], dtype=torch.float32, device=self.device)
            policy_target.scatter_(0, indices, probs)

            chosen_idx = torch.multinomial(probs, 1).item()
            chosen_move = legal_indices[chosen_idx][1]

            transitions.append((board_tensor.squeeze(0).cpu(), policy_target.cpu(), board.turn == chess.WHITE))
            board.push(chosen_move)

        outcome = board.outcome()
        if outcome is None or outcome.winner is None:
            result_for_white = 0.0
        else:
            result_for_white = 1.0 if outcome.winner else -1.0

        experiences: List[ChessExperience] = []
        for board_tensor, policy_tensor, is_white in transitions:
            value = result_for_white if is_white else -result_for_white
            experiences.append(ChessExperience(board_tensor, policy_tensor, value))
        return experiences
