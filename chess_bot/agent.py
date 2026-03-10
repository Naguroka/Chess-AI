from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

try:
    import chess  # type: ignore
except ImportError:  # pragma: no cover
    chess = None

from .resnet import BoardEncoder, ResNetChessModel, move_to_policy_index


class ResNetPolicyAgent:
    def __init__(
        self,
        model_path: Optional[Path] = None,
        device: Optional[torch.device] = None,
        temperature: float = 0.0,
        model: Optional[ResNetChessModel] = None,
        encoder: Optional[BoardEncoder] = None,
    ) -> None:
        if chess is None:
            raise RuntimeError("python-chess is required for the policy agent")
        self.device = device or torch.device("cpu")
        if model is None:
            self.model = ResNetChessModel().to(self.device)
        else:
            self.model = model
            self.model.to(self.device)
        self.encoder = encoder or BoardEncoder(device=self.device)
        self.temperature = temperature
        if model_path:
            self.load_weights(model_path)
        self.model.eval()

    def load_weights(self, model_path: Path) -> None:
        state = torch.load(model_path, map_location=self.device)
        if isinstance(state, dict) and "model_state" in state:
            self.model.load_state_dict(state["model_state"])
        else:
            self.model.load_state_dict(state)
        self.model.eval()

    def select_move(self, board: "chess.Board") -> Tuple[Optional["chess.Move"], float]:
        tensor = self.encoder.encode(board).to(self.device)
        with torch.no_grad():
            logits, value = self.model(tensor)
        logits = logits.squeeze(0)
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return None, float(value.item())

        indices = []
        moves = []
        for move in legal_moves:
            try:
                index = move_to_policy_index(move)
            except ValueError:
                continue
            indices.append(index)
            moves.append(move)

        if not moves:
            return None, float(value.item())

        idx_tensor = torch.tensor(indices, device=self.device)
        legal_logits = logits[idx_tensor]
        if self.temperature > 0:
            probs = F.softmax(legal_logits / self.temperature, dim=0)
            chosen = torch.multinomial(probs, 1).item()
        else:
            chosen = torch.argmax(legal_logits).item()
        return moves[chosen], float(value.item())
