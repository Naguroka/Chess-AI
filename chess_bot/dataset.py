from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Deque, Iterable, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class ChessExperience:
    board: torch.Tensor  # (C, 8, 8)
    policy: torch.Tensor  # (policy_size,)
    value: float


class ExperienceBuffer:
    def __init__(self, capacity: int = 65536) -> None:
        self.capacity = capacity
        self._data: Deque[ChessExperience] = deque(maxlen=capacity)

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self._data)

    def push(self, experiences: Iterable[ChessExperience]) -> None:
        for exp in experiences:
            self._data.append(exp)

    def sample(self, batch_size: int) -> List[ChessExperience]:
        batch_size = min(batch_size, len(self._data))
        return random.sample(list(self._data), k=batch_size)

    def all(self) -> List[ChessExperience]:
        return list(self._data)


class ChessDataset(Dataset):
    def __init__(self, experiences: Sequence[ChessExperience]) -> None:
        self.experiences = list(experiences)

    def __len__(self) -> int:
        return len(self.experiences)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        exp = self.experiences[index]
        board = exp.board.float()
        policy = exp.policy.float()
        value = torch.tensor([exp.value], dtype=torch.float32)
        return board, policy, value

    @classmethod
    def from_buffer(cls, buffer: ExperienceBuffer) -> "ChessDataset":
        return cls(buffer.all())


def stack_boards(experiences: Sequence[ChessExperience]) -> torch.Tensor:
    boards = torch.stack([exp.board for exp in experiences], dim=0)
    return boards


def stack_policies(experiences: Sequence[ChessExperience]) -> torch.Tensor:
    policies = torch.stack([exp.policy for exp in experiences], dim=0)
    return policies


def stack_values(experiences: Sequence[ChessExperience]) -> torch.Tensor:
    values = torch.tensor([[exp.value] for exp in experiences], dtype=torch.float32)
    return values
