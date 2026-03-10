from __future__ import annotations
from torch.utils.data import DataLoader

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import torch
import torch.nn.functional as F
from torch import optim

from .dataset import ChessDataset, ExperienceBuffer
from .resnet import ResNetChessModel


@dataclass
class TrainerConfig:
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    value_loss_weight: float = 1.0
    policy_loss_weight: float = 1.0
    checkpoint_dir: Path = Path("checkpoints")


class ResNetTrainer:
    def __init__(
        self,
        model: ResNetChessModel,
        buffer: ExperienceBuffer,
        device: Optional[torch.device] = None,
        config: Optional[TrainerConfig] = None,
    ) -> None:
        self.model = model
        self.buffer = buffer
        self.device = device or torch.device("cpu")
        self.config = config or TrainerConfig()
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        self.model.to(self.device)
        self.config.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def train_epoch(self) -> dict[str, float]:
        if len(self.buffer) == 0:
            self.model.eval()
            return {"policy_loss": math.nan, "value_loss": math.nan, "total_loss": math.nan}
        dataset = ChessDataset.from_buffer(self.buffer)
        loader = DataLoader(dataset, batch_size=self.config.batch_size, shuffle=True)

        policy_loss_total = 0.0
        value_loss_total = 0.0
        batches = 0
        self.model.train()

        for boards, policies, values in loader:
            boards = boards.to(self.device)
            policies = policies.to(self.device)
            values = values.to(self.device)

            logits, value_pred = self.model(boards)
            log_probs = F.log_softmax(logits, dim=-1)
            policy_loss = -(policies * log_probs).sum(dim=-1).mean()
            value_loss = F.mse_loss(value_pred, values)
            loss = (
                self.config.policy_loss_weight * policy_loss
                + self.config.value_loss_weight * value_loss
            )

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()

            policy_loss_total += float(policy_loss.item())
            value_loss_total += float(value_loss.item())
            batches += 1

        if batches == 0:
            self.model.eval()
            return {"policy_loss": math.nan, "value_loss": math.nan, "total_loss": math.nan}

        metrics = {
            "policy_loss": policy_loss_total / batches,
            "value_loss": value_loss_total / batches,
            "total_loss": (policy_loss_total + value_loss_total) / batches,
        }
        self.model.eval()
        return metrics

    def save_checkpoint(self, step: int) -> Path:
        path = self.config.checkpoint_dir / f"resnet_step_{step}.pt"
        torch.save({
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "step": step,
        }, path)
        return path

    def load_checkpoint(self, path: Path) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
