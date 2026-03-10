from __future__ import annotations

import argparse
from pathlib import Path

import torch

from chess_bot.dataset import ExperienceBuffer
from chess_bot.resnet import BoardEncoder, ResNetChessModel
from chess_bot.self_play import SelfPlayEngine, SelfPlayConfig
from chess_bot.trainer import ResNetTrainer, TrainerConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the chess ResNet via self-play")
    parser.add_argument("--iterations", type=int, default=10, help="Number of self-play/train iterations")
    parser.add_argument("--games-per-iter", type=int, default=8, help="Self-play games per iteration")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Optimizer learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="L2 regularisation weight")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"), help="Directory for checkpoints")
    parser.add_argument("--use-gpu", action="store_true", help="Train on CUDA if available")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature for self-play")
    parser.add_argument("--max-moves", type=int, default=256, help="Maximum moves per self-play game")

    args = parser.parse_args()

    device = torch.device("cuda" if args.use_gpu and torch.cuda.is_available() else "cpu")
    model = ResNetChessModel()
    buffer = ExperienceBuffer(capacity=131072)
    encoder = BoardEncoder(device=device)
    self_play = SelfPlayEngine(
        model,
        encoder,
        device=device,
        config=SelfPlayConfig(temperature=args.temperature, max_moves=args.max_moves),
    )

    trainer = ResNetTrainer(
        model,
        buffer,
        device=device,
        config=TrainerConfig(
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            batch_size=args.batch_size,
            checkpoint_dir=args.checkpoint_dir,
        ),
    )

    for iteration in range(1, args.iterations + 1):
        print(f"=== Iteration {iteration} ===")
        for game_idx in range(args.games_per_iter):
            experiences = self_play.play_game()
            buffer.push(experiences)
            print(f"  Game {game_idx + 1}/{args.games_per_iter}: added {len(experiences)} positions")
        metrics = trainer.train_epoch()
        print(
            f"  Train metrics: policy_loss={metrics['policy_loss']:.4f}, value_loss={metrics['value_loss']:.4f}, total={metrics['total_loss']:.4f}"
        )
        checkpoint = trainer.save_checkpoint(iteration)
        print(f"  Saved checkpoint -> {checkpoint}")


if __name__ == "__main__":
    main()
