"""
Mimir training utilities — learning rate scheduling, tracking, and checkpointing.
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.optim import Optimizer

from mimir.model.config import MimirConfig
from mimir.model.transformer import MimirModel


class CosineLRScheduler:
    """Cosine learning rate scheduler with linear warmup.

    Schedule behavior:
    1. Steps 0 to `warmup_iters`: linearly increase lr from 0 to `max_lr`.
    2. Steps `warmup_iters` to `max_iters`: cosine decay from `max_lr` down to `min_lr`.
    3. Steps > `max_iters`: keep lr fixed at `min_lr`.

    Formula for step `it`:
      decay_ratio = (it - warmup) / (max_iters - warmup)
      coeff = 0.5 * (1.0 + cos(pi * decay_ratio))
      lr = min_lr + coeff * (max_lr - min_lr)
    """

    def __init__(
        self,
        optimizer: Optimizer,
        max_lr: float = 3e-4,
        min_lr: float = 1e-5,
        warmup_iters: int = 2000,
        max_iters: int = 100000,
    ) -> None:
        self.optimizer = optimizer
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.warmup_iters = warmup_iters
        self.max_iters = max_iters
        self.current_step = 0

    def get_lr_at_step(self, it: int) -> float:
        """Compute the learning rate for a specific iteration."""
        if it < self.warmup_iters:
            # Linear warmup
            return self.max_lr * (it + 1) / self.warmup_iters

        if it > self.max_iters:
            # Beyond max_iters, maintain min_lr
            return self.min_lr

        # Cosine decay
        decay_ratio = (it - self.warmup_iters) / (self.max_iters - self.warmup_iters)
        assert 0.0 <= decay_ratio <= 1.0
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return self.min_lr + coeff * (self.max_lr - self.min_lr)

    def step(self) -> float:
        """Advance one step, update optimizer learning rates, and return current lr."""
        lr = self.get_lr_at_step(self.current_step)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
        self.current_step += 1
        return lr


class TrainingTracker:
    """Tracks training statistics, loss moving averages, throughput, and memory."""

    def __init__(self, log_interval: int = 10, window_size: int = 50) -> None:
        self.log_interval = log_interval
        self.window_size = window_size
        self.start_time = time.time()
        self.last_log_time = time.time()
        self.losses: list[float] = []
        self.tokens_processed = 0

    def update(self, loss_val: float, num_tokens: int) -> None:
        """Update tracker with the latest step results."""
        self.losses.append(loss_val)
        if len(self.losses) > self.window_size:
            self.losses.pop(0)
        self.tokens_processed += num_tokens

    @property
    def smoothed_loss(self) -> float:
        """Exponential / windowed moving average of loss."""
        if not self.losses:
            return 0.0
        return sum(self.losses) / len(self.losses)

    def should_log(self, step: int) -> bool:
        """Returns True if metrics should be printed at the given step."""
        return step % self.log_interval == 0

    def get_log_stats(self, step: int, lr: float) -> Dict[str, Any]:
        """Compute summary statistics for logging."""
        now = time.time()
        elapsed = now - self.last_log_time
        tokens_per_sec = (self.tokens_processed / elapsed) if elapsed > 0 else 0.0

        vram_allocated_mb = 0.0
        if torch.cuda.is_available():
            vram_allocated_mb = torch.cuda.memory_allocated() / (1024 * 1024)

        stats = {
            "step": step,
            "loss": self.losses[-1] if self.losses else 0.0,
            "smoothed_loss": self.smoothed_loss,
            "lr": lr,
            "tokens_per_sec": tokens_per_sec,
            "vram_mb": vram_allocated_mb,
            "total_elapsed_sec": now - self.start_time,
        }

        # Reset window for tokens per sec
        self.tokens_processed = 0
        self.last_log_time = now
        return stats


def save_checkpoint(
    model: MimirModel,
    optimizer: Optional[Optimizer] = None,
    scheduler: Optional[CosineLRScheduler] = None,
    step: int = 0,
    config: Optional[MimirConfig] = None,
    out_dir: Union[str, Path] = "checkpoints",
    filename: Optional[str] = None,
) -> Path:
    """Save model checkpoint and training state.

    Args:
        model: MimirModel instance.
        optimizer: Optional optimizer state.
        scheduler: Optional learning rate scheduler state.
        step: Current training step.
        config: Model configuration.
        out_dir: Target directory for checkpoints.
        filename: Optional explicit filename (e.g. 'mimir_step_1000.pt').

    Returns:
        Path to the saved checkpoint file.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if filename is None:
        filename = f"mimir_step_{step:07d}.pt"
    ckpt_path = out_dir / filename

    state: Dict[str, Any] = {
        "step": step,
        "model_state_dict": model.state_dict(),
        "config": config.to_dict() if config is not None else model.config.to_dict(),
    }

    if optimizer is not None:
        state["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler_step"] = scheduler.current_step

    torch.save(state, ckpt_path)
    return ckpt_path


def load_checkpoint(
    ckpt_path: Union[str, Path],
    model: Optional[MimirModel] = None,
    optimizer: Optional[Optimizer] = None,
    scheduler: Optional[CosineLRScheduler] = None,
    device: Optional[torch.device] = None,
) -> Tuple[MimirModel, int]:
    """Load checkpoint, restoring model and optionally optimizer/scheduler.

    Args:
        ckpt_path: Path to .pt checkpoint file.
        model: Existing model to load weights into, or None to construct from saved config.
        optimizer: Optional optimizer to restore.
        scheduler: Optional scheduler to restore.
        device: Device to map weights to.

    Returns:
        Tuple of (model, step).
    """
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found at: {ckpt_path}")

    map_location = device or ("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(ckpt_path, map_location=map_location)

    if model is None:
        config = MimirConfig.from_dict(state["config"])
        model = MimirModel(config)

    model.load_state_dict(state["model_state_dict"])
    model.to(map_location)

    if optimizer is not None and "optimizer_state_dict" in state:
        optimizer.load_state_dict(state["optimizer_state_dict"])

    if scheduler is not None and "scheduler_step" in state:
        scheduler.current_step = state["scheduler_step"]

    step = state.get("step", 0)
    return model, step

