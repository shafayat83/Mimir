"""
Mimir pre-training engine.

Implements high-performance autoregressive pre-training:
- Automatic Mixed Precision (AMP / bf16 / fp16)
- Gradient accumulation
- Gradient clipping
- Cosine learning rate scheduling with warmup
- Validation loss & perplexity tracking
- Automated checkpointing
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from mimir.model.config import MimirConfig
from mimir.model.transformer import MimirModel
from mimir.training.dataset import PretrainDataset, TextFileDataset
from mimir.training.utils import (
    CosineLRScheduler,
    TrainingTracker,
    load_checkpoint,
    save_checkpoint,
)


class PretrainTrainer:
    """Trainer for pre-training Mimir language models from scratch."""

    def __init__(
        self,
        model: MimirModel,
        config: MimirConfig,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        device: Optional[torch.device] = None,
        output_dir: str = "checkpoints",
    ) -> None:
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Configure AdamW optimizer with weight decay decoupling
        # (do not apply weight decay to 1D tensors like RMSNorm weights or biases)
        decay_params = []
        nodecay_params = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if param.dim() >= 2:
                decay_params.append(param)
            else:
                nodecay_params.append(param)

        optim_groups = [
            {"params": decay_params, "weight_decay": config.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        self.optimizer = AdamW(
            optim_groups,
            lr=config.learning_rate,
            betas=(0.9, 0.95),
            eps=1e-8,
        )

        # Learning rate schedule
        self.scheduler = CosineLRScheduler(
            optimizer=self.optimizer,
            max_lr=config.learning_rate,
            min_lr=config.min_lr,
            warmup_iters=config.warmup_iters,
            max_iters=config.max_iters,
        )

        # Mixed precision scalar
        self.use_amp = config.use_amp and self.device.type == "cuda"
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
        self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        self.tracker = TrainingTracker(log_interval=10)
        self.step = 0

    @torch.no_grad()
    def evaluate(self, max_batches: int = 50) -> Tuple[float, float]:
        """Compute validation loss and perplexity.

        Returns:
            Tuple of (val_loss, perplexity).
        """
        if self.val_loader is None:
            return 0.0, 0.0

        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        for i, (x, y) in enumerate(self.val_loader):
            if i >= max_batches:
                break
            x = x.to(self.device)
            y = y.to(self.device)

            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                _, loss = self.model(x, targets=y)

            total_loss += loss.item()
            num_batches += 1

        self.model.train()
        avg_loss = total_loss / max(1, num_batches)
        perplexity = math.exp(min(avg_loss, 20.0))  # guard against overflow
        return avg_loss, perplexity

    def train(
        self,
        eval_interval: int = 500,
        save_interval: int = 1000,
    ) -> None:
        """Run the training loop until max_iters is reached."""
        self.model.train()
        train_iter = iter(self.train_loader)

        print(f"🚀 Starting training on {self.device}...")
        print(f"   Model parameters: {self.model.num_parameters_million:.2f}M")
        print(f"   Mixed precision: {self.use_amp} ({self.amp_dtype if self.use_amp else 'None'})")
        print(f"   Target iterations: {self.config.max_iters}")

        while self.step < self.config.max_iters:
            # Accumulate gradients
            self.optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0

            for _ in range(self.config.gradient_accumulation_steps):
                try:
                    x, y = next(train_iter)
                except StopIteration:
                    train_iter = iter(self.train_loader)
                    x, y = next(train_iter)

                x = x.to(self.device)
                y = y.to(self.device)

                with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                    _, loss = self.model(x, targets=y)
                    loss = loss / self.config.gradient_accumulation_steps

                accum_loss += loss.item()
                self.scaler.scale(loss).backward()

            # Gradient clipping
            if self.config.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)

            # Optimizer and scaler step
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # Schedule step
            current_lr = self.scheduler.step()
            self.step += 1

            # Update tracker
            num_tokens = x.numel() * self.config.gradient_accumulation_steps
            self.tracker.update(accum_loss, num_tokens)

            # Log metrics
            if self.tracker.should_log(self.step):
                stats = self.tracker.get_log_stats(self.step, current_lr)
                print(
                    f"Step {stats['step']:06d}/{self.config.max_iters:06d} | "
                    f"Loss: {stats['loss']:.4f} (smooth: {stats['smoothed_loss']:.4f}) | "
                    f"LR: {stats['lr']:.2e} | "
                    f"{stats['tokens_per_sec']:.0f} tok/s | "
                    f"VRAM: {stats['vram_mb']:.0f}MB"
                )

            # Evaluation
            if self.step % eval_interval == 0 and self.val_loader is not None:
                val_loss, ppl = self.evaluate()
                print(f"📊 [Eval at Step {self.step}] Val Loss: {val_loss:.4f} | Perplexity: {pppl:.2f}")

            # Checkpoint
            if self.step % save_interval == 0:
                ckpt_path = save_checkpoint(
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    step=self.step,
                    config=self.config,
                    out_dir=self.output_dir,
                )
                print(f"💾 Checkpoint saved: {ckpt_path}")

        print("🎉 Pre-training complete!")


def main():
    parser = argparse.ArgumentParser(description="Mimir Pre-training")
    parser.add_argument("--config", type=str, default="tiny", choices=["tiny", "small", "medium", "large"])
    parser.add_argument("--data", type=str, required=True, help="Path to binary token file or text file")
    parser.add_argument("--val-data", type=str, default=None, help="Path to validation data")
    parser.add_argument("--output-dir", type=str, default="checkpoints")
    parser.add_argument("--max-iters", type=int, default=None)
    args = parser.parse_args()

    # Load preset config
    config_fn = getattr(MimirConfig, args.config)
    config = config_fn()
    if args.max_iters:
        config.max_iters = args.max_iters

    # Initialize model
    model = MimirModel(config)

    # Data loaders
    data_path = Path(args.data)
    if data_path.suffix == ".bin":
        train_ds = PretrainDataset(data_path, max_seq_len=config.max_seq_len)
    else:
        from mimir.model.tokenizer import MimirTokenizer
        tok = MimirTokenizer()
        train_ds = TextFileDataset(data_path, tokenizer=tok, max_seq_len=config.max_seq_len)

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=True,
    )

    trainer = PretrainTrainer(
        model=model,
        config=config,
        train_loader=train_loader,
        output_dir=args.output_dir,
    )
    trainer.train()


if __name__ == "__main__":
    main()

