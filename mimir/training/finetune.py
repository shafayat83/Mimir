"""
Mimir instruction fine-tuning (Supervised Fine-Tuning / SFT).

Trains Mimir to act as an instruction-following conversational assistant:
- Target prompt-masking so loss applies only to assistant responses
- Variable-length batch collation with padding
- Warmup and cosine learning rate decay tailored for fine-tuning
- Sample generation during training to monitor alignment
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from mimir.model.config import MimirConfig
from mimir.model.generate import GenerationConfig, MimirGenerator
from mimir.model.tokenizer import MimirTokenizer
from mimir.model.transformer import MimirModel
from mimir.training.dataset import SFTDataset, pad_collate_fn
from mimir.training.utils import (
    CosineLRScheduler,
    TrainingTracker,
    load_checkpoint,
    save_checkpoint,
)


class SFTTrainer:
    """Supervised fine-tuning trainer for Mimir."""

    def __init__(
        self,
        model: MimirModel,
        tokenizer: MimirTokenizer,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        learning_rate: float = 2e-5,
        min_lr: float = 1e-6,
        max_iters: int = 5000,
        warmup_iters: int = 200,
        output_dir: str = "checkpoints/sft",
        device: Optional[torch.device] = None,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.tokenizer = tokenizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_iters = max_iters

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=learning_rate,
            betas=(0.9, 0.95),
            weight_decay=0.01,
        )

        self.scheduler = CosineLRScheduler(
            optimizer=self.optimizer,
            max_lr=learning_rate,
            min_lr=min_lr,
            warmup_iters=warmup_iters,
            max_iters=max_iters,
        )

        self.tracker = TrainingTracker(log_interval=10)
        self.step = 0

    def sample_generation(self, prompt: str = "Hello Mimir! What can you do?") -> str:
        """Sample assistant output during training to visually check alignment progress."""
        messages = [{"role": "user", "content": prompt}]
        prompt_ids = self.tokenizer.build_chat_prompt(messages, add_generation_prompt=True)

        generator = MimirGenerator(self.model, self.tokenizer)
        output = generator.generate(
            prompt=prompt_ids,
            config=GenerationConfig(max_new_tokens=64, temperature=0.7),
        )
        return output.text

    def train(self, eval_interval: int = 250, save_interval: int = 500) -> None:
        """Execute SFT training loop."""
        self.model.train()
        train_iter = iter(self.train_loader)

        print(f"🎯 Starting Supervised Fine-Tuning (SFT) on {self.device}...")
        print(f"   Max iterations: {self.max_iters}")

        while self.step < self.max_iters:
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(self.train_loader)
                x, y = next(train_iter)

            x = x.to(self.device)
            y = y.to(self.device)

            self.optimizer.zero_grad(set_to_none=True)
            logits, loss = self.model(x, targets=y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            current_lr = self.scheduler.step()
            self.step += 1

            self.tracker.update(loss.item(), x.numel())

            if self.tracker.should_log(self.step):
                stats = self.tracker.get_log_stats(self.step, current_lr)
                print(
                    f"[SFT Step {stats['step']:05d}/{self.max_iters:05d}] "
                    f"Loss: {stats['loss']:.4f} (smooth: {stats['smoothed_loss']:.4f}) | "
                    f"LR: {stats['lr']:.2e}"
                )

            if self.step % eval_interval == 0:
                print("\n🧪 [Sample Generation]:")
                sample_text = self.sample_generation("Who are you and what is your purpose?")
                print(f"{sample_text}\n")

            if self.step % save_interval == 0:
                ckpt_path = save_checkpoint(
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    step=self.step,
                    config=self.model.config,
                    out_dir=self.output_dir,
                    filename=f"mimir_sft_step_{self.step:06d}.pt",
                )
                print(f"💾 Checkpoint saved: {ckpt_path}")

        print("🎉 Supervised Fine-Tuning complete!")

