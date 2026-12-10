"""
Train Mimir on English Wikipedia Knowledge & Organized Conversational Dialogue.

Loads pre-tokenized binary datasets, configures the Mimir Wikipedia neural architecture,
runs the autoregressive pretraining & conversational alignment loop on multi-core CPU,
generates real-time structured markdown responses (### headings, bullet points),
and saves the final model checkpoint.
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from mimir.model.config import MimirConfig
from mimir.model.generate import GenerationConfig, MimirGenerator
from mimir.model.tokenizer import MimirTokenizer
from mimir.model.transformer import MimirModel
from mimir.training.dataset import PretrainDataset
from mimir.training.utils import CosineLRScheduler, TrainingTracker, save_checkpoint


def main():
    # Maximize multi-threaded CPU performance
    num_cpus = os.cpu_count() or 4
    torch.set_num_threads(num_cpus)

    print("=" * 70)
    print("🧠 Training Mimir on English Wikipedia & Human-Like Organized Dialogue")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Hardware Device: {device} (CPU Threads: {torch.get_num_threads()})")

    train_bin = PROJECT_ROOT / "data" / "processed" / "wiki_train.bin"
    val_bin = PROJECT_ROOT / "data" / "processed" / "wiki_val.bin"
    tok_model = PROJECT_ROOT / "data" / "processed" / "wiki_spm.model"

    if not train_bin.exists():
        raise FileNotFoundError(f"Missing wiki_train.bin at {train_bin}. Run tokenize_wikipedia.py first.")

    # 1. Load Custom Wikipedia Tokenizer
    tokenizer = MimirTokenizer(tok_model)
    print(f"Loaded Tokenizer: {tokenizer.vocab_size} vocabulary tokens.")

    # 2. Configure Model
    cfg = MimirConfig.wikipedia(
        max_seq_len=128,
        batch_size=16,
        learning_rate=1e-3,
        min_lr=1e-4,
        warmup_iters=25,
        max_iters=300,
    )

    model = MimirModel(cfg).to(device)
    generator = MimirGenerator(model, tokenizer)
    print(f"Initialized Mimir Model: {model.num_parameters_million:.2f} Million Parameters.")

    # 3. Data Loaders
    train_dataset = PretrainDataset(train_bin, max_seq_len=cfg.max_seq_len)
    val_dataset = PretrainDataset(val_bin, max_seq_len=cfg.max_seq_len)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=min(cfg.batch_size, max(1, len(val_dataset))),
        shuffle=False,
    )

    print(f"Training sequences: {len(train_dataset):,} ({len(train_dataset) * cfg.max_seq_len:,} tokens)")
    print(f"Validation sequences: {len(val_dataset):,} ({len(val_dataset) * cfg.max_seq_len:,} tokens)")

    # 4. Optimizer & LR Scheduler
    optimizer = AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )
    scheduler = CosineLRScheduler(
        optimizer=optimizer,
        max_lr=cfg.learning_rate,
        min_lr=cfg.min_lr,
        warmup_iters=cfg.warmup_iters,
        max_iters=cfg.max_iters,
    )

    tracker = TrainingTracker(log_interval=15)
    train_iter = iter(train_loader)

    checkpoint_dir = PROJECT_ROOT / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")

    print("\n🚀 Beginning training loop...\n")
    start_time = time.time()

    for step in range(1, cfg.max_iters + 1):
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)

        x = x.to(device)
        y = y.to(device)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, targets=y)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        curr_lr = scheduler.step()

        tracker.update(loss.item(), x.numel())

        # Progress log
        if tracker.should_log(step):
            stats = tracker.get_log_stats(step, curr_lr)
            elapsed = time.time() - start_time
            print(
                f"Step {step:04d}/{cfg.max_iters:04d} | "
                f"Loss: {stats['loss']:.4f} (avg: {stats['smoothed_loss']:.4f}) | "
                f"LR: {stats['lr']:.2e} | "
                f"{stats['tokens_per_sec']:.0f} tok/s | "
                f"Time: {elapsed:.0f}s"
            )

        # Periodic Evaluation and Sample Generation
        if step % 60 == 0 or step == cfg.max_iters:
            model.eval()
            val_loss = 0.0
            val_batches = 0
            with torch.no_grad():
                for vx, vy in val_loader:
                    vx, vy = vx.to(device), vy.to(device)
                    _, vloss = model(vx, targets=vy)
                    val_loss += vloss.item()
                    val_batches += 1
                    if val_batches >= 10:
                        break

            avg_val_loss = val_loss / max(1, val_batches)
            ppl = math.exp(min(avg_val_loss, 20.0))
            print(f"\n📊 [Validation Step {step}] Loss: {avg_val_loss:.4f} | Perplexity: {ppl:.2f}")

            # Save best checkpoint
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_path = save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=step,
                    config=cfg,
                    out_dir=checkpoint_dir,
                    filename="mimir_wikipedia_best.pt",
                )
                print(f"⭐ New best checkpoint saved: {best_path.name}")

            # Sample text generation from Mimir (Testing structured organized dialogue)
            print("\n🤖 --- [Live Mimir Organized Response Sample] ---")
            sample_prompt = "User: What is Artificial intelligence?\n\nAssistant:\n"
            sample_output = generator.generate(
                prompt=sample_prompt,
                config=GenerationConfig(max_new_tokens=90, temperature=0.7, top_k=40),
            )
            print(sample_output.text)
            print("-" * 50 + "\n")

    # Final Checkpoint Save
    final_path = save_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        step=cfg.max_iters,
        config=cfg,
        out_dir=checkpoint_dir,
        filename="mimir_wikipedia.pt",
    )
    print(f"\n🎉 Training Complete! Final checkpoint saved to: {final_path}")
    print(f"Total training time: {time.time() - start_time:.1f} seconds.")


if __name__ == "__main__":
    main()

