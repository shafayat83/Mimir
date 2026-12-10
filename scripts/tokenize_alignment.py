"""
Tokenize Curated Alignment Dataset with ChatML special symbols.

Builds:
- data/processed/mimir_align_spm.model & .vocab (vocab=4096)
- data/processed/align_train.bin
- data/processed/align_val.bin
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import sentencepiece as spm
from mimir.model.tokenizer import MimirTokenizer


def main():
    print("=" * 70)
    print("🔤 Training ChatML BPE Tokenizer for Mimir Alignment")
    print("=" * 70)

    train_txt = PROJECT_ROOT / "data" / "raw" / "mimir_aligned_train.txt"
    val_txt = PROJECT_ROOT / "data" / "raw" / "mimir_aligned_val.txt"
    out_dir = PROJECT_ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    spm_prefix = str(out_dir / "mimir_align_spm")
    vocab_size = 4096

    print(f"Training BPE tokenizer (vocab_size={vocab_size}) on {train_txt}...")
    spm.SentencePieceTrainer.train(
        input=str(train_txt),
        model_prefix=spm_prefix,
        vocab_size=vocab_size,
        model_type="bpe",
        character_coverage=0.9995,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        user_defined_symbols=[
            "<|im_start|>",
            "<|im_end|>",
            "###",
            "```",
            "•",
            "*",
            "**",
        ],
    )

    model_path = out_dir / "mimir_align_spm.model"
    print(f"✅ Tokenizer saved: {model_path} (vocab={vocab_size})")

    # Load tokenizer and encode train/val datasets
    tokenizer = MimirTokenizer(model_path)

    print("Encoding train dataset...")
    with open(train_txt, "r", encoding="utf-8") as f:
        train_str = f.read()
    train_tokens = np.array(tokenizer.encode(train_str, add_bos=True, add_eos=True), dtype=np.uint16)

    print("Encoding val dataset...")
    with open(val_txt, "r", encoding="utf-8") as f:
        val_str = f.read()
    val_tokens = np.array(tokenizer.encode(val_str, add_bos=True, add_eos=True), dtype=np.uint16)

    train_bin = out_dir / "align_train.bin"
    val_bin = out_dir / "align_val.bin"

    train_tokens.tofile(train_bin)
    val_tokens.tofile(val_bin)

    print(f"💾 Train binary: {train_bin} ({len(train_tokens):,} tokens, {train_bin.stat().st_size / (1024*1024):.2f} MB)")
    print(f"💾 Val binary:   {val_bin} ({len(val_tokens):,} tokens, {val_bin.stat().st_size / 1024:.2f} KB)")


if __name__ == "__main__":
    main()

