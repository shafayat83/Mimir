"""
Tokenize Wikipedia & Conversational dataset using custom SentencePiece BPE tokenizer.

Builds:
- data/processed/wiki_spm.model & .vocab
- data/processed/wiki_train.bin
- data/processed/wiki_val.bin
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
    print("🔤 Training SentencePiece BPE Tokenizer for English Wikipedia & Dialogue")
    print("=" * 70)

    corpus_file = PROJECT_ROOT / "data" / "raw" / "mimir_wikipedia_all.txt"
    out_dir = PROJECT_ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not corpus_file.exists():
        raise FileNotFoundError(f"Missing corpus at {corpus_file}. Run prepare_wikipedia_dataset.py first.")

    spm_prefix = str(out_dir / "wiki_spm")
    vocab_size = 2048

    print(f"Training BPE tokenizer (vocab_size={vocab_size}) on {corpus_file}...")
    spm.SentencePieceTrainer.train(
        input=str(corpus_file),
        model_prefix=spm_prefix,
        vocab_size=vocab_size,
        model_type="bpe",
        character_coverage=1.0,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        user_defined_symbols=["<|endoftext|>", "###", "•", "*", "**"],
    )

    model_path = out_dir / "wiki_spm.model"
    print(f"✅ Tokenizer saved: {model_path} (vocab={vocab_size})")

    # Load and tokenize entire corpus
    tokenizer = MimirTokenizer(model_path)
    with open(corpus_file, "r", encoding="utf-8") as f:
        text = f.read()

    tokens = tokenizer.encode(text, add_bos=True, add_eos=True)
    tokens_arr = np.array(tokens, dtype=np.uint16)
    print(f"Total tokens in corpus: {len(tokens_arr):,}")

    # Split train (90%) and val (10%)
    split_idx = int(len(tokens_arr) * 0.90)
    train_tokens = tokens_arr[:split_idx]
    val_tokens = tokens_arr[split_idx:]

    train_bin = out_dir / "wiki_train.bin"
    val_bin = out_dir / "wiki_val.bin"

    train_tokens.tofile(train_bin)
    val_tokens.tofile(val_bin)

    print(f"💾 Train dataset: {train_bin} ({len(train_tokens):,} tokens, {train_bin.stat().st_size / 1024:.1f} KB)")
    print(f"💾 Val dataset:   {val_bin} ({len(val_tokens):,} tokens, {val_bin.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
