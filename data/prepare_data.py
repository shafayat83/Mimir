"""
Mimir data preparation utility.

Downloads sample training datasets or pre-tokenizes raw text files into
compact binary numpy arrays (`train.bin`, `val.bin`) for high-throughput pretraining.
"""

from __future__ import annotations

import argparse
import os
import urllib.request
from pathlib import Path

import numpy as np

from mimir.model.tokenizer import MimirTokenizer


SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def download_sample_corpus(out_path: Path) -> Path:
    """Download the TinyShakespeare sample dataset."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not out_path.exists():
        print(f"📥 Downloading sample dataset from {SHAKESPEARE_URL}...")
        urllib.request.urlretrieve(SHAKESPEARE_URL, out_path)
        print(f"✅ Saved sample corpus to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    else:
        print(f"ℹ️ Sample dataset already exists at {out_path}")
    return out_path


def tokenize_and_save_bin(
    text_path: Path,
    out_dir: Path,
    tokenizer: MimirTokenizer,
    val_split_ratio: float = 0.1,
) -> tuple[Path, Path]:
    """Tokenize a text file and save as train.bin and val.bin using uint16 or int32."""
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"📖 Reading text from {text_path}...")
    text = text_path.read_text(encoding="utf-8")

    print(f"🔤 Tokenizing {len(text):,} characters...")
    tokens = tokenizer.encode(text)
    total_tokens = len(tokens)
    print(f"✅ Total tokens: {total_tokens:,}")

    # Determine optimal numpy dtype
    max_token_id = max(tokens) if tokens else 0
    dtype = np.uint16 if max_token_id < 65535 else np.int32

    # Split train and validation
    split_idx = int(total_tokens * (1.0 - val_split_ratio))
    train_tokens = np.array(tokens[:split_idx], dtype=dtype)
    val_tokens = np.array(tokens[split_idx:], dtype=dtype)

    train_path = out_dir / "train.bin"
    val_path = out_dir / "val.bin"

    train_tokens.tofile(train_path)
    val_tokens.tofile(val_path)

    print(f"💾 Saved train.bin: {train_path} ({len(train_tokens):,} tokens, {train_path.stat().st_size / 1024:.1f} KB)")
    print(f"💾 Saved val.bin:   {val_path} ({len(val_tokens):,} tokens, {val_path.stat().st_size / 1024:.1f} KB)")

    return train_path, val_path


def main():
    parser = argparse.ArgumentParser(description="Mimir Data Preparation")
    parser.add_argument("--source", type=str, default="sample", help="'sample' or path to custom .txt file")
    parser.add_argument("--out-dir", type=str, default="data/processed", help="Output directory for binary files")
    parser.add_argument("--tokenizer", type=str, default=None, help="Path to sentencepiece tokenizer model")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)

    if args.source == "sample":
        raw_path = Path("data/raw/tinyshakespeare.txt")
        download_sample_corpus(raw_path)
    else:
        raw_path = Path(args.source)
        if not raw_path.exists():
            raise FileNotFoundError(f"Source file not found: {raw_path}")

    tok = MimirTokenizer(args.tokenizer) if args.tokenizer else MimirTokenizer()
    tokenize_and_save_bin(raw_path, out_dir, tokenizer=tok)


if __name__ == "__main__":
    main()

