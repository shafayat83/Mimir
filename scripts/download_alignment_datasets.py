"""
Download and curate gold-standard instruction-tuning and alignment datasets
from the user-provided sources:
- GPT-4-LLM (Alpaca GPT-4)
- Databricks Dolly-15k
- CodeAlpaca-20k
- Stanford Alpaca

Converts all samples into the standard ChatML multi-turn conversational format:
<|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n...<|im_end|>
"""

from __future__ import annotations

import json
import os
import random
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SYSTEM_PROMPT = (
    "You are Mimir, an intelligent, helpful, and articulate AI assistant. "
    "You provide thorough, well-structured, and satisfying answers with clear markdown formatting."
)

URLS = {
    "gpt4_alpaca": (
        "https://raw.githubusercontent.com/Instruction-Tuning-with-GPT-4/GPT-4-LLM/main/data/alpaca_gpt4_data.json"
    ),
    "code_alpaca": (
        "https://raw.githubusercontent.com/sahil280114/codealpaca/master/data/code_alpaca_20k.json"
    ),
    "dolly_15k": (
        "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl"
    ),
}


def download_url(url: str, dest_path: Path) -> bool:
    """Download file from url to dest_path if not already present."""
    if dest_path.exists() and dest_path.stat().st_size > 10_000:
        print(f"  ⚡ Found cached {dest_path.name} ({dest_path.stat().st_size:,} bytes)")
        return True

    print(f"  ⬇️ Downloading from {url}...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "MimirAI/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            content = resp.read()
        with open(dest_path, "wb") as f:
            f.write(content)
        print(f"  ✅ Saved to {dest_path.name} ({len(content):,} bytes)")
        return True
    except Exception as e:
        print(f"  ⚠️ Error downloading {url}: {e}")
        return False


def format_chatml(instruction: str, response: str, input_context: str = "") -> str:
    """Format an instruction-response pair into clean ChatML dialogue string."""
    user_msg = instruction.strip()
    if input_context and input_context.strip():
        user_msg += f"\n\nContext:\n{input_context.strip()}"

    resp_msg = response.strip()

    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n{resp_msg}<|im_end|>\n"
    )


def main():
    print("=" * 70)
    print("🚀 Curating Gold-Standard Alignment Dataset for Mimir")
    print("=" * 70)

    raw_dir = PROJECT_ROOT / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    gpt4_path = raw_dir / "alpaca_gpt4_data.json"
    code_path = raw_dir / "code_alpaca_20k.json"
    dolly_path = raw_dir / "databricks-dolly-15k.jsonl"

    download_url(URLS["gpt4_alpaca"], gpt4_path)
    download_url(URLS["code_alpaca"], code_path)
    download_url(URLS["dolly_15k"], dolly_path)

    curated_samples = []

    # 1. Parse GPT-4-LLM (High Quality General Knowledge & Advice)
    if gpt4_path.exists():
        print("📖 Processing GPT-4-LLM dataset...")
        with open(gpt4_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            # Pick high-value, structured samples (length between 100 and 1200 characters)
            valid = [
                x for x in data
                if 80 < len(x.get("output", "")) < 1200
                and len(x.get("instruction", "")) > 15
            ]
            random.seed(42)
            selected = random.sample(valid, min(3000, len(valid)))
            for x in selected:
                chatml = format_chatml(x["instruction"], x["output"], x.get("input", ""))
                curated_samples.append(chatml)
            print(f"  ✅ Added {len(selected)} GPT-4-LLM instruction samples.")

    # 2. Parse CodeAlpaca (Coding & Algorithmic Problem Solving)
    if code_path.exists():
        print("💻 Processing CodeAlpaca dataset...")
        with open(code_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            valid = [
                x for x in data
                if 80 < len(x.get("output", "")) < 1200
                and len(x.get("instruction", "")) > 15
            ]
            random.seed(42)
            selected = random.sample(valid, min(2000, len(valid)))
            for x in selected:
                chatml = format_chatml(x["instruction"], x["output"], x.get("input", ""))
                curated_samples.append(chatml)
            print(f"  ✅ Added {len(selected)} CodeAlpaca programming samples.")

    # 3. Parse Databricks Dolly 15k (Factual QA, Brainstorming, Summarization)
    if dolly_path.exists():
        print("📚 Processing Databricks Dolly-15k dataset...")
        dolly_samples = []
        with open(dolly_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        obj = json.loads(line)
                        inst = obj.get("instruction", "")
                        resp = obj.get("response", "")
                        ctx = obj.get("context", "")
                        if 80 < len(resp) < 1200 and len(inst) > 15:
                            dolly_samples.append((inst, resp, ctx))
                    except Exception:
                        pass
        random.seed(42)
        selected = random.sample(dolly_samples, min(2000, len(dolly_samples)))
        for inst, resp, ctx in selected:
            chatml = format_chatml(inst, resp, ctx)
            curated_samples.append(chatml)
        print(f"  ✅ Added {len(selected)} Databricks Dolly-15k samples.")

    random.seed(42)
    random.shuffle(curated_samples)

    print(f"\n🌟 Total Curated Alignment Samples: {len(curated_samples):,}")

    # Split train (95%) and validation (5%)
    split_idx = int(len(curated_samples) * 0.95)
    train_samples = curated_samples[:split_idx]
    val_samples = curated_samples[split_idx:]

    out_train = raw_dir / "mimir_aligned_train.txt"
    out_val = raw_dir / "mimir_aligned_val.txt"

    with open(out_train, "w", encoding="utf-8") as f:
        f.write("\n\n".join(train_samples))

    with open(out_val, "w", encoding="utf-8") as f:
        f.write("\n\n".join(val_samples))

    print(f"💾 Training dataset saved: {out_train} ({out_train.stat().st_size:,} bytes, {len(train_samples):,} pairs)")
    print(f"💾 Validation dataset saved: {out_val} ({out_val.stat().st_size:,} bytes, {len(val_samples):,} pairs)")


if __name__ == "__main__":
    main()

