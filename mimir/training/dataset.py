"""
Mimir training datasets and data loaders.

Provides:
- Memory-mapped binary token dataset for high-throughput pretraining
- Streaming text dataset with on-the-fly tokenization
- Supervised Fine-Tuning (SFT) dataset with prompt-masking
  (so cross-entropy loss is computed ONLY on assistant responses, not user prompts)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from mimir.model.tokenizer import MimirTokenizer


class PretrainDataset(Dataset):
    """Memory-mapped binary dataset for autoregressive next-token prediction pretraining.

    Reads a contiguous array of token IDs (e.g. uint16 or int32) from disk using
    `numpy.memmap`. Samples slices of length `max_seq_len + 1`, splitting them into:
      x = tokens[i : i + max_seq_len]
      y = tokens[i + 1 : i + max_seq_len + 1]

    Args:
        bin_path: Path to the binary file containing token IDs.
        max_seq_len: Sequence length for each training example.
        dtype: Numpy dtype of the binary array (typically np.uint16 or np.int32).
    """

    def __init__(
        self,
        bin_path: Union[str, Path],
        max_seq_len: int = 2048,
        dtype: type = np.uint16,
    ) -> None:
        self.bin_path = Path(bin_path)
        self.max_seq_len = max_seq_len
        self.dtype = dtype

        if not self.bin_path.exists():
            raise FileNotFoundError(f"Binary token file not found at: {self.bin_path}")

        # Memory-map the token array (read-only)
        self.data = np.memmap(self.bin_path, dtype=self.dtype, mode="r")
        self.total_tokens = len(self.data)

        if self.total_tokens <= self.max_seq_len:
            raise ValueError(
                f"Dataset contains {self.total_tokens} tokens, which is smaller "
                f"than max_seq_len={self.max_seq_len}."
            )

        # Number of non-overlapping or stepped sequences
        self.num_samples = (self.total_tokens - 1) // self.max_seq_len

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.max_seq_len
        chunk = self.data[start : start + self.max_seq_len + 1].astype(np.int64)

        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])

        return x, y


class TextFileDataset(Dataset):
    """Dataset that tokenizes text files on the fly.

    Useful for smaller experiments or datasets before converting to binary memmap.
    Splits text into chunks of `max_seq_len`.

    Args:
        text_or_path: Raw text string or Path to a .txt file.
        tokenizer: An instantiated MimirTokenizer.
        max_seq_len: Maximum sequence length.
    """

    def __init__(
        self,
        text_or_path: Union[str, Path],
        tokenizer: MimirTokenizer,
        max_seq_len: int = 512,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

        path = Path(text_or_path) if isinstance(text_or_path, (str, Path)) and Path(text_or_path).is_file() else None
        if path is not None:
            text = path.read_text(encoding="utf-8")
        else:
            text = str(text_or_path)

        # Tokenize entire text
        self.tokens = np.array(self.tokenizer.encode(text), dtype=np.int64)
        self.num_samples = max(0, (len(self.tokens) - 1) // self.max_seq_len)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.max_seq_len
        chunk = self.tokens[start : start + self.max_seq_len + 1]

        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y


class SFTDataset(Dataset):
    """Supervised Fine-Tuning (SFT) dataset for instruction tuning.

    Converts conversations or prompt/response pairs into token sequences with
    target masking: tokens belonging to the system prompt or user query have
    their target labels set to `-1` (ignore_index in CrossEntropyLoss).
    Only the assistant's tokens produce gradients!

    Supported data formats in JSON or JSONL:
    1. Multi-turn format:
       `[{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}]`
    2. Prompt-response format:
       `[{"prompt": "...", "response": "..."}]`
    3. Instruction format (Alpaca style):
       `[{"instruction": "...", "input": "...", "output": "..."}]`
    """

    def __init__(
        self,
        data_path_or_items: Union[str, Path, List[Dict[str, Any]]],
        tokenizer: MimirTokenizer,
        max_seq_len: int = 2048,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.examples: List[Dict[str, Any]] = []

        if isinstance(data_path_or_items, (str, Path)):
            path = Path(data_path_or_items)
            if not path.exists():
                raise FileNotFoundError(f"SFT data file not found: {path}")

            if path.suffix == ".jsonl":
                with open(path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            self.examples.append(json.loads(line))
            elif path.suffix == ".json":
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        self.examples = data
                    else:
                        raise ValueError("JSON file must contain an array of objects.")
        elif isinstance(data_path_or_items, list):
            self.examples = list(data_path_or_items)
        else:
            raise TypeError("Expected file path or list of dictionaries.")

    def __len__(self) -> int:
        return len(self.examples)

    def _normalize_item(self, item: Dict[str, Any]) -> List[Dict[str, str]]:
        """Normalize various instruction formats into standardized message lists."""
        if "messages" in item:
            return item["messages"]

        if "prompt" in item and "response" in item:
            return [
                {"role": "user", "content": item["prompt"]},
                {"role": "assistant", "content": item["response"]},
            ]

        if "instruction" in item and "output" in item:
            content = item["instruction"]
            if item.get("input"):
                content += f"\n\nContext:\n{item['input']}"
            return [
                {"role": "user", "content": content},
                {"role": "assistant", "content": item["output"]},
            ]

        raise ValueError(f"Unrecognized example format: {list(item.keys())}")

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        messages = self._normalize_item(self.examples[idx])

        # Build token sequence with prompt masking
        input_ids: List[int] = [self.tokenizer.bos_id]
        labels: List[int] = [-1]  # ignore bos token in loss

        for msg in messages:
            role = msg["role"]
            content = msg["content"]

            if role == "system":
                prefix = [self.tokenizer.system_id]
                body = self.tokenizer.encode(content)
                suffix = [self.tokenizer.end_turn_id] if hasattr(self.tokenizer, "end_turn_id") else []
                chunk = prefix + body + suffix
                input_ids.extend(chunk)
                labels.extend([-1] * len(chunk))  # Mask system prompt

            elif role == "user":
                prefix = [self.tokenizer.user_id]
                body = self.tokenizer.encode(content)
                suffix = [self.tokenizer.end_turn_id] if hasattr(self.tokenizer, "end_turn_id") else []
                chunk = prefix + body + suffix
                input_ids.extend(chunk)
                labels.extend([-1] * len(chunk))  # Mask user prompt

            elif role == "assistant":
                prefix = [self.tokenizer.assistant_id]
                body = self.tokenizer.encode(content)
                suffix = [self.tokenizer.eos_id]
                chunk = prefix + body + suffix
                input_ids.extend(chunk)

                # Do NOT mask assistant response tokens!
                # Only mask the prefix tag if desired, or learn predicting everything after prefix
                labels.append(-1)  # mask assistant tag itself
                labels.extend(body + suffix)  # loss applies to content + eos

        # Truncate to max_seq_len + 1 if needed
        if len(input_ids) > self.max_seq_len + 1:
            input_ids = input_ids[: self.max_seq_len + 1]
            labels = labels[: self.max_seq_len + 1]

        # Shift by 1 for next token prediction:
        # x is input_ids[:-1], y is labels[1:]
        x = torch.tensor(input_ids[:-1], dtype=torch.long)
        y = torch.tensor(labels[1:], dtype=torch.long)

        return x, y


def pad_collate_fn(
    batch: List[Tuple[torch.Tensor, torch.Tensor]],
    pad_id: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Collate function that pads variable-length sequences to the max length in batch."""
    xs, ys = zip(*batch)
    max_len = max(len(x) for x in xs)

    batch_size = len(xs)
    padded_x = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
    padded_y = torch.full((batch_size, max_len), -1, dtype=torch.long)

    for i, (x, y) in enumerate(zip(xs, ys)):
        padded_x[i, : len(x)] = x
        padded_y[i, : len(y)] = y

    return padded_x, padded_y

