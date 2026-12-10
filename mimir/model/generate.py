"""
Mimir text generation engine.

Provides high-performance autoregressive generation with:
- KV-cache acceleration
- Temperature scaling
- Top-k sampling
- Top-p (nucleus) sampling
- Repetition penalty
- Stop tokens and end-of-sequence detection
- Real-time token streaming for chat interfaces and CLI
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Generator, List, Optional, Sequence, Union

import torch
import torch.nn.functional as F

from mimir.model.tokenizer import MimirTokenizer
from mimir.model.transformer import MimirModel


@dataclass
class GenerationConfig:
    """Hyperparameters for text generation."""

    max_new_tokens: int = 256
    """Maximum number of new tokens to generate."""

    temperature: float = 0.7
    """Sampling temperature. Lower values (e.g. 0.2) make output more deterministic;
    higher values (e.g. 0.9) make it more creative. 0.0 means greedy decoding."""

    top_k: int = 50
    """Only sample from top K tokens with highest probability. 0 disables top_k."""

    top_p: float = 0.9
    """Nucleus sampling: keep smallest set of tokens with cumulative probability >= top_p.
    1.0 disables top_p."""

    repetition_penalty: float = 1.1
    """Penalty applied to already generated tokens to discourage repetition.
    1.0 means no penalty."""

    stop_tokens: list[int] = field(default_factory=list)
    """Token IDs that halt generation when produced."""

    use_kv_cache: bool = True
    """Whether to use the Key-Value cache for faster generation."""


@dataclass
class GenerationOutput:
    """Result of a generation request."""

    token_ids: list[int]
    """Generated token IDs including prompt tokens."""

    text: str
    """Decoded text string."""

    new_token_count: int
    """Number of newly generated tokens (excluding prompt)."""

    finish_reason: str
    """Why generation ended: 'stop_token', 'eos', or 'length'."""


def apply_repetition_penalty(
    logits: torch.Tensor,
    generated_tokens: Sequence[int],
    penalty: float,
) -> torch.Tensor:
    """Penalize tokens that have already been generated to reduce loops (vectorized)."""
    if penalty == 1.0 or not generated_tokens:
        return logits

    device = logits.device
    unique_tokens = list(set(generated_tokens))
    token_indices = torch.tensor(unique_tokens, dtype=torch.long, device=device)
    token_indices = token_indices[token_indices < logits.shape[-1]]

    if len(token_indices) == 0:
        return logits

    scores = logits[:, token_indices]
    penalized = torch.where(scores < 0, scores * penalty, scores / penalty)
    logits[:, token_indices] = penalized
    return logits


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 0.9,
) -> torch.Tensor:
    """Sample next token from logits with temperature, top-k, and top-p filtering.

    Args:
        logits: 1D or 2D tensor of raw logits (batch, vocab_size).
        temperature: Sampling temperature. 0.0 = greedy.
        top_k: Top-k cutoff.
        top_p: Nucleus sampling probability cutoff.

    Returns:
        Sampled token tensor of shape (batch, 1).
    """
    if temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)

    logits = logits / temperature

    # Top-K filtering
    if top_k > 0:
        top_k = min(top_k, logits.size(-1))
        values, _ = torch.topk(logits, top_k)
        min_value = values[:, -1].unsqueeze(-1)
        logits = torch.where(logits < min_value, float("-inf"), logits)

    # Top-P (nucleus) filtering
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        # Shift right so first token above threshold is kept
        sorted_indices_to_remove = cumulative_probs - F.softmax(sorted_logits, dim=-1) > top_p
        sorted_logits[sorted_indices_to_remove] = float("-inf")

        # Re-scatter to original token order
        logits = sorted_logits.scatter(1, sorted_indices, sorted_logits)

    probs = F.softmax(logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1)
    return next_token


class MimirGenerator:
    """High-level text generation orchestrator for Mimir models.

    Supports both full-response generation and streaming token generation.

    Args:
        model: An instantiated MimirModel.
        tokenizer: Optional MimirTokenizer for text encoding/decoding.
    """

    def __init__(
        self,
        model: MimirModel,
        tokenizer: Optional[MimirTokenizer] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer

    @torch.no_grad()
    def generate(
        self,
        prompt: Union[str, list[int], torch.Tensor],
        config: Optional[GenerationConfig] = None,
    ) -> GenerationOutput:
        """Generate text from a prompt.

        Args:
            prompt: Text prompt string, list of token IDs, or 1D/2D tensor.
            config: Optional generation configuration.

        Returns:
            GenerationOutput with generated tokens, decoded text, and stats.
        """
        if config is None:
            config = GenerationConfig()

        self.model.eval()
        device = next(self.model.parameters()).device

        # Prepare input token tensor
        if isinstance(prompt, str):
            if self.tokenizer is None:
                raise ValueError("Tokenizer required when passing string prompt.")
            input_ids = self.tokenizer.encode(prompt)
            input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
        elif isinstance(prompt, list):
            input_ids = list(prompt)
            input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
        elif isinstance(prompt, torch.Tensor):
            if prompt.ndim == 1:
                input_tensor = prompt.unsqueeze(0).to(device)
            else:
                input_tensor = prompt.to(device)
            input_ids = input_tensor[0].tolist()
        else:
            raise TypeError(f"Unsupported prompt type: {type(prompt)}")

        # Configure stop tokens
        stop_tokens = set(config.stop_tokens)
        if self.tokenizer is not None:
            stop_tokens.add(self.tokenizer.eos_id)
            if hasattr(self.tokenizer, "end_turn_id"):
                stop_tokens.add(self.tokenizer.end_turn_id)

        all_tokens = list(input_ids)
        new_tokens: list[int] = []
        finish_reason = "length"

        if config.use_kv_cache:
            # Setup KV cache
            self.model.setup_kv_cache(batch_size=input_tensor.shape[0])
            try:
                # Initial prefill pass for prompt
                logits, _ = self.model(input_tensor, start_pos=0)
                next_token_logits = logits[:, -1, :].clone()

                # Autoregressive decoding loop
                curr_pos = input_tensor.shape[1]
                for _ in range(config.max_new_tokens):
                    # Apply repetition penalty
                    next_token_logits = apply_repetition_penalty(
                        next_token_logits,
                        all_tokens,
                        config.repetition_penalty,
                    )

                    next_token = sample_next_token(
                        next_token_logits,
                        temperature=config.temperature,
                        top_k=config.top_k,
                        top_p=config.top_p,
                    )
                    next_token_id = next_token.item()

                    new_tokens.append(next_token_id)
                    all_tokens.append(next_token_id)

                    if next_token_id in stop_tokens:
                        finish_reason = "stop_token" if next_token_id in config.stop_tokens else "eos"
                        break

                    # Step single token with KV cache
                    curr_input = torch.tensor([[next_token_id]], dtype=torch.long, device=device)
                    logits, _ = self.model(curr_input, start_pos=curr_pos)
                    next_token_logits = logits[:, -1, :].clone()
                    curr_pos += 1

            finally:
                self.model.clear_kv_cache()
        else:
            # Without KV cache (fallback / comparison)
            curr_tensor = input_tensor
            for _ in range(config.max_new_tokens):
                logits, _ = self.model(curr_tensor, start_pos=0)
                next_token_logits = logits[:, -1, :].clone()

                next_token_logits = apply_repetition_penalty(
                    next_token_logits,
                    all_tokens,
                    config.repetition_penalty,
                )

                next_token = sample_next_token(
                    next_token_logits,
                    temperature=config.temperature,
                    top_k=config.top_k,
                    top_p=config.top_p,
                )
                next_token_id = next_token.item()

                new_tokens.append(next_token_id)
                all_tokens.append(next_token_id)

                if next_token_id in stop_tokens:
                    finish_reason = "stop_token" if next_token_id in config.stop_tokens else "eos"
                    break

                curr_tensor = torch.cat([curr_tensor, next_token], dim=1)

        # Decode output
        decoded_text = self.tokenizer.decode(all_tokens) if self.tokenizer is not None else ""

        return GenerationOutput(
            token_ids=all_tokens,
            text=decoded_text,
            new_token_count=len(new_tokens),
            finish_reason=finish_reason,
        )

    @torch.no_grad()
    def stream_generate(
        self,
        prompt: Union[str, list[int]],
        config: Optional[GenerationConfig] = None,
    ) -> Generator[str, None, None]:
        """Stream generated text token-by-token.

        Yields decoded text chunks as they become available.
        """
        if config is None:
            config = GenerationConfig()

        if self.tokenizer is None:
            raise ValueError("Tokenizer required for streaming text generation.")

        self.model.eval()
        device = next(self.model.parameters()).device

        if isinstance(prompt, str):
            input_ids = self.tokenizer.encode(prompt)
        else:
            input_ids = list(prompt)

        input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)

        stop_tokens = set(config.stop_tokens)
        stop_tokens.add(self.tokenizer.eos_id)
        if hasattr(self.tokenizer, "end_turn_id"):
            stop_tokens.add(self.tokenizer.end_turn_id)

        all_tokens = list(input_ids)

        self.model.setup_kv_cache(batch_size=1)
        try:
            logits, _ = self.model(input_tensor, start_pos=0)
            next_token_logits = logits[:, -1, :].clone()
            curr_pos = input_tensor.shape[1]

            for _ in range(config.max_new_tokens):
                next_token_logits = apply_repetition_penalty(
                    next_token_logits,
                    all_tokens,
                    config.repetition_penalty,
                )

                next_token = sample_next_token(
                    next_token_logits,
                    temperature=config.temperature,
                    top_k=config.top_k,
                    top_p=config.top_p,
                )
                next_token_id = next_token.item()

                if next_token_id in stop_tokens:
                    break

                all_tokens.append(next_token_id)
                chunk = self.tokenizer.decode([next_token_id])
                yield chunk

                curr_input = torch.tensor([[next_token_id]], dtype=torch.long, device=device)
                logits, _ = self.model(curr_input, start_pos=curr_pos)
                next_token_logits = logits[:, -1, :].clone()
                curr_pos += 1

        finally:
            self.model.clear_kv_cache()

