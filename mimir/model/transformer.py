"""
Mimir — Custom Decoder-Only Transformer Language Model.

A modern transformer architecture built from scratch with:
- RMSNorm (pre-normalization)
- Rotary Position Embeddings (RoPE)
- SwiGLU feed-forward network
- Grouped-Query Attention (GQA)
- Optional weight tying between embeddings and output head
- KV-cache for efficient autoregressive inference

This is the core "brain" of the Mimir AI system.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from mimir.model.attention import (
    GroupedQueryAttention,
    KVCache,
    build_causal_mask,
    precompute_rope_frequencies,
)
from mimir.model.config import MimirConfig
from mimir.model.layers import RMSNorm, SwiGLU


class MimirTransformerBlock(nn.Module):
    """A single transformer decoder block.

    Architecture (pre-norm, following LLaMA/Mistral):
        x → RMSNorm → GQA Attention → Residual Add
          → RMSNorm → SwiGLU FFN → Residual Add → output

    Args:
        config: Model configuration.
        layer_idx: Index of this layer (for debugging).
    """

    def __init__(self, config: MimirConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.layer_idx = layer_idx

        # Pre-norm for attention
        self.attention_norm = RMSNorm(config.d_model, eps=config.norm_eps)

        # Grouped-Query Attention with RoPE
        self.attention = GroupedQueryAttention(
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_kv_heads=config.n_kv_heads,
            max_seq_len=config.max_seq_len,
            dropout=config.dropout,
            bias=config.use_bias,
        )

        # Pre-norm for FFN
        self.ffn_norm = RMSNorm(config.d_model, eps=config.norm_eps)

        # SwiGLU Feed-Forward Network
        self.feed_forward = SwiGLU(
            d_model=config.d_model,
            d_ff=config.d_ff,
            dropout=config.dropout,
            bias=config.use_bias,
        )

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None,
    ) -> torch.Tensor:
        """Forward pass through the transformer block.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model).
            freqs_cis: RoPE frequencies for the current positions.
            mask: Optional causal attention mask.
            kv_cache: Optional KV-cache for inference.

        Returns:
            Output tensor of shape (batch, seq_len, d_model).
        """
        # Attention with residual connection
        h = x + self.attention(self.attention_norm(x), freqs_cis, mask, kv_cache)

        # FFN with residual connection
        out = h + self.feed_forward(self.ffn_norm(h))

        return out


class MimirModel(nn.Module):
    """Mimir — Custom Decoder-Only Transformer Language Model.

    The complete model architecture:
        Token IDs → Embedding → [N × TransformerBlock] → RMSNorm → LM Head → Logits

    Features:
        - Modern architecture (RoPE, RMSNorm, SwiGLU, GQA)
        - Optional weight tying (embedding ↔ output head)
        - KV-cache for efficient autoregressive generation
        - Mixed precision training support
        - Gradient checkpointing for memory efficiency

    Args:
        config: Model configuration specifying all hyperparameters.

    Example:
        >>> config = MimirConfig.tiny()
        >>> model = MimirModel(config)
        >>> input_ids = torch.randint(0, config.vocab_size, (2, 128))
        >>> logits, loss = model(input_ids)
        >>> print(logits.shape)  # (2, 128, vocab_size)
    """

    def __init__(self, config: MimirConfig) -> None:
        super().__init__()
        self.config = config

        # Token embedding
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)

        # Transformer blocks
        self.layers = nn.ModuleList([
            MimirTransformerBlock(config, layer_idx=i)
            for i in range(config.n_layers)
        ])

        # Final normalization
        self.norm = RMSNorm(config.d_model, eps=config.norm_eps)

        # Language model head (projects back to vocabulary)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying: share weights between embedding and output projection
        if config.tie_weights:
            self.lm_head.weight = self.token_embedding.weight

        # Precompute RoPE frequencies (not a parameter, but should persist)
        head_dim = config.d_model // config.n_heads
        freqs_cis = precompute_rope_frequencies(
            head_dim=head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)

        # KV caches for inference (one per layer)
        self._kv_caches: Optional[list[KVCache]] = None

        # Gradient checkpointing flag
        self._gradient_checkpointing = False

        # Initialize weights
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize model weights using scaled normal initialization.

        Following GPT-2 / LLaMA initialization:
        - Embeddings: N(0, 0.02)
        - Linear layers: N(0, 0.02)
        - Output projections: N(0, 0.02 / sqrt(2 * n_layers)) for residual scaling
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

        # Scale residual projections by 1/sqrt(2*n_layers) for training stability
        residual_scale = 0.02 / (2.0 * self.config.n_layers) ** 0.5
        for layer in self.layers:
            torch.nn.init.normal_(layer.attention.o_proj.weight, mean=0.0, std=residual_scale)
            torch.nn.init.normal_(layer.feed_forward.down_proj.weight, mean=0.0, std=residual_scale)

    def enable_gradient_checkpointing(self) -> None:
        """Enable gradient checkpointing to trade compute for memory.

        Reduces memory usage by ~60% at the cost of ~30% slower training.
        Useful for training larger models on limited VRAM.
        """
        self._gradient_checkpointing = True

    def disable_gradient_checkpointing(self) -> None:
        """Disable gradient checkpointing."""
        self._gradient_checkpointing = False

    def setup_kv_cache(self, batch_size: int = 1) -> None:
        """Initialize KV caches for autoregressive inference.

        Call this before generation. Creates one KV cache per layer.

        Args:
            batch_size: Batch size for generation.
        """
        self._kv_caches = [KVCache() for _ in range(self.config.n_layers)]

    def clear_kv_cache(self) -> None:
        """Clear all KV caches (call between different prompts)."""
        if self._kv_caches is not None:
            for cache in self._kv_caches:
                cache.reset()
        self._kv_caches = None

    @property
    def num_parameters(self) -> int:
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @property
    def num_parameters_million(self) -> float:
        """Total number of trainable parameters in millions."""
        return self.num_parameters / 1e6

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass through the complete model.

        Args:
            input_ids: Token IDs of shape (batch, seq_len).
            targets: Optional target token IDs of shape (batch, seq_len)
                     for computing cross-entropy loss.
            start_pos: Starting position in the sequence (for KV-cache
                       during generation). 0 for training.

        Returns:
            Tuple of (logits, loss):
            - logits: Prediction logits of shape (batch, seq_len, vocab_size).
            - loss: Cross-entropy loss if targets are provided, else None.
        """
        batch, seq_len = input_ids.shape
        device = input_ids.device

        # Get token embeddings
        h = self.token_embedding(input_ids)  # (B, S, d_model)

        # Get RoPE frequencies for the current positions (dynamically expanding if needed)
        total_len = start_pos + seq_len
        if total_len > self.freqs_cis.shape[0]:
            head_dim = self.config.d_model // self.config.n_heads
            new_len = max(total_len, self.freqs_cis.shape[0] * 2, self.config.max_seq_len)
            self.freqs_cis = precompute_rope_frequencies(
                head_dim=head_dim,
                max_seq_len=new_len,
                theta=self.config.rope_theta,
                device=device,
            )

        freqs_cis = self.freqs_cis[start_pos: start_pos + seq_len].to(device)

        # Build causal mask (not needed for single-token generation with cache)
        mask = None
        if seq_len > 1:
            mask = build_causal_mask(seq_len, total_len, device=device, dtype=h.dtype)

        # Pass through transformer blocks
        for i, layer in enumerate(self.layers):
            kv_cache = self._kv_caches[i] if self._kv_caches is not None else None

            if self._gradient_checkpointing and self.training:
                h = torch.utils.checkpoint.checkpoint(
                    layer, h, freqs_cis, mask, kv_cache,
                    use_reentrant=False,
                )
            else:
                h = layer(h, freqs_cis, mask, kv_cache)

        # Final normalization
        h = self.norm(h)  # (B, S, d_model)

        # Compute logits
        logits = self.lm_head(h)  # (B, S, vocab_size)

        # Compute loss if targets provided
        loss = None
        if targets is not None:
            # Flatten for cross-entropy: (B*S, vocab_size) vs (B*S,)
            loss = F.cross_entropy(
                logits.view(-1, self.config.vocab_size),
                targets.view(-1),
                ignore_index=-1,  # Ignore padding tokens
            )

        return logits, loss

    @torch.no_grad()
    def generate_next_token(
        self,
        input_ids: torch.Tensor,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
    ) -> torch.Tensor:
        """Generate the next token given input IDs.

        Low-level generation primitive. For full text generation,
        use the MimirGenerator class in generate.py.

        Args:
            input_ids: Input token IDs of shape (batch, seq_len).
            temperature: Sampling temperature. Lower = more deterministic.
            top_k: Number of top tokens to consider. 0 = no filtering.
            top_p: Nucleus sampling probability threshold.

        Returns:
            Next token IDs of shape (batch, 1).
        """
        # Get logits for the last position
        logits, _ = self.forward(input_ids)
        logits = logits[:, -1, :]  # (B, vocab_size)

        if temperature == 0.0:
            # Greedy decoding
            return logits.argmax(dim=-1, keepdim=True)

        # Apply temperature
        logits = logits / temperature

        # Top-k filtering
        if top_k > 0:
            top_k = min(top_k, logits.size(-1))
            values, _ = torch.topk(logits, top_k)
            min_value = values[:, -1].unsqueeze(-1)
            logits = torch.where(logits < min_value, float("-inf"), logits)

        # Top-p (nucleus) filtering
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

            # Remove tokens with cumulative probability above top_p
            sorted_mask = cumulative_probs - F.softmax(sorted_logits, dim=-1) > top_p
            sorted_logits[sorted_mask] = float("-inf")

            # Scatter back to original order
            logits = sorted_logits.scatter(1, sorted_indices, sorted_logits)

        # Sample from the filtered distribution
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)

        return next_token

    def __repr__(self) -> str:
        return (
            f"MimirModel(\n"
            f"  params={self.num_parameters_million:.1f}M,\n"
            f"  config={self.config}\n"
            f")"
        )

