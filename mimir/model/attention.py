"""
Mimir attention mechanisms.

Implements modern attention with:
- Rotary Position Embeddings (RoPE) — better than absolute position embeddings
- Grouped-Query Attention (GQA) — fewer KV heads for memory efficiency
- KV-Cache for efficient autoregressive inference
- Optional FlashAttention integration

Architecture references:
- RoPE: "RoFormer: Enhanced Transformer with Rotary Position Embedding" (Su et al., 2021)
- GQA: "GQA: Training Generalized Multi-Query Transformer Models" (Ainslie et al., 2023)
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def precompute_rope_frequencies(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Precompute the complex exponential frequencies for Rotary Position Embeddings.

    RoPE encodes position information by rotating pairs of dimensions in the
    query and key vectors. This approach naturally captures relative positions
    and generalizes better to longer sequences than absolute embeddings.

    The frequencies are: freq_i = 1 / (theta^(2i/d)) for i in [0, d/2)

    Args:
        head_dim: Dimension of each attention head (must be even).
        max_seq_len: Maximum sequence length to precompute for.
        theta: Base frequency (higher = slower decay for high-frequency components).
        device: Device to create tensors on.

    Returns:
        Complex tensor of shape (max_seq_len, head_dim // 2) containing
        the rotation frequencies as complex exponentials.
    """
    assert head_dim % 2 == 0, f"head_dim must be even for RoPE, got {head_dim}"

    # Compute frequency for each dimension pair: [0, 2, 4, ..., head_dim-2]
    freq_indices = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
    frequencies = 1.0 / (theta ** (freq_indices / head_dim))

    # Compute position × frequency for all positions
    positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    angles = torch.outer(positions, frequencies)  # (max_seq_len, head_dim // 2)

    # Convert to complex exponentials: e^(i * angle) = cos(angle) + i * sin(angle)
    freqs_cis = torch.polar(torch.ones_like(angles), angles)  # complex64

    return freqs_cis


def apply_rotary_embeddings(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Rotary Position Embeddings to query and key tensors.

    Treats consecutive pairs of dimensions as 2D vectors and rotates them
    by position-dependent angles, effectively encoding relative position
    information into the attention scores.

    Args:
        xq: Query tensor of shape (batch, seq_len, n_heads, head_dim).
        xk: Key tensor of shape (batch, seq_len, n_kv_heads, head_dim).
        freqs_cis: Precomputed complex frequencies of shape (seq_len, head_dim // 2).

    Returns:
        Tuple of (rotated_query, rotated_key) with the same shapes as inputs.
    """
    # Reshape to pairs of dimensions and view as complex numbers
    # (batch, seq_len, n_heads, head_dim) → (batch, seq_len, n_heads, head_dim//2, 2)
    xq_complex = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_complex = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))

    # Reshape freqs for broadcasting: (seq_len, head_dim//2) → (1, seq_len, 1, head_dim//2)
    freqs_cis = freqs_cis.unsqueeze(0).unsqueeze(2)

    # Apply rotation via complex multiplication
    xq_rotated = torch.view_as_real(xq_complex * freqs_cis).flatten(-2)
    xk_rotated = torch.view_as_real(xk_complex * freqs_cis).flatten(-2)

    return xq_rotated.type_as(xq), xk_rotated.type_as(xk)


class KVCache:
    """Key-Value cache for efficient autoregressive generation.

    During inference, stores previously computed key and value tensors
    to avoid redundant computation. Each new token only needs to compute
    its own K/V and concatenate with the cache.

    Attributes:
        cache_k: Cached key tensor of shape (batch, cached_len, n_kv_heads, head_dim).
        cache_v: Cached value tensor of shape (batch, cached_len, n_kv_heads, head_dim).
    """

    def __init__(self) -> None:
        self.cache_k: Optional[torch.Tensor] = None
        self.cache_v: Optional[torch.Tensor] = None

    def update(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update the cache with new key/value tensors and return the full sequence.

        Args:
            key: New key tensor of shape (batch, new_len, n_kv_heads, head_dim).
            value: New value tensor of shape (batch, new_len, n_kv_heads, head_dim).

        Returns:
            Tuple of (full_keys, full_values) including cached entries.
        """
        if self.cache_k is None:
            self.cache_k = key
            self.cache_v = value
        else:
            self.cache_k = torch.cat([self.cache_k, key], dim=1)
            self.cache_v = torch.cat([self.cache_v, value], dim=1)

        return self.cache_k, self.cache_v

    @property
    def seq_len(self) -> int:
        """Current length of the cached sequence."""
        return self.cache_k.shape[1] if self.cache_k is not None else 0

    def reset(self) -> None:
        """Clear the cache."""
        self.cache_k = None
        self.cache_v = None


class GroupedQueryAttention(nn.Module):
    """Grouped-Query Attention (GQA) with Rotary Position Embeddings.

    GQA is a generalization of Multi-Head Attention (MHA) and Multi-Query
    Attention (MQA). It uses fewer key-value heads than query heads,
    with each KV head shared across a group of query heads:

    - n_kv_heads == n_heads → standard MHA (no sharing)
    - n_kv_heads == 1 → MQA (all queries share one KV head)
    - 1 < n_kv_heads < n_heads → GQA (balanced sharing)

    This reduces the KV-cache memory during inference by a factor of
    (n_heads / n_kv_heads) with minimal quality loss.

    Args:
        d_model: Model hidden dimension.
        n_heads: Number of query attention heads.
        n_kv_heads: Number of key-value heads (must divide n_heads evenly).
        max_seq_len: Maximum sequence length (for causal mask).
        dropout: Attention dropout rate.
        bias: Whether to use bias in projection layers.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        max_seq_len: int = 2048,
        dropout: float = 0.0,
        bias: bool = False,
    ) -> None:
        super().__init__()

        assert d_model % n_heads == 0, (
            f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        )
        assert n_heads % n_kv_heads == 0, (
            f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})"
        )

        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_groups = n_heads // n_kv_heads  # queries per KV head
        self.head_dim = d_model // n_heads
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.dropout_rate = dropout

        # Projection layers
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=bias)

        self.attn_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        """Repeat KV heads to match the number of query heads.

        For GQA, each KV head is repeated n_groups times so that
        the attention computation works with standard batched matmul.

        Args:
            x: Tensor of shape (batch, seq_len, n_kv_heads, head_dim).

        Returns:
            Tensor of shape (batch, seq_len, n_heads, head_dim).
        """
        if self.n_groups == 1:
            return x  # MHA: no repetition needed

        batch, seq_len, n_kv_heads, head_dim = x.shape
        # (B, S, n_kv, 1, D) → (B, S, n_kv, groups, D) → (B, S, n_heads, D)
        x = x.unsqueeze(3).expand(batch, seq_len, n_kv_heads, self.n_groups, head_dim)
        return x.reshape(batch, seq_len, self.n_heads, head_dim)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None,
    ) -> torch.Tensor:
        """Apply grouped-query attention with RoPE.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model).
            freqs_cis: RoPE frequencies of shape (seq_len, head_dim // 2).
            mask: Optional causal attention mask of shape (seq_len, total_len).
                  If None, no masking is applied (useful for single-token generation).
            kv_cache: Optional KV-cache for autoregressive inference.

        Returns:
            Output tensor of shape (batch, seq_len, d_model).
        """
        batch, seq_len, _ = x.shape

        # Project to Q, K, V
        q = self.q_proj(x).view(batch, seq_len, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(batch, seq_len, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).view(batch, seq_len, self.n_kv_heads, self.head_dim)

        # Apply RoPE to Q and K
        q, k = apply_rotary_embeddings(q, k, freqs_cis)

        # Update KV cache if provided (inference mode)
        if kv_cache is not None:
            k, v = kv_cache.update(k, v)

        # Repeat KV heads for GQA
        k = self._repeat_kv(k)  # (B, total_len, n_heads, head_dim)
        v = self._repeat_kv(v)  # (B, total_len, n_heads, head_dim)

        # Transpose for attention: (B, n_heads, seq_len, head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Try to use PyTorch's scaled_dot_product_attention (FlashAttention when available)
        if hasattr(F, "scaled_dot_product_attention") and mask is None and kv_cache is None:
            # Use PyTorch's fused attention (uses FlashAttention/xFormers under the hood)
            output = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=self.dropout_rate if self.training else 0.0,
                is_causal=True,
            )
        else:
            # Manual attention computation
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # (B, n_heads, seq, total)

            if mask is not None:
                scores = scores + mask

            attn_weights = F.softmax(scores, dim=-1, dtype=torch.float32).type_as(q)
            attn_weights = self.attn_dropout(attn_weights)
            output = torch.matmul(attn_weights, v)

        # Reshape back: (B, n_heads, seq_len, head_dim) → (B, seq_len, d_model)
        output = output.transpose(1, 2).contiguous().view(batch, seq_len, self.d_model)

        return self.o_proj(output)


def build_causal_mask(
    seq_len: int,
    total_len: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build a causal attention mask.

    Creates an upper-triangular mask filled with -inf to prevent
    attending to future tokens during autoregressive generation.

    Args:
        seq_len: Length of the current query sequence.
        total_len: Total length including cached KV entries.
        device: Device to create the mask on.
        dtype: Data type of the mask.

    Returns:
        Mask tensor of shape (1, 1, seq_len, total_len) suitable for
        broadcasting with attention scores.
    """
    # Create full mask
    mask = torch.full((seq_len, total_len), float("-inf"), device=device, dtype=dtype)
    # Fill lower triangle (including diagonal) with 0
    # For KV-cache: the query at position i can attend to all cached positions
    # plus positions up to and including i
    start_pos = total_len - seq_len
    for i in range(seq_len):
        mask[i, : start_pos + i + 1] = 0.0

    return mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, total_len)

