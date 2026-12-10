"""
Mimir custom neural network layers.

Modern transformer building blocks:
- RMSNorm (Root Mean Square Layer Normalization)
- SwiGLU (Gated Linear Unit with Swish activation)
- FeedForward network

These replace traditional LayerNorm and ReLU-based FFN used in the
original transformer, following LLaMA/Mistral/Gemma architectures.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization.

    Unlike standard LayerNorm, RMSNorm skips mean-centering and only
    normalizes by the root mean square of the activations. This is
    computationally cheaper and empirically just as effective.

    Used in: LLaMA, Mistral, Gemma, Qwen, and most modern LLMs.

    Args:
        dim: The dimension to normalize over (typically d_model).
        eps: Small constant for numerical stability.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        """Compute RMS normalization."""
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply RMSNorm.

        Args:
            x: Input tensor of shape (..., dim).

        Returns:
            Normalized tensor of the same shape, scaled by learned weight.
        """
        # float32 for numerical stability during normalization
        output = self._norm(x.float()).type_as(x)
        return output * self.weight


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network.

    Replaces the standard ReLU-based FFN with a gated architecture:
        FFN(x) = W2 * (SiLU(W1 * x) ⊙ W3 * x)

    where ⊙ denotes element-wise multiplication. This gating mechanism
    improves model quality per parameter count.

    Used in: LLaMA, Mistral, Gemma, PaLM, and most modern LLMs.

    Note: The effective FFN dimension is (2/3) * d_ff due to the gating,
    so d_ff should be set ~1.5x larger than in a standard FFN to maintain
    the same parameter count. Many implementations use d_ff = (8/3) * d_model
    rounded to a multiple of 256.

    Args:
        d_model: Model hidden dimension.
        d_ff: Feed-forward intermediate dimension.
        dropout: Dropout rate applied after the output projection.
        bias: Whether to use bias in linear layers.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=bias)  # W1: gate projection
        self.up_proj = nn.Linear(d_model, d_ff, bias=bias)    # W3: up projection
        self.down_proj = nn.Linear(d_ff, d_model, bias=bias)  # W2: down projection
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply SwiGLU feed-forward transformation.

        Args:
            x: Input tensor of shape (..., d_model).

        Returns:
            Output tensor of shape (..., d_model).
        """
        # SwiGLU: down_proj(SiLU(gate_proj(x)) * up_proj(x))
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        return self.dropout(self.down_proj(gate * up))


class FeedForward(nn.Module):
    """Standard Feed-Forward Network (for reference/fallback).

    Two-layer MLP with GELU activation:
        FFN(x) = W2 * GELU(W1 * x)

    This is the original transformer FFN. Use SwiGLU instead for
    better performance.

    Args:
        d_model: Model hidden dimension.
        d_ff: Feed-forward intermediate dimension.
        dropout: Dropout rate.
        bias: Whether to use bias in linear layers.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=bias)
        self.w2 = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply standard FFN transformation.

        Args:
            x: Input tensor of shape (..., d_model).

        Returns:
            Output tensor of shape (..., d_model).
        """
        return self.dropout(self.w2(F.gelu(self.w1(x))))

