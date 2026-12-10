"""Mimir model configuration — dataclass-based hyperparameter management.

Defines ``MimirConfig``, the single source of truth for every architectural
and training hyperparameter.  Includes factory presets (tiny → large),
parameter/VRAM estimation, and YAML serialisation.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Union

import yaml


# ---------------------------------------------------------------------------
# Main configuration dataclass
# ---------------------------------------------------------------------------

@dataclass
class MimirConfig:
    """Complete configuration for the Mimir transformer model.

    Covers both *architecture* (vocab size, depth, width, attention layout …)
    and *training* (optimiser settings, mixed-precision, gradient clipping …).

    Use the factory class methods — :pymeth:`tiny`, :pymeth:`small`,
    :pymeth:`medium`, :pymeth:`large` — for well-tested presets, or
    construct directly for custom experiments.

    Examples
    --------
    >>> cfg = MimirConfig.small()
    >>> cfg.estimate_params()          # ≈125 M
    >>> cfg.estimate_vram_gb()         # approximate GB for training

    >>> cfg = MimirConfig(d_model=512, n_layers=8, n_heads=8, n_kv_heads=4)
    >>> cfg.save("configs/custom.yaml")
    >>> loaded = MimirConfig.load("configs/custom.yaml")
    """

    # ── Model architecture ────────────────────────────────────────────────
    vocab_size: int = 32_000
    """Vocabulary size (number of token embeddings)."""

    d_model: int = 768
    """Hidden / embedding dimension."""

    n_layers: int = 12
    """Number of transformer (decoder) blocks."""

    n_heads: int = 12
    """Number of query attention heads."""

    n_kv_heads: int = 4
    """Number of key/value heads for Grouped-Query Attention (GQA).

    When ``n_kv_heads == n_heads`` the model uses standard Multi-Head
    Attention.  When ``n_kv_heads == 1`` it uses Multi-Query Attention.
    """

    d_ff: int = 2048
    """Feed-forward intermediate dimension (SwiGLU uses ⅔ internally)."""

    max_seq_len: int = 2048
    """Maximum sequence length the model can handle."""

    dropout: float = 0.0
    """Dropout rate.  Set to 0 for inference / evaluation."""

    rope_theta: float = 10_000.0
    """Base frequency for Rotary Position Embeddings (RoPE)."""

    norm_eps: float = 1e-6
    """Epsilon for RMSNorm layers."""

    use_bias: bool = False
    """Whether linear projections carry a bias term."""

    tie_weights: bool = True
    """Tie the token-embedding and final output-projection weights."""

    # ── Training ──────────────────────────────────────────────────────────
    batch_size: int = 32
    """Per-device micro-batch size."""

    learning_rate: float = 3e-4
    """Peak learning rate (after warm-up)."""

    weight_decay: float = 0.1
    """AdamW weight-decay coefficient."""

    max_iters: int = 100_000
    """Total training iterations."""

    warmup_iters: int = 2_000
    """Linear warm-up iterations."""

    min_lr: float = 1e-5
    """Minimum learning rate at end of cosine decay."""

    grad_clip: float = 1.0
    """Maximum gradient norm for clipping (0 disables)."""

    gradient_accumulation_steps: int = 1
    """Number of micro-steps to accumulate before an optimiser step."""

    use_amp: bool = True
    """Enable automatic mixed-precision (AMP) training."""

    # ── Derived / cached properties ───────────────────────────────────────

    @property
    def head_dim(self) -> int:
        """Dimension of each attention head (``d_model // n_heads``)."""
        return self.d_model // self.n_heads

    @property
    def kv_dim(self) -> int:
        """Total key/value projection dimension (``head_dim * n_kv_heads``)."""
        return self.head_dim * self.n_kv_heads

    # ── Validation ────────────────────────────────────────────────────────

    def __post_init__(self) -> None:
        """Validate inter-dependent hyperparameters after construction."""
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})."
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})."
            )
        if self.head_dim % 2 != 0:
            raise ValueError(
                f"head_dim (d_model // n_heads = {self.head_dim}) must be even "
                f"for Rotary Position Embeddings."
            )
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}.")
        if self.n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {self.n_layers}.")
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}.")
        if self.max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {self.max_seq_len}.")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}.")

    # ── Factory presets ───────────────────────────────────────────────────

    @classmethod
    def shakespeare(cls, **overrides: Any) -> MimirConfig:
        """~2.5 M parameter model specifically tuned for Shakespeare's Complete Works.

        Uses vocab_size=4096 (matching custom BPE tokenizer), 4 layers, 6 heads,
        2 KV heads, max_seq_len=256, and optimized learning rate.
        """
        defaults: Dict[str, Any] = dict(
            vocab_size=4096,
            d_model=192,
            n_layers=4,
            n_heads=6,
            n_kv_heads=2,
            d_ff=512,
            max_seq_len=256,
            batch_size=32,
            learning_rate=1e-3,
            min_lr=1e-4,
            warmup_iters=100,
            max_iters=2000,
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def wikipedia(cls, **overrides: Any) -> MimirConfig:
        """~2.0 M parameter model specifically tuned for English Wikipedia & Dialogue.

        Uses vocab_size=2048 (matching Wikipedia SentencePiece BPE tokenizer),
        4 layers, 6 heads, 2 KV heads, max_seq_len=128, and optimized learning rate.
        """
        defaults: Dict[str, Any] = dict(
            vocab_size=2048,
            d_model=192,
            n_layers=4,
            n_heads=6,
            n_kv_heads=2,
            d_ff=512,
            max_seq_len=128,
            batch_size=16,
            learning_rate=1e-3,
            min_lr=1e-4,
            warmup_iters=30,
            max_iters=350,
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def aligned(cls, **overrides: Any) -> MimirConfig:
        """~4.5 M parameter model specifically tuned for ChatML SFT Alignment & User Satisfaction.

        Uses vocab_size=4096 (ChatML BPE tokenizer with <|im_start|>, <|im_end|>),
        6 layers, 8 heads, 2 KV heads, d_ff=768, max_seq_len=256, and optimized learning rate.
        """
        defaults: Dict[str, Any] = dict(
            vocab_size=4096,
            d_model=256,
            n_layers=6,
            n_heads=8,
            n_kv_heads=2,
            d_ff=768,
            max_seq_len=256,
            batch_size=16,
            learning_rate=8e-4,
            min_lr=8e-5,
            warmup_iters=30,
            max_iters=400,
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def tiny(cls, **overrides: Any) -> MimirConfig:
        """~15 M parameter model — for unit tests and fast prototyping.

        Parameters
        ----------
        **overrides
            Any ``MimirConfig`` field to override on top of the preset.
        """
        defaults: Dict[str, Any] = dict(
            d_model=256,
            n_layers=6,
            n_heads=8,
            n_kv_heads=2,
            d_ff=512,
            max_seq_len=4096,
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def small(cls, **overrides: Any) -> MimirConfig:
        """~125 M parameter model — comparable to GPT-2 small.

        Parameters
        ----------
        **overrides
            Any ``MimirConfig`` field to override on top of the preset.
        """
        defaults: Dict[str, Any] = dict(
            d_model=768,
            n_layers=12,
            n_heads=12,
            n_kv_heads=4,
            d_ff=2048,
            max_seq_len=2048,
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def medium(cls, **overrides: Any) -> MimirConfig:
        """~350 M parameter model — comparable to GPT-2 medium.

        Parameters
        ----------
        **overrides
            Any ``MimirConfig`` field to override on top of the preset.
        """
        defaults: Dict[str, Any] = dict(
            d_model=1024,
            n_layers=24,
            n_heads=16,
            n_kv_heads=4,
            d_ff=4096,
            max_seq_len=2048,
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def large(cls, **overrides: Any) -> MimirConfig:
        """~1 B parameter model.

        Parameters
        ----------
        **overrides
            Any ``MimirConfig`` field to override on top of the preset.
        """
        defaults: Dict[str, Any] = dict(
            d_model=2048,
            n_layers=24,
            n_heads=32,
            n_kv_heads=8,
            d_ff=5632,
            max_seq_len=4096,
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def tpu_v5e(cls, **overrides: Any) -> MimirConfig:
        """~1.7 B parameter model specifically configured for Google Cloud TPU v5e-8.

        Features:
        - 1.71 Billion parameters with Grouped-Query Attention (GQA)
        - Extended 8,192-token context length with scaled RoPE theta
        - 49,152 token vocabulary for multilingual and code comprehension
        - Hardware-aligned dimensions optimized for TPU TensorCore matrix units
        """
        defaults: Dict[str, Any] = dict(
            vocab_size=49_152,
            d_model=2048,
            n_layers=24,
            n_heads=32,
            n_kv_heads=8,
            d_ff=8192,
            max_seq_len=8192,
            rope_theta=100_000.0,
            batch_size=2,
            gradient_accumulation_steps=16,
            learning_rate=2e-5,
            min_lr=2e-6,
            warmup_iters=500,
            max_iters=50_000,
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def xlarge(cls, **overrides: Any) -> MimirConfig:
        """~3.2 B parameter model with extended context and expanded vocabulary.

        Parameters
        ----------
        **overrides
            Any ``MimirConfig`` field to override on top of the preset.
        """
        defaults: Dict[str, Any] = dict(
            vocab_size=128_256,
            d_model=3072,
            n_layers=28,
            n_heads=24,
            n_kv_heads=8,
            d_ff=8192,
            max_seq_len=8192,
            rope_theta=500_000.0,
            batch_size=1,
            gradient_accumulation_steps=32,
            learning_rate=1.5e-5,
            min_lr=1.5e-6,
            warmup_iters=500,
            max_iters=50_000,
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def ultra(cls, **overrides: Any) -> MimirConfig:
        """~7.8 B parameter frontier-scale foundation model.

        Parameters
        ----------
        **overrides
            Any ``MimirConfig`` field to override on top of the preset.
        """
        defaults: Dict[str, Any] = dict(
            vocab_size=128_256,
            d_model=4096,
            n_layers=32,
            n_heads=32,
            n_kv_heads=8,
            d_ff=14336,
            max_seq_len=16384,
            rope_theta=1_000_000.0,
            batch_size=1,
            gradient_accumulation_steps=64,
            learning_rate=1e-5,
            min_lr=1e-6,
            warmup_iters=1000,
            max_iters=100_000,
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def tpu_max(cls, **overrides: Any) -> MimirConfig:
        """~14.2 B parameter maximum scale model for multi-pod TPU distributed training.

        Parameters
        ----------
        **overrides
            Any ``MimirConfig`` field to override on top of the preset.
        """
        defaults: Dict[str, Any] = dict(
            vocab_size=151_936,
            d_model=5120,
            n_layers=40,
            n_heads=40,
            n_kv_heads=8,
            d_ff=18432,
            max_seq_len=32768,
            rope_theta=1_000_000.0,
            batch_size=1,
            gradient_accumulation_steps=128,
            learning_rate=8e-6,
            min_lr=8e-7,
            warmup_iters=1000,
            max_iters=100_000,
        )
        defaults.update(overrides)
        return cls(**defaults)

    # ── Estimation helpers ────────────────────────────────────────────────

    def estimate_params(self) -> int:
        """Estimate the total number of trainable parameters.

        Counts embedding, per-layer attention + FFN + norms, and the final
        norm + output projection.  Accounts for GQA's reduced KV
        projections and weight tying.

        Returns
        -------
        int
            Estimated total parameter count.
        """
        d = self.d_model
        V = self.vocab_size
        h = self.n_heads
        kv = self.n_kv_heads
        hd = self.head_dim
        ff = self.d_ff

        # Token embeddings
        embed_params = V * d

        # Per transformer block:
        #   Q projection:  d → h * hd  = d * d
        #   K projection:  d → kv * hd
        #   V projection:  d → kv * hd
        #   O projection:  h * hd → d  = d * d
        attn_q = d * (h * hd)
        attn_k = d * (kv * hd)
        attn_v = d * (kv * hd)
        attn_o = (h * hd) * d
        attn_params = attn_q + attn_k + attn_v + attn_o

        # SwiGLU FFN:  gate (d→ff), up (d→ff), down (ff→d)
        ffn_params = 3 * d * ff

        # Two RMSNorm per layer (attn pre-norm + ffn pre-norm), each has `d` params
        norm_params_per_layer = 2 * d

        # Bias terms (if enabled)
        bias_per_layer = 0
        if self.use_bias:
            bias_per_layer += (h * hd) + (kv * hd) + (kv * hd) + d  # attn
            bias_per_layer += ff + ff + d  # ffn

        layer_params = attn_params + ffn_params + norm_params_per_layer + bias_per_layer
        total_layer_params = self.n_layers * layer_params

        # Final RMSNorm
        final_norm_params = d

        # Output projection (lm_head): d → V
        if self.tie_weights:
            output_params = 0  # shared with embedding
        else:
            output_params = d * V

        total = embed_params + total_layer_params + final_norm_params + output_params
        return total

    def estimate_vram_gb(self, training: bool = True) -> float:
        """Estimate GPU VRAM consumption in GiB.

        This is a rough estimate assuming:
        - Parameters stored in fp16/bf16 (2 bytes each)
        - Training adds: fp32 master weights (4 B), Adam states (8 B),
          gradients (2 B), plus ~2× activation memory
        - Inference adds: KV cache for ``max_seq_len``

        Parameters
        ----------
        training : bool, default True
            Whether to estimate for training (True) or inference (False).

        Returns
        -------
        float
            Estimated VRAM in GiB.
        """
        n_params = self.estimate_params()
        GiB = 1 << 30  # 1 GiB in bytes

        # Model weights in fp16/bf16
        weight_bytes = n_params * 2

        if training:
            # fp32 master copy  : 4 bytes per param
            # Adam m + v states : 4 + 4 = 8 bytes per param
            # Gradients (fp16)  : 2 bytes per param
            optimiser_bytes = n_params * (4 + 8 + 2)

            # Activation memory (rough): proportional to
            # batch_size × seq_len × d_model × n_layers × bytes_per_activation
            # Using a simplified heuristic: ~12 bytes per param per sample
            # scaled by (batch_size * seq_len / base) where base = 32 * 2048
            effective_batch = self.batch_size * self.gradient_accumulation_steps
            seq_ratio = (effective_batch * self.max_seq_len) / (32 * 2048)
            activation_bytes = n_params * 2.0 * seq_ratio  # rough heuristic

            total_bytes = weight_bytes + optimiser_bytes + activation_bytes
        else:
            # KV cache: 2 tensors (K, V) × n_kv_heads × head_dim × max_seq_len
            # × n_layers × 2 bytes (fp16), per batch element (assume batch=1)
            kv_cache_bytes = (
                2 * self.n_kv_heads * self.head_dim * self.max_seq_len
                * self.n_layers * 2
            )
            total_bytes = weight_bytes + kv_cache_bytes

        return total_bytes / GiB

    # ── Serialisation ─────────────────────────────────────────────────────

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to a plain dictionary.

        Returns
        -------
        dict[str, Any]
            All fields as a JSON-compatible dictionary.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> MimirConfig:
        """Construct a ``MimirConfig`` from a plain dictionary.

        Unknown keys are silently ignored so configs created by newer
        versions of Mimir remain forward-compatible.

        Parameters
        ----------
        d : dict[str, Any]
            Dictionary of configuration values.

        Returns
        -------
        MimirConfig
        """
        valid_keys = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in d.items() if k in valid_keys}
        return cls(**filtered)

    def save(self, path: Union[str, Path]) -> None:
        """Persist the configuration as a YAML file.

        Parent directories are created automatically.

        Parameters
        ----------
        path : str | Path
            Destination file path (e.g. ``"configs/mimir_small.yaml"``).
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            yaml.dump(
                self.to_dict(),
                fh,
                default_flow_style=False,
                sort_keys=False,
                allow_unicode=True,
            )

    @classmethod
    def load(cls, path: Union[str, Path]) -> MimirConfig:
        """Load a configuration from a YAML file.

        Parameters
        ----------
        path : str | Path
            Path to the YAML configuration file.

        Returns
        -------
        MimirConfig

        Raises
        ------
        FileNotFoundError
            If *path* does not exist.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        if not isinstance(data, dict):
            raise ValueError(f"Expected a YAML mapping at top level, got {type(data).__name__}.")
        return cls.from_dict(data)

    # ── Display ───────────────────────────────────────────────────────────

    @staticmethod
    def _human_readable_params(n: int) -> str:
        """Format a parameter count as a human-friendly string."""
        if n >= 1_000_000_000:
            return f"{n / 1_000_000_000:.2f}B"
        if n >= 1_000_000:
            return f"{n / 1_000_000:.1f}M"
        if n >= 1_000:
            return f"{n / 1_000:.1f}K"
        return str(n)

    def __repr__(self) -> str:
        params = self.estimate_params()
        human = self._human_readable_params(params)
        return (
            f"MimirConfig("
            f"params≈{human}, "
            f"d_model={self.d_model}, "
            f"n_layers={self.n_layers}, "
            f"n_heads={self.n_heads}, "
            f"n_kv_heads={self.n_kv_heads}, "
            f"d_ff={self.d_ff}, "
            f"max_seq_len={self.max_seq_len}, "
            f"vocab_size={self.vocab_size}"
            f")"
        )
