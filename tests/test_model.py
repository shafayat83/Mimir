"""
Tests for Mimir custom transformer architecture and components.
"""

import math
import pytest
import torch

from mimir.model.attention import (
    GroupedQueryAttention,
    KVCache,
    apply_rotary_embeddings,
    build_causal_mask,
    precompute_rope_frequencies,
)
from mimir.model.config import MimirConfig
from mimir.model.generate import GenerationConfig, MimirGenerator
from mimir.model.layers import RMSNorm, SwiGLU
from mimir.model.transformer import MimirModel, MimirTransformerBlock


class TestMimirConfig:
    """Test configuration validation, presets, and estimations."""

    def test_presets_validity(self):
        for preset_fn in [MimirConfig.tiny, MimirConfig.small, MimirConfig.medium, MimirConfig.large]:
            cfg = preset_fn()
            assert cfg.d_model % cfg.n_heads == 0
            assert cfg.n_heads % cfg.n_kv_heads == 0
            assert (cfg.d_model // cfg.n_heads) % 2 == 0
            assert cfg.estimate_params() > 0
            assert cfg.estimate_vram_gb() > 0

    def test_invalid_configurations_raise(self):
        with pytest.raises((ValueError, AssertionError)):
            # d_model (100) not divisible by n_heads (8)
            MimirConfig(d_model=100, n_heads=8, n_kv_heads=2)

        with pytest.raises((ValueError, AssertionError)):
            # n_heads (10) not divisible by n_kv_heads (4)
            MimirConfig(d_model=320, n_heads=10, n_kv_heads=4)


class TestLayers:
    """Test custom neural network layers."""

    def test_rmsnorm(self):
        norm = RMSNorm(dim=64, eps=1e-6)
        x = torch.randn(2, 16, 64)
        out = norm(x)

        assert out.shape == x.shape
        # Check that RMS is approximately 1 (scaled by weights which are initially 1s)
        rms = torch.sqrt(torch.mean(out ** 2, dim=-1))
        assert torch.allclose(rms, torch.ones_like(rms), atol=1e-3)

    def test_swiglu(self):
        swiglu = SwiGLU(d_model=64, d_ff=128)
        x = torch.randn(2, 16, 64)
        out = swiglu(x)
        assert out.shape == (2, 16, 64)


class TestAttention:
    """Test RoPE and Grouped-Query Attention."""

    def test_rope_frequencies(self):
        head_dim = 32
        seq_len = 64
        freqs = precompute_rope_frequencies(head_dim, seq_len)
        assert freqs.shape == (seq_len, head_dim // 2)
        assert freqs.is_complex()

    def test_gqa_forward_shape(self):
        d_model = 128
        n_heads = 8
        n_kv_heads = 2
        seq_len = 16
        batch = 2

        gqa = GroupedQueryAttention(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            max_seq_len=64,
        )

        freqs = precompute_rope_frequencies(d_model // n_heads, seq_len)
        x = torch.randn(batch, seq_len, d_model)
        out = gqa(x, freqs)
        assert out.shape == (batch, seq_len, d_model)

    def test_causal_mask(self):
        mask = build_causal_mask(seq_len=4, total_len=4, device=torch.device("cpu"))
        assert mask.shape == (1, 1, 4, 4)
        # Position 0 should only attend to 0
        assert mask[0, 0, 0, 0] == 0.0
        assert mask[0, 0, 0, 1] == float("-inf")
        # Position 3 can attend to 0, 1, 2, 3
        assert torch.all(mask[0, 0, 3, :4] == 0.0)


class TestMimirModel:
    """Test full transformer model forward and generation."""

    @pytest.fixture
    def tiny_model(self):
        cfg = MimirConfig.tiny()
        # Scale down even further for super fast test
        cfg.vocab_size = 500
        cfg.d_model = 64
        cfg.n_layers = 2
        cfg.n_heads = 4
        cfg.n_kv_heads = 2
        cfg.d_ff = 128
        cfg.max_seq_len = 64
        return MimirModel(cfg)

    def test_forward_pass_without_targets(self, tiny_model):
        batch, seq_len = 2, 12
        input_ids = torch.randint(0, tiny_model.config.vocab_size, (batch, seq_len))
        logits, loss = tiny_model(input_ids)

        assert logits.shape == (batch, seq_len, tiny_model.config.vocab_size)
        assert loss is None

    def test_forward_pass_with_targets(self, tiny_model):
        batch, seq_len = 2, 12
        input_ids = torch.randint(0, tiny_model.config.vocab_size, (batch, seq_len))
        targets = torch.randint(0, tiny_model.config.vocab_size, (batch, seq_len))
        logits, loss = tiny_model(input_ids, targets=targets)

        assert logits.shape == (batch, seq_len, tiny_model.config.vocab_size)
        assert loss is not None
        assert not torch.isnan(loss)
        assert loss.item() > 0

    def test_kv_cache_consistency(self, tiny_model):
        """Verify that generation with KV cache matches standard forward pass."""
        tiny_model.eval()
        tokens = torch.randint(0, tiny_model.config.vocab_size, (1, 5))

        # Standard forward pass
        logits_full, _ = tiny_model(tokens)
        last_logit_standard = logits_full[:, -1, :]

        # With KV cache
        tiny_model.setup_kv_cache(batch_size=1)
        try:
            # Prefill first 4 tokens
            tiny_model(tokens[:, :4], start_pos=0)
            # Step the 5th token
            logits_step, _ = tiny_model(tokens[:, 4:5], start_pos=4)
            last_logit_cached = logits_step[:, -1, :]

            # Should be numerically very close
            assert torch.allclose(last_logit_standard, last_logit_cached, atol=1e-4)
        finally:
            tiny_model.clear_kv_cache()

    def test_generator_deterministic(self, tiny_model):
        generator = MimirGenerator(tiny_model)
        prompt = [10, 20, 30]
        config = GenerationConfig(
            max_new_tokens=5,
            temperature=0.0,  # greedy
            use_kv_cache=True,
        )
        out1 = generator.generate(prompt, config)
        out2 = generator.generate(prompt, config)

        assert out1.token_ids == out2.token_ids
        assert out1.new_token_count == 5
