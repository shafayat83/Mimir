"""
Mimir unified multimodal model — vision, audio, and language.

Bridges modality representations into language model embedding space
using two-layer MLP projectors (following LLaVA / PaliGemma architecture).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mimir.model.audio import AudioEncoder
from mimir.model.config import MimirConfig
from mimir.model.transformer import MimirModel
from mimir.model.vision import VisionTransformerEncoder


class MultimodalProjector(nn.Module):
    """Two-layer MLP projector mapping modality features to LLM embedding dimension."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, out_features),
            nn.GELU(),
            nn.Linear(out_features, out_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MimirMultimodalModel(nn.Module):
    """Unified Multimodal Model combining vision, audio, and language understanding."""

    def __init__(
        self,
        config: MimirConfig,
        vision_dim: int = 768,
        audio_dim: int = 384,
    ) -> None:
        super().__init__()
        self.config = config

        # Core language model
        self.language_model = MimirModel(config)

        # Modality encoders
        self.vision_encoder = VisionTransformerEncoder(
            img_size=224,
            patch_size=16,
            emb_dim=vision_dim,
            depth=4,
            num_heads=8,
        )
        self.audio_encoder = AudioEncoder(
            n_mels=80,
            d_model=audio_dim,
            n_layers=3,
        )

        # Modality projectors into LLM space
        self.vision_projector = MultimodalProjector(vision_dim, config.d_model)
        self.audio_projector = MultimodalProjector(audio_dim, config.d_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        images: Optional[torch.Tensor] = None,
        audios: Optional[torch.Tensor] = None,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Multimodal forward pass.

        Prefixes projected image and/or audio tokens to the text embeddings.

        Args:
            input_ids: Text token IDs of shape (batch, text_seq_len).
            images: Optional image tensors of shape (batch, 3, 224, 224).
            audios: Optional audio mel-spectrogram of shape (batch, 80, time_steps).
            targets: Optional text targets.

        Returns:
            Tuple of (logits, loss).
        """
        device = input_ids.device
        # 1. Text embeddings
        text_embeds = self.language_model.token_embedding(input_ids)

        prefix_list = []

        # 2. Vision tokens
        if images is not None:
            vision_feats = self.vision_encoder(images)  # (B, N_patches, vision_dim)
            vision_tokens = self.vision_projector(vision_feats)  # (B, N_patches, d_model)
            prefix_list.append(vision_tokens)

        # 3. Audio tokens
        if audios is not None:
            audio_feats = self.audio_encoder(audios)  # (B, T_audio, audio_dim)
            audio_tokens = self.audio_projector(audio_feats)  # (B, T_audio, d_model)
            prefix_list.append(audio_tokens)

        # 4. Concatenate prefix tokens with text embeddings
        if prefix_list:
            combined_prefix = torch.cat(prefix_list, dim=1)
            h = torch.cat([combined_prefix, text_embeds], dim=1)
        else:
            h = text_embeds

        seq_len = h.shape[1]

        # RoPE frequencies for total sequence length
        freqs_cis = self.language_model.freqs_cis[:seq_len].to(device)

        # Masking
        from mimir.model.attention import build_causal_mask
        mask = build_causal_mask(seq_len, seq_len, device=device, dtype=h.dtype)

        # Transformer blocks
        for layer in self.language_model.layers:
            h = layer(h, freqs_cis, mask)

        h = self.language_model.norm(h)
        logits = self.language_model.lm_head(h)

        loss = None
        if targets is not None:
            # When targets provided, only calculate loss over the text portion
            prefix_len = seq_len - input_ids.shape[1]
            text_logits = logits[:, prefix_len:, :]
            loss = F.cross_entropy(
                text_logits.reshape(-1, self.config.vocab_size),
                targets.reshape(-1),
                ignore_index=-1,
            )

        return logits, loss

