"""
Mimir Vision Transformer (ViT) encoder.

Extracts visual representations by dividing images into 2D patches,
projecting them to hidden dimensions, and running multi-head self-attention.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbedding(nn.Module):
    """Splits an image into patches and projects each patch into an embedding vector."""

    def __init__(
        self,
        in_channels: int = 3,
        patch_size: int = 16,
        emb_dim: int = 768,
        img_size: int = 224,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2

        # 2D Conv with stride=patch_size implements patch projection efficiently
        self.proj = nn.Conv2d(
            in_channels,
            emb_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:
            x: Tensor of shape (batch, in_channels, height, width).

        Returns:
            Tensor of shape (batch, n_patches, emb_dim).
        """
        # (B, C, H, W) -> (B, emb_dim, H/P, W/P) -> (B, emb_dim, n_patches)
        x = self.proj(x).flatten(2)
        # (B, emb_dim, n_patches) -> (B, n_patches, emb_dim)
        return x.transpose(1, 2)


class VisionTransformerEncoder(nn.Module):
    """Vision Transformer (ViT) for image understanding."""

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        emb_dim: int = 768,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.patch_embed = PatchEmbedding(
            in_channels=in_channels,
            patch_size=patch_size,
            emb_dim=emb_dim,
            img_size=img_size,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, emb_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.n_patches + 1, emb_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=emb_dim,
            nhead=num_heads,
            dim_feedforward=int(emb_dim * mlp_ratio),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(emb_dim)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:
            x: Tensor of shape (batch, 3, img_size, img_size).

        Returns:
            Sequence of patch feature embeddings of shape (batch, n_patches, emb_dim).
        """
        b = x.shape[0]
        patches = self.patch_embed(x)

        # Prepend [CLS] token
        cls_tokens = self.cls_token.expand(b, -1, -1)
        x = torch.cat((cls_tokens, patches), dim=1)
        x = x + self.pos_embed

        x = self.transformer(x)
        x = self.norm(x)

        # Return patch representations (excluding [CLS] token at index 0)
        return x[:, 1:, :]

