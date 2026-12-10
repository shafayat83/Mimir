"""
Mimir audio encoder.

Processes audio mel-spectrograms through convolutional stride downsampling
and transformer encoder blocks (Whisper-style acoustic model).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AudioEncoder(nn.Module):
    """Audio feature encoder for speech recognition and acoustic reasoning."""

    def __init__(
        self,
        n_mels: int = 80,
        d_model: int = 384,
        n_layers: int = 4,
        n_heads: Optional[int] = None,
        max_source_positions: int = 1500,
    ) -> None:
        super().__init__()
        # Determine valid number of attention heads dividing d_model
        if n_heads is None:
            for h in [8, 6, 4, 2, 1]:
                if d_model % h == 0:
                    n_heads = h
                    break
            else:
                n_heads = 1

        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        # Conv stem: downsample time dimension by factor of 2
        self.conv1 = nn.Conv1d(n_mels, d_model, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1)

        self.positional_embedding = nn.Parameter(torch.randn(max_source_positions, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """Args:
            mel: Mel-spectrogram tensor of shape (batch, n_mels, time_steps).

        Returns:
            Encoded audio representations of shape (batch, time_steps // 2, d_model).
        """
        # Conv stem
        x = F.gelu(self.conv1(mel))
        x = F.gelu(self.conv2(x))

        # (B, d_model, T') -> (B, T', d_model)
        x = x.permute(0, 2, 1)

        seq_len = x.shape[1]
        x = x + self.positional_embedding[:seq_len, :].unsqueeze(0)

        x = self.transformer(x)
        return self.layer_norm(x)

