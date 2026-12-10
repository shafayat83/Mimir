"""
Unit tests for Mimir multimodal architecture — Vision Transformer, Audio Encoder, and Multimodal Projector.
"""

import pytest
import torch

from mimir.model.audio import AudioEncoder
from mimir.model.config import MimirConfig
from mimir.model.multimodal import MimirMultimodalModel, MultimodalProjector
from mimir.model.vision import PatchEmbedding, VisionTransformerEncoder


class TestMultimodalComponents:
    """Test vision, audio, and multimodal projection modules."""

    def test_patch_embedding_shape(self):
        patch_embed = PatchEmbedding(in_channels=3, patch_size=16, emb_dim=128, img_size=64)
        x = torch.randn(2, 3, 64, 64)
        out = patch_embed(x)
        expected_patches = (64 // 16) ** 2  # 16 patches
        assert out.shape == (2, expected_patches, 128)

    def test_vit_encoder_forward(self):
        vit = VisionTransformerEncoder(
            img_size=64,
            patch_size=16,
            in_channels=3,
            emb_dim=64,
            depth=2,
            num_heads=4,
        )
        x = torch.randn(2, 3, 64, 64)
        out = vit(x)
        expected_patches = (64 // 16) ** 2
        assert out.shape == (2, expected_patches, 64)

    def test_audio_encoder_forward(self):
        audio_enc = AudioEncoder(
            n_mels=80,
            d_model=64,
            n_layers=2,
            n_heads=4,
        )
        mel = torch.randn(2, 80, 100)
        out = audio_enc(mel)
        # Conv stride 2 downsamples 100 to 50
        assert out.shape == (2, 50, 64)

    def test_multimodal_unified_forward(self):
        cfg = MimirConfig.tiny()
        cfg.vocab_size = 200
        cfg.d_model = 64
        cfg.n_layers = 2
        cfg.n_heads = 4
        cfg.n_kv_heads = 2
        cfg.d_ff = 128
        cfg.max_seq_len = 512

        mm_model = MimirMultimodalModel(
            config=cfg,
            vision_dim=64,
            audio_dim=64,
        )

        batch = 2
        text_seq_len = 8
        input_ids = torch.randint(0, cfg.vocab_size, (batch, text_seq_len))
        # Note: ViT expects 224x224 default or configured img_size
        images = torch.randn(batch, 3, 224, 224)
        audios = torch.randn(batch, 80, 40)
        targets = torch.randint(0, cfg.vocab_size, (batch, text_seq_len))

        logits, loss = mm_model(input_ids=input_ids, images=images, audios=audios, targets=targets)

        # Logits should contain prefix vision + prefix audio + text tokens
        n_patches = (224 // 16) ** 2  # 196
        audio_tokens = 40 // 2         # 20
        total_tokens = n_patches + audio_tokens + text_seq_len

        assert logits.shape == (batch, total_tokens, cfg.vocab_size)
        assert loss is not None
        assert not torch.isnan(loss)

    def test_multimodal_engine_image_and_video(self):
        import base64
        import cv2
        import numpy as np
        import tempfile
        import os
        from mimir.multimodal.processor import get_multimodal_engine

        engine = get_multimodal_engine()

        # Test Image
        _, img_buf = cv2.imencode('.png', np.full((120, 160, 3), (40, 150, 220), dtype=np.uint8))
        img_b64 = 'data:image/png;base64,' + base64.b64encode(img_buf.tobytes()).decode('utf-8')
        rep_img = engine.process_media(img_b64, filename="sample.png", media_type="image")
        assert "[Image Analysis Report: sample.png]" in rep_img
        assert "160 × 120 pixels" in rep_img

        # Test Video
        tfile = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
        tfile.close()
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(tfile.name, fourcc, 10.0, (64, 64))
        for i in range(15):
            out.write(np.full((64, 64, 3), (i * 15 % 255, 100, 150), dtype=np.uint8))
        out.release()

        with open(tfile.name, "rb") as f:
            v_b64 = "data:video/mp4;base64," + base64.b64encode(f.read()).decode("utf-8")
        os.unlink(tfile.name)

        rep_vid = engine.process_media(v_b64, filename="sample.mp4", media_type="video")
        assert "[Video Analysis Report: sample.mp4]" in rep_vid
        assert "64 × 64 pixels" in rep_vid
        assert "Duration" in rep_vid

    def test_conversational_intent_media_and_name(self):
        from mimir.model.pretrained import handle_conversational_intent

        # Name queries
        resp_name = handle_conversational_intent("what is my name ?", user_name="Shafayat")
        assert "Shafayat" in resp_name
        assert "solo creator" in resp_name

        resp_guest = handle_conversational_intent("who am i ?", user_name="Alice")
        assert "Alice" in resp_guest

        # Jokes query
        resp_joke = handle_conversational_intent("Tell me a jokes")
        assert len(resp_joke) > 10

        # Unattached video query
        resp_unatt_vid = handle_conversational_intent("what is that video tell me about it", rag_context="")
        assert "attach your video file" in resp_unatt_vid

        # Attached video query
        resp_att_vid = handle_conversational_intent(
            "what is that video tell me about it",
            rag_context="[Video Analysis Report: test.mp4]\n• Duration: 3.5 seconds",
        )
        assert "Video Analysis (test.mp4)" in resp_att_vid
        assert "3.5 seconds" in resp_att_vid
