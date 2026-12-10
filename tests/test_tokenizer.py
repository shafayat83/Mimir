"""
Tests for Mimir custom tokenizer and chat prompt builder.
"""

from pathlib import Path
import tempfile
import pytest

from mimir.model.tokenizer import MimirTokenizer


class TestMimirTokenizer:
    """Test tokenizer initialization, encoding, decoding, and chat prompt building."""

    def test_fallback_tokenizer_basics(self):
        """Test fallback character-level tokenizer when no sentencepiece model is loaded."""
        tokenizer = MimirTokenizer()  # creates fallback instance

        assert tokenizer.is_fallback
        assert tokenizer.vocab_size > 0
        assert tokenizer.pad_id == 0
        assert tokenizer.unk_id == 1
        assert tokenizer.bos_id == 2
        assert tokenizer.eos_id == 3

    def test_fallback_encode_decode_roundtrip(self):
        tokenizer = MimirTokenizer()
        text = "Hello, Mimir! 12345."
        token_ids = tokenizer.encode(text)

        assert isinstance(token_ids, list)
        assert len(token_ids) > 0
        assert all(isinstance(t, int) for t in token_ids)

        decoded = tokenizer.decode(token_ids)
        assert decoded == text

    def test_chat_prompt_builder(self):
        tokenizer = MimirTokenizer()
        messages = [
            {"role": "system", "content": "You are Mimir, an ancient and wise AI."},
            {"role": "user", "content": "Who are you?"},
        ]

        prompt_ids = tokenizer.build_chat_prompt(messages, add_generation_prompt=True)
        assert isinstance(prompt_ids, list)
        assert len(prompt_ids) > 0

        # Prompt should start with bos token
        assert prompt_ids[0] == tokenizer.bos_id

        # Since add_generation_prompt is True, last token should be assistant turn token
        assert prompt_ids[-1] == tokenizer.assistant_id

    def test_train_sentencepiece_tokenizer(self, tmp_path: Path):
        """Test training a custom BPE tokenizer on a small corpus."""
        corpus_path = tmp_path / "corpus.txt"
        model_prefix = tmp_path / "mimir_test_tok"

        sample_text = (
            "Mimir was the keeper of the well of knowledge in Norse mythology.\n"
            "The god Odin gave up one of his eyes to drink from Mimir's well.\n"
            "Mimir is an autonomous intelligence system with agent capabilities.\n"
            "Transformers use attention mechanisms to model long-range dependencies.\n"
        ) * 10
        corpus_path.write_text(sample_text, encoding="utf-8")

        try:
            tok = MimirTokenizer.train(
                input_path=corpus_path,
                model_prefix=model_prefix,
                vocab_size=500,
            )
            assert not tok.is_fallback
            assert tok.vocab_size >= 300

            test_sentence = "Mimir is an intelligent agent."
            encoded = tok.encode(test_sentence)
            decoded = tok.decode(encoded)
            assert "Mimir" in decoded
        except ImportError:
            pytest.skip("sentencepiece library not installed in current environment")
