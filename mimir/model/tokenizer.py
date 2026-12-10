"""Mimir BPE Tokenizer — SentencePiece-backed tokenizer with chat formatting.

This module provides :class:`MimirTokenizer`, a thread-safe, picklable BPE
tokenizer built on top of Google's SentencePiece library.  It supports:

* Training a new BPE model from a raw text corpus.
* Loading a previously trained ``.model`` file.
* Encoding / decoding with proper special-token handling.
* Formatting multi-turn chat conversations with role delimiters.
* A character-level **fallback mode** for lightweight testing when no
  SentencePiece model is available.

Typical usage::

    # Train from scratch
    tok = MimirTokenizer.train("corpus.txt", "tokenizer", vocab_size=32000)

    # Or load an existing model
    tok = MimirTokenizer("tokenizer.model")

    # Encode / decode
    ids = tok.encode("Hello, world!")
    text = tok.decode(ids)

    # Chat formatting
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hi!"},
    ]
    ids = tok.build_chat_prompt(messages)
"""

from __future__ import annotations

import copy
import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Special tokens
# ---------------------------------------------------------------------------

_SPECIAL_TOKENS: List[tuple[str, int]] = [
    ("<pad>", 0),
    ("<unk>", 1),
    ("<bos>", 2),
    ("<eos>", 3),
    ("<|system|>", 4),
    ("<|user|>", 5),
    ("<|assistant|>", 6),
    ("<|tool_call|>", 7),
    ("<|tool_result|>", 8),
    ("<|image|>", 9),
    ("<|audio|>", 10),
    ("<|end_turn|>", 11),
]

# Mapping from chat-message *role* strings to their delimiter token ids.
_ROLE_TO_TOKEN_ID: Dict[str, int] = {
    "system": 4,
    "user": 5,
    "assistant": 6,
    "tool_call": 7,
    "tool_result": 8,
}

NUM_SPECIAL_TOKENS: int = len(_SPECIAL_TOKENS)
"""Number of reserved special tokens at the start of the vocabulary."""


# ---------------------------------------------------------------------------
# Data class that captures tokenizer configuration (easy to serialise)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TokenizerConfig:
    """Immutable snapshot of tokenizer hyper-parameters."""

    vocab_size: int = 32_000
    model_path: Optional[str] = None
    model_type: str = "bpe"
    character_coverage: float = 0.9995
    num_threads: int = os.cpu_count() or 4
    special_tokens: List[tuple[str, int]] = field(default_factory=lambda: list(_SPECIAL_TOKENS))

    # -- convenience ---------------------------------------------------------

    @property
    def special_token_map(self) -> Dict[str, int]:
        """Return ``{token_str: token_id}`` for every special token."""
        return {tok: idx for tok, idx in self.special_tokens}

    @property
    def special_id_map(self) -> Dict[int, str]:
        """Return ``{token_id: token_str}`` for every special token."""
        return {idx: tok for tok, idx in self.special_tokens}


# ---------------------------------------------------------------------------
# Character-level fallback tokenizer
# ---------------------------------------------------------------------------

class _CharFallbackTokenizer:
    """Minimal character-level tokenizer used when no SentencePiece model exists.

    This is **not** intended for production use — it exists purely so that
    downstream code can instantiate a :class:`MimirTokenizer` without first
    training a SentencePiece model (useful for unit tests, shape checks, etc.).

    The vocabulary is the set of special tokens plus one id per unique byte
    value (256 entries), giving a fixed vocab of ``NUM_SPECIAL_TOKENS + 256``.
    """

    def __init__(self) -> None:
        self._special_map: Dict[str, int] = {tok: idx for tok, idx in _SPECIAL_TOKENS}
        self._special_id_map: Dict[int, str] = {idx: tok for tok, idx in _SPECIAL_TOKENS}
        self._offset: int = NUM_SPECIAL_TOKENS  # byte ids start here

    @property
    def vocab_size(self) -> int:
        return NUM_SPECIAL_TOKENS + 256

    # -- encode / decode -----------------------------------------------------

    def encode(self, text: str) -> List[int]:
        """Encode *text* into a list of token ids (one per byte)."""
        return [b + self._offset for b in text.encode("utf-8")]

    def decode(self, ids: Sequence[int]) -> str:
        """Decode a sequence of token ids back into a string.

        Special-token ids are expanded to their string form; regular ids are
        mapped back to the corresponding byte.
        """
        parts: List[str] = []
        byte_buf: bytearray = bytearray()

        for token_id in ids:
            if token_id in self._special_id_map:
                # Flush accumulated bytes first
                if byte_buf:
                    parts.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                parts.append(self._special_id_map[token_id])
            else:
                byte_val = token_id - self._offset
                if 0 <= byte_val < 256:
                    byte_buf.append(byte_val)
                else:
                    # Unknown id — flush and insert replacement char
                    if byte_buf:
                        parts.append(byte_buf.decode("utf-8", errors="replace"))
                        byte_buf.clear()
                    parts.append("\ufffd")

        if byte_buf:
            parts.append(byte_buf.decode("utf-8", errors="replace"))

        return "".join(parts)

    def piece_to_id(self, piece: str) -> int:
        """Return the id for a single special-token string, or ``-1``."""
        return self._special_map.get(piece, -1)

    def id_to_piece(self, idx: int) -> str:
        """Return the string representation of a token id."""
        if idx in self._special_id_map:
            return self._special_id_map[idx]
        byte_val = idx - self._offset
        if 0 <= byte_val < 256:
            return chr(byte_val) if 32 <= byte_val < 127 else f"<0x{byte_val:02X}>"
        return "<unk>"


# ---------------------------------------------------------------------------
# Main tokenizer class
# ---------------------------------------------------------------------------

class MimirTokenizer:
    """SentencePiece BPE tokenizer with Mimir-specific chat formatting.

    Parameters
    ----------
    model_path : str or Path or None
        Path to a trained ``.model`` file.  If *None* or the file does not
        exist the tokenizer starts in **fallback mode** (character-level).
    config : TokenizerConfig or None
        Optional configuration override.  When *None*, defaults are used.

    Notes
    -----
    * The class is **thread-safe**: a :class:`threading.Lock` guards the
      mutable SentencePiece processor so concurrent ``encode`` / ``decode``
      calls are safe.
    * The class is **picklable**: ``__getstate__`` / ``__setstate__`` strip
      the non-picklable C++ processor and reload the model on the other side.
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        model_path: Union[str, Path, None] = None,
        config: Optional[TokenizerConfig] = None,
    ) -> None:
        self._config: TokenizerConfig = config or TokenizerConfig(
            model_path=str(model_path) if model_path else None,
        )
        self._lock: threading.Lock = threading.Lock()
        self._sp: Any = None  # sentencepiece.SentencePieceProcessor | None
        self._fallback: Optional[_CharFallbackTokenizer] = None

        # Derived maps (immutable after __init__)
        self._special_token_to_id: Dict[str, int] = self._config.special_token_map
        self._special_id_to_token: Dict[int, str] = self._config.special_id_map

        if model_path is not None:
            resolved = Path(model_path)
            if resolved.is_file():
                self._load_model(resolved)
            else:
                logger.warning(
                    "SentencePiece model '%s' not found — using character-level fallback.",
                    resolved,
                )
                self._fallback = _CharFallbackTokenizer()
        else:
            self._fallback = _CharFallbackTokenizer()

    # ------------------------------------------------------------------
    # Model loading helpers
    # ------------------------------------------------------------------

    def _load_model(self, path: Path) -> None:
        """Load a SentencePiece ``.model`` from *path*."""
        try:
            import sentencepiece as spm  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "The 'sentencepiece' package is required to load a trained "
                "tokenizer model.  Install it with:\n\n"
                "    pip install sentencepiece\n"
            ) from exc

        sp = spm.SentencePieceProcessor()
        sp.Load(str(path))
        self._sp = sp
        self._fallback = None
        logger.info(
            "Loaded SentencePiece model from '%s' (vocab_size=%d).",
            path,
            sp.GetPieceSize(),
        )

    @property
    def is_fallback(self) -> bool:
        """``True`` when running in character-level fallback mode."""
        return self._fallback is not None

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    @classmethod
    def train(
        cls,
        input_path: Union[str, Path],
        model_prefix: Union[str, Path],
        vocab_size: int = 32_000,
        character_coverage: float = 0.9995,
        num_threads: Optional[int] = None,
        model_type: str = "bpe",
    ) -> "MimirTokenizer":
        """Train a new BPE tokenizer on a text corpus.

        Parameters
        ----------
        input_path : str or Path
            Path to a plain-text training file (one sentence per line is ideal,
            but SentencePiece is flexible).
        model_prefix : str or Path
            Output prefix — two files will be created:
            ``{model_prefix}.model`` and ``{model_prefix}.vocab``.
        vocab_size : int
            Target vocabulary size (*including* special tokens).
        character_coverage : float
            Fraction of characters to cover (raise for CJK/non-Latin scripts).
        num_threads : int or None
            Training threads.  ``None`` → ``os.cpu_count()``.
        model_type : str
            SentencePiece model type (``"bpe"``, ``"unigram"``, ``"char"``,
            ``"word"``).

        Returns
        -------
        MimirTokenizer
            A fully initialised tokenizer backed by the freshly trained model.
        """
        try:
            import sentencepiece as spm  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "The 'sentencepiece' package is required to train a tokenizer.  "
                "Install it with:\n\n    pip install sentencepiece\n"
            ) from exc

        input_path = Path(input_path)
        if not input_path.is_file():
            raise FileNotFoundError(f"Training corpus not found: {input_path}")

        model_prefix = Path(model_prefix)
        model_prefix.parent.mkdir(parents=True, exist_ok=True)

        threads = num_threads or os.cpu_count() or 4

        # Build user_defined_symbols list (everything except <pad>/<unk>/<bos>/<eos>
        # which are natively handled by SentencePiece via their dedicated flags).
        user_defined_symbols = [tok for tok, _idx in _SPECIAL_TOKENS if _idx >= 4]

        logger.info(
            "Training SentencePiece %s tokenizer (vocab=%d, coverage=%.4f) on '%s' …",
            model_type,
            vocab_size,
            character_coverage,
            input_path,
        )

        spm.SentencePieceTrainer.Train(
            input=str(input_path),
            model_prefix=str(model_prefix),
            vocab_size=vocab_size,
            model_type=model_type,
            character_coverage=character_coverage,
            num_threads=threads,
            pad_id=0,
            unk_id=1,
            bos_id=2,
            eos_id=3,
            pad_piece="<pad>",
            unk_piece="<unk>",
            bos_piece="<bos>",
            eos_piece="<eos>",
            user_defined_symbols=user_defined_symbols,
            # Normalisation settings — keep text as-is for LLM training.
            normalization_rule_name="identity",
            remove_extra_whitespaces=False,
            add_dummy_prefix=True,
            byte_fallback=True,
        )

        model_file = model_prefix.with_suffix(".model")
        logger.info("Training complete → '%s'.", model_file)

        config = TokenizerConfig(
            vocab_size=vocab_size,
            model_path=str(model_file),
            model_type=model_type,
            character_coverage=character_coverage,
            num_threads=threads,
        )
        return cls(model_path=model_file, config=config)

    # ------------------------------------------------------------------
    # Vocabulary properties
    # ------------------------------------------------------------------

    @property
    def vocab_size(self) -> int:
        """Total number of tokens in the vocabulary."""
        with self._lock:
            if self._sp is not None:
                return self._sp.GetPieceSize()
        if self._fallback is not None:
            return self._fallback.vocab_size
        return self._config.vocab_size

    @property
    def pad_id(self) -> int:
        """Token id for ``<pad>``."""
        return 0

    @property
    def unk_id(self) -> int:
        """Token id for ``<unk>``."""
        return 1

    @property
    def bos_id(self) -> int:
        """Token id for ``<bos>``."""
        return 2

    @property
    def eos_id(self) -> int:
        """Token id for ``<eos>``."""
        return 3

    @property
    def system_id(self) -> int:
        """Token id for ``<|system|>``."""
        return 4

    @property
    def user_id(self) -> int:
        """Token id for ``<|user|>``."""
        return 5

    @property
    def assistant_id(self) -> int:
        """Token id for ``<|assistant|>``."""
        return 6

    @property
    def tool_call_id(self) -> int:
        """Token id for ``<|tool_call|>``."""
        return 7

    @property
    def tool_result_id(self) -> int:
        """Token id for ``<|tool_result|>``."""
        return 8

    @property
    def image_id(self) -> int:
        """Token id for ``<|image|>``."""
        return 9

    @property
    def audio_id(self) -> int:
        """Token id for ``<|audio|>``."""
        return 10

    @property
    def end_turn_id(self) -> int:
        """Token id for ``<|end_turn|>``."""
        return 11

    # ------------------------------------------------------------------
    # Encode / Decode
    # ------------------------------------------------------------------

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        """Encode a string into a list of token ids.

        Parameters
        ----------
        text : str
            Input text.
        add_bos : bool
            Prepend the ``<bos>`` token.
        add_eos : bool
            Append the ``<eos>`` token.

        Returns
        -------
        list[int]
            Encoded token-id sequence.
        """
        ids: List[int] = []

        if add_bos:
            ids.append(self.bos_id)

        with self._lock:
            if self._sp is not None:
                ids.extend(self._sp.Encode(text))
            elif self._fallback is not None:
                ids.extend(self._fallback.encode(text))

        if add_eos:
            ids.append(self.eos_id)

        return ids

    def decode(self, ids: Sequence[int]) -> str:
        """Decode a sequence of token ids back into a string.

        Special tokens are expanded to their string representations so that
        round-tripping ``decode(encode(text))`` is transparent.

        Parameters
        ----------
        ids : sequence of int
            Token-id sequence.

        Returns
        -------
        str
            Decoded text.
        """
        with self._lock:
            if self._sp is not None:
                return self._decode_with_sp(ids)
            if self._fallback is not None:
                return self._fallback.decode(ids)
        return ""

    def _decode_with_sp(self, ids: Sequence[int]) -> str:
        """Decode using SentencePiece, handling special tokens inline.

        SentencePiece may not round-trip our user-defined symbols cleanly via
        ``DecodeIds`` when they are mixed with regular tokens, so we segment
        the id list at special-token boundaries and decode each regular chunk
        separately.
        """
        assert self._sp is not None
        parts: List[str] = []
        buf: List[int] = []

        for token_id in ids:
            if token_id in self._special_id_to_token:
                # Flush accumulated regular ids
                if buf:
                    parts.append(self._sp.DecodeIds(buf))
                    buf.clear()
                parts.append(self._special_id_to_token[token_id])
            else:
                buf.append(token_id)

        if buf:
            parts.append(self._sp.DecodeIds(buf))

        return "".join(parts)

    # ------------------------------------------------------------------
    # Token / id look-ups
    # ------------------------------------------------------------------

    def token_to_id(self, token: str) -> int:
        """Return the integer id for *token*, or ``unk_id`` if not found."""
        if token in self._special_token_to_id:
            return self._special_token_to_id[token]
        with self._lock:
            if self._sp is not None:
                piece_id: int = self._sp.PieceToId(token)
                return piece_id if piece_id != self._sp.unk_id() else self.unk_id
        if self._fallback is not None:
            fid = self._fallback.piece_to_id(token)
            return fid if fid >= 0 else self.unk_id
        return self.unk_id

    def id_to_token(self, token_id: int) -> str:
        """Return the string piece for *token_id*."""
        if token_id in self._special_id_to_token:
            return self._special_id_to_token[token_id]
        with self._lock:
            if self._sp is not None:
                return self._sp.IdToPiece(token_id)
        if self._fallback is not None:
            return self._fallback.id_to_piece(token_id)
        return "<unk>"

    # ------------------------------------------------------------------
    # Chat prompt construction
    # ------------------------------------------------------------------

    def build_chat_prompt(
        self,
        messages: Sequence[Dict[str, str]],
        *,
        add_bos: bool = True,
        add_generation_prompt: bool = False,
    ) -> List[int]:
        """Format a multi-turn conversation into a token-id sequence.

        Each message dict must contain ``"role"`` and ``"content"`` keys.
        Recognised roles: ``"system"``, ``"user"``, ``"assistant"``,
        ``"tool_call"``, ``"tool_result"``.

        The encoding layout for every message is::

            <|role|> {content tokens} <|end_turn|>

        The full sequence is wrapped with ``<bos>`` (if *add_bos*) and a
        trailing ``<eos>`` after the last message.

        If *add_generation_prompt* is ``True``, an ``<|assistant|>`` token is
        appended at the end (without ``<|end_turn|>``), priming the model to
        start generating a reply.

        Parameters
        ----------
        messages : sequence of dict
            Conversation turns, each with ``"role"`` and ``"content"``.
        add_bos : bool
            Prepend ``<bos>`` to the sequence.
        add_generation_prompt : bool
            Append a bare ``<|assistant|>`` token to prompt generation.

        Returns
        -------
        list[int]
            The full token-id sequence ready for model input.

        Raises
        ------
        ValueError
            If a message has an unrecognised role.
        """
        ids: List[int] = []

        if add_bos:
            ids.append(self.bos_id)

        for msg in messages:
            role: str = msg["role"]
            content: str = msg.get("content", "")

            role_token_id = _ROLE_TO_TOKEN_ID.get(role)
            if role_token_id is None:
                raise ValueError(
                    f"Unknown chat role '{role}'. "
                    f"Expected one of {list(_ROLE_TO_TOKEN_ID.keys())}."
                )

            ids.append(role_token_id)
            ids.extend(self.encode(content))
            ids.append(self.end_turn_id)

        if add_generation_prompt:
            ids.append(self.assistant_id)
        else:
            ids.append(self.eos_id)

        return ids

    # ------------------------------------------------------------------
    # Pickling support
    # ------------------------------------------------------------------

    def __getstate__(self) -> Dict[str, Any]:
        """Prepare state for pickling (drop the C++ SentencePiece object)."""
        state = self.__dict__.copy()
        # The SentencePieceProcessor is not picklable — store model path instead.
        state.pop("_sp", None)
        # threading.Lock is also not picklable.
        state.pop("_lock", None)
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        """Restore state after unpickling."""
        self.__dict__.update(state)
        self._lock = threading.Lock()
        self._sp = None

        model_path = self._config.model_path
        if model_path is not None and Path(model_path).is_file():
            self._load_model(Path(model_path))
        elif self._fallback is None:
            # Model path was set but file is gone — fall back gracefully.
            logger.warning(
                "SentencePiece model '%s' unavailable after unpickling — "
                "using character-level fallback.",
                model_path,
            )
            self._fallback = _CharFallbackTokenizer()

    def __copy__(self) -> "MimirTokenizer":
        """Shallow copy — reloads the SentencePiece model."""
        new = MimirTokenizer(
            model_path=self._config.model_path,
            config=self._config,
        )
        return new

    def __deepcopy__(self, memo: Dict[int, Any]) -> "MimirTokenizer":
        """Deep copy — reloads the SentencePiece model with a copied config."""
        new = MimirTokenizer(
            model_path=self._config.model_path,
            config=copy.deepcopy(self._config, memo),
        )
        memo[id(self)] = new
        return new

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        mode = "fallback" if self.is_fallback else "sentencepiece"
        return (
            f"MimirTokenizer(vocab_size={self.vocab_size}, mode='{mode}', "
            f"model_path={self._config.model_path!r})"
        )
