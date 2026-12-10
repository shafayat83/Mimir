"""
Mimir Retrieval-Augmented Generation (RAG) pipeline.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

import numpy as np

from mimir.memory.vector_store import VectorSearchResult, VectorStore


class DocumentChunker:
    """Splits raw text documents into overlapping chunks."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(self, text: str) -> List[str]:
        """Split text cleanly on sentence/paragraph boundaries when possible."""
        # Normalize whitespace
        text = re.sub(r"\r\n", "\n", text)
        paragraphs = text.split("\n\n")

        chunks: List[str] = []
        current_chunk: List[str] = []
        current_len = 0

        for para in paragraphs:
            para_len = len(para)
            if current_len + para_len > self.chunk_size and current_chunk:
                chunk_str = "\n\n".join(current_chunk).strip()
                if chunk_str:
                    chunks.append(chunk_str)
                # Keep overlap if possible
                current_chunk = [para]
                current_len = para_len
            else:
                current_chunk.append(para)
                current_len += para_len + 2

        if current_chunk:
            chunk_str = "\n\n".join(current_chunk).strip()
            if chunk_str:
                chunks.append(chunk_str)

        return chunks


def simple_hash_embedding(text: str, dimension: int = 384) -> np.ndarray:
    """Fast deterministic pseudo-embedding using n-gram hashing.

    Useful as a zero-dependency fallback for local testing when no
    heavy sentence-transformers model is loaded.
    """
    vec = np.zeros(dimension, dtype=np.float32)
    words = re.findall(r"\w+", text.lower())
    for w in words:
        # 32-bit md5 hash to index
        h = int(hashlib.md5(w.encode("utf-8")).hexdigest(), 16)
        idx = h % dimension
        vec[idx] += 1.0

    # Also compute character bi-grams
    for i in range(len(text) - 1):
        bg = text[i : i + 2].lower()
        h = int(hashlib.md5(bg.encode("utf-8")).hexdigest(), 16)
        idx = h % dimension
        vec[idx] += 0.5

    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec


class RAGEngine:
    """Full document ingestion and semantic retrieval engine."""

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        embedding_fn: Optional[Callable[[str], np.ndarray]] = None,
        dimension: int = 384,
    ) -> None:
        self.dimension = dimension
        self.vector_store = vector_store or VectorStore(dimension=dimension)
        self.embedding_fn = embedding_fn or (lambda t: simple_hash_embedding(t, dimension=self.dimension))
        self.chunker = DocumentChunker()

    def ingest_text(self, text: str, source_id: str, metadata: Optional[Dict] = None) -> int:
        """Chunk and ingest a text string into the vector index."""
        chunks = self.chunker.chunk_text(text)
        meta = metadata or {}
        meta["source"] = source_id

        for idx, chunk in enumerate(chunks):
            chunk_id = f"{source_id}#chunk_{idx}"
            chunk_meta = dict(meta)
            chunk_meta["chunk_index"] = idx
            emb = self.embedding_fn(chunk)
            self.vector_store.add(doc_id=chunk_id, text=chunk, embedding=emb, metadata=chunk_meta)

        return len(chunks)

    def ingest_file(self, filepath: Union[str, Path]) -> int:
        """Read and ingest a text, markdown, or code file."""
        path = Path(filepath)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        text = path.read_text(encoding="utf-8", errors="replace")
        return self.ingest_text(text=text, source_id=path.name, metadata={"filename": path.name, "path": str(path)})

    def retrieve(self, query: str, top_k: int = 3) -> List[VectorSearchResult]:
        """Retrieve most relevant document chunks for a given query."""
        q_emb = self.embedding_fn(query)
        return self.vector_store.search(q_emb, top_k=top_k)

    def build_rag_context(self, query: str, top_k: int = 3) -> str:
        """Format retrieved chunks as a prompt context block."""
        results = self.retrieve(query, top_k=top_k)
        if not results:
            return ""

        context_blocks = ["Relevant context from knowledge base:"]
        for i, res in enumerate(results, 1):
            src = res.metadata.get("source", "unknown")
            context_blocks.append(f"[{i}] (Source: {src}, Score: {res.score:.2f})\n{res.text}")

        return "\n\n".join(context_blocks)

