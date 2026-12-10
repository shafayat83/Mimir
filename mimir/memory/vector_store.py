"""
Mimir vector store for semantic similarity search.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class VectorSearchResult:
    """Result of a semantic vector search."""

    doc_id: str
    text: str
    score: float
    metadata: Dict[str, Any]


class VectorStore:
    """In-memory vector store with disk persistence.

    Uses NumPy for vectorized cosine similarity computation.
    Works seamlessly without external C++ or compiled database dependencies,
    with an optional FAISS backend when installed.
    """

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self.doc_ids: List[str] = []
        self.texts: List[str] = []
        self.metadatas: List[Dict[str, Any]] = []
        self.embeddings: Optional[np.ndarray] = None  # shape: (N, dimension)

    def add(
        self,
        doc_id: str,
        text: str,
        embedding: np.ndarray,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Add an embedded document to the store."""
        emb = np.asarray(embedding, dtype=np.float32).flatten()
        if emb.shape[0] != self.dimension:
            raise ValueError(f"Embedding dimension mismatch: expected {self.dimension}, got {emb.shape[0]}")

        # Normalize embedding for cosine distance
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm

        self.doc_ids.append(doc_id)
        self.texts.append(text)
        self.metadatas.append(metadata or {})

        if self.embeddings is None:
            self.embeddings = emb.reshape(1, -1)
        else:
            self.embeddings = np.vstack([self.embeddings, emb.reshape(1, -1)])

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> List[VectorSearchResult]:
        """Search for most similar documents using cosine similarity."""
        if self.embeddings is None or len(self.doc_ids) == 0:
            return []

        q_emb = np.asarray(query_embedding, dtype=np.float32).flatten()
        q_norm = np.linalg.norm(q_emb)
        if q_norm > 0:
            q_emb = q_emb / q_norm

        # Cosine similarity is dot product of normalized vectors
        scores = np.dot(self.embeddings, q_emb)

        # Get top-k indices
        k = min(top_k, len(scores))
        top_indices = np.argsort(scores)[::-1][:k]

        results = []
        for idx in top_indices:
            score = float(scores[idx])
            if score >= min_score:
                results.append(
                    VectorSearchResult(
                        doc_id=self.doc_ids[idx],
                        text=self.texts[idx],
                        score=score,
                        metadata=self.metadatas[idx],
                    )
                )

        return results

    def save(self, filepath: Path | str) -> None:
        """Persist store to disk."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "dimension": self.dimension,
            "doc_ids": self.doc_ids,
            "texts": self.texts,
            "metadatas": self.metadatas,
        }
        meta_path = path.with_suffix(".json")
        emb_path = path.with_suffix(".npy")

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        if self.embeddings is not None:
            np.save(emb_path, self.embeddings)

    @classmethod
    def load(cls, filepath: Path | str) -> VectorStore:
        """Load vector store from disk."""
        path = Path(filepath)
        meta_path = path.with_suffix(".json")
        emb_path = path.with_suffix(".npy")

        with open(meta_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        store = cls(dimension=data["dimension"])
        store.doc_ids = data["doc_ids"]
        store.texts = data["texts"]
        store.metadatas = data["metadatas"]

        if emb_path.exists():
            store.embeddings = np.load(emb_path)

        return store

