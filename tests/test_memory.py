"""
Unit tests for Mimir memory systems — short-term, long-term, vector store, and RAG.
"""

from pathlib import Path
import numpy as np
import pytest

from mimir.memory.long_term import LongTermMemory
from mimir.memory.rag import DocumentChunker, RAGEngine
from mimir.memory.short_term import ShortTermMemory
from mimir.memory.vector_store import VectorStore


class TestShortTermMemory:
    """Test sliding window conversation memory."""

    def test_turn_sliding_window(self):
        mem = ShortTermMemory(max_turns=3)
        mem.add_turn("user", "1")
        mem.add_turn("assistant", "2")
        mem.add_turn("user", "3")
        assert len(mem.get_turns()) == 3

        # Exceed limit
        mem.add_turn("assistant", "4")
        turns = mem.get_turns()
        assert len(turns) == 3
        assert turns[0].content == "2"
        assert turns[-1].content == "4"


class TestLongTermMemory:
    """Test SQLite-based persistent memory."""

    def test_store_and_recall(self, tmp_path: Path):
        db_file = tmp_path / "test_memory.db"
        mem = LongTermMemory(db_path=str(db_file))

        # Store
        rec = mem.store(key="user_name", content="Alice", category="profile")
        assert rec.content == "Alice"

        # Retrieve
        fetched = mem.get("user_name")
        assert fetched is not None
        assert fetched.content == "Alice"

        # Update
        mem.store(key="user_name", content="Alice Smith", category="profile")
        assert mem.get("user_name").content == "Alice Smith"

        # Search
        results = mem.search_by_keyword("Alice")
        assert len(results) == 1

        # Delete
        assert mem.delete("user_name") is True
        assert mem.get("user_name") is None


class TestVectorStore:
    """Test vector similarity storage and search."""

    def test_add_and_search(self):
        store = VectorStore(dimension=4)
        store.add("doc1", "apple pie", np.array([1.0, 0.0, 0.0, 0.0]))
        store.add("doc2", "banana split", np.array([0.0, 1.0, 0.0, 0.0]))

        # Search for something close to doc1
        query = np.array([0.9, 0.1, 0.0, 0.0])
        results = store.search(query, top_k=1)

        assert len(results) == 1
        assert results[0].doc_id == "doc1"
        assert results[0].score > 0.8

    def test_save_and_load(self, tmp_path: Path):
        file_path = tmp_path / "vectors"
        store = VectorStore(dimension=3)
        store.add("d1", "test item", np.array([0.1, 0.2, 0.3]), metadata={"tag": "fruit"})
        store.save(file_path)

        loaded = VectorStore.load(file_path)
        assert len(loaded.doc_ids) == 1
        assert loaded.texts[0] == "test item"
        assert loaded.metadatas[0]["tag"] == "fruit"


class TestRAGEngine:
    """Test chunking and retrieval pipeline."""

    def test_document_chunker(self):
        chunker = DocumentChunker(chunk_size=50, chunk_overlap=10)
        text = "Paragraph one is short.\n\nParagraph two has more words in it.\n\nParagraph three."
        chunks = chunker.chunk_text(text)
        assert len(chunks) >= 2

    def test_rag_ingest_and_retrieve(self):
        rag = RAGEngine(dimension=64)
        rag.ingest_text(
            text="Antigravity is an agentic AI coding environment. It supports tool execution and subagents.",
            source_id="antigravity_docs",
        )

        context = rag.build_rag_context("What is Antigravity?")
        assert len(context) > 0
        assert "Antigravity is an agentic AI" in context

