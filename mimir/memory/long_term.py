"""
Mimir long-term persistent memory backed by SQLite.
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class MemoryRecord:
    """A persistent memory record."""

    id: int
    key: str
    content: str
    category: str
    created_at: float
    updated_at: float
    metadata: Dict[str, Any]


class LongTermMemory:
    """Stores key-value facts and long-term knowledge in a local SQLite database."""

    def __init__(self, db_path: str = "mimir_memory.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    key TEXT UNIQUE NOT NULL,
                    content TEXT NOT NULL,
                    category TEXT DEFAULT 'general',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    metadata_json TEXT DEFAULT '{}'
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_key ON memories(key)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_cat ON memories(category)")
            conn.commit()

    def store(
        self,
        key: str,
        content: str,
        category: str = "general",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> MemoryRecord:
        """Store or update a memory record."""
        now = time.time()
        meta_str = json.dumps(metadata or {})

        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO memories (key, content, category, created_at, updated_at, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    content = excluded.content,
                    category = excluded.category,
                    updated_at = excluded.updated_at,
                    metadata_json = excluded.metadata_json
                """,
                (key, content, category, now, now, meta_str),
            )
            conn.commit()

        rec = self.get(key)
        assert rec is not None
        return rec

    def get(self, key: str) -> Optional[MemoryRecord]:
        """Retrieve a memory record by its key."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT id, key, content, category, created_at, updated_at, metadata_json FROM memories WHERE key = ?",
                (key,),
            )
            row = cursor.fetchone()
            if not row:
                return None
            return MemoryRecord(
                id=row["id"],
                key=row["key"],
                content=row["content"],
                category=row["category"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                metadata=json.loads(row["metadata_json"]),
            )

    def search_by_keyword(self, query: str, limit: int = 5) -> List[MemoryRecord]:
        """Search stored memories containing keyword in key or content."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT id, key, content, category, created_at, updated_at, metadata_json
                FROM memories
                WHERE content LIKE ? OR key LIKE ?
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (f"%{query}%", f"%{query}%", limit),
            )
            rows = cursor.fetchall()
            return [
                MemoryRecord(
                    id=r["id"],
                    key=r["key"],
                    content=r["content"],
                    category=r["category"],
                    created_at=r["created_at"],
                    updated_at=r["updated_at"],
                    metadata=json.loads(r["metadata_json"]),
                )
                for r in rows
            ]

    def delete(self, key: str) -> bool:
        """Delete a memory record by key."""
        with self._get_connection() as conn:
            cursor = conn.execute("DELETE FROM memories WHERE key = ?", (key,))
            conn.commit()
            return cursor.rowcount > 0

