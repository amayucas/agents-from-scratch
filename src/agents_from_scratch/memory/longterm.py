"""Persistent long-term memory backed by SQLite."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from agents_from_scratch.rag.embeddings import Embedder, HashingEmbedder, cosine_similarity


@dataclass
class MemoryRecord:
    id: int
    content: str
    tags: str
    created_at: str
    score: float = 0.0


class LongTermMemory:
    """Store notes on disk and retrieve them by embedding similarity or keywords.

    Each record keeps a JSON embedding so retrieval still works offline with
    ``HashingEmbedder``. Pass a filesystem path, or ``:memory:`` for tests.
    """

    def __init__(
        self,
        path: str | Path = ":memory:",
        *,
        embedder: Embedder | None = None,
    ) -> None:
        self.path = str(path)
        self.embedder = embedder or HashingEmbedder()
        self._conn = sqlite3.connect(self.path)
        self._conn.row_factory = sqlite3.Row
        self._setup()

    def add(self, content: str, *, tags: str = "") -> MemoryRecord:
        text = content.strip()
        if not text:
            raise ValueError("Cannot store an empty memory.")
        vector = self.embedder.embed([text])[0]
        created = datetime.now(UTC).isoformat()
        cursor = self._conn.execute(
            "INSERT INTO memories (content, tags, created_at, embedding) VALUES (?, ?, ?, ?)",
            (text, tags, created, json.dumps(vector)),
        )
        self._conn.commit()
        row_id = int(cursor.lastrowid or 0)
        return MemoryRecord(id=row_id, content=text, tags=tags, created_at=created, score=1.0)

    def search(self, query: str, *, k: int = 5) -> list[MemoryRecord]:
        query_vec = self.embedder.embed([query])[0]
        rows = self._conn.execute(
            "SELECT id, content, tags, created_at, embedding FROM memories"
        ).fetchall()
        scored: list[MemoryRecord] = []
        for row in rows:
            vector = json.loads(row["embedding"])
            score = cosine_similarity(query_vec, vector)
            scored.append(
                MemoryRecord(
                    id=int(row["id"]),
                    content=str(row["content"]),
                    tags=str(row["tags"]),
                    created_at=str(row["created_at"]),
                    score=score,
                )
            )
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:k]

    def keyword_search(self, query: str, *, k: int = 5) -> list[MemoryRecord]:
        needle = f"%{query.strip()}%"
        rows = self._conn.execute(
            """
            SELECT id, content, tags, created_at
            FROM memories
            WHERE content LIKE ? OR tags LIKE ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (needle, needle, k),
        ).fetchall()
        return [
            MemoryRecord(
                id=int(row["id"]),
                content=str(row["content"]),
                tags=str(row["tags"]),
                created_at=str(row["created_at"]),
            )
            for row in rows
        ]

    def all(self) -> list[MemoryRecord]:
        rows = self._conn.execute(
            "SELECT id, content, tags, created_at FROM memories ORDER BY id ASC"
        ).fetchall()
        return [
            MemoryRecord(
                id=int(row["id"]),
                content=str(row["content"]),
                tags=str(row["tags"]),
                created_at=str(row["created_at"]),
            )
            for row in rows
        ]

    def close(self) -> None:
        self._conn.close()

    def _setup(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                tags TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                embedding TEXT NOT NULL
            )
            """
        )
        self._conn.commit()
