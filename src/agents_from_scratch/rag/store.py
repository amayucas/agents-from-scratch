"""In-memory vector store with cosine similarity search."""

from __future__ import annotations

from dataclasses import dataclass

from agents_from_scratch.rag.chunking import Chunk
from agents_from_scratch.rag.embeddings import cosine_similarity


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float


class InMemoryVectorStore:
    """Store chunk embeddings and return the nearest neighbors of a query."""

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._vectors: list[list[float]] = []

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length.")
        self._chunks.extend(chunks)
        self._vectors.extend(embeddings)

    def search(self, query_embedding: list[float], *, k: int = 4) -> list[ScoredChunk]:
        scored = [
            ScoredChunk(chunk=chunk, score=cosine_similarity(query_embedding, vector))
            for chunk, vector in zip(self._chunks, self._vectors, strict=True)
        ]
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:k]

    def __len__(self) -> int:
        return len(self._chunks)
