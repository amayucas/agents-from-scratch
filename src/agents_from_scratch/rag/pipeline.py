"""End-to-end RAG: ingest documents, retrieve chunks, answer with citations."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from agents_from_scratch.llm.base import LLM
from agents_from_scratch.llm.types import Message
from agents_from_scratch.rag.chunking import Chunk, chunk_documents
from agents_from_scratch.rag.documents import Document, load_documents
from agents_from_scratch.rag.embeddings import Embedder, HashingEmbedder
from agents_from_scratch.rag.store import InMemoryVectorStore, ScoredChunk

CITATION_PROMPT = """You answer questions using only the numbered sources below.
Cite sources inline as [1], [2], and so on. If the sources do not contain the
answer, say that you do not know.

Sources:
{sources}

Question: {question}
"""


@dataclass
class Citation:
    index: int
    source: str
    chunk_id: str
    text: str
    score: float


@dataclass
class CitedAnswer:
    answer: str
    citations: list[Citation] = field(default_factory=list)

    def format(self) -> str:
        lines = [self.answer, "", "Citations:"]
        if not self.citations:
            lines.append("- none")
            return "\n".join(lines)
        for item in self.citations:
            preview = item.text.replace("\n", " ")
            if len(preview) > 160:
                preview = preview[:157] + "..."
            lines.append(f"[{item.index}] {item.source} ({item.chunk_id}, score={item.score:.3f})")
            lines.append(f"    {preview}")
        return "\n".join(lines)


class RAGPipeline:
    """A small retrieve-then-read pipeline."""

    def __init__(
        self,
        llm: LLM,
        *,
        embedder: Embedder | None = None,
        store: InMemoryVectorStore | None = None,
        chunk_size: int = 500,
        overlap: int = 80,
        k: int = 4,
    ) -> None:
        self.llm = llm
        self.embedder = embedder or HashingEmbedder()
        self.store = store or InMemoryVectorStore()
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.k = k

    def ingest_path(self, path: str | Path) -> int:
        return self.ingest_documents(load_documents(path))

    def ingest_documents(self, documents: list[Document]) -> int:
        chunks = chunk_documents(documents, chunk_size=self.chunk_size, overlap=self.overlap)
        return self.ingest_chunks(chunks)

    def ingest_chunks(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        vectors = self.embedder.embed([chunk.text for chunk in chunks])
        self.store.add(chunks, vectors)
        return len(chunks)

    def retrieve(self, query: str, *, k: int | None = None) -> list[ScoredChunk]:
        vector = self.embedder.embed([query])[0]
        return self.store.search(vector, k=k or self.k)

    def query(self, question: str, *, k: int | None = None) -> CitedAnswer:
        hits = self.retrieve(question, k=k)
        citations = [
            Citation(
                index=index,
                source=hit.chunk.source,
                chunk_id=hit.chunk.id,
                text=hit.chunk.text,
                score=hit.score,
            )
            for index, hit in enumerate(hits, start=1)
        ]
        sources = _format_sources(citations)
        prompt = CITATION_PROMPT.format(sources=sources or "(no sources)", question=question)
        response = self.llm.complete(
            [
                Message(role="system", content="You are a careful research assistant."),
                Message(role="user", content=prompt),
            ]
        )
        return CitedAnswer(answer=response.message.content.strip(), citations=citations)


def _format_sources(citations: list[Citation]) -> str:
    blocks = []
    for item in citations:
        blocks.append(f"[{item.index}] ({item.source})\n{item.text}")
    return "\n\n".join(blocks)
