"""Split documents into overlapping character chunks."""

from __future__ import annotations

from dataclasses import dataclass, field

from agents_from_scratch.rag.documents import Document


@dataclass
class Chunk:
    """A slice of a document that can be embedded and retrieved."""

    id: str
    document_id: str
    text: str
    source: str
    start: int
    end: int
    metadata: dict[str, str] = field(default_factory=dict)


def chunk_document(
    document: Document,
    *,
    chunk_size: int = 500,
    overlap: int = 80,
) -> list[Chunk]:
    """Pack paragraphs into windows of about ``chunk_size`` characters."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size.")

    text = document.text.strip()
    if not text:
        return []

    windows = _windows(text, chunk_size=chunk_size, overlap=overlap)
    chunks: list[Chunk] = []
    for index, (start, end) in enumerate(windows):
        chunks.append(
            Chunk(
                id=f"{document.id}:{index}",
                document_id=document.id,
                text=text[start:end].strip(),
                source=document.source,
                start=start,
                end=end,
                metadata=dict(document.metadata),
            )
        )
    return [chunk for chunk in chunks if chunk.text]


def chunk_documents(
    documents: list[Document],
    *,
    chunk_size: int = 500,
    overlap: int = 80,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(chunk_document(document, chunk_size=chunk_size, overlap=overlap))
    return chunks


def _windows(text: str, *, chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    if len(text) <= chunk_size:
        return [(0, len(text))]

    windows: list[tuple[int, int]] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        if end < len(text):
            split_at = _best_split(text, start, end)
            if split_at > start:
                end = split_at
        windows.append((start, end))
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return windows


def _best_split(text: str, start: int, end: int) -> int:
    window = text[start:end]
    for separator in ("\n\n", "\n", ". ", " "):
        index = window.rfind(separator)
        if index >= chunk_floor(len(window)):
            return start + index + len(separator)
    return end


def chunk_floor(length: int) -> int:
    return max(1, length // 3)
