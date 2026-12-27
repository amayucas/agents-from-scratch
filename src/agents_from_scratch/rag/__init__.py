"""Document loading, chunking, embeddings, vector search, and cited answers."""

from agents_from_scratch.rag.chunking import Chunk, chunk_document, chunk_documents
from agents_from_scratch.rag.documents import Document, load_documents
from agents_from_scratch.rag.embeddings import (
    Embedder,
    HashingEmbedder,
    OpenAICompatibleEmbedder,
    cosine_similarity,
)
from agents_from_scratch.rag.pipeline import Citation, CitedAnswer, RAGPipeline
from agents_from_scratch.rag.store import InMemoryVectorStore, ScoredChunk

__all__ = [
    "Chunk",
    "Citation",
    "CitedAnswer",
    "Document",
    "Embedder",
    "HashingEmbedder",
    "InMemoryVectorStore",
    "OpenAICompatibleEmbedder",
    "RAGPipeline",
    "ScoredChunk",
    "chunk_document",
    "chunk_documents",
    "cosine_similarity",
    "load_documents",
]
