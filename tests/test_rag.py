from pathlib import Path

from agents_from_scratch.llm.fake import FakeLLM
from agents_from_scratch.rag.chunking import chunk_document
from agents_from_scratch.rag.documents import Document, load_documents
from agents_from_scratch.rag.embeddings import HashingEmbedder, cosine_similarity
from agents_from_scratch.rag.pipeline import RAGPipeline
from agents_from_scratch.rag.store import InMemoryVectorStore


def test_load_and_chunk_documents(tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("Alpha paragraph.\n\n" + ("Beta " * 80), encoding="utf-8")
    documents = load_documents(tmp_path)
    assert len(documents) == 1
    chunks = chunk_document(documents[0], chunk_size=80, overlap=10)
    assert len(chunks) >= 2
    assert chunks[0].document_id == "notes"


def test_hashing_embeddings_are_deterministic_and_similar() -> None:
    embedder = HashingEmbedder(dim=64)
    left, right, other = embedder.embed(
        [
            "agents use tools to act",
            "agents use tools to act",
            "completely unrelated cooking recipe",
        ]
    )
    assert left == right
    assert cosine_similarity(left, right) > cosine_similarity(left, other)


def test_vector_store_returns_nearest_chunk() -> None:
    embedder = HashingEmbedder()
    store = InMemoryVectorStore()
    chunks = chunk_document(
        Document(id="d", text="Paris is the capital of France.", source="geo.md")
    )
    store.add(chunks, embedder.embed([chunk.text for chunk in chunks]))
    query = embedder.embed(["capital of France"])[0]
    hits = store.search(query, k=1)
    assert hits[0].chunk.source == "geo.md"


def test_rag_pipeline_returns_cited_answer() -> None:
    llm = FakeLLM(script=["Paris is the capital of France [1]."])
    pipeline = RAGPipeline(llm, chunk_size=200, overlap=20, k=2)
    pipeline.ingest_documents(
        [
            Document(
                id="geo",
                text="Paris is the capital of France. Berlin is the capital of Germany.",
                source="geo.md",
            )
        ]
    )
    result = pipeline.query("What is the capital of France?")
    assert "Paris" in result.answer
    assert result.citations
    assert "[1]" in result.format()
