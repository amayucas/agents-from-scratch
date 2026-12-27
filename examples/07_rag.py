"""Load local documents, retrieve chunks, and print a cited answer."""

from pathlib import Path

from agents_from_scratch import FakeLLM, RAGPipeline

DATA_DIR = Path(__file__).resolve().parent / "data"


def main() -> None:
    print("\n=== RAG with citations ===")
    llm = FakeLLM(
        script=[
            "International trips always need manager approval [1].",
        ]
    )
    pipeline = RAGPipeline(llm, chunk_size=280, overlap=40, k=3)
    ingested = pipeline.ingest_path(DATA_DIR)
    print(f"ingested_chunks={ingested}")
    result = pipeline.query("Who approves international travel?")
    print(result.format())


if __name__ == "__main__":
    main()
