"""Load plain-text documents from files or directories."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

TEXT_SUFFIXES = {".txt", ".md", ".markdown"}


@dataclass
class Document:
    """A source document before chunking."""

    id: str
    text: str
    source: str
    metadata: dict[str, str] = field(default_factory=dict)


def load_documents(path: str | Path) -> list[Document]:
    """Load one text file or every ``.txt`` / ``.md`` file under a directory."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"No such path: {target}")
    files = [target] if target.is_file() else sorted(_iter_text_files(target))
    documents: list[Document] = []
    for file_path in files:
        text = file_path.read_text(encoding="utf-8")
        documents.append(
            Document(
                id=file_path.stem,
                text=text,
                source=str(file_path),
                metadata={"filename": file_path.name},
            )
        )
    return documents


def _iter_text_files(directory: Path) -> list[Path]:
    return [
        item
        for item in directory.rglob("*")
        if item.is_file() and item.suffix.lower() in TEXT_SUFFIXES
    ]
