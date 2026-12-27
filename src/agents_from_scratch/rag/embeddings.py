"""Embedding backends: offline hashing vectors and optional HTTP embeddings."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Protocol

from agents_from_scratch.llm.openai_compat import OpenAICompatibleLLM

_TOKEN = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per input string."""
        ...


class HashingEmbedder:
    """Deterministic bag-of-tokens embeddings that need no model download.

    Each token is hashed into a fixed-size vector with a signed contribution.
    The result is L2-normalized so cosine similarity is a plain dot product.
    This is weaker than a neural encoder, but it is stable and fully offline.
    """

    def __init__(self, *, dim: int = 256) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive.")
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [_normalize(_hash_vector(text, self.dim)) for text in texts]


class OpenAICompatibleEmbedder:
    """Call an OpenAI-compatible ``/embeddings`` endpoint."""

    def __init__(self, client: OpenAICompatibleLLM, *, model: str | None = None) -> None:
        self.client = client
        self.model = model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return self.client.embed(texts, model=self.model)


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Vectors must have the same dimension.")
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for a, b in zip(left, right, strict=True):
        dot += a * b
        left_norm += a * a
        right_norm += b * b
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / math.sqrt(left_norm * right_norm)


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _hash_vector(text: str, dim: int) -> list[float]:
    vector = [0.0] * dim
    for token in tokenize(text):
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign
    return vector


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return vector
    return [value / norm for value in vector]
