"""Provider-agnostic language-model interface."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from agents_from_scratch.llm.types import ChatResponse, Message, ToolSpec


class LLM(Protocol):
    """Minimal chat interface used by agents, planners, and RAG.

    Implementations must be deterministic for a given input when used in tests.
    Live providers wrap an HTTP API; the fake model returns scripted turns.
    """

    def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] | None = None,
        temperature: float = 0.0,
        response_schema: dict[str, Any] | None = None,
    ) -> ChatResponse:
        """Return the next assistant message for ``messages``."""
        ...
