"""Result object returned by a completed agent run."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agents_from_scratch.llm.types import Message, Usage
from agents_from_scratch.tracing import Tracer


@dataclass
class AgentResult:
    """Final output plus the transcript and bookkeeping from one run."""

    output: str
    parsed: Any = None
    messages: list[Message] = field(default_factory=list)
    steps: int = 0
    usage: Usage = field(default_factory=Usage)
    tracer: Tracer | None = None
