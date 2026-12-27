"""Language-model backends and shared chat types."""

from agents_from_scratch.llm.base import LLM
from agents_from_scratch.llm.fake import FakeLLM, FakeTurn
from agents_from_scratch.llm.openai_compat import OpenAICompatibleLLM
from agents_from_scratch.llm.types import ChatResponse, Message, ToolCall, ToolSpec, Usage

__all__ = [
    "ChatResponse",
    "FakeLLM",
    "FakeTurn",
    "LLM",
    "Message",
    "OpenAICompatibleLLM",
    "ToolCall",
    "ToolSpec",
    "Usage",
]
