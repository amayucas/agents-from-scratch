"""Tool registration and a few built-in helpers."""

from agents_from_scratch.tools.builtin import calculator, word_count
from agents_from_scratch.tools.registry import Tool, ToolRegistry, as_tool, tool
from agents_from_scratch.tools.schema import schema_from_callable

__all__ = [
    "Tool",
    "ToolRegistry",
    "as_tool",
    "calculator",
    "schema_from_callable",
    "tool",
    "word_count",
]
