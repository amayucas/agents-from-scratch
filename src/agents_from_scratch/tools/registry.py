"""Register Python functions as tools the agent loop can execute."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from agents_from_scratch.errors import ToolError
from agents_from_scratch.llm.types import ToolSpec
from agents_from_scratch.tools.schema import schema_from_callable


@dataclass
class Tool:
    """A callable tool plus the schema advertised to the model."""

    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[..., Any]

    def spec(self) -> ToolSpec:
        return ToolSpec(name=self.name, description=self.description, parameters=self.parameters)

    def run(self, arguments: dict[str, Any]) -> str:
        """Execute the tool and return a string result for the transcript."""
        try:
            result = self.func(**arguments)
        except TypeError as exc:
            raise ToolError(f"Tool {self.name!r} received invalid arguments: {exc}") from exc
        except Exception as exc:  # noqa: BLE001 - tool failures are returned to the model
            raise ToolError(f"Tool {self.name!r} failed: {exc}") from exc
        if result is None:
            return ""
        return result if isinstance(result, str) else str(result)


def tool(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
) -> Callable[..., Any]:
    """Decorator that marks a function as a tool.

    The JSON schema is inferred from type hints. The first line of the
    docstring becomes the tool description unless ``description`` is given.
    """

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        tool_name = name or func.__name__
        doc = inspect.getdoc(func) or tool_name
        tool_description = description or doc.splitlines()[0]
        wrapped = Tool(
            name=tool_name,
            description=tool_description,
            parameters=schema_from_callable(func),
            func=func,
        )
        func.__tool__ = wrapped  # type: ignore[attr-defined]
        return func

    if fn is not None:
        return decorator(fn)
    return decorator


def as_tool(obj: Tool | Callable[..., Any]) -> Tool:
    """Accept either a ``Tool`` or a function decorated with ``@tool``."""
    if isinstance(obj, Tool):
        return obj
    attached = getattr(obj, "__tool__", None)
    if isinstance(attached, Tool):
        return attached
    if callable(obj):
        decorated = tool(obj)
        attached = getattr(decorated, "__tool__", None)
        if isinstance(attached, Tool):
            return attached
    raise ToolError(f"Cannot convert {obj!r} into a Tool.")


class ToolRegistry:
    """Name-to-tool lookup used by the agent loop."""

    def __init__(self, tools: Iterable[Tool | Callable[..., Any]] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for item in tools or []:
            self.add(item)

    def add(self, item: Tool | Callable[..., Any]) -> Tool:
        registered = as_tool(item)
        if registered.name in self._tools:
            raise ToolError(f"Duplicate tool name: {registered.name}")
        self._tools[registered.name] = registered
        return registered

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise ToolError(f"Unknown tool: {name}") from exc

    def specs(self) -> list[ToolSpec]:
        return [item.spec() for item in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)
