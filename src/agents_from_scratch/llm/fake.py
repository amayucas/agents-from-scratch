"""Deterministic offline language model for tests and examples."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from agents_from_scratch.errors import LLMError
from agents_from_scratch.llm.types import ChatResponse, Message, ToolCall, ToolSpec, Usage


@dataclass
class FakeTurn:
    """One scripted model reply: either text or a list of tool calls."""

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"


Handler = Callable[[Sequence[Message], Sequence[ToolSpec] | None], FakeTurn]


class FakeLLM:
    """A stand-in model that never calls the network.

    Provide ``script`` to play back exact turns, or ``handler`` to decide the
    next turn from the transcript. If both are set, the script is used first
    and the handler takes over when the script is exhausted.
    """

    def __init__(
        self,
        script: Sequence[FakeTurn | str] | None = None,
        handler: Handler | None = None,
        *,
        fallback: bool = True,
    ) -> None:
        self._script: list[FakeTurn] = [_coerce_turn(item) for item in (script or [])]
        self._handler = handler
        self._fallback = fallback
        self.calls: list[list[Message]] = []
        self._index = 0

    @staticmethod
    def text(content: str) -> FakeTurn:
        return FakeTurn(content=content, finish_reason="stop")

    @staticmethod
    def tool_call(name: str, arguments: dict[str, Any], *, call_id: str | None = None) -> FakeTurn:
        tool_id = call_id or f"call_{name}"
        return FakeTurn(
            tool_calls=[ToolCall(id=tool_id, name=name, arguments=arguments)],
            finish_reason="tool_calls",
        )

    @staticmethod
    def json(payload: dict[str, Any]) -> FakeTurn:
        return FakeTurn(content=json.dumps(payload), finish_reason="stop")

    def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] | None = None,
        temperature: float = 0.0,
        response_schema: dict[str, Any] | None = None,
    ) -> ChatResponse:
        del temperature, response_schema
        snapshot = [Message(**_message_copy(message)) for message in messages]
        self.calls.append(snapshot)

        if self._index < len(self._script):
            turn = self._script[self._index]
            self._index += 1
        elif self._handler is not None:
            turn = self._handler(messages, tools)
        elif self._fallback:
            turn = _default_turn(messages, tools)
        else:
            raise LLMError("FakeLLM script is exhausted and no handler was provided.")

        message = Message(
            role="assistant",
            content=turn.content,
            tool_calls=list(turn.tool_calls),
        )
        prompt_tokens = sum(max(1, len(item.content) // 4) for item in messages)
        completion_tokens = max(1, len(turn.content) // 4) if turn.content else 1
        return ChatResponse(
            message=message,
            finish_reason=turn.finish_reason,
            usage=Usage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
        )


def _coerce_turn(item: FakeTurn | str) -> FakeTurn:
    if isinstance(item, FakeTurn):
        return item
    return FakeTurn(content=item)


def _message_copy(message: Message) -> dict[str, Any]:
    return {
        "role": message.role,
        "content": message.content,
        "tool_calls": list(message.tool_calls),
        "tool_call_id": message.tool_call_id,
        "name": message.name,
    }


def _default_turn(messages: Sequence[Message], tools: Sequence[ToolSpec] | None) -> FakeTurn:
    """Produce a stable reply from the latest user or tool message."""
    last = messages[-1] if messages else Message(role="user", content="")
    if last.role == "tool":
        tool_bits = [item.content for item in messages if item.role == "tool"]
        joined = " | ".join(tool_bits[-3:])
        return FakeTurn(content=f"Offline model answer based on tool results: {joined}")

    user_text = _last_user_text(messages)
    if tools:
        names = ", ".join(spec.name for spec in tools)
        return FakeTurn(content=f"Offline model reply to {user_text!r}. Available tools: {names}.")
    return FakeTurn(content=f"Offline model reply to {user_text!r}.")


def _last_user_text(messages: Sequence[Message]) -> str:
    for message in reversed(messages):
        if message.role == "user" and message.content:
            return message.content
    return ""
