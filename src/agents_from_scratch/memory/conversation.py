"""Short-term conversation memory with context-window trimming."""

from __future__ import annotations

from agents_from_scratch.llm.types import Message, estimate_tokens


class ConversationMemory:
    """Keep a chat transcript and drop the oldest turns when it grows too large.

    System messages are preserved. Trimming is based on a token estimate so the
    agent can stay inside a model context window without a tokenizer dependency.
    """

    def __init__(self, *, max_tokens: int = 2_000, max_messages: int = 40) -> None:
        self.max_tokens = max_tokens
        self.max_messages = max_messages
        self._messages: list[Message] = []

    def add(self, message: Message) -> None:
        self._messages.append(message)
        self.trim()

    def extend(self, messages: list[Message]) -> None:
        self._messages.extend(messages)
        self.trim()

    def messages(self) -> list[Message]:
        return list(self._messages)

    def clear(self) -> None:
        self._messages.clear()

    def token_count(self) -> int:
        return sum(_message_tokens(message) for message in self._messages)

    def trim(self) -> None:
        """Drop oldest non-system messages until both limits are satisfied."""
        while self._messages and (
            len(self._messages) > self.max_messages or self.token_count() > self.max_tokens
        ):
            index = _first_droppable(self._messages)
            if index is None:
                break
            del self._messages[index]


def _message_tokens(message: Message) -> int:
    total = estimate_tokens(message.content) + 4
    for call in message.tool_calls:
        total += estimate_tokens(call.name) + estimate_tokens(str(call.arguments))
    return total


def _first_droppable(messages: list[Message]) -> int | None:
    for index, message in enumerate(messages):
        if message.role != "system":
            return index
    return None
