"""The agent loop: model call, tool execution, structured output, stop."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from agents_from_scratch.agent.result import AgentResult
from agents_from_scratch.errors import (
    AgentError,
    LLMError,
    StepLimitError,
    StructuredOutputError,
    ToolError,
)
from agents_from_scratch.guardrails import Guardrails
from agents_from_scratch.llm.base import LLM
from agents_from_scratch.llm.types import Message, ToolCall, Usage
from agents_from_scratch.memory.conversation import ConversationMemory
from agents_from_scratch.memory.longterm import LongTermMemory
from agents_from_scratch.structured import parse_structured, schema_from_dataclass
from agents_from_scratch.tools.registry import Tool, ToolRegistry
from agents_from_scratch.tracing import Tracer

DEFAULT_SYSTEM = (
    "You are a helpful assistant. Use tools when they improve the answer. "
    "When you have enough information, reply to the user directly."
)


class Agent:
    """A single agent that loops until the model stops calling tools.

    Each iteration:
    1. Send the transcript (and tool schemas) to the LLM.
    2. If the model requested tools, run them and append the results.
    3. If the model returned text, optionally parse structured output and stop.

    Tool failures are written back as tool messages so the model can recover.
    The loop raises ``StepLimitError`` if it cannot finish in ``max_steps``.
    """

    def __init__(
        self,
        llm: LLM,
        *,
        name: str = "agent",
        system_prompt: str = DEFAULT_SYSTEM,
        tools: Sequence[Tool | Callable[..., Any]] | None = None,
        max_steps: int = 8,
        memory: ConversationMemory | None = None,
        long_term_memory: LongTermMemory | None = None,
        long_term_k: int = 3,
        tracer: Tracer | None = None,
        guardrails: Guardrails | None = None,
        temperature: float = 0.0,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1.")
        self.llm = llm
        self.name = name
        self.system_prompt = system_prompt
        self.registry = ToolRegistry(tools)
        self.max_steps = max_steps
        self.memory = memory
        self.long_term_memory = long_term_memory
        self.long_term_k = long_term_k
        self.tracer = tracer
        self.guardrails = guardrails
        self.temperature = temperature

    def add_tool(self, item: Tool | Callable[..., Any]) -> Tool:
        return self.registry.add(item)

    def run(self, user_input: str, *, output_type: type[Any] | None = None) -> AgentResult:
        text = self.guardrails.check_input(user_input) if self.guardrails else user_input
        transcript = self._start_transcript(text, output_type=output_type)
        usage = Usage()
        schema = schema_from_dataclass(output_type) if output_type is not None else None
        tracer = self.tracer

        for step in range(1, self.max_steps + 1):
            response = self._complete(transcript, schema=schema, step=step)
            usage.prompt_tokens += response.usage.prompt_tokens
            usage.completion_tokens += response.usage.completion_tokens
            assistant = response.message
            transcript.append(assistant)
            if self.memory is not None:
                self.memory.add(assistant)

            if assistant.tool_calls:
                for call in assistant.tool_calls:
                    tool_message = self._run_tool(call, step=step)
                    transcript.append(tool_message)
                    if self.memory is not None:
                        self.memory.add(tool_message)
                continue

            output = assistant.content
            if self.guardrails is not None:
                output = self.guardrails.check_output(output)

            parsed = None
            if output_type is not None:
                parsed = self._parse_or_retry(
                    output,
                    output_type=output_type,
                    transcript=transcript,
                    schema=schema,
                    usage=usage,
                    step=step,
                )
                output = assistant.content if parsed is None else _stringify(parsed)

            if tracer is not None:
                tracer.event("agent.finish", agent=self.name, steps=step)

            return AgentResult(
                output=output if parsed is None else _stringify(parsed),
                parsed=parsed,
                messages=list(transcript),
                steps=step,
                usage=usage,
                tracer=tracer,
            )

        raise StepLimitError(
            f"Agent {self.name!r} reached max_steps={self.max_steps} without a final answer."
        )

    def _start_transcript(self, user_input: str, *, output_type: type[Any] | None) -> list[Message]:
        system = self.system_prompt
        if output_type is not None:
            system += (
                "\nReply with a single JSON object that matches the requested schema. "
                "Do not wrap the JSON in markdown."
            )
        recalled = self._recall(user_input)
        if recalled:
            system += "\n\nRelevant long-term memories:\n" + recalled

        if self.memory is not None:
            if not any(message.role == "system" for message in self.memory.messages()):
                self.memory.add(Message(role="system", content=system))
            self.memory.add(Message(role="user", content=user_input))
            return self.memory.messages()

        return [
            Message(role="system", content=system),
            Message(role="user", content=user_input),
        ]

    def _recall(self, query: str) -> str:
        if self.long_term_memory is None:
            return ""
        hits = self.long_term_memory.search(query, k=self.long_term_k)
        lines = [f"- {item.content}" for item in hits if item.score > 0]
        return "\n".join(lines)

    def _complete(
        self,
        transcript: list[Message],
        *,
        schema: dict[str, Any] | None,
        step: int,
    ) -> Any:
        tools = self.registry.specs() or None
        tracer = self.tracer
        try:
            if tracer is None:
                return self.llm.complete(
                    transcript,
                    tools=tools,
                    temperature=self.temperature,
                    response_schema=schema,
                )
            with tracer.span("llm.complete", agent=self.name, step=step):
                return self.llm.complete(
                    transcript,
                    tools=tools,
                    temperature=self.temperature,
                    response_schema=schema,
                )
        except LLMError:
            raise
        except Exception as exc:
            raise AgentError(f"LLM call failed: {exc}") from exc

    def _run_tool(self, call: ToolCall, *, step: int) -> Message:
        tracer = self.tracer
        try:
            if tracer is None:
                result = self.registry.get(call.name).run(call.arguments)
            else:
                with tracer.span("tool.run", agent=self.name, tool=call.name, step=step):
                    result = self.registry.get(call.name).run(call.arguments)
        except ToolError as exc:
            result = f"Error: {exc}"
        return Message(
            role="tool",
            content=result,
            tool_call_id=call.id,
            name=call.name,
        )

    def _parse_or_retry(
        self,
        output: str,
        *,
        output_type: type[Any],
        transcript: list[Message],
        schema: dict[str, Any] | None,
        usage: Usage,
        step: int,
    ) -> Any:
        try:
            return parse_structured(output, output_type)
        except StructuredOutputError as first_error:
            if step >= self.max_steps:
                raise
            repair = Message(
                role="user",
                content=(
                    "The previous reply was not valid JSON for the required schema. "
                    f"Parser error: {first_error}. Reply again with JSON only."
                ),
            )
            transcript.append(repair)
            response = self._complete(transcript, schema=schema, step=step)
            usage.prompt_tokens += response.usage.prompt_tokens
            usage.completion_tokens += response.usage.completion_tokens
            transcript.append(response.message)
            try:
                return parse_structured(response.message.content, output_type)
            except StructuredOutputError as exc:
                raise StructuredOutputError(
                    f"Could not parse structured output from agent {self.name!r}."
                ) from exc


def _stringify(value: Any) -> str:
    if hasattr(value, "__dict__"):
        return str(value)
    return str(value)
