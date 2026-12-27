from dataclasses import dataclass

import pytest

from agents_from_scratch.agent.core import Agent
from agents_from_scratch.errors import GuardrailError, StepLimitError, StructuredOutputError
from agents_from_scratch.guardrails import Guardrails
from agents_from_scratch.llm.fake import FakeLLM
from agents_from_scratch.memory.conversation import ConversationMemory
from agents_from_scratch.tools.builtin import calculator
from agents_from_scratch.tracing import Tracer


@dataclass
class Summary:
    title: str
    score: float


def test_agent_runs_tool_then_answers() -> None:
    llm = FakeLLM(
        script=[
            FakeLLM.tool_call("calculator", {"expression": "19 + 23"}, call_id="c1"),
            FakeLLM.text("The sum is 42."),
        ]
    )
    agent = Agent(llm, tools=[calculator], tracer=Tracer())
    result = agent.run("What is 19 + 23?")
    assert result.output == "The sum is 42."
    assert result.steps == 2
    assert any(message.role == "tool" and message.content == "42" for message in result.messages)
    assert result.tracer is not None
    assert "tool.run" in result.tracer.report()


def test_agent_returns_tool_errors_to_the_model() -> None:
    llm = FakeLLM(
        script=[
            FakeLLM.tool_call("missing", {}, call_id="c1"),
            FakeLLM.text("I could not find that tool."),
        ]
    )
    result = Agent(llm, tools=[calculator]).run("try a tool")
    tool_messages = [message.content for message in result.messages if message.role == "tool"]
    assert tool_messages
    assert "Unknown tool" in tool_messages[0]
    assert result.output == "I could not find that tool."


def test_agent_step_limit() -> None:
    llm = FakeLLM(
        script=[
            FakeLLM.tool_call("calculator", {"expression": "1+1"}, call_id="c1"),
            FakeLLM.tool_call("calculator", {"expression": "2+2"}, call_id="c2"),
        ],
        fallback=False,
    )
    agent = Agent(llm, tools=[calculator], max_steps=2)
    with pytest.raises(StepLimitError):
        agent.run("keep going")


def test_structured_output() -> None:
    llm = FakeLLM(script=[FakeLLM.json({"title": "Agents", "score": 0.9})])
    result = Agent(llm).run("Summarize", output_type=Summary)
    assert isinstance(result.parsed, Summary)
    assert result.parsed.title == "Agents"
    assert result.parsed.score == 0.9


def test_structured_output_retries_then_fails() -> None:
    llm = FakeLLM(script=["not json", "still not json"], fallback=False)
    with pytest.raises(StructuredOutputError):
        Agent(llm, max_steps=2).run("Summarize", output_type=Summary)


def test_guardrails_reject_empty_input() -> None:
    agent = Agent(FakeLLM(script=["ok"]), guardrails=Guardrails())
    with pytest.raises(GuardrailError):
        agent.run("   ")


def test_conversation_memory_is_reused() -> None:
    memory = ConversationMemory()
    llm = FakeLLM(script=["first", "second"])
    agent = Agent(llm, memory=memory)
    assert agent.run("one").output == "first"
    assert agent.run("two").output == "second"
    roles = [message.role for message in memory.messages()]
    assert roles.count("user") == 2
    assert roles.count("assistant") == 2
