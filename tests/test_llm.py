from __future__ import annotations

import json

import httpx
import pytest

from agents_from_scratch.errors import LLMError
from agents_from_scratch.llm.fake import FakeLLM
from agents_from_scratch.llm.openai_compat import OpenAICompatibleLLM
from agents_from_scratch.llm.types import Message, ToolSpec


def test_fake_llm_plays_script_in_order() -> None:
    llm = FakeLLM(
        script=[
            FakeLLM.tool_call("calculator", {"expression": "1+1"}, call_id="c1"),
            FakeLLM.text("2"),
        ]
    )
    first = llm.complete([Message(role="user", content="add")])
    assert first.finish_reason == "tool_calls"
    assert first.message.tool_calls[0].name == "calculator"
    second = llm.complete(
        [
            Message(role="user", content="add"),
            first.message,
            Message(role="tool", content="2", tool_call_id="c1", name="calculator"),
        ]
    )
    assert second.message.content == "2"
    assert len(llm.calls) == 2


def test_fake_llm_fallback_is_deterministic() -> None:
    llm = FakeLLM()
    messages = [Message(role="user", content="hello")]
    assert llm.complete(messages).message.content == llm.complete(messages).message.content


def test_fake_llm_exhausted_script_without_fallback() -> None:
    llm = FakeLLM(script=["only"], fallback=False)
    llm.complete([Message(role="user", content="x")])
    with pytest.raises(LLMError):
        llm.complete([Message(role="user", content="y")])


def test_openai_compatible_client_parses_tool_calls() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        assert payload["model"] == "demo"
        assert payload["tools"][0]["function"]["name"] == "calculator"
        body = {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "calculator",
                                    "arguments": '{"expression": "2+2"}',
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 9, "completion_tokens": 4},
        }
        return httpx.Response(200, json=body)

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport)
    llm = OpenAICompatibleLLM(
        api_key="test",
        base_url="https://example.test/v1",
        model="demo",
        client=client,
    )
    response = llm.complete(
        [Message(role="user", content="what is 2+2?")],
        tools=[
            ToolSpec(
                name="calculator",
                description="math",
                parameters={"type": "object", "properties": {}},
            )
        ],
    )
    assert response.message.tool_calls[0].arguments == {"expression": "2+2"}
    assert response.usage.total_tokens == 13


def test_openai_compatible_client_raises_on_http_error() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(500, text="nope"))
    llm = OpenAICompatibleLLM(
        api_key="test",
        base_url="https://example.test/v1",
        model="demo",
        client=httpx.Client(transport=transport),
    )
    with pytest.raises(LLMError, match="HTTP 500"):
        llm.complete([Message(role="user", content="hi")])
