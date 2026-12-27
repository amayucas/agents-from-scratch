"""OpenAI-compatible HTTP client for OpenAI, xAI, Ollama, and similar servers."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from typing import Any

import httpx

from agents_from_scratch.errors import LLMError
from agents_from_scratch.llm.types import ChatResponse, Message, ToolCall, ToolSpec, Usage


class OpenAICompatibleLLM:
    """Chat-completions client that speaks the OpenAI HTTP API.

    Configure with constructor arguments or environment variables:

    - ``LLM_API_KEY`` (aliases: ``OPENAI_API_KEY``, ``XAI_API_KEY``)
    - ``LLM_BASE_URL`` (alias: ``OPENAI_BASE_URL``), default OpenAI
    - ``LLM_MODEL``, default ``gpt-4o-mini``
    - ``LLM_TIMEOUT`` in seconds, default 60
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else _env_api_key()
        self.base_url = (base_url or _env_base_url()).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL") or "gpt-4o-mini"
        self.timeout = timeout if timeout is not None else float(os.getenv("LLM_TIMEOUT") or 60)
        self._client = client
        self._owns_client = client is None

    @classmethod
    def from_env(cls) -> OpenAICompatibleLLM:
        return cls()

    def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] | None = None,
        temperature: float = 0.0,
        response_schema: dict[str, Any] | None = None,
    ) -> ChatResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [message.to_openai() for message in messages],
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = [spec.to_openai() for spec in tools]
            payload["tool_choice"] = "auto"
        if response_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_output",
                    "schema": response_schema,
                    "strict": False,
                },
            }

        data = self._post("/chat/completions", payload)
        try:
            choice = data["choices"][0]
            raw_message = choice["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected chat completion payload: {data!r}") from exc

        tool_calls = [_parse_tool_call(item) for item in raw_message.get("tool_calls") or []]
        content = raw_message.get("content") or ""
        usage_raw = data.get("usage") or {}
        return ChatResponse(
            message=Message(role="assistant", content=content, tool_calls=tool_calls),
            finish_reason=str(choice.get("finish_reason") or "stop"),
            usage=Usage(
                prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
                completion_tokens=int(usage_raw.get("completion_tokens") or 0),
            ),
            raw=data,
        )

    def embed(self, texts: Sequence[str], *, model: str | None = None) -> list[list[float]]:
        """Call the OpenAI-compatible embeddings endpoint."""
        payload = {"model": model or self.model, "input": list(texts)}
        data = self._post("/embeddings", payload)
        try:
            rows = sorted(data["data"], key=lambda item: int(item["index"]))
            return [list(map(float, row["embedding"])) for row in rows]
        except (KeyError, TypeError, ValueError) as exc:
            raise LLMError(f"Unexpected embeddings payload: {data!r}") from exc

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        client = self._get_client()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        url = f"{self.base_url}{path}"
        try:
            response = client.post(url, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc
        if response.status_code >= 400:
            raise LLMError(
                f"LLM request failed with HTTP {response.status_code}: {response.text[:500]}"
            )
        try:
            data = response.json()
        except json.JSONDecodeError as exc:
            raise LLMError("LLM response was not valid JSON.") from exc
        if not isinstance(data, dict):
            raise LLMError("LLM response JSON must be an object.")
        return data

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self.timeout)
        return self._client


def _parse_tool_call(item: dict[str, Any]) -> ToolCall:
    function = item.get("function") or {}
    raw_args = function.get("arguments") or "{}"
    if isinstance(raw_args, dict):
        arguments = raw_args
    else:
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError as exc:
            raise LLMError(f"Tool arguments were not valid JSON: {raw_args!r}") from exc
        if not isinstance(parsed, dict):
            raise LLMError("Tool arguments must be a JSON object.")
        arguments = parsed
    return ToolCall(
        id=str(item.get("id") or function.get("name") or "call"),
        name=str(function.get("name") or ""),
        arguments=arguments,
    )


def _env_api_key() -> str:
    return os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("XAI_API_KEY") or ""


def _env_base_url() -> str:
    return os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
