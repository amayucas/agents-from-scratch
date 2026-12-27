"""Parse model JSON into dataclasses used as structured outputs."""

from __future__ import annotations

import json
import re
from dataclasses import fields, is_dataclass
from typing import Any, get_args, get_origin, get_type_hints

from agents_from_scratch.errors import StructuredOutputError
from agents_from_scratch.tools.schema import annotation_to_schema

_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def schema_from_dataclass(cls: type[Any]) -> dict[str, Any]:
    """Build a JSON Schema object from a dataclass type."""
    if not is_dataclass(cls):
        raise StructuredOutputError(f"{cls!r} is not a dataclass type.")
    hints = get_type_hints(cls)
    properties: dict[str, Any] = {}
    required: list[str] = []
    for item in fields(cls):
        properties[item.name] = annotation_to_schema(hints.get(item.name, item.type))
        if item.default is item.default_factory:  # both missing => required
            required.append(item.name)
    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        schema["required"] = required
    return schema


def parse_structured(text: str, cls: type[Any]) -> Any:
    """Parse ``text`` as JSON and construct ``cls``."""
    payload = extract_json(text)
    if not isinstance(payload, dict):
        raise StructuredOutputError("Structured output must be a JSON object.")
    return dataclass_from_dict(cls, payload)


def extract_json(text: str) -> Any:
    """Load JSON from a raw model reply, including fenced code blocks."""
    candidate = text.strip()
    fenced = _FENCE.search(candidate)
    if fenced:
        candidate = fenced.group(1).strip()
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise StructuredOutputError(f"No JSON object found in model reply: {text!r}") from None
        try:
            return json.loads(candidate[start : end + 1])
        except json.JSONDecodeError as exc:
            raise StructuredOutputError(f"Invalid JSON in model reply: {text!r}") from exc


def dataclass_from_dict(cls: type[Any], payload: dict[str, Any]) -> Any:
    if not is_dataclass(cls):
        raise StructuredOutputError(f"{cls!r} is not a dataclass type.")
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    missing: list[str] = []
    for item in fields(cls):
        if item.name not in payload:
            if item.default is item.default_factory:
                missing.append(item.name)
            continue
        kwargs[item.name] = _coerce(payload[item.name], hints.get(item.name, item.type))
    if missing:
        raise StructuredOutputError(f"Missing fields for {cls.__name__}: {', '.join(missing)}")
    try:
        return cls(**kwargs)
    except TypeError as exc:
        raise StructuredOutputError(f"Could not construct {cls.__name__}: {exc}") from exc


def _coerce(value: Any, annotation: Any) -> Any:
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is list and args:
        if not isinstance(value, list):
            raise StructuredOutputError(f"Expected a list, got {type(value).__name__}")
        return [_coerce(item, args[0]) for item in value]
    if isinstance(annotation, type) and is_dataclass(annotation) and isinstance(value, dict):
        return dataclass_from_dict(annotation, value)
    if annotation is float and isinstance(value, int):
        return float(value)
    return value
