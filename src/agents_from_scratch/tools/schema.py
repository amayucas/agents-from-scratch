"""Build JSON Schema objects from Python type hints."""

from __future__ import annotations

import inspect
import types
from collections.abc import Callable
from typing import Any, Union, get_args, get_origin, get_type_hints


def schema_from_callable(fn: Callable[..., Any]) -> dict[str, Any]:
    """Return a JSON Schema object for ``fn`` parameters (excluding ``self``)."""
    signature = inspect.signature(fn)
    hints = get_type_hints(fn)
    properties: dict[str, Any] = {}
    required: list[str] = []

    for name, parameter in signature.parameters.items():
        if name in {"self", "cls"}:
            continue
        if parameter.kind in {
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        }:
            continue
        annotation = hints.get(name, parameter.annotation)
        properties[name] = annotation_to_schema(annotation)
        if parameter.default is inspect.Parameter.empty:
            required.append(name)
        else:
            properties[name] = {**properties[name], "default": parameter.default}

    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        schema["required"] = required
    return schema


def annotation_to_schema(annotation: Any) -> dict[str, Any]:
    """Map a Python annotation to a small JSON Schema fragment."""
    if annotation is inspect.Parameter.empty or annotation is Any:
        return {}

    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is Union or origin is types.UnionType:
        non_none = [arg for arg in args if arg is not type(None)]
        if len(non_none) == 1 and len(non_none) != len(args):
            inner = annotation_to_schema(non_none[0])
            return {"anyOf": [inner, {"type": "null"}]}
        return {"anyOf": [annotation_to_schema(arg) for arg in args]}

    if origin is list:
        item = annotation_to_schema(args[0]) if args else {}
        return {"type": "array", "items": item}

    if origin is dict:
        value = annotation_to_schema(args[1]) if len(args) == 2 else {}
        return {"type": "object", "additionalProperties": value}

    mapping: dict[Any, dict[str, Any]] = {
        str: {"type": "string"},
        int: {"type": "integer"},
        float: {"type": "number"},
        bool: {"type": "boolean"},
        list: {"type": "array"},
        dict: {"type": "object"},
    }
    if annotation in mapping:
        return mapping[annotation]
    return {"type": "string"}
