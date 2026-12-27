from dataclasses import dataclass

import pytest

from agents_from_scratch.errors import StructuredOutputError
from agents_from_scratch.structured import parse_structured, schema_from_dataclass


@dataclass
class Item:
    name: str
    tags: list[str]


def test_parse_structured_from_fenced_json() -> None:
    text = '```json\n{"name": "rag", "tags": ["search"]}\n```'
    item = parse_structured(text, Item)
    assert item == Item(name="rag", tags=["search"])


def test_schema_from_dataclass_lists_required_fields() -> None:
    schema = schema_from_dataclass(Item)
    assert schema["required"] == ["name", "tags"]
    assert schema["properties"]["tags"]["type"] == "array"


def test_parse_structured_rejects_missing_fields() -> None:
    with pytest.raises(StructuredOutputError):
        parse_structured('{"name": "rag"}', Item)
