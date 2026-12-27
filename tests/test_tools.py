from agents_from_scratch.tools.builtin import calculator
from agents_from_scratch.tools.registry import ToolRegistry, tool
from agents_from_scratch.tools.schema import schema_from_callable


@tool
def greet(name: str, excited: bool = False) -> str:
    """Return a short greeting."""
    suffix = "!" if excited else "."
    return f"Hello, {name}{suffix}"


def test_schema_from_callable_marks_required_fields() -> None:
    schema = schema_from_callable(greet)
    assert schema["required"] == ["name"]
    assert schema["properties"]["name"]["type"] == "string"
    assert schema["properties"]["excited"]["type"] == "boolean"


def test_registry_runs_decorated_tool() -> None:
    registry = ToolRegistry([greet])
    assert registry.get("greet").run({"name": "Ada"}) == "Hello, Ada."


def test_calculator_evaluates_arithmetic() -> None:
    registry = ToolRegistry([calculator])
    assert registry.get("calculator").run({"expression": "19 + 23"}) == "42"
    assert "Could not evaluate" in registry.get("calculator").run({"expression": "import os"})
