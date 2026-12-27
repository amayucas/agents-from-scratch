"""Small tools used by examples and tests."""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable

from agents_from_scratch.tools.registry import tool

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


@tool
def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression such as ``19 + 23``."""
    try:
        tree = ast.parse(expression, mode="eval")
        value = _eval_arith(tree.body)
    except (SyntaxError, ValueError, ZeroDivisionError, TypeError) as exc:
        return f"Could not evaluate {expression!r}: {exc}"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


@tool
def word_count(text: str) -> str:
    """Count the words in ``text``."""
    return str(len(text.split()))


def _eval_arith(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_arith(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_arith(node.left)
        right = _eval_arith(node.right)
        return _BIN_OPS[type(node.op)](left, right)
    raise ValueError("Only numbers and arithmetic operators are allowed.")
