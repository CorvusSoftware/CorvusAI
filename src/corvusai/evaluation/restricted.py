"""Evaluate a tiny integer-expression subset without executing generated Python."""

from __future__ import annotations

import ast
import operator

MAX_SOURCE = 512
MAX_NODES = 64
MAX_INTEGER = 1_000_000_000

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_COMPARISONS = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


def _bounded(value: int) -> int:
    if type(value) is not int or abs(value) > MAX_INTEGER:
        raise ValueError("Integer outside supported range")
    return value


def _validate(node: ast.AST) -> None:
    match node:
        case ast.Constant(value=value) if type(value) is int:
            _bounded(value)
        case ast.Name(id="x", ctx=ast.Load()):
            return
        case ast.UnaryOp(op=ast.UAdd() | ast.USub(), operand=operand):
            _validate(operand)
        case ast.BinOp(left=left, op=op, right=right) if type(op) in _BINARY:
            _validate(left)
            _validate(right)
        case ast.IfExp(test=test, body=body, orelse=orelse):
            if (not isinstance(test, ast.Compare) or len(test.ops) != 1
                    or len(test.comparators) != 1 or type(test.ops[0]) not in _COMPARISONS):
                raise ValueError("Unsupported conditional test")
            _validate(test.left)
            _validate(test.comparators[0])
            _validate(body)
            _validate(orelse)
        case _:
            raise ValueError("Unsupported expression")


def parse_expression(source: str) -> ast.expr:
    """Parse and validate the entire expression, including untaken branches."""
    if len(source) > MAX_SOURCE or not source.strip():
        raise ValueError("Empty or oversized expression")
    try:
        tree = ast.parse(source.strip(), mode="eval")
    except (SyntaxError, RecursionError, ValueError) as exc:
        raise ValueError("Invalid expression syntax") from exc
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise ValueError("Expression has too many AST nodes")
    _validate(tree.body)
    return tree.body


def _interpret(node: ast.expr, x: int) -> int:
    match node:
        case ast.Constant(value=value):
            return _bounded(value)
        case ast.Name(id="x"):
            return x
        case ast.UnaryOp(op=op, operand=operand):
            value = _interpret(operand, x)
            return _bounded(-value if isinstance(op, ast.USub) else value)
        case ast.BinOp(left=left, op=op, right=right):
            return _bounded(_BINARY[type(op)](_interpret(left, x), _interpret(right, x)))
        case ast.IfExp(test=ast.Compare(left=left, ops=[op], comparators=[right]),
                       body=body, orelse=orelse):
            condition = _COMPARISONS[type(op)](_interpret(left, x), _interpret(right, x))
            return _interpret(body if condition else orelse, x)
        case _:
            raise ValueError("Unsupported expression")


def check_expression(source: str, cases: list[tuple[int, int]]) -> dict[str, object]:
    """Score only the allowlisted subset; no eval, exec, imports or subprocesses."""
    if not cases:
        raise ValueError("At least one test case is required")
    try:
        expression = parse_expression(source)
    except ValueError:
        return {"supported": False, "cases_passed": 0, "cases": len(cases), "correct": False}
    passed = 0
    for argument, expected in cases:
        try:
            actual = _interpret(expression, _bounded(argument))
        except (ValueError, ArithmeticError):
            continue
        if actual == expected:
            passed += 1
    return {"supported": True, "cases_passed": passed, "cases": len(cases),
            "correct": passed == len(cases)}
