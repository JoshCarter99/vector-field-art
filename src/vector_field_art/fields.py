"""A bounded numerical expression language; no Python evaluation is used."""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable

import numpy as np

MAX_EXPRESSION_LENGTH = 500
MAX_AST_NODES = 160
MAX_AST_DEPTH = 24
MAX_SAMPLES = 5000
MAX_VALUE = 1_000_000.0
MAX_EXPONENT = 16.0

FUNCTIONS = {
    "sin": (np.sin, 1),
    "cos": (np.cos, 1),
    "tan": (np.tan, 1),
    "sqrt": (np.sqrt, 1),
    "exp": (np.exp, 1),
    "log": (np.log, 1),
    "abs": (np.abs, 1),
    "minimum": (np.minimum, 2),
    "maximum": (np.maximum, 2),
}
OPERATORS: dict[type[ast.operator], Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: np.power,
}


class FieldExpressionError(ValueError):
    """Invalid syntax or values, with affected flattened sample indices."""

    def __init__(self, message: str, indices: tuple[int, ...] = ()) -> None:
        super().__init__(message)
        self.indices = indices


def evaluate_expression(
    expr: str, x: np.ndarray, y: np.ndarray, *, aspect: float = 1.0
) -> np.ndarray:
    """Evaluate allowed arithmetic over broadcast-compatible finite coordinates.

    Aspect is the board width divided by its height. Constants broadcast to
    the coordinate shape. Resource limits also apply to
    intermediate values, so cancellation cannot hide a numerical overflow.
    """
    if not isinstance(expr, str) or not expr.strip():
        raise FieldExpressionError("Enter a nonempty field expression.")
    if len(expr) > MAX_EXPRESSION_LENGTH:
        raise FieldExpressionError(
            f"Expressions are limited to {MAX_EXPRESSION_LENGTH} characters."
        )
    try:
        xs, ys = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    except (TypeError, ValueError) as exc:
        raise FieldExpressionError("Field coordinates must be compatible numeric arrays.") from exc
    if xs.size == 0 or xs.size > MAX_SAMPLES:
        raise FieldExpressionError(f"Evaluate between 1 and {MAX_SAMPLES} samples at a time.")
    shape = xs.shape
    names = {"x": xs, "y": ys, "aspect": aspect, "pi": np.pi, "e": np.e}

    def checked(value: object) -> np.ndarray:
        try:
            result = np.broadcast_to(np.asarray(value, dtype=float), shape)
        except (TypeError, ValueError, OverflowError) as exc:
            raise FieldExpressionError(
                "Expression contains an unsupported or oversized number."
            ) from exc
        invalid = ~np.isfinite(result) | (np.abs(result) > MAX_VALUE)
        if np.any(invalid):
            indices = tuple(int(i) for i in np.flatnonzero(invalid))
            raise FieldExpressionError(
                f"Expression produced an undefined value or magnitude above {MAX_VALUE:g}.", indices
            )
        return result

    xs, ys = checked(xs), checked(ys)
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise FieldExpressionError(
            "Invalid expression syntax. Use arithmetic, x, y and approved functions."
        ) from exc
    if sum(1 for _ in ast.walk(tree)) > MAX_AST_NODES:
        raise FieldExpressionError(
            f"Expression is too complex (maximum {MAX_AST_NODES} syntax nodes)."
        )

    def evaluate(node: ast.AST, depth: int = 0) -> np.ndarray:
        if depth > MAX_AST_DEPTH:
            raise FieldExpressionError(f"Expression nesting exceeds {MAX_AST_DEPTH} levels.")
        if isinstance(node, ast.Expression):
            return evaluate(node.body, depth + 1)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return checked(node.value)
        if isinstance(node, ast.Name):
            if node.id in names:
                return checked(names[node.id])
            raise FieldExpressionError(f"Unknown name '{node.id}'. Use x, y, aspect, pi or e.")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand, depth + 1)
            return checked(-value if isinstance(node.op, ast.USub) else value)
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            left, right = evaluate(node.left, depth + 1), evaluate(node.right, depth + 1)
            if isinstance(node.op, ast.Pow) and np.any(np.abs(right) > MAX_EXPONENT):
                raise FieldExpressionError(
                    f"Power exponents must have magnitude at most {MAX_EXPONENT:g}."
                )
            with np.errstate(all="ignore"):
                return checked(OPERATORS[type(node.op)](left, right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id not in FUNCTIONS:
                raise FieldExpressionError(f"Function '{node.func.id}' is not supported.")
            function, arity = FUNCTIONS[node.func.id]
            if node.keywords or len(node.args) != arity:
                raise FieldExpressionError(
                    f"{node.func.id} takes exactly {arity} positional argument(s)."
                )
            args = [evaluate(arg, depth + 1) for arg in node.args]
            with np.errstate(all="ignore"):
                return checked(function(*args))
        raise FieldExpressionError(
            "Unsupported syntax. Use numbers, x, y, +, -, *, /, ** and approved functions."
        )

    return np.array(evaluate(tree), dtype=float, copy=True)
