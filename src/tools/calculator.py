"""
Safe arithmetic calculator for the agent toolkit.

Why a dedicated tool instead of letting the model do mental math: LLMs
are bad at arithmetic past a couple of digits and silently confident
when they're wrong. A 17-digit multiplication or a compound interest
calculation should not be vibes — push it through a deterministic
evaluator and let the model reason about the *result*, not produce it.

We parse the input with `ast` and walk the tree manually instead of
using `eval()`. `eval` on model-generated strings is a known foot-gun
even with restricted globals — attribute access (`().__class__...`)
and similar tricks can break out. AST walking lets us hard-whitelist
exactly the nodes and names we accept, and reject everything else.

Failure modes are returned as a `CalculatorError` variant rather than
raised. Tools must NEVER raise (see `test_tools_error_paths.py`):
raising — especially `ModelRetry` — exhausts pydantic_ai's per-tool
retry budget and then escalates to `UnexpectedModelBehavior`, which
aborts the whole graph run. The model can read a structured error
back and either fix its expression or give up gracefully.

Supported:
  - Arithmetic: + - * / // % **
  - Unary +/-
  - Comparison and logical ops are intentionally NOT supported — this
    is a calculator, not a Python sandbox.
  - Functions: math module (sin, cos, sqrt, log, log10, exp, floor,
    ceil, factorial, pow, ...) plus min/max/abs/round/sum.
  - Constants: pi, e, tau, inf.

No new dependencies. No imports from stdlib beyond `ast` and `math`.
"""

from __future__ import annotations

import ast
import math
import operator
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

# Whitelist of identifiers the expression may reference. Anything else
# (attribute access, unknown name, lambda, etc.) is rejected before
# evaluation.
_ALLOWED_NAMES: dict[str, Any] = {
    # constants
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
    "inf": math.inf,
    # math functions worth exposing
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
    "factorial": math.factorial,
    "gcd": math.gcd,
    "lcm": math.lcm,
    "pow": math.pow,
    "hypot": math.hypot,
    "degrees": math.degrees,
    "radians": math.radians,
    # builtins that fit a calculator
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
}

# Binary operators we allow. Each maps the AST node class to the
# corresponding callable.
_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

# Cap factorial input to avoid trivial DoS — `factorial(10**8)` would
# burn CPU and memory for no good reason.
_FACTORIAL_LIMIT = 1000

# Cap the exponent on `**` and `pow()` for the same reason. Python's
# bigint exponentiation has no built-in size limit, so `2 ** 10000000`
# will happily allocate a multi-million-digit integer and block the
# worker. 10_000 covers any realistic calculation while keeping the
# worst case bounded (`(2**10000).bit_length() == 10001`).
_POW_EXPONENT_LIMIT = 10_000


class _RejectExpression(Exception):
    """Internal-only signal raised by `_eval` to bail out of evaluation.

    Caught at the boundary in `calculate()` and converted into a
    `CalculatorError` response. Never escapes this module.
    """


def _check_pow_exponent(exponent: Any) -> None:
    """Reject exponents that would explode CPU/memory.

    Python's bigint `**` has no size cap; `2 ** 10**8` will gladly try
    to materialise an integer with 30 million digits and block the
    worker thread for minutes. Cap the absolute value at
    `_POW_EXPONENT_LIMIT` to keep the worst case bounded.

    Floats overflow to `inf` quickly enough that they're self-limiting,
    but we cap them too for consistency — there's no realistic
    calculator use case for `1.0 ** 10**12`.
    """
    if not isinstance(exponent, (int, float)):
        return
    if abs(exponent) > _POW_EXPONENT_LIMIT:
        raise _RejectExpression(
            f"Exponent too large (max {_POW_EXPONENT_LIMIT})"
        )


def _eval(node: ast.AST) -> Any:
    """Recursively evaluate a whitelisted AST node.

    Each `_eval` call handles exactly one node kind. Anything not
    explicitly listed falls through to the final `raise`, which keeps
    the surface area tight: adding a new node type is a deliberate
    decision, not an accident."""
    # Numeric literal: 1, 1.5, etc.
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value

    # Bare identifier — must be in the whitelist (e.g. `pi`).
    if isinstance(node, ast.Name):
        if node.id not in _ALLOWED_NAMES:
            raise _RejectExpression(f"Unknown name: {node.id}")
        return _ALLOWED_NAMES[node.id]

    # Unary +x / -x.
    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise _RejectExpression(
                f"Unsupported unary operator: {type(node.op).__name__}"
            )
        return op(_eval(node.operand))

    # Binary x <op> y.
    if isinstance(node, ast.BinOp):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise _RejectExpression(
                f"Unsupported operator: {type(node.op).__name__}"
            )
        left = _eval(node.left)
        right = _eval(node.right)
        # Bound exponentiation: `2 ** 10000000` would build a
        # multi-million-digit integer and block the worker.
        if isinstance(node.op, ast.Pow):
            _check_pow_exponent(right)
        return op(left, right)

    # Function call — name must be whitelisted, no kwargs/starargs.
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise _RejectExpression("Only direct function calls are allowed")
        if node.keywords:
            raise _RejectExpression("Keyword arguments are not allowed")
        if node.func.id not in _ALLOWED_NAMES:
            raise _RejectExpression(f"Unknown function: {node.func.id}")
        func = _ALLOWED_NAMES[node.func.id]
        if not callable(func):
            raise _RejectExpression(f"{node.func.id} is not callable")
        args = [_eval(a) for a in node.args]
        # Cheap guard against `factorial(10**9)` and similar.
        if node.func.id == "factorial":
            if args and isinstance(args[0], (int, float)) and args[0] > _FACTORIAL_LIMIT:
                raise _RejectExpression(
                    f"factorial argument too large (max {_FACTORIAL_LIMIT})"
                )
        # `pow(base, exp)` mirrors `base ** exp` — bound it the same way.
        if node.func.id == "pow" and len(args) >= 2:
            _check_pow_exponent(args[1])
        return func(*args)

    # Tuple — needed so things like sum((1, 2, 3)) and min(1, 2, 3) work
    # naturally; we already restrict the contents recursively.
    if isinstance(node, ast.Tuple):
        return tuple(_eval(elt) for elt in node.elts)

    # List — same reasoning as tuple.
    if isinstance(node, ast.List):
        return [_eval(elt) for elt in node.elts]

    raise _RejectExpression(
        f"Unsupported expression element: {type(node).__name__}"
    )


class CalculatorSuccess(BaseModel):
    """Successful evaluation. The agent should use `result` verbatim."""

    success: Literal[True] = True
    expression: str
    """Echo of the input so the model can reference it."""
    result: str
    """Numeric result formatted as a string. Integers stay integers."""


class CalculatorError(BaseModel):
    """Evaluation failed. The agent can either fix the expression and
    call again, or fall back to mental math / asking the user."""

    success: Literal[False] = False
    error: str
    """Short machine-friendly tag (e.g. 'Invalid expression')."""
    message: str
    """Human-readable explanation the model can paraphrase or act on."""
    expression: str
    """The expression the caller passed in, for context."""


def calculate(
    expression: Annotated[
        str,
        Field(
            description=(
                "A Python-style math expression. Supports +, -, *, /, //, %, "
                "**, parentheses, math module functions (sin, cos, sqrt, log, "
                "log10, exp, floor, ceil, factorial, gcd, hypot, ...), and "
                "min/max/abs/round/sum. Constants pi, e, tau, inf are "
                "available. Examples: '2 + 2', 'sqrt(2) ** 2', "
                "'log(1000, 10)', 'factorial(10) / factorial(8)'."
            )
        ),
    ],
) -> CalculatorSuccess | CalculatorError:
    """Evaluate an arithmetic / math expression deterministically.

    Returns a structured success / error variant — the tool never
    raises, so the agent can react to bad inputs (typos, unsupported
    functions, division by zero) by issuing a corrected call rather
    than aborting the whole run.
    """
    if not expression or not expression.strip():
        return CalculatorError(
            error="Empty expression",
            message="The expression was empty. Pass a math expression like '2 + 2'.",
            expression=expression,
        )

    # Strip surrounding whitespace before parsing — `ast.parse` in
    # `mode="eval"` treats leading whitespace as indentation and fails
    # with a useless "unexpected indent" error.
    cleaned = expression.strip()

    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        return CalculatorError(
            error="Invalid syntax",
            message=(
                f"Could not parse expression: {exc.msg}. "
                "Re-check parentheses, operators, and function names."
            ),
            expression=expression,
        )

    try:
        result = _eval(tree.body)
    except _RejectExpression as exc:
        return CalculatorError(
            error="Disallowed expression",
            message=(
                f"{exc}. This calculator only supports arithmetic and the "
                "whitelisted math functions; no attribute access, lambdas, "
                "comparisons, or assignments."
            ),
            expression=expression,
        )
    except ZeroDivisionError:
        return CalculatorError(
            error="Division by zero",
            message=(
                "The expression divides by zero. If the divisor depends on a "
                "variable, guard against zero before calling the calculator."
            ),
            expression=expression,
        )
    except OverflowError as exc:
        return CalculatorError(
            error="Math overflow",
            message=str(exc),
            expression=expression,
        )
    except ValueError as exc:
        # Math domain errors from the math module surface as ValueError
        # ("math domain error", "math range error"). Forward verbatim.
        return CalculatorError(
            error="Math domain error",
            message=str(exc),
            expression=expression,
        )

    return CalculatorSuccess(expression=expression, result=str(result))
