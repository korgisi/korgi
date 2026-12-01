"""
Tests for the safe arithmetic calculator tool.

Three contracts to lock down:

1. Happy path — the calculator returns the right number for whatever
   the model throws at it (basic arithmetic, math module functions,
   nested calls, collections inside reducers like sum/min/max).

2. Error path — bad input returns a `CalculatorError` variant, never
   raises. This is the same contract enforced for every other tool in
   `test_tools_error_paths.py`: tools that raise blow up the workflow,
   tools that return errors let the agent retry or recover.

3. Security path — anything outside the whitelist is rejected as a
   `CalculatorError`, not evaluated. If this slips, an LLM can make
   the tool execute arbitrary Python.

Tests are grouped by intent so a regression flips a clearly-named
test, not a buried assertion.
"""

from __future__ import annotations

import math
import unittest

from src.tools.calculator import (
    CalculatorError,
    CalculatorSuccess,
    calculate,
)


def _ok(expression: str) -> str:
    """Evaluate, assert success, return the formatted result string."""
    out = calculate(expression)
    if not isinstance(out, CalculatorSuccess):
        raise AssertionError(
            f"Expected CalculatorSuccess for {expression!r}, got {out!r}"
        )
    return out.result


def _err(expression: str) -> CalculatorError:
    """Evaluate, assert error, return the error variant."""
    out = calculate(expression)
    if not isinstance(out, CalculatorError):
        raise AssertionError(
            f"Expected CalculatorError for {expression!r}, got {out!r}"
        )
    return out


class TestCalculatorHappyPath(unittest.TestCase):
    """Expressions the agent will plausibly send."""

    def test_basic_arithmetic(self) -> None:
        self.assertEqual(_ok("2 + 2"), "4")
        self.assertEqual(_ok("10 - 7"), "3")
        self.assertEqual(_ok("3 * 4"), "12")
        self.assertEqual(_ok("12 / 4"), "3.0")
        self.assertEqual(_ok("10 // 3"), "3")
        self.assertEqual(_ok("10 % 3"), "1")
        self.assertEqual(_ok("2 ** 10"), "1024")

    def test_unary_operators(self) -> None:
        self.assertEqual(_ok("-5"), "-5")
        self.assertEqual(_ok("+5"), "5")
        self.assertEqual(_ok("--5"), "5")

    def test_precedence_and_parentheses(self) -> None:
        self.assertEqual(_ok("1 + 2 * 3"), "7")
        self.assertEqual(_ok("(1 + 2) * 3"), "9")
        self.assertEqual(_ok("(1 + 2) * 3 - 4 / 2"), "7.0")

    def test_constants(self) -> None:
        self.assertEqual(_ok("pi"), str(math.pi))
        self.assertEqual(_ok("e"), str(math.e))
        self.assertEqual(_ok("tau"), str(math.tau))

    def test_math_functions(self) -> None:
        self.assertEqual(_ok("sqrt(16)"), "4.0")
        self.assertEqual(_ok("log(1000, 10)"), str(math.log(1000, 10)))
        self.assertAlmostEqual(float(_ok("log10(100)")), 2.0)
        self.assertEqual(_ok("exp(0)"), "1.0")

    def test_factorial_and_gcd(self) -> None:
        self.assertEqual(_ok("factorial(5)"), "120")
        self.assertEqual(_ok("gcd(12, 8)"), "4")
        self.assertEqual(_ok("factorial(10) / factorial(8)"), "90.0")

    def test_builtins(self) -> None:
        self.assertEqual(_ok("abs(-7)"), "7")
        self.assertEqual(_ok("round(3.14159, 2)"), "3.14")
        self.assertEqual(_ok("min(3, 4, 5)"), "3")
        self.assertEqual(_ok("max(3, 4, 5)"), "5")
        self.assertEqual(_ok("sum([1, 2, 3, 4, 5])"), "15")

    def test_hypot(self) -> None:
        self.assertEqual(_ok("hypot(3, 4)"), "5.0")

    def test_sqrt_of_two_squared_is_close_to_two(self) -> None:
        self.assertAlmostEqual(float(_ok("sqrt(2) ** 2")), 2.0, places=10)

    def test_whitespace_is_tolerated(self) -> None:
        self.assertEqual(_ok("  2 + 2  "), "4")
        self.assertEqual(_ok("\n2 + 2\n"), "4")

    def test_success_echoes_expression(self) -> None:
        # The success variant should round-trip the original expression
        # so the model can quote it back without re-deriving it.
        out = calculate("2 + 2")
        self.assertIsInstance(out, CalculatorSuccess)
        assert isinstance(out, CalculatorSuccess)  # narrow for type checker
        self.assertEqual(out.expression, "2 + 2")
        self.assertEqual(out.result, "4")


class TestCalculatorErrorPath(unittest.TestCase):
    """Inputs that should return a `CalculatorError` (never raise).

    Every assertion checks BOTH the variant type and the `error` tag so
    a regression that swaps one error type for another fails loudly.
    """

    def test_empty_input(self) -> None:
        err = _err("")
        self.assertEqual(err.error, "Empty expression")
        self.assertEqual(err.expression, "")

        err = _err("   ")
        self.assertEqual(err.error, "Empty expression")

    def test_division_by_zero(self) -> None:
        err = _err("1 / 0")
        self.assertEqual(err.error, "Division by zero")
        self.assertIn("zero", err.message.lower())
        self.assertEqual(err.expression, "1 / 0")

    def test_syntax_error(self) -> None:
        err = _err("1 +")
        self.assertEqual(err.error, "Invalid syntax")
        # Message should be actionable, not a Python traceback.
        self.assertIn("parse", err.message.lower())

    def test_math_domain_error_surfaces(self) -> None:
        err = _err("log(-1)")
        self.assertEqual(err.error, "Math domain error")
        self.assertIn("math domain", err.message.lower())


class TestCalculatorSecurityPath(unittest.TestCase):
    """The whitelist must reject anything that isn't a math expression.

    These are the cases that matter: an LLM could be coaxed (or just
    confused) into emitting one of these strings. The calculator
    should refuse before evaluating, not after.
    """

    def test_unknown_function_rejected(self) -> None:
        err = _err("foo(1)")
        self.assertEqual(err.error, "Disallowed expression")
        self.assertIn("unknown function", err.message.lower())

    def test_unknown_name_rejected(self) -> None:
        err = _err("bar")
        self.assertEqual(err.error, "Disallowed expression")
        self.assertIn("unknown name", err.message.lower())

    def test_dunder_import_rejected(self) -> None:
        # The classic `eval` exploit. Must be refused, not executed.
        err = _err('__import__("os")')
        self.assertEqual(err.error, "Disallowed expression")

    def test_attribute_access_rejected(self) -> None:
        # Another `eval`-style breakout vector — reach into `object`'s
        # subclasses through attribute access.
        err = _err("(1).__class__")
        self.assertEqual(err.error, "Disallowed expression")
        self.assertIn("unsupported", err.message.lower())

    def test_lambda_rejected(self) -> None:
        err = _err("lambda x: x")
        self.assertEqual(err.error, "Disallowed expression")

    def test_comparison_rejected(self) -> None:
        err = _err("1 == 2")
        self.assertEqual(err.error, "Disallowed expression")

    def test_assignment_rejected(self) -> None:
        # `mode='eval'` rejects assignments at parse time as a syntax
        # error — that's still a CalculatorError, just under a
        # different tag. Either is fine; what matters is that it
        # doesn't raise and doesn't execute.
        err = _err("x = 5")
        self.assertIn(err.error, {"Invalid syntax", "Disallowed expression"})

    def test_keyword_arguments_rejected(self) -> None:
        # Even on a whitelisted function — kwargs add surface we don't
        # need.
        err = _err("round(3.14, ndigits=2)")
        self.assertEqual(err.error, "Disallowed expression")
        self.assertIn("keyword", err.message.lower())

    def test_factorial_input_capped(self) -> None:
        # `factorial(10**8)` would burn CPU and memory — the cap stops
        # that before the `math.factorial` call.
        err = _err("factorial(10000)")
        self.assertEqual(err.error, "Disallowed expression")
        self.assertIn("too large", err.message.lower())

    def test_pow_exponent_capped(self) -> None:
        # `2 ** 10000000` would allocate a multi-million-digit int and
        # block the worker. The cap rejects it before evaluation.
        err = _err("2 ** 10000000")
        self.assertEqual(err.error, "Disallowed expression")
        self.assertIn("exponent", err.message.lower())

    def test_nested_pow_exponent_capped(self) -> None:
        # `10 ** 10 ** 10` evaluates right-to-left: the inner result
        # (10**10 = 10_000_000_000) becomes the outer exponent, well
        # past the cap.
        err = _err("10 ** 10 ** 10")
        self.assertEqual(err.error, "Disallowed expression")
        self.assertIn("exponent", err.message.lower())

    def test_pow_function_exponent_capped(self) -> None:
        # `pow(base, exp)` mirrors `**` and gets the same cap.
        err = _err("pow(2, 10000000)")
        self.assertEqual(err.error, "Disallowed expression")
        self.assertIn("exponent", err.message.lower())

    def test_pow_within_limit_works(self) -> None:
        # Sanity: a normal exponent still evaluates.
        self.assertEqual(_ok("2 ** 16"), "65536")


class TestCalculatorNeverRaises(unittest.TestCase):
    """Belt-and-braces: every input we can think of returns a value,
    no exceptions escape. This locks in the tool error contract.
    """

    def test_a_battery_of_inputs_never_raises(self) -> None:
        inputs = [
            # happy
            "1 + 1",
            "sqrt(2)",
            # syntax
            "(",
            "1 +",
            "**",
            # disallowed
            '__import__("os")',
            "(1).__class__",
            "lambda: 1",
            "x = 1",
            "1 == 1",
            "foo()",
            # numeric edge cases
            "1 / 0",
            "log(-1)",
            "factorial(-1)",
            # weird whitespace
            "",
            "   ",
            "\n\n",
        ]
        for expr in inputs:
            try:
                out = calculate(expr)
            except Exception as exc:  # pragma: no cover — failure means contract violation
                self.fail(f"calculate({expr!r}) raised {exc!r}")
            self.assertIsInstance(out, (CalculatorSuccess, CalculatorError))


if __name__ == "__main__":
    unittest.main()
