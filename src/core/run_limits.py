"""Default limits for one agent run, configured once at startup from Settings.

Any run may override these defaults (e.g. in tests or per-run options).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

DEFAULT_MAX_STEPS = 25
DEFAULT_MAX_TOKENS = 200_000
DEFAULT_MAX_COST_USD = Decimal("2.00")
DEFAULT_TIMEOUT_SECONDS = 300.0
DEFAULT_MAX_TOOL_FAILURES = 3

DEFAULT_CHILD_MAX_STEPS = 12
DEFAULT_CHILD_MAX_TOKENS = 80_000
DEFAULT_CHILD_MAX_COST_USD = Decimal("0.50")
DEFAULT_CHILD_TIMEOUT_SECONDS = 120.0
DEFAULT_CHILD_MAX_TOOL_FAILURES = 3


@dataclass(frozen=True)
class RunLimits:
    """Bounds enforced by the agent step loop."""

    max_steps: int = DEFAULT_MAX_STEPS
    max_tokens: int | None = DEFAULT_MAX_TOKENS
    max_cost_usd: Decimal | None = DEFAULT_MAX_COST_USD
    timeout_seconds: float | None = DEFAULT_TIMEOUT_SECONDS
    max_tool_failures: int = DEFAULT_MAX_TOOL_FAILURES


_default_limits = RunLimits()
_default_child_limits = RunLimits(
    max_steps=DEFAULT_CHILD_MAX_STEPS,
    max_tokens=DEFAULT_CHILD_MAX_TOKENS,
    max_cost_usd=DEFAULT_CHILD_MAX_COST_USD,
    timeout_seconds=DEFAULT_CHILD_TIMEOUT_SECONDS,
    max_tool_failures=DEFAULT_CHILD_MAX_TOOL_FAILURES,
)


def configure_run_limits(limits: RunLimits) -> None:
    global _default_limits
    _default_limits = limits


def default_run_limits() -> RunLimits:
    return _default_limits


def configure_child_run_limits(limits: RunLimits) -> None:
    global _default_child_limits
    _default_child_limits = limits


def default_child_run_limits() -> RunLimits:
    return _default_child_limits
