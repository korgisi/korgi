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

DEFAULT_GOAL_MAX_COST_USD = Decimal("5.00")
DEFAULT_GOAL_MAX_STEPS = 200
DEFAULT_GOAL_MAX_DURATION_SECONDS = 3600


@dataclass(frozen=True)
class GoalLimits:
    """Cumulative caps for an autonomous multi-segment goal."""

    max_cost_usd: Decimal = DEFAULT_GOAL_MAX_COST_USD
    max_steps: int = DEFAULT_GOAL_MAX_STEPS
    max_duration_seconds: int = DEFAULT_GOAL_MAX_DURATION_SECONDS


@dataclass(frozen=True)
class RunLimits:
    """Bounds enforced by the agent step loop."""

    max_steps: int = DEFAULT_MAX_STEPS
    max_tokens: int | None = DEFAULT_MAX_TOKENS
    max_cost_usd: Decimal | None = DEFAULT_MAX_COST_USD
    timeout_seconds: float | None = DEFAULT_TIMEOUT_SECONDS
    max_tool_failures: int = DEFAULT_MAX_TOOL_FAILURES


@dataclass(frozen=True)
class RunLimitOverrides:
    """Nullable per-user overrides for per-turn run limits."""

    max_steps: int | None = None
    max_tokens: int | None = None
    max_cost_usd: Decimal | None = None
    timeout_seconds: float | None = None
    max_tool_failures: int | None = None


def merge_run_limits(base: RunLimits, overrides: RunLimitOverrides) -> RunLimits:
    """Combine base server `RunLimits` with nullable per-user overrides."""
    return RunLimits(
        max_steps=(
            overrides.max_steps if overrides.max_steps is not None else base.max_steps
        ),
        max_tokens=(
            overrides.max_tokens
            if overrides.max_tokens is not None
            else base.max_tokens
        ),
        max_cost_usd=(
            overrides.max_cost_usd
            if overrides.max_cost_usd is not None
            else base.max_cost_usd
        ),
        timeout_seconds=(
            overrides.timeout_seconds
            if overrides.timeout_seconds is not None
            else base.timeout_seconds
        ),
        max_tool_failures=(
            overrides.max_tool_failures
            if overrides.max_tool_failures is not None
            else base.max_tool_failures
        ),
    )


_default_limits = RunLimits()
_default_child_limits = RunLimits(
    max_steps=DEFAULT_CHILD_MAX_STEPS,
    max_tokens=DEFAULT_CHILD_MAX_TOKENS,
    max_cost_usd=DEFAULT_CHILD_MAX_COST_USD,
    timeout_seconds=DEFAULT_CHILD_TIMEOUT_SECONDS,
    max_tool_failures=DEFAULT_CHILD_MAX_TOOL_FAILURES,
)
_default_goal_limits = GoalLimits()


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


def configure_goal_limits(limits: GoalLimits) -> None:
    global _default_goal_limits
    _default_goal_limits = limits


def default_goal_limits() -> GoalLimits:
    return _default_goal_limits
