"""Default limits for one agent run, configured once at startup from Settings.

Any run may override these defaults (e.g. in tests or per-run options).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

DEFAULT_MAX_STEPS = 25
DEFAULT_MAX_COST_USD = Decimal("2.00")
DEFAULT_TIMEOUT_SECONDS = 300.0

DEFAULT_CHILD_MAX_STEPS = 12
DEFAULT_CHILD_MAX_COST_USD = Decimal("0.50")
DEFAULT_CHILD_TIMEOUT_SECONDS = 120.0

DEFAULT_GOAL_MAX_COST_USD = Decimal("5.00")
DEFAULT_GOAL_MAX_STEPS = 200
DEFAULT_GOAL_MAX_DURATION_SECONDS = 3600

DEFAULT_COMPACTION_MAX_CONTEXT_TOKENS = 80_000
DEFAULT_PRUNE_PROTECT_TOKENS = 24_000
DEFAULT_TOOL_OUTPUT_MAX_CHARS = 100_000


@dataclass(frozen=True)
class CompactionLimits:
    """Active context cap, pruning protection, and single tool-output bound."""

    max_context_tokens: int = DEFAULT_COMPACTION_MAX_CONTEXT_TOKENS
    prune_protect_tokens: int = DEFAULT_PRUNE_PROTECT_TOKENS
    tool_output_max_chars: int = DEFAULT_TOOL_OUTPUT_MAX_CHARS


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
    max_cost_usd: Decimal | None = DEFAULT_MAX_COST_USD
    timeout_seconds: float | None = DEFAULT_TIMEOUT_SECONDS


@dataclass(frozen=True)
class RunLimitOverrides:
    """Nullable per-user overrides for per-turn run limits."""

    max_steps: int | None = None
    max_cost_usd: Decimal | None = None


def merge_run_limits(base: RunLimits, overrides: RunLimitOverrides) -> RunLimits:
    """Combine base server `RunLimits` with nullable per-user overrides."""
    return RunLimits(
        max_steps=(
            overrides.max_steps if overrides.max_steps is not None else base.max_steps
        ),
        max_cost_usd=(
            overrides.max_cost_usd
            if overrides.max_cost_usd is not None
            else base.max_cost_usd
        ),
        timeout_seconds=base.timeout_seconds,
    )


_default_limits = RunLimits()
_default_child_limits = RunLimits(
    max_steps=DEFAULT_CHILD_MAX_STEPS,
    max_cost_usd=DEFAULT_CHILD_MAX_COST_USD,
    timeout_seconds=DEFAULT_CHILD_TIMEOUT_SECONDS,
)
_default_goal_limits = GoalLimits()
_default_compaction_limits = CompactionLimits()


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


def configure_compaction_limits(limits: CompactionLimits) -> None:
    global _default_compaction_limits
    _default_compaction_limits = limits


def default_compaction_limits() -> CompactionLimits:
    return _default_compaction_limits
