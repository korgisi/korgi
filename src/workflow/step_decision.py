"""Pure step-decision policy and limit guards for the agent step loop."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal

from pydantic_ai.messages import ModelMessage

from src.core.run_limits import RunLimits
from src.domain.chat_run.models import (
    STOP_BUDGET,
    STOP_DOOM_LOOP,
    STOP_END_TURN,
    STOP_ERROR,
    STOP_MAX_STEPS,
    STOP_TIMEOUT,
    STOP_USER_ABORT,
)

MAX_STEPS_NOTICE = (
    "I stopped here because this run reached the maximum number of steps. "
    "Send another message if you'd like me to continue."
)
MAX_TOKENS_NOTICE = (
    "I stopped here because this run reached its token limit. "
    "Send another message if you'd like me to continue."
)
MAX_COST_NOTICE = (
    "I stopped here because this run reached its cost limit. "
    "Send another message if you'd like me to continue."
)
TIMEOUT_NOTICE = (
    "I stopped here because this run reached its time limit. "
    "Send another message if you'd like me to continue."
)
DOOM_LOOP_NOTICE = (
    "I stopped here because I detected a repeated tool call loop. "
    "Please let me know how you'd like to proceed."
)
TOOL_FAILURES_NOTICE = (
    "I stopped here because my tool calls kept failing. "
    "Send another message if you'd like me to try again."
)


@dataclass(frozen=True)
class PendingToolRequest:
    """A question or permission ask that pauses the run in `waiting_input`."""

    kind: Literal["question", "permission"]
    tool_call_id: str
    tool_name: str
    payload: dict[str, Any]


@dataclass(frozen=True)
class StepState:
    """Snapshot of the loop after a step, used to pick the next action."""

    steps: int
    total_tokens: int
    cost_usd: Decimal
    elapsed_seconds: float
    has_tool_calls: bool
    aborted: bool = False
    pending_requests: tuple[PendingToolRequest, ...] = ()
    needs_compaction: bool = False
    doom_loop: bool = False
    consecutive_tool_failures: int = 0


@dataclass(frozen=True)
class ContinueStep:
    action: Literal["continue"] = "continue"


@dataclass(frozen=True)
class StopRun:
    stop_reason: str
    notice: str | None = None
    action: Literal["stop"] = "stop"


@dataclass(frozen=True)
class CompactContext:
    action: Literal["compact"] = "compact"


@dataclass(frozen=True)
class WaitForUser:
    requests: tuple[PendingToolRequest, ...] = ()
    action: Literal["wait_for_user"] = "wait_for_user"


StepDecision = ContinueStep | StopRun | CompactContext | WaitForUser


@dataclass(frozen=True)
class StepLoopResult:
    status: str
    stop_reason: str | None
    messages: list[ModelMessage]
    pending_requests: tuple[PendingToolRequest, ...] = ()
    output: str = ""


def check_pre_step_limits(
    *,
    steps: int,
    total_tokens: int,
    cost_usd: Decimal,
    elapsed_seconds: float,
    limits: RunLimits,
    aborted: bool = False,
) -> StopRun | None:
    """Guard evaluated before starting the next model call."""
    if aborted:
        return StopRun(STOP_USER_ABORT)
    if limits.timeout_seconds is not None and elapsed_seconds >= limits.timeout_seconds:
        return StopRun(STOP_TIMEOUT, TIMEOUT_NOTICE)
    if steps >= limits.max_steps:
        return StopRun(STOP_MAX_STEPS, MAX_STEPS_NOTICE)
    if limits.max_tokens is not None and total_tokens >= limits.max_tokens:
        return StopRun(STOP_BUDGET, MAX_TOKENS_NOTICE)
    if limits.max_cost_usd is not None and cost_usd >= limits.max_cost_usd:
        return StopRun(STOP_BUDGET, MAX_COST_NOTICE)
    return None


def check_tool_execution_limits(
    *,
    total_tokens: int,
    cost_usd: Decimal,
    elapsed_seconds: float,
    limits: RunLimits,
    aborted: bool = False,
    doom_loop: bool = False,
) -> StopRun | None:
    """Hard guards checked after a model response before executing its tool calls."""
    if aborted:
        return StopRun(STOP_USER_ABORT)
    if doom_loop:
        return StopRun(STOP_DOOM_LOOP, DOOM_LOOP_NOTICE)
    if limits.timeout_seconds is not None and elapsed_seconds >= limits.timeout_seconds:
        return StopRun(STOP_TIMEOUT, TIMEOUT_NOTICE)
    if limits.max_tokens is not None and total_tokens >= limits.max_tokens:
        return StopRun(STOP_BUDGET, MAX_TOKENS_NOTICE)
    if limits.max_cost_usd is not None and cost_usd >= limits.max_cost_usd:
        return StopRun(STOP_BUDGET, MAX_COST_NOTICE)
    return None


def classify_usage_limit_error(
    exc: Exception, *, total_tokens: int, limits: RunLimits
) -> StopRun:
    """Map pydantic-ai `UsageLimitExceeded` to our `stop_reason` and user notice."""
    is_token_limit = limits.max_tokens is not None and (
        "token" in str(exc).lower() or total_tokens >= limits.max_tokens
    )
    if is_token_limit:
        return StopRun(STOP_BUDGET, MAX_TOKENS_NOTICE)
    return StopRun(STOP_MAX_STEPS, MAX_STEPS_NOTICE)


def decide_next_step(state: StepState, limits: RunLimits) -> StepDecision:
    """Explicit post-step decision: stop, wait for the user, compact, or continue."""
    if state.aborted:
        return StopRun(STOP_USER_ABORT)
    if state.pending_requests:
        return WaitForUser(state.pending_requests)
    if not state.has_tool_calls:
        return StopRun(STOP_END_TURN)
    if state.doom_loop:
        return StopRun(STOP_DOOM_LOOP, DOOM_LOOP_NOTICE)
    if state.consecutive_tool_failures >= limits.max_tool_failures:
        return StopRun(STOP_ERROR, TOOL_FAILURES_NOTICE)
    if (
        limits.timeout_seconds is not None
        and state.elapsed_seconds >= limits.timeout_seconds
    ):
        return StopRun(STOP_TIMEOUT, TIMEOUT_NOTICE)
    if state.steps >= limits.max_steps:
        return StopRun(STOP_MAX_STEPS, MAX_STEPS_NOTICE)
    if limits.max_tokens is not None and state.total_tokens >= limits.max_tokens:
        return StopRun(STOP_BUDGET, MAX_TOKENS_NOTICE)
    if limits.max_cost_usd is not None and state.cost_usd >= limits.max_cost_usd:
        return StopRun(STOP_BUDGET, MAX_COST_NOTICE)
    if state.needs_compaction:
        return CompactContext()
    return ContinueStep()
