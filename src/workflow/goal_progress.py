"""Pure helpers for Goal Mode: serialization, budget/segment limit math,
progress & stagnation detection, and notification text formatting."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal
from typing import Any

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ToolReturnPart,
)

from src.core.run_limits import RunLimits, default_run_limits
from src.db.models import Goal, Notification
from src.domain.goal.models import (
    GOAL_COMPLETED,
    GOAL_PAUSE_BUDGET,
    GOAL_PAUSE_ERROR,
    GOAL_PAUSE_STAGNANT,
    GOAL_PAUSED,
)

STAGNANT_SEGMENTS_LIMIT = 3
_NON_PROGRESS_TOOLS = frozenset({"goal_complete", "todo_read", "question"})


def _iso(value: Any) -> str | None:
    return value.isoformat() if value is not None else None


def serialize_goal_notification(row: Notification) -> dict[str, Any]:
    """The app's `Notification` shape (camelCase, ISO dates)."""
    return {
        "id": row.id,
        "userId": row.user_id,
        "chatId": row.chat_id,
        "jobId": row.job_id,
        "kind": row.kind,
        "title": row.title,
        "body": row.body,
        "readAt": _iso(row.read_at),
        "createdAt": _iso(row.created_at),
        "updatedAt": _iso(row.updated_at),
    }


def serialize_goal(goal: Goal) -> dict[str, Any]:
    """Serialize a `Goal` row into the camelCase shape used by SSE and API."""
    return {
        "id": goal.id,
        "chatId": goal.chat_id,
        "botId": goal.bot_id,
        "objective": goal.objective,
        "status": goal.status,
        "pauseReason": goal.pause_reason,
        "maxCostUsd": float(goal.max_cost_usd),
        "maxSteps": goal.max_steps,
        "maxDurationSeconds": goal.max_duration_seconds,
        "costUsd": float(goal.cost_usd or 0),
        "totalSteps": goal.total_steps or 0,
        "totalTokens": goal.total_tokens or 0,
        "runsCount": goal.runs_count or 0,
        "stagnantRuns": goal.stagnant_runs or 0,
        "elapsedSeconds": goal.elapsed_seconds or 0,
        "summary": goal.summary,
        "lastError": goal.last_error,
        "startedAt": _iso(goal.started_at),
        "completedAt": _iso(goal.completed_at),
        "createdAt": _iso(goal.created_at),
        "updatedAt": _iso(goal.updated_at),
    }


def is_goal_budget_reached(goal: Goal) -> bool:
    """Whether any cumulative goal cap (cost, steps, or duration) has been reached."""
    cost = goal.cost_usd or Decimal(0)
    steps = goal.total_steps or 0
    elapsed = goal.elapsed_seconds or 0
    return (
        cost >= goal.max_cost_usd
        or steps >= goal.max_steps
        or elapsed >= goal.max_duration_seconds
    )


def compute_segment_limits(
    goal: Goal, base_limits: RunLimits | None = None
) -> RunLimits | None:
    """Bound one segment's `RunLimits` by both the per-segment limit and the
    goal's remaining budget. Returns None when the goal's budget is exhausted."""
    if is_goal_budget_reached(goal):
        return None
    base = base_limits or default_run_limits()
    remaining_steps = max(0, goal.max_steps - (goal.total_steps or 0))
    remaining_cost = max(Decimal(0), goal.max_cost_usd - (goal.cost_usd or Decimal(0)))
    remaining_duration = max(
        0, goal.max_duration_seconds - (goal.elapsed_seconds or 0)
    )
    if remaining_steps <= 0 or remaining_cost <= 0 or remaining_duration <= 0:
        return None

    seg_max_steps = min(base.max_steps, remaining_steps)
    seg_max_cost = (
        min(base.max_cost_usd, remaining_cost)
        if base.max_cost_usd is not None
        else remaining_cost
    )
    seg_timeout = (
        min(base.timeout_seconds, float(remaining_duration))
        if base.timeout_seconds is not None
        else float(remaining_duration)
    )
    return RunLimits(
        max_steps=seg_max_steps,
        max_cost_usd=seg_max_cost,
        timeout_seconds=seg_timeout,
    )


def todo_snapshot(todos: Sequence[Any]) -> tuple[tuple[str, str, str], ...]:
    """Stable comparable snapshot of a chat's todo list."""
    return tuple(
        (
            str(getattr(item, "id", "")),
            str(getattr(item, "content", "")),
            str(getattr(item, "status", "")),
        )
        for item in todos
    )


def _tool_return_succeeded(content: Any, metadata: Any = None) -> bool:
    if isinstance(metadata, dict) and metadata.get("tool_succeeded") is False:
        return False
    if isinstance(content, dict):
        if content.get("success") is False:
            return False
        if content.get("interrupted") is True:
            return False
        if content.get("error"):
            return False
        if content.get("completed") is False:
            return False
    return True


def extract_verified_completion(messages: Sequence[ModelMessage]) -> str | None:
    """Return the verified summary if any `goal_complete` tool return in
    `messages` passed verification (`completed: True`)."""
    summary: str | None = None
    for msg in messages:
        if not isinstance(msg, ModelRequest):
            continue
        for part in msg.parts:
            if not isinstance(part, ToolReturnPart) or part.tool_name != "goal_complete":
                continue
            content = part.content
            if isinstance(content, dict) and content.get("completed") is True:
                raw = content.get("summary")
                summary = raw.strip() if isinstance(raw, str) and raw.strip() else "Goal completed."
            elif getattr(content, "completed", False) is True:
                raw = getattr(content, "summary", None)
                summary = raw.strip() if isinstance(raw, str) and raw.strip() else "Goal completed."
    return summary


def segment_made_progress(
    messages: Sequence[ModelMessage],
    *,
    todos_before: Sequence[tuple[str, str, str]] = (),
    todos_after: Sequence[tuple[str, str, str]] = (),
    files_before: int = 0,
    files_after: int = 0,
) -> bool:
    """Whether a segment achieved observable progress: a successful tool call,
    todo change/completion, or new artifact/file."""
    if files_after > files_before:
        return True
    if tuple(todos_after) != tuple(todos_before):
        return True
    for msg in messages:
        if not isinstance(msg, ModelRequest):
            continue
        for part in msg.parts:
            if not isinstance(part, ToolReturnPart):
                continue
            if part.tool_name in _NON_PROGRESS_TOOLS:
                continue
            if part.tool_name == "todo_write":
                # todo_write only counts if it actually changed the todo snapshot above.
                continue
            if _tool_return_succeeded(part.content, part.metadata):
                return True
    return False


def goal_notification_content(goal: Goal) -> tuple[str, str, str | None] | None:
    """Return `(kind, title, body)` when `goal` should produce a user
    notification, or None for user-initiated pause/cancel."""
    short_objective = goal.objective.strip().splitlines()[0][:80]
    if goal.status == GOAL_COMPLETED:
        body = (goal.summary or short_objective)[:240]
        return ("goal_completed", f"Goal completed: {short_objective}", body)
    if goal.status == GOAL_PAUSED and goal.pause_reason in (
        GOAL_PAUSE_BUDGET,
        GOAL_PAUSE_STAGNANT,
        GOAL_PAUSE_ERROR,
    ):
        reason_text = {
            GOAL_PAUSE_BUDGET: (
                f"Reached budget cap (${float(goal.cost_usd):.2f} / "
                f"{goal.total_steps} steps / {goal.elapsed_seconds}s). "
                "Resume to continue."
            ),
            GOAL_PAUSE_STAGNANT: (
                "Paused after 3 consecutive segments with no tool, todo, or "
                "artifact progress. Review and resume to continue."
            ),
            GOAL_PAUSE_ERROR: (
                goal.last_error or "Paused due to an error during execution."
            ),
        }[goal.pause_reason]
        return ("goal_paused", f"Goal paused: {short_objective}", reason_text[:240])
    return None
