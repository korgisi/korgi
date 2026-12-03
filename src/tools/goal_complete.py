"""Explicit goal completion tool (`goal_complete`) with todo and verifier gates.

Only exposed while a goal is active (`ctx.deps.goal_id is not None`). Before
marking the goal verified complete, `goal_complete`:
1. Rejects completion if the chat still has `pending` or `in_progress` todos.
2. Runs the lightweight structured verifier against the goal objective, summary,
   and recorded tool/conversation evidence, returning any missing items so the
   agent can finish them and retry.
"""

from __future__ import annotations

import logging
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints
from pydantic_ai import RunContext
from pydantic_ai.messages import ModelResponse, ToolCallPart

from src.deps import RunDeps
from src.domain.todo import (
    TODO_STATUS_IN_PROGRESS,
    TODO_STATUS_PENDING,
    TodoRepository,
)
from src.workflow.goal_verifier import (
    GoalVerification,
    build_verification_evidence,
    verify_goal_completion,
)

logger = logging.getLogger(__name__)

_OPEN_TODO_STATUSES = frozenset({TODO_STATUS_PENDING, TODO_STATUS_IN_PROGRESS})
MAX_SUMMARY_LENGTH = 4000


class GoalCompleteResult(BaseModel):
    """Structured outcome of a `goal_complete` verification attempt."""

    completed: bool
    reason: Literal[
        "verified",
        "not_in_goal",
        "sibling_tool_calls",
        "open_todos",
        "verification_failed",
        "verifier_error",
    ]
    summary: str | None = None
    missing: list[str] = Field(default_factory=list)
    message: str


def _has_sibling_tool_calls(ctx: RunContext[RunDeps]) -> bool:
    """True when the model emitted other tool calls alongside `goal_complete`
    in the same assistant response."""
    messages = getattr(ctx, "messages", None) or ()
    for msg in reversed(messages):
        if isinstance(msg, ModelResponse):
            calls = [p for p in msg.parts if isinstance(p, ToolCallPart)]
            return any(
                call.tool_call_id != ctx.tool_call_id for call in calls
            )
    return False


async def goal_complete(
    ctx: RunContext[RunDeps],
    summary: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=MAX_SUMMARY_LENGTH
        ),
        Field(
            description=(
                "Concise, factual summary of what was accomplished and how "
                "the goal objective was satisfied."
            )
        ),
    ],
) -> GoalCompleteResult:
    """Verify and finish the active autonomous goal.

    Call this ONLY once all planned todos are completed or cancelled and every
    requirement of the goal objective has been verified. If open todos remain or
    verification finds missing requirements, address them and call `goal_complete`
    again.
    """
    if not ctx.deps.goal_id or not ctx.deps.goal_objective:
        return GoalCompleteResult(
            completed=False,
            reason="not_in_goal",
            message="There is no active goal in this chat.",
        )

    if _has_sibling_tool_calls(ctx):
        return GoalCompleteResult(
            completed=False,
            reason="sibling_tool_calls",
            message=(
                "Do not call goal_complete in the same turn as other tool calls. "
                "Wait for all tool calls and todo updates to finish, then call "
                "goal_complete by itself."
            ),
        )

    chat_id = (ctx.deps.thread_id or "").strip()
    todos = []
    if chat_id and not ctx.deps.incognito:
        try:
            todos = await TodoRepository.list_for_chat(chat_id)
        except Exception:
            logger.exception(
                "[goal_complete] failed to read todos for chat_id=%s goal_id=%s",
                chat_id,
                ctx.deps.goal_id,
            )
            return GoalCompleteResult(
                completed=False,
                reason="verifier_error",
                message="Could not check the todo list; retry goal_complete.",
            )

    open_todos = [
        item for item in todos if getattr(item, "status", None) in _OPEN_TODO_STATUSES
    ]
    if open_todos:
        missing = [f"[{item.status}] {item.content}" for item in open_todos]
        return GoalCompleteResult(
            completed=False,
            reason="open_todos",
            missing=missing,
            message=(
                f"Cannot complete the goal yet: {len(open_todos)} todo item(s) "
                "are still pending or in_progress. Finish or cancel them with "
                "todo_write, then call goal_complete again."
            ),
        )

    evidence = build_verification_evidence(ctx.messages, todos=todos)
    try:
        if ctx.deps.goal_verifier is not None:
            raw = await ctx.deps.goal_verifier(
                objective=ctx.deps.goal_objective,
                summary=summary,
                evidence=evidence,
                usage_collector=ctx.deps.usage_collector,
            )
            verification = (
                raw
                if isinstance(raw, GoalVerification)
                else GoalVerification.model_validate(raw)
            )
        else:
            verification = await verify_goal_completion(
                objective=ctx.deps.goal_objective,
                summary=summary,
                evidence=evidence,
                usage_collector=ctx.deps.usage_collector,
            )
    except Exception:
        logger.exception(
            "[goal_complete] verifier failed for goal_id=%s", ctx.deps.goal_id
        )
        return GoalCompleteResult(
            completed=False,
            reason="verifier_error",
            message=(
                "Goal verification encountered a temporary error. "
                "Retry goal_complete."
            ),
        )

    if not verification.verified:
        missing = [item.strip() for item in verification.missing if item and item.strip()]
        if not missing:
            missing = ["Objective requirements are not yet fully verified."]
        return GoalCompleteResult(
            completed=False,
            reason="verification_failed",
            missing=missing,
            message=(
                "Goal verification found missing or unverified items. "
                "Address each missing item and call goal_complete again."
            ),
        )

    # Re-check todos right after awaiting the verifier so concurrent updates
    # cannot slip an open todo past completion.
    if chat_id and not ctx.deps.incognito:
        try:
            latest_todos = await TodoRepository.list_for_chat(chat_id)
        except Exception:
            logger.exception(
                "[goal_complete] failed to re-check todos for chat_id=%s goal_id=%s",
                chat_id,
                ctx.deps.goal_id,
            )
            return GoalCompleteResult(
                completed=False,
                reason="verifier_error",
                message="Could not re-check the todo list; retry goal_complete.",
            )
        rechecked_open = [
            item
            for item in latest_todos
            if getattr(item, "status", None) in _OPEN_TODO_STATUSES
        ]
        if rechecked_open:
            missing = [f"[{item.status}] {item.content}" for item in rechecked_open]
            return GoalCompleteResult(
                completed=False,
                reason="open_todos",
                missing=missing,
                message=(
                    f"Cannot complete the goal yet: {len(rechecked_open)} todo item(s) "
                    "are still pending or in_progress. Finish or cancel them with "
                    "todo_write, then call goal_complete again."
                ),
            )

    if ctx.deps.on_goal_verified is not None:
        ctx.deps.on_goal_verified(summary)

    return GoalCompleteResult(
        completed=True,
        reason="verified",
        summary=summary,
        message=(
            "Goal verified and marked complete. "
            "Provide a clear, concise final summary for the user."
        ),
    )
