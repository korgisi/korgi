"""Checkpointed multi-segment goal execution and settlement.

Each goal runs as a sequence of bounded `RunEngine` segments orchestrated by
Procrastinate (`goal.run_segment`). After every segment ends, `settle_goal_segment`
rolls up counters, checks verified completion, budget caps, and stagnation,
writes notifications on completion/pause, and tells the caller whether another
segment should be deferred.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from pydantic_ai.messages import ModelMessage

from src.core.realtime import (
    publish_chat_updated,
    publish_goal_updated,
    publish_notification_created,
)
from src.core.run_limits import RunLimits, default_run_limits, merge_run_limits
from src.db.models import Goal
from src.domain.chat.repository import ChatRepository
from src.domain.chat_run.models import (
    RUN_ABORTED,
    RUN_COMPLETED,
    RUN_FAILED,
    RUN_INTERRUPTED,
    RUN_RUNNING,
    RUN_WAITING_INPUT,
    STOP_DOOM_LOOP,
    STOP_ERROR,
    STOP_USER_ABORT,
)
from src.domain.chat_run.repository import ChatRunRepository
from src.domain.goal.models import (
    GOAL_ACTIVE,
    GOAL_COMPLETED,
    GOAL_FAILED,
    GOAL_PAUSE_BUDGET,
    GOAL_PAUSE_ERROR,
    GOAL_PAUSE_STAGNANT,
    GOAL_PAUSE_USER,
    GOAL_PAUSED,
    GoalSegmentStats,
)
from src.domain.goal.repository import GoalRepository
from src.domain.message.repository import MessageRepository
from src.domain.notification.repository import NotificationRepository
from src.domain.todo.repository import TodoRepository
from src.domain.user.repository import UserRepository
from src.runs.models import RunJob, ThreadBusy, UserMessage
from src.workflow.goal_progress import (
    STAGNANT_SEGMENTS_LIMIT,
    compute_segment_limits,
    extract_verified_completion,
    goal_notification_content,
    is_goal_budget_reached,
    segment_made_progress,
    serialize_goal,
    serialize_goal_notification,
    todo_snapshot,
)
from src.workflow.history import rows_to_model_messages
from src.workflow.prompts import GOAL_SEGMENT_CONTINUE_PROMPT
from src.workflow.push_notifications import push_notification

if TYPE_CHECKING:
    from src.runs.engine import RunEngine

logger = logging.getLogger(__name__)


async def _notify_goal(goal: Goal, *, incognito: bool) -> None:
    content = goal_notification_content(goal)
    if content is None:
        return
    kind, title, body = content
    if goal.status == GOAL_COMPLETED:
        job_key = f"goal:{goal.id}:completed"
    else:
        job_key = f"goal:{goal.id}:paused:{goal.runs_count}:{goal.pause_reason}"
    try:
        row = await NotificationRepository.create_for_goal(
            user_id=goal.user_id,
            chat_id=goal.chat_id,
            job_id=job_key,
            kind=kind,
            title=title,
            body=body,
        )
    except Exception:
        logger.exception("Failed to write goal notification for goal_id=%s", goal.id)
        return
    if row is None:
        return
    publish_notification_created(goal.user_id, serialize_goal_notification(row))
    if not incognito:
        await push_notification(row)


def _elapsed_seconds(started_at: datetime | None, completed_at: datetime | None) -> int:
    if started_at is None:
        return 0
    end = completed_at or datetime.now(UTC).replace(tzinfo=None)
    return max(0, int((end - started_at).total_seconds()))


async def settle_goal_segment(
    goal_id: str,
    run_id: str,
    *,
    run_status: str,
    stop_reason: str | None = None,
    error: str | None = None,
    messages: Sequence[ModelMessage] = (),
    todos_before: Sequence[tuple[str, str, str]] = (),
    files_before: int = 0,
    files_after: int = 0,
    verified_summary: str | None = None,
    incognito: bool = False,
    count_stagnation_on_interrupt: bool = False,
    keep_active_on_abort: bool = False,
) -> tuple[Goal | None, bool]:
    """Roll up a finished segment run onto its goal and decide its next state.

    Returns `(updated_goal, should_continue)` where `should_continue` is True
    when the goal remains `active` and should immediately defer its next segment.
    """
    goal = await GoalRepository.get(goal_id)
    if goal is None:
        return None, False

    if run_status == RUN_WAITING_INPUT:
        updated = await GoalRepository.mark_waiting_input(goal_id) or goal
        publish_goal_updated(updated.user_id, serialize_goal(updated))
        publish_chat_updated(updated.user_id, updated.chat_id)
        return updated, False

    if run_status == RUN_INTERRUPTED and not count_stagnation_on_interrupt:
        # Process shut down mid-segment: keep `active` so startup recovery
        # settles partial stats and re-queues the next segment.
        return goal, False

    chat_run = await ChatRunRepository.get_by_id(run_id)
    if chat_run is None:
        return goal, False

    todos_after: tuple[tuple[str, str, str], ...] = ()
    if not incognito:
        try:
            todos_after = todo_snapshot(await TodoRepository.list_for_chat(goal.chat_id))
        except Exception:
            logger.warning(
                "Failed to read todos while settling goal_id=%s", goal_id, exc_info=True
            )

    verified = verified_summary or extract_verified_completion(messages)
    made_progress = (
        True
        if verified is not None or run_status == RUN_INTERRUPTED
        else segment_made_progress(
            messages,
            todos_before=todos_before,
            todos_after=todos_after,
            files_before=files_before,
            files_after=files_after,
        )
    )
    stats = GoalSegmentStats(
        cost_usd=chat_run.provider_cost_usd or Decimal(0),
        steps=chat_run.requests or 0,
        tokens=chat_run.total_tokens or 0,
        elapsed_seconds=_elapsed_seconds(chat_run.started_at, chat_run.completed_at),
        made_progress=made_progress,
    )

    def decide_transition(
        row: Goal,
    ) -> tuple[str | None, str | None, str | None, str | None]:
        if verified is not None:
            return GOAL_COMPLETED, None, verified, None
        if run_status == RUN_ABORTED:
            if row.status == GOAL_ACTIVE and not keep_active_on_abort:
                return GOAL_PAUSED, GOAL_PAUSE_USER, None, None
            return None, None, None, None
        if run_status == RUN_FAILED or stop_reason in (STOP_ERROR, STOP_DOOM_LOOP):
            err_msg = error or chat_run.error or f"Segment stopped ({stop_reason or run_status})"
            return GOAL_PAUSED, GOAL_PAUSE_ERROR, None, err_msg
        if is_goal_budget_reached(row):
            return GOAL_PAUSED, GOAL_PAUSE_BUDGET, None, None
        if row.stagnant_runs >= STAGNANT_SEGMENTS_LIMIT:
            return GOAL_PAUSED, GOAL_PAUSE_STAGNANT, None, None
        return None, None, None, None

    updated, settled_now = await GoalRepository.settle_segment(
        goal_id,
        run_id=run_id,
        stats=stats,
        decide_transition=decide_transition,
        count_run=True,
    )
    if updated is None:
        return None, False

    if settled_now:
        await _notify_goal(updated, incognito=incognito)
        publish_goal_updated(updated.user_id, serialize_goal(updated))
        publish_chat_updated(updated.user_id, updated.chat_id)

    should_continue = (
        updated.status == GOAL_ACTIVE
        and run_status in (RUN_COMPLETED, RUN_INTERRUPTED)
    )
    return updated, should_continue


async def _settle_unsettled_latest_run(goal: Goal, *, incognito: bool) -> Goal | None:
    """If the previous segment was `interrupted` by a restart (or finished
    without settling before a crash), roll up its partial stats idempotently."""
    latest = await ChatRunRepository.get_latest_for_goal(goal.id)
    if latest is None:
        return goal
    if latest.status == RUN_RUNNING:
        raise ThreadBusy(latest.id)
    if latest.status == RUN_WAITING_INPUT:
        await GoalRepository.mark_waiting_input(goal.id)
        return await GoalRepository.get(goal.id)
    if goal.last_settled_run_id == latest.id:
        return goal

    run_rows = await MessageRepository.list_run_rows(latest.id)
    messages = rows_to_model_messages(run_rows)
    updated, _ = await settle_goal_segment(
        goal.id,
        latest.id,
        run_status=latest.status,
        stop_reason=latest.stop_reason,
        error=latest.error,
        messages=messages,
        incognito=incognito,
        count_stagnation_on_interrupt=True,
        keep_active_on_abort=(
            latest.status == RUN_ABORTED and latest.stop_reason != STOP_USER_ABORT
        ),
    )
    return updated


async def pause_goal_on_error(goal_id: str, *, error: str) -> Goal | None:
    """Pause an active/waiting goal on an unrecoverable worker error and
    publish the same notification and realtime updates as segment settlement."""
    paused = await GoalRepository.mark_paused(
        goal_id,
        reason=GOAL_PAUSE_ERROR,
        last_error=error,
    )
    if paused is None:
        return None
    chat = await ChatRepository.get_chat(paused.chat_id)
    incognito = bool(chat.is_incognito) if chat is not None else False
    await _notify_goal(paused, incognito=incognito)
    publish_goal_updated(paused.user_id, serialize_goal(paused))
    publish_chat_updated(paused.user_id, paused.chat_id)
    return paused


async def run_goal_segment(
    goal_id: str,
    engine: RunEngine,
    *,
    limits: RunLimits | None = None,
) -> dict[str, Any]:
    """Execute one bounded segment for an `active` goal on `RunEngine`."""
    goal = await GoalRepository.get(goal_id)
    if goal is None or goal.status != GOAL_ACTIVE:
        return {"status": "skipped"}

    chat = await ChatRepository.get_chat(goal.chat_id)
    if chat is None or chat.user_id != goal.user_id:
        await GoalRepository.settle_segment(
            goal.id,
            run_id=f"missing-chat:{uuid4().hex[:8]}",
            stats=GoalSegmentStats(),
            decide_transition=lambda _row: (GOAL_FAILED, None, None, "Chat not found"),
            count_run=False,
        )
        return {"status": "chat_not_found"}

    incognito = bool(chat.is_incognito)
    goal = await _settle_unsettled_latest_run(goal, incognito=incognito)
    if goal is None or goal.status != GOAL_ACTIVE:
        return {"status": goal.status if goal is not None else "missing"}

    base_limits = limits
    if base_limits is None:
        try:
            overrides = await UserRepository.get_run_settings(goal.user_id)
            base_limits = merge_run_limits(default_run_limits(), overrides)
        except Exception:
            logger.warning(
                "Failed to load run limits for goal_id=%s user_id=%s",
                goal_id,
                goal.user_id,
                exc_info=True,
            )
            base_limits = default_run_limits()

    segment_limits = compute_segment_limits(goal, base_limits)
    if segment_limits is None:
        paused = await GoalRepository.mark_paused(
            goal.id, reason=GOAL_PAUSE_BUDGET
        )
        if paused is not None:
            await _notify_goal(paused, incognito=incognito)
            publish_goal_updated(paused.user_id, serialize_goal(paused))
            publish_chat_updated(paused.user_id, paused.chat_id)
        return {"status": GOAL_PAUSED}

    segment_num = (goal.runs_count or 0) + 1
    run_id = f"goal:{goal.id}:seg:{segment_num}:{uuid4().hex[:8]}"
    is_first_segment = segment_num == 1
    prompt_text = goal.objective if is_first_segment else GOAL_SEGMENT_CONTINUE_PROMPT
    user_msg = (
        UserMessage(role="user", parts=[{"type": "text", "text": goal.objective}])
        if is_first_segment
        else UserMessage(role="data", parts=[])
    )

    started = await engine.start(
        RunJob(
            id=run_id,
            chat_id=goal.chat_id,
            user_id=goal.user_id,
            messages=[
                {
                    "id": run_id,
                    "role": "user",
                    "parts": [{"type": "text", "text": prompt_text}],
                }
            ],
            user_message=user_msg,
            kind="goal",
            goal_id=goal.id,
            bot_id=goal.bot_id,
            is_incognito=incognito,
            limits=segment_limits,
        )
    )
    if started.kind in ("busy", "attached"):
        raise ThreadBusy(started.run.id if started.run else None)
    if started.kind == "started":
        assert started.run is not None
        await started.run.finished.wait()
    refreshed = await GoalRepository.get(goal.id)
    return {
        "status": refreshed.status if refreshed is not None else "completed",
        "run_id": run_id,
    }
