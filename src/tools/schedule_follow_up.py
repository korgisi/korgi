from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, Field
from pydantic_ai import RunContext

from src.background.queueing import defer_follow_up
from src.core.realtime import publish_chat_updated
from src.deps import RunDeps
from src.domain.chat_run.models import TRIGGER_SCHEDULED
from src.domain.scheduled_job.models import ScheduledJobLimitError
from src.domain.scheduled_job.repository import (
    PendingScheduledJob,
    ScheduledJobRepository,
)
from src.tools.idempotency import tool_idempotency_key
from src.tools.schedule_follow_up_utils import parse_scheduled_for
from src.workflow.events import emit_follow_up_event

logger = logging.getLogger(__name__)


class PendingFollowUpView(BaseModel):
    job_id: str
    title: str
    instruction: str
    scheduled_for: str
    timezone: str | None = None


class ScheduledFollowUpSuccess(BaseModel):
    success: Literal[True] = True
    action: Literal["create"] = "create"
    job_id: str
    chat_id: str
    user_id: str
    scheduled_for: str
    delay_ms: int
    timezone: str | None = None


class ScheduledFollowUpListSuccess(BaseModel):
    success: Literal[True] = True
    action: Literal["list"] = "list"
    chat_id: str
    follow_ups: list[PendingFollowUpView]


class ScheduledFollowUpCancelSuccess(BaseModel):
    success: Literal[True] = True
    action: Literal["cancel"] = "cancel"
    chat_id: str
    cancelled_job_id: str


class ScheduledFollowUpError(BaseModel):
    success: Literal[False] = False
    error: str
    message: str


def _iso_utc(value: datetime) -> str:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC).isoformat()
    return value.astimezone(UTC).isoformat()


def _to_view(job: PendingScheduledJob) -> PendingFollowUpView:
    return PendingFollowUpView(
        job_id=job.job_id,
        title=job.title,
        instruction=job.instruction,
        scheduled_for=_iso_utc(job.scheduled_for),
        timezone=job.timezone,
    )


async def _emit_and_publish(
    ctx: RunContext[RunDeps],
    *,
    action: Literal["created", "cancelled"],
    user_id: str,
    chat_id: str,
    follow_up: dict[str, object],
) -> None:
    publish_chat_updated(user_id, chat_id)
    if ctx.deps.event_queue is not None:
        await emit_follow_up_event(
            ctx.deps.event_queue,
            action=action,
            follow_up=follow_up,
            run_id=ctx.deps.run_id,
        )


async def schedule_follow_up(
    ctx: RunContext[RunDeps],
    title: Annotated[
        str | None,
        Field(
            default=None,
            min_length=1,
            max_length=120,
            description=(
                "Short user-facing title for the later follow-up (required for "
                "action='create'). This appears in the notification and the "
                "centered trigger marker in the chat."
            ),
        ),
    ] = None,
    instruction: Annotated[
        str | None,
        Field(
            default=None,
            min_length=1,
            max_length=4000,
            description=(
                "The exact hidden instruction the assistant should execute later "
                "(required for action='create'). Write the full follow-up task "
                "here; do not include chat IDs or user IDs."
            ),
        ),
    ] = None,
    scheduled_for: Annotated[
        str | None,
        Field(
            default=None,
            min_length=1,
            description=(
                "Exact ISO 8601 timestamp for when the follow-up should run in the user's local time "
                "(required for action='create'). Prefer timezone-aware values with the correct UTC "
                "offset for the user's timezone, for example 2026-01-15T09:30:00+00:00. This is the "
                "only time field: put the full date AND time here. Do not send separate 'date', "
                "'time', 'delay' or similar arguments."
            ),
        ),
    ] = None,
    timezone: Annotated[
        str | None,
        Field(
            default=None,
            description=(
                "Optional IANA timezone name like Europe/London. Use this when "
                "scheduled_for is a local timestamp without an offset. "
                "The user's timezone is available in the system prompt."
            ),
        ),
    ] = None,
    action: Annotated[
        Literal["create", "list", "cancel"],
        Field(
            default="create",
            description=(
                "Operation on one-shot follow-ups in the current chat: 'create' "
                "(default) to schedule a new follow-up, 'list' to inspect pending "
                "follow-ups in this chat, or 'cancel' to cancel a pending follow-up "
                "by job_id."
            ),
        ),
    ] = "create",
    job_id: Annotated[
        str | None,
        Field(
            default=None,
            description=(
                "Identifier of a pending follow-up to cancel (required for "
                "action='cancel'). Call action='list' first if you do not know the job_id."
            ),
        ),
    ] = None,
) -> (
    ScheduledFollowUpSuccess
    | ScheduledFollowUpListSuccess
    | ScheduledFollowUpCancelSuccess
    | ScheduledFollowUpError
):
    """Manage one-shot delayed follow-ups in the current chat.

    Use `action='create'` (the default) when the user explicitly wants the
    assistant to return later on its own at a specific time or after a delay
    (for example reminders, scheduled check-ins, or a later follow-up on a task).

    Use `action='list'` to inspect pending one-shot follow-ups in this chat.
    Use `action='cancel'` with `job_id` to cancel a pending follow-up before it
    fires. To reschedule a pending reminder, create the replacement with the
    updated time first and then cancel the old `job_id` once creation succeeds.

    When scheduling a future follow-up (`action='create'`), it replaces doing
    that task now. After scheduling successfully, stop and reply with a short
    confirmation (when rescheduling, first cancel the old `job_id`, then reply).
    Do not also run web search, browsing, or other data-gathering
    tools for the same future task in the current turn unless the user explicitly
    asks for both an immediate result and a scheduled follow-up.
    """

    if ctx.deps.incognito:
        return ScheduledFollowUpError(
            error="schedule_follow_up_disabled_in_incognito",
            message="Scheduled follow-ups are disabled in incognito chats.",
        )

    if ctx.deps.trigger == TRIGGER_SCHEDULED:
        return ScheduledFollowUpError(
            error="schedule_follow_up_restricted_in_scheduled_run",
            message="Scheduling follow-ups is restricted during scheduled runs.",
        )

    if not ctx.deps.resource_id:
        return ScheduledFollowUpError(
            error="chat_schedule_follow_up_error_missing_resource_id",
            message="Missing resource id",
        )

    if action == "list":
        rows = await ScheduledJobRepository.list_pending_for_chat(
            ctx.deps.thread_id, ctx.deps.resource_id
        )
        return ScheduledFollowUpListSuccess(
            chat_id=ctx.deps.thread_id,
            follow_ups=[_to_view(row) for row in rows],
        )

    if action == "cancel":
        target_job_id = (job_id or "").strip()
        if not target_job_id:
            return ScheduledFollowUpError(
                error="chat_schedule_follow_up_error_missing_job_id",
                message="job_id is required when action='cancel'.",
            )
        deleted = await ScheduledJobRepository.delete_owned(
            target_job_id, ctx.deps.thread_id, ctx.deps.resource_id
        )
        if not deleted:
            return ScheduledFollowUpError(
                error="follow_up_not_found",
                message=(
                    f"No pending follow-up found with job_id '{target_job_id}' in this chat."
                ),
            )
        await _emit_and_publish(
            ctx,
            action="cancelled",
            user_id=ctx.deps.resource_id,
            chat_id=ctx.deps.thread_id,
            follow_up={
                "jobId": target_job_id,
                "chatId": ctx.deps.thread_id,
            },
        )
        return ScheduledFollowUpCancelSuccess(
            chat_id=ctx.deps.thread_id,
            cancelled_job_id=target_job_id,
        )

    if not title or not title.strip():
        return ScheduledFollowUpError(
            error="chat_schedule_follow_up_error_missing_title",
            message="title is required when action='create'.",
        )
    if not instruction or not instruction.strip():
        return ScheduledFollowUpError(
            error="chat_schedule_follow_up_error_missing_instruction",
            message="instruction is required when action='create'.",
        )
    if not scheduled_for or not scheduled_for.strip():
        return ScheduledFollowUpError(
            error="chat_schedule_follow_up_error_invalid_schedule",
            message="Invalid schedule",
        )

    effective_timezone = timezone or ctx.deps.timezone

    try:
        scheduled_dt = parse_scheduled_for(scheduled_for, effective_timezone)
    except ValueError:
        return ScheduledFollowUpError(
            error="chat_schedule_follow_up_error_invalid_schedule",
            message="Invalid schedule",
        )

    scheduled_utc = scheduled_dt.astimezone(UTC)
    now_utc = datetime.now(UTC)
    delay_ms = int((scheduled_utc - now_utc).total_seconds() * 1000)

    if delay_ms <= 0:
        return ScheduledFollowUpError(
            error="chat_schedule_follow_up_error_scheduled_for_in_the_past",
            message="Schedule is in the past",
        )

    # Derive a deterministic key from run_id + tool_call_id so retrying the
    # same tool call never creates a second scheduled follow-up.
    resolved_job_id = (
        tool_idempotency_key(
            "schedule_follow_up", ctx.deps.run_id, getattr(ctx, "tool_call_id", None)
        )
        or str(uuid4())
    )

    # The row is what the user sees; the queue job runs it at `scheduled_for`.
    # Without a job the row would never run, so it is removed again.
    try:
        created = await ScheduledJobRepository.create(
            chat_id=ctx.deps.thread_id,
            job_id=resolved_job_id,
            run_id=ctx.deps.run_id,
            title=title,
            instruction=instruction,
            scheduled_for=scheduled_utc,
            timezone=effective_timezone,
        )
        if created:
            try:
                await defer_follow_up(resolved_job_id, schedule_at=scheduled_utc)
            except Exception:
                await ScheduledJobRepository.delete_by_job_id(resolved_job_id)
                raise
    except ScheduledJobLimitError as exc:
        return ScheduledFollowUpError(
            error="chat_schedule_follow_up_error_limit_reached",
            message=str(exc),
        )
    except Exception:
        logger.exception(
            "[schedule_follow_up] failed to store job thread_id=%s job_id=%s",
            ctx.deps.thread_id,
            resolved_job_id,
        )
        return ScheduledFollowUpError(
            error="chat_schedule_follow_up_error_enqueue_failed",
            message="Queue enqueue failed",
        )

    if created:
        await _emit_and_publish(
            ctx,
            action="created",
            user_id=ctx.deps.resource_id,
            chat_id=ctx.deps.thread_id,
            follow_up={
                "jobId": resolved_job_id,
                "chatId": ctx.deps.thread_id,
                "title": title,
                "scheduledFor": scheduled_utc.isoformat(),
                "timezone": effective_timezone,
                "createdAt": now_utc.isoformat(),
            },
        )

    return ScheduledFollowUpSuccess(
        job_id=resolved_job_id,
        chat_id=ctx.deps.thread_id,
        user_id=ctx.deps.resource_id,
        scheduled_for=scheduled_utc.isoformat(),
        delay_ms=delay_ms,
        timezone=effective_timezone,
    )
