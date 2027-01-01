from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, Field
from pydantic_ai import RunContext

from src.background.queueing import defer_follow_up
from src.deps import RunDeps
from src.domain.chat_run.models import TRIGGER_SCHEDULED
from src.domain.scheduled_job.models import ScheduledJobLimitError
from src.domain.scheduled_job.repository import ScheduledJobRepository
from src.tools.idempotency import tool_idempotency_key
from src.tools.schedule_follow_up_utils import parse_scheduled_for

logger = logging.getLogger(__name__)


class ScheduledFollowUpSuccess(BaseModel):
    success: Literal[True] = True
    job_id: str
    chat_id: str
    user_id: str
    scheduled_for: str
    delay_ms: int
    timezone: str | None = None


class ScheduledFollowUpError(BaseModel):
    success: Literal[False] = False
    error: str
    message: str


async def schedule_follow_up(
    ctx: RunContext[RunDeps],
    title: Annotated[
        str,
        Field(
            min_length=1,
            max_length=120,
            description=(
                "Short user-facing title for the later follow-up. This appears in "
                "the notification and the centered trigger marker in the chat."
            ),
        ),
    ],
    instruction: Annotated[
        str,
        Field(
            min_length=1,
            max_length=4000,
            description=(
                "The exact hidden instruction the assistant should execute later. "
                "Write the full follow-up task here; do not include chat IDs or user IDs."
            ),
        ),
    ],
    scheduled_for: Annotated[
        str,
        Field(
            min_length=1,
            description=(
                "Exact ISO 8601 timestamp for when the follow-up should run in the user's local time. "
                "Prefer timezone-aware values with the correct UTC offset for the user's timezone, "
                "for example 2026-01-15T09:30:00+00:00. This is the only time field: put the full "
                "date AND time here. Do not send separate 'date', 'time', 'delay' or similar arguments."
            ),
        ),
    ],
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
) -> ScheduledFollowUpSuccess | ScheduledFollowUpError:
    """Schedule a delayed follow-up in the current chat.

    Call this only when the user explicitly wants the assistant to return later
    on its own at a specific time or after a delay (for example reminders,
    scheduled check-ins, or a later follow-up on a task).

    If this tool applies, it replaces doing that task now. After scheduling a
    future follow-up successfully, stop and reply with a short confirmation.
    Do not also run web search, browsing, or other data-gathering tools for the
    same future task in the current turn.

    Only do both now and later when the user explicitly asks for both an
    immediate result and a scheduled follow-up.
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
    job_id = (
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
            job_id=job_id,
            run_id=ctx.deps.run_id,
            title=title,
            instruction=instruction,
            scheduled_for=scheduled_utc,
            timezone=effective_timezone,
        )
        if created:
            try:
                await defer_follow_up(job_id, schedule_at=scheduled_utc)
            except Exception:
                await ScheduledJobRepository.delete_by_job_id(job_id)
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
            job_id,
        )
        return ScheduledFollowUpError(
            error="chat_schedule_follow_up_error_enqueue_failed",
            message="Queue enqueue failed",
        )

    return ScheduledFollowUpSuccess(
        job_id=job_id,
        chat_id=ctx.deps.thread_id,
        user_id=ctx.deps.resource_id,
        scheduled_for=scheduled_utc.isoformat(),
        delay_ms=delay_ms,
        timezone=effective_timezone,
    )
