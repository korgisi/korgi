"""Run one due occurrence of a recurring bot routine in its canonical chat.

Each occurrence gets a deterministic id (`routine:{routine_id}:{epoch}`) so
re-deliveries never duplicate messages or notifications. After the run settles,
the caller always advances `next_run_at` to the next future cron tick so a
single failed occurrence never breaks future scheduled runs.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from src.core.realtime import (
    publish_bot_updated,
    publish_chat_updated,
    publish_notification_created,
)
from src.domain.chat.repository import ChatRepository
from src.domain.chat_run.models import RUN_ABORTED, RUN_RUNNING, RUN_WAITING_INPUT
from src.domain.chat_run.repository import ChatRunRepository
from src.domain.message.repository import MessageRepository
from src.domain.notification.repository import NotificationRepository
from src.domain.routine.models import DueRoutine
from src.domain.routine.schedule import compute_next_run_at
from src.domain.user.repository import UserRepository
from src.runs.engine import RunEngine
from src.runs.models import ActiveRun, RunJob, ThreadBusy, UserMessage
from src.workflow.context import build_scheduled_trigger_prompt
from src.workflow.push_notifications import notification_body, push_notification
from src.workflow.scheduled_run import serialize_notification

logger = logging.getLogger(__name__)

ROUTINE_TRIGGER_PREFIX = "routine-trigger"
ROUTINE_ASSISTANT_PREFIX = "routine-assistant"


class RoutineRunFailed(Exception):
    """The occurrence failed permanently (missing chat/user or rejected run)."""


def occurrence_job_id(routine_id: str, scheduled_for: datetime) -> str:
    return f"routine:{routine_id}:{int(scheduled_for.astimezone(UTC).timestamp())}"


def routine_trigger_message_id(occurrence_id: str) -> str:
    return f"{ROUTINE_TRIGGER_PREFIX}:{occurrence_id}"


def routine_assistant_message_id(occurrence_id: str) -> str:
    return f"{ROUTINE_ASSISTANT_PREFIX}:{occurrence_id}"


def routine_trigger_prompt(routine: DueRoutine) -> str:
    """Prompt sent to the model when a routine fires on schedule."""
    return build_scheduled_trigger_prompt(
        "routine", title=routine.title, instruction=routine.instruction
    )


def routine_trigger_parts(
    routine: DueRoutine, scheduled_for: datetime
) -> list[dict[str, Any]]:
    """UI parts of the routine trigger card, stored on the run's `data` row."""
    return [
        {
            "type": "data-routine-trigger",
            "data": {
                "routineId": routine.id,
                "botId": routine.bot_id,
                "title": routine.title,
                "cron": routine.cron,
                "scheduledFor": scheduled_for.astimezone(UTC).isoformat(),
                "timezone": routine.timezone,
            },
        }
    ]


async def _notify_routine(
    routine: DueRoutine,
    *,
    job_id: str,
    kind: str,
    body: str | None,
) -> None:
    row = await NotificationRepository.create_for_routine(
        user_id=routine.user_id,
        chat_id=routine.chat_id,
        job_id=job_id,
        kind=kind,
        title=routine.title,
        body=body,
    )
    if row is None:
        return
    publish_notification_created(routine.user_id, serialize_notification(row))
    await push_notification(row)


async def run_routine_occurrence(
    routine: DueRoutine,
    scheduled_for: datetime,
    engine: RunEngine,
) -> dict[str, Any]:
    """Execute one scheduled occurrence of `routine` on `engine`.

    Returns `{"status": "completed" | "failed" | "in_progress", "error": str | None}`.
    Raises `ThreadBusy` when the bot's chat already has a different active run.
    """
    job_id = occurrence_job_id(routine.id, scheduled_for)
    run_id = routine_trigger_message_id(job_id)
    reply_id = routine_assistant_message_id(job_id)

    existing_kind = await NotificationRepository.get_kind_for_job(job_id)
    if existing_kind is not None:
        failed = existing_kind == "routine_failed"
        return {
            "status": "failed" if failed else "completed",
            "error": "Routine occurrence previously failed." if failed else None,
        }

    active = engine.get(run_id)
    if isinstance(active, ActiveRun):
        await active.finished.wait()
        outcome = active.outcome
        if outcome is not None and outcome.status == "rejected":
            raise RoutineRunFailed(f"Agent run rejected: {outcome.reason}")
    # If the reply was persisted before a crash that prevented notification
    # creation, skip re-running the model and settle the missing notification.
    elif not await MessageRepository.message_exists(reply_id):
        chat = await ChatRepository.get_chat(routine.chat_id)
        if (
            chat is None
            or chat.user_id != routine.user_id
            or chat.bot_id != routine.bot_id
        ):
            raise RoutineRunFailed("Bot conversation not found")
        user = await UserRepository.get_contact(routine.user_id)
        if user is None:
            raise RoutineRunFailed("User not found")

        started = await engine.start(
            RunJob(
                id=run_id,
                chat_id=routine.chat_id,
                user_id=user.id,
                messages=[
                    {
                        "id": run_id,
                        "role": "user",
                        "parts": [{"type": "text", "text": routine_trigger_prompt(routine)}],
                    }
                ],
                user_message=UserMessage(
                    role="data", parts=routine_trigger_parts(routine, scheduled_for)
                ),
                assistant_message_id=reply_id,
                kind="scheduled_job",
                timezone=routine.timezone,
                is_incognito=False,
            )
        )
        if started.kind == "busy":
            raise ThreadBusy(started.run.id if started.run else None)
        if started.kind in ("started", "attached"):
            assert started.run is not None
            await started.run.finished.wait()
            outcome = started.run.outcome
            if outcome is not None and outcome.status == "rejected":
                raise RoutineRunFailed(f"Agent run rejected: {outcome.reason}")

    run_status, contents = await MessageRepository.get_run_reply(reply_id)
    if run_status is None:
        run_status = await ChatRunRepository.get_status(run_id)
    if run_status == RUN_RUNNING:
        return {"status": "in_progress", "error": None}
    if run_status == RUN_WAITING_INPUT:
        next_after_slot = compute_next_run_at(
            routine.cron,
            routine.timezone,
            after=scheduled_for,
            enforce_min_interval=False,
        )
        if datetime.now(UTC) < next_after_slot:
            return {"status": "in_progress", "error": None}
        if await ChatRunRepository.abort_waiting_run(run_id):
            run_status = RUN_ABORTED
        else:
            run_status, contents = await MessageRepository.get_run_reply(reply_id)
            if run_status is None:
                run_status = await ChatRunRepository.get_status(run_id)
            if run_status in (RUN_RUNNING, RUN_WAITING_INPUT):
                return {"status": "in_progress", "error": None}

    completed = run_status == "completed" and bool(contents)
    await _notify_routine(
        routine,
        job_id=job_id,
        kind="routine_completed" if completed else "routine_failed",
        body=notification_body(contents) if completed else None,
    )
    publish_chat_updated(routine.user_id, routine.chat_id)
    publish_bot_updated(routine.user_id, routine.bot_id)
    return {
        "status": "completed" if completed else "failed",
        "error": None
        if completed
        else f"Run ended with status: {run_status or 'unknown'}",
    }
