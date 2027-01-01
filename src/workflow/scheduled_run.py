"""Run a due scheduled follow-up in its chat.

The `schedule_follow_up` tool stores the `scheduled_job` row; when it is due
(see `src/core/follow_ups.py`) this module starts the turn on the run engine
the way a user turn starts (output goes to the run's broadcaster, so an open
chat can attach to it), waits for it, then writes the notification, clears
the pending job, nudges the user's open clients and pushes to their devices.

Scheduled work is never discarded: when another run owns the chat the caller
tries again later (`ThreadBusy`).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import UTC
from typing import TYPE_CHECKING, Any

from procrastinate.exceptions import AlreadyEnqueued

from src.background.queueing import defer_follow_up
from src.core.realtime import publish_chat_updated, publish_notification_created
from src.db.models import Notification
from src.domain.chat.repository import ChatRepository
from src.domain.chat_run.models import RUN_RUNNING, RUN_WAITING_INPUT
from src.domain.chat_run.repository import ChatRunRepository
from src.domain.message.repository import MessageRepository
from src.domain.notification.repository import NotificationRepository
from src.domain.scheduled_job.repository import ScheduledJobRepository
from src.domain.user.repository import UserRepository
from src.jobs.payloads import ChatTriggerJob
from src.runs.models import RunJob, ThreadBusy, UserMessage
from src.workflow.context import build_scheduled_trigger_prompt
from src.workflow.push_notifications import notification_body, push_notification

if TYPE_CHECKING:
    from src.runs.engine import RunEngine

logger = logging.getLogger(__name__)

# Message ids of a scheduled run; the app reads the same prefixes.
TRIGGER_PREFIX = "scheduled-trigger"
ASSISTANT_PREFIX = "scheduled-assistant"


class ScheduledRunFailed(Exception):
    """The run can't succeed on retry (chat/user gone, run rejected)."""


def trigger_message_id(job_id: str) -> str:
    return f"{TRIGGER_PREFIX}:{job_id}"


def assistant_message_id(job_id: str) -> str:
    return f"{ASSISTANT_PREFIX}:{job_id}"


def scheduled_trigger_prompt(job: ChatTriggerJob) -> str:
    """Prompt sent to the model when a scheduled follow-up fires."""
    return build_scheduled_trigger_prompt(
        "follow_up", title=job.title, instruction=job.instruction
    )


def trigger_parts(job: ChatTriggerJob) -> list[dict[str, Any]]:
    """UI parts of the trigger card, stored on the run's `data` request row."""
    data: dict[str, Any] = {
        "jobId": job.jobId,
        "title": job.title,
        "scheduledFor": job.scheduledFor,
    }
    if job.timezone:
        data["timezone"] = job.timezone
    return [{"type": "data-scheduled-trigger", "data": data}]


def serialize_notification(row: Notification) -> dict[str, Any]:
    """The app's `Notification` shape (camelCase, ISO dates)."""

    def iso(value: Any) -> str | None:
        return value.isoformat() if value is not None else None

    return {
        "id": row.id,
        "userId": row.user_id,
        "chatId": row.chat_id,
        "jobId": row.job_id,
        "kind": row.kind,
        "title": row.title,
        "body": row.body,
        "readAt": iso(row.read_at),
        "createdAt": iso(row.created_at),
        "updatedAt": iso(row.updated_at),
    }


async def _notify(
    job: ChatTriggerJob, kind: str, body: str | None, *, incognito: bool
) -> None:
    row = await NotificationRepository.create_for_finished_job(
        user_id=job.userId,
        chat_id=job.chatId,
        job_id=job.jobId,
        kind=kind,
        title=job.title,
        body=body,
    )
    if row is None:
        return
    publish_notification_created(job.userId, serialize_notification(row))
    # The app hides incognito chats' notifications, so they get no push either.
    if not incognito:
        await push_notification(row)


async def run_scheduled_job(job: ChatTriggerJob, engine: RunEngine) -> dict[str, Any]:
    """Run the follow-up once. Returns `{"status": ...}`: `completed`,
    `failed`, `waiting_input`, or `duplicate`."""
    run_id = trigger_message_id(job.jobId)
    reply_id = assistant_message_id(job.jobId)

    if await NotificationRepository.exists_for_job(job.jobId):
        await ScheduledJobRepository.delete_by_job_id(job.jobId)
        return {"status": "duplicate"}

    if await MessageRepository.message_exists(reply_id):
        chat = await ChatRepository.get_chat(job.chatId)
        return await _settle(
            job,
            run_id=run_id,
            reply_id=reply_id,
            incognito=bool(chat.is_incognito) if chat is not None else False,
        )

    chat = await ChatRepository.get_chat(job.chatId)
    if chat is None or chat.user_id != job.userId:
        raise ScheduledRunFailed("Chat not found")
    user = await UserRepository.get_contact(job.userId)
    if user is None:
        raise ScheduledRunFailed("User not found")

    started = await engine.start(
        RunJob(
            id=run_id,
            chat_id=job.chatId,
            user_id=user.id,
            messages=[
                {
                    "id": run_id,
                    "role": "user",
                    "parts": [{"type": "text", "text": scheduled_trigger_prompt(job)}],
                }
            ],
            user_message=UserMessage(role="data", parts=trigger_parts(job)),
            assistant_message_id=reply_id,
            kind="scheduled_job",
            timezone=job.timezone,
            is_incognito=bool(chat.is_incognito),
        )
    )
    if started.kind in ("busy", "attached"):
        raise ThreadBusy(started.run.id if started.run else None)
    if started.kind == "started":
        assert started.run is not None
        await started.run.finished.wait()
        outcome = started.run.outcome
        if outcome is not None and outcome.status == "rejected":
            raise ScheduledRunFailed(f"Agent run rejected: {outcome.reason}")
    # A run that already ran (e.g. the server stopped before the notification
    # was written) is settled from what it stored; it is never run again.
    return await _settle(
        job,
        run_id=run_id,
        reply_id=reply_id,
        incognito=bool(chat.is_incognito),
    )


async def settle_scheduled_run(run_id: str, *, incognito: bool) -> bool:
    """Settle a finished `scheduled-trigger:<jobId>` run (for example after the
    user answers a paused schema-drift approval and the resumed run completes).
    Returns True when a pending follow-up was settled into a notification."""
    prefix = f"{TRIGGER_PREFIX}:"
    if not run_id.startswith(prefix):
        return False
    job_id = run_id[len(prefix) :]
    if not job_id:
        return False
    pending = await ScheduledJobRepository.get_pending(job_id)
    if pending is None:
        return False
    job = ChatTriggerJob(
        jobId=pending.job_id,
        chatId=pending.chat_id,
        userId=pending.user_id,
        title=pending.title,
        instruction=pending.instruction,
        scheduledFor=pending.scheduled_for.astimezone(UTC).isoformat(),
        timezone=pending.timezone,
    )
    result = await _settle(
        job,
        run_id=run_id,
        reply_id=assistant_message_id(job_id),
        incognito=incognito,
    )
    return result.get("status") in ("completed", "failed")


_SETTLE_RETRY_DELAY_SECONDS = 30
_SETTLE_BG_BACKOFF_SECONDS = 1.0
_SETTLE_BG_MAX_BACKOFF_SECONDS = 60.0
_pending_settle_retries: dict[str, asyncio.Task[None]] = {}


async def settle_scheduled_run_with_retry(
    run_id: str,
    *,
    incognito: bool = False,
) -> bool:
    """Settle a resumed scheduled follow-up run, falling back to durable
    `follow_up.run` queue re-deferral (plus capped-backoff background retry if
    the DB queue itself is momentarily unreachable) until settlement or durable
    enqueue succeeds."""
    try:
        return await settle_scheduled_run(run_id, incognito=incognito)
    except Exception:
        logger.warning(
            "Transient failure settling scheduled run_id=%s inline; queueing durable retry",
            run_id,
            exc_info=True,
        )
    prefix = f"{TRIGGER_PREFIX}:"
    if not run_id.startswith(prefix):
        return False
    job_id = run_id.removeprefix(prefix)
    if not job_id:
        return False
    try:
        with contextlib.suppress(AlreadyEnqueued):
            await defer_follow_up(
                job_id, schedule_in={"seconds": _SETTLE_RETRY_DELAY_SECONDS}
            )
        return False
    except Exception:
        logger.warning(
            "Failed to enqueue follow_up retry for job_id=%s; scheduling capped-backoff recovery",
            job_id,
            exc_info=True,
        )

    existing = _pending_settle_retries.get(job_id)
    if existing is not None and not existing.done():
        return False

    async def _recover() -> None:
        attempt = 0
        try:
            while True:
                attempt += 1
                delay = min(
                    _SETTLE_BG_MAX_BACKOFF_SECONDS,
                    _SETTLE_BG_BACKOFF_SECONDS * (2 ** min(attempt - 1, 6)),
                )
                await asyncio.sleep(delay)
                try:
                    await settle_scheduled_run(run_id, incognito=incognito)
                    return
                except Exception:
                    logger.warning(
                        "Scheduled settlement recovery attempt %d failed for run_id=%s",
                        attempt,
                        run_id,
                        exc_info=True,
                    )
                try:
                    with contextlib.suppress(AlreadyEnqueued):
                        await defer_follow_up(
                            job_id,
                            schedule_in={"seconds": _SETTLE_RETRY_DELAY_SECONDS},
                        )
                    return
                except Exception:
                    logger.warning(
                        "Scheduled durable enqueue attempt %d failed for job_id=%s",
                        attempt,
                        job_id,
                        exc_info=True,
                    )
        finally:
            if _pending_settle_retries.get(job_id) is asyncio.current_task():
                _pending_settle_retries.pop(job_id, None)

    task = asyncio.create_task(
        _recover(), name=f"scheduled-settle-retry:{job_id}"
    )
    _pending_settle_retries[job_id] = task
    return False


async def _settle(
    job: ChatTriggerJob,
    *,
    run_id: str,
    reply_id: str,
    incognito: bool,
) -> dict[str, Any]:
    """Notify about the finished run: its reply, or that it did not complete.
    When the run is still `running` or paused in `waiting_input` (for example on
    an MCP schema-drift approval), leave `scheduled_job` intact until it settles."""
    run_status, contents = await MessageRepository.get_run_reply(reply_id)
    if run_status is None:
        run_status = await ChatRunRepository.get_status(run_id)
    if run_status in (RUN_RUNNING, RUN_WAITING_INPUT):
        publish_chat_updated(job.userId, job.chatId)
        return {"status": run_status}
    completed = run_status == "completed" and bool(contents)
    await _notify(
        job,
        "scheduled_follow_up_completed" if completed else "scheduled_follow_up_failed",
        notification_body(contents) if completed else None,
        incognito=incognito,
    )
    publish_chat_updated(job.userId, job.chatId)
    return {"status": "completed" if completed else "failed"}
