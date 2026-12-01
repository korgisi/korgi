"""Scheduled follow-ups as queue jobs.

The `scheduled_job` row is what the user sees and the source of truth; the
`follow_up.run` job only carries its id and is deferred to `scheduled_for`.
When the job fires it runs the follow-up on the run engine
(`src/workflow/scheduled_run.py`). A chat that is busy is tried again shortly,
without counting as a failure; any other error is retried with a growing delay
and given up (with a failure notification) after `MAX_ATTEMPTS`.

A job that is still running when the server stops goes back to the queue (the
worker retries it) and runs again on the next start. A row can still end up
without a job (the server stopped between writing the row and deferring), so
every start defers the rows that have none (`defer_pending_follow_ups`).
Running a follow-up twice is harmless: `run_scheduled_job` settles a run that
already ran.
"""

from __future__ import annotations

import logging
from datetime import UTC

from procrastinate import JobContext
from procrastinate.exceptions import AlreadyEnqueued

from src.background.app import app
from src.background.queueing import FOLLOW_UP_TASK, defer_follow_up
from src.background.retry import DoublingBackoff
from src.domain.notification.repository import NotificationRepository
from src.domain.scheduled_job.repository import (
    PendingScheduledJob,
    ScheduledJobRepository,
)
from src.jobs.payloads import ChatTriggerJob
from src.runs.engine import RunEngine
from src.workflow.scheduled_run import (
    ScheduledRunFailed,
    ThreadBusy,
    run_scheduled_job,
)

logger = logging.getLogger(__name__)

BUSY_RETRY_SECONDS = 30
RETRY_BASE_SECONDS = 30
MAX_ATTEMPTS = 5


def to_payload(job: PendingScheduledJob) -> ChatTriggerJob:
    return ChatTriggerJob(
        jobId=job.job_id,
        chatId=job.chat_id,
        userId=job.user_id,
        title=job.title,
        instruction=job.instruction,
        scheduledFor=job.scheduled_for.astimezone(UTC).isoformat(),
        timezone=job.timezone,
    )


async def give_up(job: ChatTriggerJob, reason: str) -> None:
    """Drop the job; the user is told it did not run."""
    logger.error("Scheduled job %s given up: %s", job.jobId, reason)
    try:
        await NotificationRepository.create_for_finished_job(
            user_id=job.userId,
            chat_id=job.chatId,
            job_id=job.jobId,
            kind="scheduled_follow_up_failed",
            title=job.title,
            body=None,
        )
    except Exception:
        logger.exception("Failed to notify about scheduled job %s", job.jobId)
        await ScheduledJobRepository.delete_by_job_id(job.jobId)


async def defer_pending_follow_ups() -> int:
    """Queue every pending `scheduled_job` row that has no waiting job.
    Returns how many were queued."""
    queued = 0
    for pending in await ScheduledJobRepository.list_pending():
        try:
            await defer_follow_up(pending.job_id, schedule_at=pending.scheduled_for)
        except AlreadyEnqueued:
            continue
        queued += 1
    return queued


@app.task(
    name=FOLLOW_UP_TASK,
    pass_context=True,
    retry=DoublingBackoff(base_seconds=RETRY_BASE_SECONDS, max_attempts=MAX_ATTEMPTS),
)
async def run_follow_up(context: JobContext, job_id: str) -> None:
    pending = await ScheduledJobRepository.get_pending(job_id)
    if pending is None:
        logger.info("Scheduled job %s is gone; nothing to run", job_id)
        return
    job = to_payload(pending)
    engine: RunEngine = context.additional_context["run_engine"]
    try:
        await run_scheduled_job(job, engine)
    except ThreadBusy as busy:
        logger.info(
            "Scheduled job %s deferred: chat %s busy with run %s",
            job_id,
            job.chatId,
            busy.active_run_id,
        )
        await defer_follow_up(job_id, schedule_in={"seconds": BUSY_RETRY_SECONDS})
    except ScheduledRunFailed as error:
        await give_up(job, str(error))
    except Exception as error:
        if context.job.attempts + 1 >= MAX_ATTEMPTS:
            await give_up(job, f"{type(error).__name__}: {error}")
            return
        raise
