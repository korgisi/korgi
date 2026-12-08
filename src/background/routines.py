"""Recurring bot routines as Procrastinate tasks.

Each enabled `routine` row owns its `next_run_at` timestamp; a single
`routine.run` job is deferred for that exact slot. When the job fires:
- If the routine was deleted, paused, or edited to a different `next_run_at`,
  the stale job exits cleanly.
- If the bot's chat is busy with another run, it retries shortly until the next
  cron occurrence arrives.
- Whether the occurrence succeeds or fails, `next_run_at` is always advanced to
  the next future cron tick and re-deferred so a single failure never breaks
  future scheduled runs.
- Startup recovery (`defer_enabled_routines`) and a 5-minute periodic reconciler
  ensure no enabled routine is ever left without a queued job.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from procrastinate import JobContext

from src.background.app import app
from src.background.queueing import ROUTINE_TASK, try_defer_routine
from src.core.realtime import publish_bot_updated
from src.domain.routine.models import DueRoutine
from src.domain.routine.repository import RoutineRepository
from src.domain.routine.schedule import compute_next_run_at
from src.runs.engine import RunEngine
from src.runs.models import ThreadBusy
from src.workflow.routine_run import (
    RoutineRunFailed,
    occurrence_job_id,
    run_routine_occurrence,
)
from src.domain.notification.repository import NotificationRepository
from src.workflow.push_notifications import push_notification
from src.workflow.scheduled_run import serialize_notification
from src.core.realtime import publish_notification_created

logger = logging.getLogger(__name__)

BUSY_RETRY_SECONDS = 30
RECONCILE_CRON = "*/5 * * * *"


def _parse_iso_utc(raw: str) -> datetime | None:
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _same_slot(a: datetime | None, b: datetime | None) -> bool:
    if a is None or b is None:
        return False
    return int(a.astimezone(UTC).timestamp()) == int(b.astimezone(UTC).timestamp())


async def _advance_and_requeue(
    routine: DueRoutine,
    *,
    expected_run_at: datetime,
    ran_at: datetime,
    status: str,
    error: str | None,
) -> None:
    updated, advanced = await RoutineRepository.record_run_outcome(
        routine.id,
        expected_run_at=expected_run_at,
        ran_at=ran_at,
        status=status,
        error=error,
    )
    if (
        advanced
        and updated is not None
        and updated.enabled
        and updated.next_run_at is not None
    ):
        await try_defer_routine(
            updated.id,
            expected_run_at=updated.next_run_at,
            schedule_at=updated.next_run_at,
        )
    publish_bot_updated(routine.user_id, routine.bot_id)


async def _notify_failure(routine: DueRoutine, scheduled_for: datetime) -> None:
    try:
        row = await NotificationRepository.create_for_routine(
            user_id=routine.user_id,
            chat_id=routine.chat_id,
            job_id=occurrence_job_id(routine.id, scheduled_for),
            kind="routine_failed",
            title=routine.title,
            body=None,
        )
        if row is not None:
            publish_notification_created(routine.user_id, serialize_notification(row))
            await push_notification(row)
    except Exception:
        logger.exception("Failed to notify routine failure routine_id=%s", routine.id)


async def defer_enabled_routines() -> int:
    """Queue every enabled routine that lacks a waiting job for its `next_run_at`.
    Returns how many jobs were newly queued."""
    now = datetime.now(UTC)
    queued = 0
    for routine in await RoutineRepository.list_enabled():
        target = routine.next_run_at
        if target is None:
            target = compute_next_run_at(
                routine.cron, routine.timezone, after=now, enforce_min_interval=False
            )
            await RoutineRepository.set_next_run_at(routine.id, next_run_at=target)
        schedule_at = target if target > now else None
        if await try_defer_routine(
            routine.id,
            expected_run_at=target,
            schedule_at=schedule_at,
        ):
            queued += 1
    return queued


@app.periodic(cron=RECONCILE_CRON)
@app.task(
    name="routine.reconcile",
    queueing_lock="routine.reconcile",
    retry=False,
)
async def reconcile_routines(timestamp: int) -> None:
    del timestamp
    queued = await defer_enabled_routines()
    if queued:
        logger.info("Reconciled %s enabled routine(s)", queued)


@app.task(
    name=ROUTINE_TASK,
    pass_context=True,
    retry=False,
)
async def run_routine(
    context: JobContext, routine_id: str, expected_run_at: str
) -> None:
    routine = await RoutineRepository.get_runnable(routine_id)
    if routine is None:
        logger.info("Routine %s is paused or deleted; nothing to run", routine_id)
        return

    expected_dt = _parse_iso_utc(expected_run_at)
    if not _same_slot(routine.next_run_at, expected_dt) or expected_dt is None:
        logger.info(
            "Routine %s job slot %s is stale (current next_run_at=%s); skipping",
            routine_id,
            expected_run_at,
            routine.next_run_at,
        )
        return

    engine: RunEngine = context.additional_context["run_engine"]
    now = datetime.now(UTC)
    try:
        result = await run_routine_occurrence(routine, expected_dt, engine)
    except ThreadBusy as busy:
        next_after_slot = compute_next_run_at(
            routine.cron,
            routine.timezone,
            after=expected_dt,
            enforce_min_interval=False,
        )
        if now >= next_after_slot:
            logger.info(
                "Routine %s slot %s skipped because chat %s stayed busy until next tick",
                routine_id,
                expected_run_at,
                routine.chat_id,
            )
            await _notify_failure(routine, expected_dt)
            await _advance_and_requeue(
                routine,
                expected_run_at=expected_dt,
                ran_at=now,
                status="failed",
                error="Skipped because the bot conversation was busy.",
            )
            return
        logger.info(
            "Routine %s deferred: chat %s busy with run %s",
            routine_id,
            routine.chat_id,
            busy.active_run_id,
        )
        await try_defer_routine(
            routine_id,
            expected_run_at=expected_dt,
            schedule_in={"seconds": BUSY_RETRY_SECONDS},
            retry_busy=True,
        )
        return
    except RoutineRunFailed as error:
        logger.error("Routine %s occurrence failed: %s", routine_id, error)
        await _notify_failure(routine, expected_dt)
        await _advance_and_requeue(
            routine,
            expected_run_at=expected_dt,
            ran_at=datetime.now(UTC),
            status="failed",
            error=str(error),
        )
        return
    except Exception as error:
        logger.exception("Routine %s occurrence raised unexpected error", routine_id)
        await _notify_failure(routine, expected_dt)
        await _advance_and_requeue(
            routine,
            expected_run_at=expected_dt,
            ran_at=datetime.now(UTC),
            status="failed",
            error=f"{type(error).__name__}: {error}",
        )
        return

    if result["status"] == "in_progress":
        logger.info(
            "Routine %s slot %s is still in progress; skipping settlement",
            routine_id,
            expected_run_at,
        )
        return

    status = "completed" if result["status"] == "completed" else "failed"
    await _advance_and_requeue(
        routine,
        expected_run_at=expected_dt,
        ran_at=datetime.now(UTC),
        status=status,
        error=result.get("error"),
    )
