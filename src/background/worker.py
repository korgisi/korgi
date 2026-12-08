"""The queue worker, run as one of the process's background tasks."""

from __future__ import annotations

import logging

from src.background import (  # noqa: F401
    chat_titles,
    follow_ups,
    goals,
    maintenance,
    routines,
)
from src.background.app import app
from src.runs.engine import RunEngine

logger = logging.getLogger(__name__)

CONCURRENCY = 8
# A follow-up holds its slot for the whole agent run, so a stopping server
# does not wait for it: the job goes back to the queue and runs on the next
# start.
SHUTDOWN_GRACEFUL_SECONDS = 10


async def run_worker(run_engine: RunEngine) -> None:
    """Queue follow-ups and active goals the queue lost, then work jobs until
    cancelled. The app must be open (the FastAPI lifespan does that)."""
    try:
        queued = await follow_ups.defer_pending_follow_ups()
        if queued:
            logger.info("Queued %s pending follow-up(s)", queued)
    except Exception:
        logger.exception("Failed to queue the pending follow-ups")
    try:
        queued_goals = await goals.defer_active_goals()
        if queued_goals:
            logger.info("Queued %s active goal segment(s)", queued_goals)
    except Exception:
        logger.exception("Failed to queue active goal segments")
    try:
        queued_routines = await routines.defer_enabled_routines()
        if queued_routines:
            logger.info("Queued %s enabled bot routine(s)", queued_routines)
    except Exception:
        logger.exception("Failed to queue enabled bot routines")
    await app.run_worker_async(
        name="server",
        concurrency=CONCURRENCY,
        delete_jobs="successful",
        shutdown_graceful_timeout=SHUTDOWN_GRACEFUL_SECONDS,
        install_signal_handlers=False,
        additional_context={"run_engine": run_engine},
    )
