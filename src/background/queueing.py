"""Queue jobs from request and agent code.

Jobs are queued by task name, so callers do not import the task modules (and
through them the run engine); `src/background/worker.py` imports those.
"""

from __future__ import annotations

import logging
from datetime import datetime

from procrastinate.types import TimeDeltaParams

from src.background.app import app

logger = logging.getLogger(__name__)

FOLLOW_UP_TASK = "follow_up.run"
CHAT_TITLE_TASK = "chat_title.generate"


async def defer_follow_up(
    job_id: str,
    *,
    schedule_at: datetime | None = None,
    schedule_in: TimeDeltaParams | None = None,
) -> None:
    """Queue the follow-up of the `scheduled_job` row `job_id`. Raises
    `AlreadyEnqueued` when a job is already waiting for it."""
    await app.configure_task(
        FOLLOW_UP_TASK,
        queueing_lock=f"follow-up:{job_id}",
        schedule_at=schedule_at,
        schedule_in=schedule_in,
    ).defer_async(job_id=job_id)


async def defer_chat_title(*, chat_id: str, user_id: str, text: str) -> None:
    """Queue the title of a new chat. A chat that cannot be queued keeps its
    placeholder: the turn is never held up by it."""
    if not text:
        return
    try:
        await app.configure_task(CHAT_TITLE_TASK).defer_async(
            chat_id=chat_id, user_id=user_id, text=text
        )
    except Exception:
        logger.exception("Failed to queue the title of chat_id=%s", chat_id)
