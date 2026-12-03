"""Queue jobs from request and agent code.

Jobs are queued by task name, so callers do not import the task modules (and
through them the run engine); `src/background/worker.py` imports those.
"""

from __future__ import annotations

import logging
from datetime import datetime

from procrastinate.exceptions import AlreadyEnqueued
from procrastinate.types import TimeDeltaParams

from src.background.app import app

logger = logging.getLogger(__name__)

FOLLOW_UP_TASK = "follow_up.run"
CHAT_TITLE_TASK = "chat_title.generate"
GOAL_SEGMENT_TASK = "goal.run_segment"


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


async def defer_goal_segment(
    goal_id: str,
    *,
    schedule_in: TimeDeltaParams | None = None,
) -> None:
    """Queue the next bounded segment for `goal_id`. Raises `AlreadyEnqueued`
    when a segment job is already waiting for this goal."""
    await app.configure_task(
        GOAL_SEGMENT_TASK,
        queueing_lock=f"goal:{goal_id}",
        schedule_in=schedule_in,
    ).defer_async(goal_id=goal_id)


async def try_defer_goal_segment(
    goal_id: str,
    *,
    schedule_in: TimeDeltaParams | None = None,
) -> bool:
    """Best-effort queue of the next goal segment; ignores `AlreadyEnqueued`
    and logs queue errors so run finalisation never crashes."""
    try:
        await defer_goal_segment(goal_id, schedule_in=schedule_in)
        return True
    except AlreadyEnqueued:
        return False
    except Exception:
        logger.exception("Failed to queue goal segment for goal_id=%s", goal_id)
        return False
