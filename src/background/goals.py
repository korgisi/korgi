"""Autonomous Goal Mode segments as Procrastinate queue jobs.

Uses a per-goal queueing lock (`goal:{goal_id}`) so two segments of the same
goal can never run concurrently. On worker startup, `defer_active_goals`
re-queues every `active` goal (including those whose in-flight run was marked
`interrupted` by a restart).
"""

from __future__ import annotations

import logging

from procrastinate import JobContext
from procrastinate.exceptions import AlreadyEnqueued

from src.background.app import app
from src.background.queueing import GOAL_SEGMENT_TASK, defer_goal_segment
from src.background.retry import DoublingBackoff
from src.domain.goal.models import GOAL_PAUSE_ERROR
from src.domain.goal.repository import GoalRepository
from src.runs.engine import RunEngine
from src.runs.models import ThreadBusy
from src.workflow.goal_run import run_goal_segment

logger = logging.getLogger(__name__)

BUSY_RETRY_SECONDS = 10
RETRY_BASE_SECONDS = 15
MAX_ATTEMPTS = 5


async def defer_active_goals() -> int:
    """Queue a `goal.run_segment` job for every `active` goal that does not
    already have one queued. Returns how many were queued."""
    queued = 0
    for goal in await GoalRepository.list_active_for_recovery():
        try:
            await defer_goal_segment(goal.id)
        except AlreadyEnqueued:
            continue
        queued += 1
    return queued


@app.task(
    name=GOAL_SEGMENT_TASK,
    pass_context=True,
    retry=DoublingBackoff(base_seconds=RETRY_BASE_SECONDS, max_attempts=MAX_ATTEMPTS),
)
async def execute_goal_segment(context: JobContext, goal_id: str) -> None:
    engine: RunEngine = context.additional_context["run_engine"]
    try:
        await run_goal_segment(goal_id, engine)
    except ThreadBusy as busy:
        logger.info(
            "Goal %s segment deferred: chat busy with run %s",
            goal_id,
            busy.active_run_id,
        )
        try:
            await defer_goal_segment(
                goal_id, schedule_in={"seconds": BUSY_RETRY_SECONDS}
            )
        except AlreadyEnqueued:
            return
    except Exception as error:
        if context.job.attempts + 1 >= MAX_ATTEMPTS:
            logger.error("Goal %s segment failed after retries: %s", goal_id, error)
            await GoalRepository.mark_paused(
                goal_id,
                reason=GOAL_PAUSE_ERROR,
                last_error=f"{type(error).__name__}: {error}",
            )
            return
        raise
