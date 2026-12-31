from __future__ import annotations

import unittest
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

from pydantic_ai import RunContext

from src.deps import RunDeps
from src.domain.scheduled_job.models import ScheduledJobLimitError
from src.tools.schedule_follow_up import (
    ScheduledFollowUpSuccess,
    schedule_follow_up,
)


def _ctx(
    *,
    thread_id: str = "thread-123",
    resource_id: str | None = "user-123",
    timezone: str | None = "Europe/Moscow",
    run_id: str | None = "run-1",
) -> RunContext[RunDeps]:
    deps = RunDeps(
        thread_id=thread_id,
        run_id=run_id,
        resource_id=resource_id,
        timezone=timezone,
    )
    return RunContext(deps=deps, model=MagicMock(), usage=MagicMock(), prompt="test")


class TestScheduleFollowUpTool(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        create = patch(
            "src.tools.schedule_follow_up.ScheduledJobRepository.create",
            new=AsyncMock(),
        )
        self.create_job = create.start()
        self.addCleanup(create.stop)
        defer = patch(
            "src.tools.schedule_follow_up.defer_follow_up", new=AsyncMock()
        )
        self.defer_job = defer.start()
        self.addCleanup(defer.stop)

    async def test_missing_resource_id_returns_error_variant(self) -> None:
        ctx = _ctx(resource_id=None)

        result = await schedule_follow_up(
            ctx,
            title="Check later",
            instruction="Follow up on the task",
            scheduled_for=(datetime.now(UTC) + timedelta(hours=1)).isoformat(),
        )

        self.assertEqual(
            {
                "type": type(result).__name__,
                "success": result.success,
                "error": result.error,
            },
            {
                "type": "ScheduledFollowUpError",
                "success": False,
                "error": "chat_schedule_follow_up_error_missing_resource_id",
            },
        )

    async def test_past_schedule_returns_error_variant(self) -> None:
        ctx = _ctx()

        result = await schedule_follow_up(
            ctx,
            title="Check later",
            instruction="Follow up on the task",
            scheduled_for=(datetime.now(UTC) - timedelta(minutes=5)).isoformat(),
        )

        self.assertEqual(
            {
                "type": type(result).__name__,
                "success": result.success,
                "error": result.error,
            },
            {
                "type": "ScheduledFollowUpError",
                "success": False,
                "error": "chat_schedule_follow_up_error_scheduled_for_in_the_past",
            },
        )

    async def test_happy_path_stores_the_pending_job(self) -> None:
        ctx = _ctx(thread_id="chat-42", resource_id="user-99")
        scheduled_for = (datetime.now(UTC) + timedelta(hours=2)).isoformat()

        result = await schedule_follow_up(
            ctx,
            title="Daily check-in",
            instruction="Check whether the issue was resolved and report back.",
            scheduled_for=scheduled_for,
        )

        self.assertIsInstance(result, ScheduledFollowUpSuccess)
        self.assertEqual(result.chat_id, "chat-42")
        self.assertEqual(result.user_id, "user-99")
        self.assertEqual(result.timezone, "Europe/Moscow")
        self.assertGreater(result.delay_ms, 0)
        self.create_job.assert_awaited_once_with(
            chat_id="chat-42",
            job_id=result.job_id,
            run_id="run-1",
            title="Daily check-in",
            instruction="Check whether the issue was resolved and report back.",
            scheduled_for=datetime.fromisoformat(result.scheduled_for),
            timezone="Europe/Moscow",
        )
        self.defer_job.assert_awaited_once_with(
            result.job_id, schedule_at=datetime.fromisoformat(result.scheduled_for)
        )


class TestScheduleFollowUpStoreFailure(unittest.IsolatedAsyncioTestCase):
    async def test_store_failure_is_reported(self) -> None:
        with patch(
            "src.tools.schedule_follow_up.ScheduledJobRepository.create",
            new=AsyncMock(side_effect=RuntimeError("db down")),
        ):
            result = await schedule_follow_up(
                _ctx(),
                title="Later",
                instruction="Do it",
                scheduled_for=(datetime.now(UTC) + timedelta(hours=1)).isoformat(),
            )

        self.assertFalse(result.success)
        self.assertEqual(
            result.error, "chat_schedule_follow_up_error_enqueue_failed"
        )


class TestScheduleFollowUpQueueFailure(unittest.IsolatedAsyncioTestCase):
    async def test_a_job_that_cannot_be_queued_removes_the_row(self) -> None:
        with (
            patch(
                "src.tools.schedule_follow_up.ScheduledJobRepository.create",
                new=AsyncMock(),
            ),
            patch(
                "src.tools.schedule_follow_up.defer_follow_up",
                new=AsyncMock(side_effect=RuntimeError("db down")),
            ),
            patch(
                "src.tools.schedule_follow_up.ScheduledJobRepository.delete_by_job_id",
                new=AsyncMock(),
            ) as delete,
        ):
            result = await schedule_follow_up(
                _ctx(),
                title="Later",
                instruction="Do it",
                scheduled_for=(datetime.now(UTC) + timedelta(hours=1)).isoformat(),
            )

        self.assertFalse(result.success)
        self.assertEqual(result.error, "chat_schedule_follow_up_error_enqueue_failed")
        delete.assert_awaited_once()


class TestScheduleFollowUpLimit(unittest.IsolatedAsyncioTestCase):
    async def test_limit_reached_returns_structured_error_without_queueing(
        self,
    ) -> None:
        with (
            patch(
                "src.tools.schedule_follow_up.ScheduledJobRepository.create",
                new=AsyncMock(
                    side_effect=ScheduledJobLimitError(
                        "Maximum of 20 pending follow-ups per chat reached."
                    )
                ),
            ),
            patch(
                "src.tools.schedule_follow_up.defer_follow_up",
                new=AsyncMock(),
            ) as defer,
        ):
            result = await schedule_follow_up(
                _ctx(),
                title="Later",
                instruction="Do it",
                scheduled_for=(datetime.now(UTC) + timedelta(hours=1)).isoformat(),
            )

        self.assertFalse(result.success)
        self.assertEqual(result.error, "chat_schedule_follow_up_error_limit_reached")
        self.assertIn("20", result.message)
        defer.assert_not_awaited()
