from __future__ import annotations

import asyncio
import json
import unittest
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

from pydantic_ai import RunContext

from src.deps import RunDeps
from src.domain.scheduled_job.models import (
    PendingScheduledJob,
    ScheduledJobLimitError,
)
from src.tools.schedule_follow_up import (
    ScheduledFollowUpCancelSuccess,
    ScheduledFollowUpError,
    ScheduledFollowUpListSuccess,
    ScheduledFollowUpSuccess,
    schedule_follow_up,
)


def _ctx(
    *,
    thread_id: str = "thread-123",
    resource_id: str | None = "user-123",
    timezone: str | None = "Europe/Moscow",
    run_id: str | None = "run-1",
    incognito: bool = False,
    event_queue: asyncio.Queue[str | None] | None = None,
) -> RunContext[RunDeps]:
    deps = RunDeps(
        thread_id=thread_id,
        run_id=run_id,
        resource_id=resource_id,
        timezone=timezone,
        incognito=incognito,
        event_queue=event_queue,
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


class TestScheduleFollowUpListAndCancel(unittest.IsolatedAsyncioTestCase):
    async def test_incognito_is_rejected(self) -> None:
        result = await schedule_follow_up(_ctx(incognito=True), action="list")
        self.assertIsInstance(result, ScheduledFollowUpError)
        self.assertEqual(result.error, "schedule_follow_up_disabled_in_incognito")

    async def test_list_returns_pending_follow_ups_for_chat(self) -> None:
        due = datetime.now(UTC) + timedelta(hours=2)
        pending = PendingScheduledJob(
            job_id="fu-1",
            chat_id="chat-42",
            user_id="user-99",
            title="Check PR",
            instruction="Check whether CI passed.",
            scheduled_for=due,
            timezone="UTC",
            created_at=datetime.now(UTC),
        )
        with patch(
            "src.tools.schedule_follow_up.ScheduledJobRepository.list_pending_for_chat",
            new=AsyncMock(return_value=[pending]),
        ) as list_mock:
            result = await schedule_follow_up(
                _ctx(thread_id="chat-42", resource_id="user-99"),
                action="list",
            )

        self.assertIsInstance(result, ScheduledFollowUpListSuccess)
        assert isinstance(result, ScheduledFollowUpListSuccess)
        self.assertEqual(result.chat_id, "chat-42")
        self.assertEqual(len(result.follow_ups), 1)
        self.assertEqual(result.follow_ups[0].job_id, "fu-1")
        self.assertEqual(result.follow_ups[0].title, "Check PR")
        list_mock.assert_awaited_once_with("chat-42", "user-99")

    async def test_cancel_emits_sse_and_publishes_chat_updated(self) -> None:
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        with (
            patch(
                "src.tools.schedule_follow_up.ScheduledJobRepository.delete_owned",
                new=AsyncMock(return_value=True),
            ) as delete_mock,
            patch(
                "src.tools.schedule_follow_up.publish_chat_updated"
            ) as publish_mock,
        ):
            result = await schedule_follow_up(
                _ctx(
                    thread_id="chat-42",
                    resource_id="user-99",
                    run_id="run-7",
                    event_queue=queue,
                ),
                action="cancel",
                job_id="fu-1",
            )

        self.assertIsInstance(result, ScheduledFollowUpCancelSuccess)
        assert isinstance(result, ScheduledFollowUpCancelSuccess)
        self.assertEqual(result.cancelled_job_id, "fu-1")
        delete_mock.assert_awaited_once_with("fu-1", "chat-42", "user-99")
        publish_mock.assert_called_once_with("user-99", "chat-42")
        event = json.loads(queue.get_nowait() or "")
        self.assertEqual(event["type"], "data-follow-up")
        self.assertEqual(event["data"]["action"], "cancelled")
        self.assertEqual(event["data"]["followUp"]["jobId"], "fu-1")

    async def test_cancel_missing_job_returns_follow_up_not_found(self) -> None:
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        with patch(
            "src.tools.schedule_follow_up.ScheduledJobRepository.delete_owned",
            new=AsyncMock(return_value=False),
        ):
            result = await schedule_follow_up(
                _ctx(event_queue=queue),
                action="cancel",
                job_id="fu-missing",
            )

        self.assertIsInstance(result, ScheduledFollowUpError)
        assert isinstance(result, ScheduledFollowUpError)
        self.assertEqual(result.error, "follow_up_not_found")
        self.assertTrue(queue.empty())

    async def test_cancel_without_job_id_returns_error(self) -> None:
        result = await schedule_follow_up(_ctx(), action="cancel")
        self.assertIsInstance(result, ScheduledFollowUpError)
        assert isinstance(result, ScheduledFollowUpError)
        self.assertEqual(result.error, "chat_schedule_follow_up_error_missing_job_id")

    async def test_create_emits_data_follow_up_event(self) -> None:
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        due = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
        with (
            patch(
                "src.tools.schedule_follow_up.ScheduledJobRepository.create",
                new=AsyncMock(return_value=True),
            ),
            patch(
                "src.tools.schedule_follow_up.defer_follow_up",
                new=AsyncMock(),
            ),
            patch(
                "src.tools.schedule_follow_up.publish_chat_updated"
            ) as publish_mock,
        ):
            result = await schedule_follow_up(
                _ctx(
                    thread_id="chat-42",
                    resource_id="user-99",
                    run_id="run-7",
                    event_queue=queue,
                ),
                title="Ping me",
                instruction="Say hi",
                scheduled_for=due,
            )

        self.assertIsInstance(result, ScheduledFollowUpSuccess)
        publish_mock.assert_called_once_with("user-99", "chat-42")
        event = json.loads(queue.get_nowait() or "")
        self.assertEqual(event["type"], "data-follow-up")
        self.assertEqual(event["data"]["action"], "created")
        self.assertEqual(event["data"]["followUp"]["title"], "Ping me")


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
