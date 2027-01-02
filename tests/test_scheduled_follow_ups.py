"""Scheduled follow-ups (the queue job, the run itself) and daily maintenance."""

from __future__ import annotations

import unittest
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from procrastinate import RetryDecision
from procrastinate.exceptions import AlreadyEnqueued
from procrastinate.jobs import Job
from procrastinate.testing import InMemoryConnector

from src.background import follow_ups, queueing
from src.background import maintenance as maintenance_tasks
from src.background.app import app
from src.background.retry import DoublingBackoff
from src.core import maintenance
from src.domain.scheduled_job.repository import PendingScheduledJob
from src.jobs import file_cleanup as file_cleanup_job
from src.jobs import incognito_purge as incognito_purge_job
from src.jobs.payloads import ChatTriggerJob
from src.runs.models import ActiveRun, RunOutcome, StartResult
from src.workflow import scheduled_run

JOB = {
    "jobId": "j1",
    "chatId": "c1",
    "userId": "u1",
    "title": "Check in",
    "instruction": "Say hi",
    "scheduledFor": "2026-01-01T09:00:00+00:00",
    "timezone": "Europe/London",
}


class FakeEngine:
    """Starts runs that end at once with the given outcome."""

    def __init__(self) -> None:
        self.jobs = []
        self.kind = "started"
        self.outcome = RunOutcome("completed")
        self.active: ActiveRun | None = None

    async def start(self, job):
        self.jobs.append(job)
        if self.kind != "started":
            return StartResult(self.kind, self.active)
        run = ActiveRun(id=job.id, chat_id=job.chat_id, user_id=job.user_id)
        run.outcome = self.outcome
        run.finished.set()
        return StartResult("started", run)


class TestRunScheduledJob(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.engine = FakeEngine()
        self.notification = SimpleNamespace(
            id="n1",
            user_id="u1",
            chat_id="c1",
            job_id="j1",
            kind="scheduled_follow_up_completed",
            title="Check in",
            body="Hi",
            read_at=None,
            created_at=datetime(2026, 1, 1, 9, 1),
            updated_at=datetime(2026, 1, 1, 9, 1),
        )
        self.create_notification = AsyncMock(return_value=self.notification)
        self.publish_notification = Mock()
        self.publish_chat = Mock()
        self.push = AsyncMock(return_value=1)
        self.chat = SimpleNamespace(id="c1", user_id="u1", is_incognito=False)
        self.delete_job = AsyncMock()
        self.reply = (
            "completed",
            [
                {
                    "kind": "response",
                    "parts": [
                        {"part_kind": "tool-call", "tool_name": "x"},
                        {"part_kind": "text", "content": "**Hi** there"},
                    ],
                }
            ],
        )
        patches = [
            patch.object(
                scheduled_run.NotificationRepository,
                "exists_for_job",
                AsyncMock(return_value=False),
            ),
            patch.object(
                scheduled_run.NotificationRepository,
                "create_for_finished_job",
                self.create_notification,
            ),
            patch.object(
                scheduled_run.MessageRepository,
                "message_exists",
                AsyncMock(return_value=False),
            ),
            patch.object(
                scheduled_run.MessageRepository,
                "get_run_reply",
                AsyncMock(side_effect=lambda _id: self.reply),
            ),
            patch.object(
                scheduled_run.ChatRepository,
                "get_chat",
                AsyncMock(side_effect=lambda _id: self.chat),
            ),
            patch.object(
                scheduled_run.UserRepository,
                "get_contact",
                AsyncMock(return_value=SimpleNamespace(id="u1", email="u@x.io")),
            ),
            patch.object(
                scheduled_run.ScheduledJobRepository,
                "delete_by_job_id",
                self.delete_job,
            ),
            patch.object(
                scheduled_run, "publish_notification_created", self.publish_notification
            ),
            patch.object(scheduled_run, "publish_chat_updated", self.publish_chat),
            patch.object(scheduled_run, "push_notification", self.push),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    async def run_job(self, **overrides):
        job = ChatTriggerJob.model_validate({**JOB, **overrides})
        return await scheduled_run.run_scheduled_job(job, self.engine)

    async def test_completed_run_notifies_and_nudges(self) -> None:
        self.assertEqual(await self.run_job(), {"status": "completed"})
        (job,) = self.engine.jobs
        self.assertEqual(job.id, "scheduled-trigger:j1")
        self.assertEqual(job.assistant_message_id, "scheduled-assistant:j1")
        self.assertEqual(job.kind, "scheduled_job")
        self.assertEqual(job.user_id, "u1")
        self.assertEqual(job.chat_id, "c1")
        self.assertEqual(job.user_message.role, "data")
        self.assertEqual(
            job.user_message.parts[0]["data"],
            {
                "jobId": "j1",
                "title": "Check in",
                "scheduledFor": JOB["scheduledFor"],
                "timezone": "Europe/London",
            },
        )
        expected_prompt = scheduled_run.scheduled_trigger_prompt(
            ChatTriggerJob.model_validate(JOB)
        )
        self.assertEqual(job.messages[0]["parts"][0]["text"], expected_prompt)
        self.assertIn("Check in", expected_prompt)
        self.assertIn("Execute this scheduled follow-up now", expected_prompt)
        self.assertIn("Say hi", expected_prompt)
        kwargs = self.create_notification.await_args.kwargs
        self.assertEqual(kwargs["kind"], "scheduled_follow_up_completed")
        self.assertEqual(kwargs["body"], "Hi there")
        payload = self.publish_notification.call_args.args[1]
        self.assertEqual(payload["jobId"], "j1")
        self.assertEqual(payload["createdAt"], "2026-01-01T09:01:00")
        self.publish_chat.assert_called_once_with("u1", "c1")
        self.push.assert_awaited_once_with(self.notification)

    async def test_incognito_chat_is_notified_without_a_push(self) -> None:
        self.chat = SimpleNamespace(id="c1", user_id="u1", is_incognito=True)
        self.assertEqual(await self.run_job(), {"status": "completed"})
        self.assertTrue(self.engine.jobs[0].is_incognito)
        self.create_notification.assert_awaited_once()
        self.push.assert_not_awaited()

    async def test_busy_chat_raises_without_notifying(self) -> None:
        self.engine.kind = "busy"
        self.engine.active = ActiveRun(id="other-run", chat_id="c1", user_id="u1")
        with self.assertRaises(scheduled_run.ThreadBusy) as caught:
            await self.run_job()
        self.assertEqual(caught.exception.active_run_id, "other-run")
        self.create_notification.assert_not_awaited()

    async def test_own_attempt_still_running_is_busy(self) -> None:
        self.engine.kind = "attached"
        self.engine.active = ActiveRun(
            id="scheduled-trigger:j1", chat_id="c1", user_id="u1"
        )
        with self.assertRaises(scheduled_run.ThreadBusy):
            await self.run_job()

    async def test_run_that_already_ran_is_settled_from_what_it_stored(self) -> None:
        self.engine.kind = "duplicate"
        self.assertEqual(await self.run_job(), {"status": "completed"})
        self.create_notification.assert_awaited_once()

    async def test_existing_notification_is_duplicate_and_clears_job(self) -> None:
        with patch.object(
            scheduled_run.NotificationRepository,
            "exists_for_job",
            AsyncMock(return_value=True),
        ):
            self.assertEqual(await self.run_job(), {"status": "duplicate"})
        self.delete_job.assert_awaited_once_with("j1")
        self.assertEqual(self.engine.jobs, [])

    async def test_missing_chat_fails_permanently(self) -> None:
        with patch.object(
            scheduled_run.ChatRepository, "get_chat", AsyncMock(return_value=None)
        ), self.assertRaises(scheduled_run.ScheduledRunFailed):
            await self.run_job()

    async def test_rejected_run_fails_permanently(self) -> None:
        self.engine.outcome = RunOutcome("rejected", "chat_not_found")
        with self.assertRaises(scheduled_run.ScheduledRunFailed):
            await self.run_job()

    async def test_run_without_completed_reply_notifies_the_failure(self) -> None:
        self.reply = ("failed", [])
        self.assertEqual(await self.run_job(), {"status": "failed"})
        kwargs = self.create_notification.await_args.kwargs
        self.assertEqual(kwargs["kind"], "scheduled_follow_up_failed")
        self.assertIsNone(kwargs["body"])

    async def test_waiting_input_run_does_not_emit_premature_failure_and_settles_later(
        self,
    ) -> None:
        self.reply = ("waiting_input", [])
        self.assertEqual(await self.run_job(), {"status": "waiting_input"})
        self.create_notification.assert_not_awaited()
        self.delete_job.assert_not_awaited()
        self.publish_chat.assert_called_once_with("u1", "c1")

        # Once the user answers and the resumed run completes, settle_scheduled_run
        # writes the completion notification and pushes it.
        self.reply = (
            "completed",
            [
                {
                    "kind": "response",
                    "parts": [{"part_kind": "text", "content": "Approved follow-up done"}],
                }
            ],
        )
        with patch.object(
            scheduled_run.ScheduledJobRepository,
            "get_pending",
            AsyncMock(return_value=pending("j1")),
        ):
            settled = await scheduled_run.settle_scheduled_run(
                "scheduled-trigger:j1", incognito=False
            )
        self.assertTrue(settled)
        self.create_notification.assert_awaited_once()
        self.assertEqual(
            self.create_notification.await_args.kwargs["kind"],
            "scheduled_follow_up_completed",
        )
        self.assertEqual(
            self.create_notification.await_args.kwargs["body"],
            "Approved follow-up done",
        )


def pending(job_id: str = "j1", **overrides) -> PendingScheduledJob:
    data = {
        "job_id": job_id,
        "chat_id": "c1",
        "user_id": "u1",
        "title": "Check in",
        "instruction": "Say hi",
        "scheduled_for": datetime(2026, 1, 1, 9, 0, tzinfo=UTC),
        "timezone": "Europe/London",
    }
    data.update(overrides)
    return PendingScheduledJob(**data)


def context(engine: object, attempts: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        job=SimpleNamespace(attempts=attempts),
        additional_context={"run_engine": engine},
    )


class TestFollowUpJob(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.engine = object()
        self.run_job = AsyncMock(return_value={"status": "completed"})
        self.notify = AsyncMock()
        self.delete_job = AsyncMock()
        self.defer = AsyncMock()
        self.pending: PendingScheduledJob | None = pending()
        patches = [
            patch.object(follow_ups, "run_scheduled_job", self.run_job),
            patch.object(follow_ups, "defer_follow_up", self.defer),
            patch.object(
                follow_ups.ScheduledJobRepository,
                "get_pending",
                AsyncMock(side_effect=lambda _id: self.pending),
            ),
            patch.object(
                follow_ups.ScheduledJobRepository, "delete_by_job_id", self.delete_job
            ),
            patch.object(
                follow_ups.NotificationRepository,
                "create_for_finished_job",
                self.notify,
            ),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    async def run_follow_up(self, attempts: int = 0) -> None:
        await follow_ups.run_follow_up(context(self.engine, attempts), job_id="j1")

    async def test_runs_the_stored_follow_up_on_the_engine(self) -> None:
        await self.run_follow_up()
        payload, engine = self.run_job.await_args.args
        self.assertIs(engine, self.engine)
        self.assertEqual(payload.jobId, "j1")
        self.assertEqual(payload.userId, "u1")
        self.assertEqual(payload.scheduledFor, "2026-01-01T09:00:00+00:00")
        self.assertEqual(payload.timezone, "Europe/London")
        self.defer.assert_not_awaited()
        self.notify.assert_not_awaited()

    async def test_a_follow_up_that_is_gone_is_skipped(self) -> None:
        self.pending = None
        await self.run_follow_up()
        self.run_job.assert_not_awaited()

    async def test_busy_chat_is_queued_again_after_a_pause(self) -> None:
        self.run_job.side_effect = scheduled_run.ThreadBusy("other")
        await self.run_follow_up(attempts=3)
        self.defer.assert_awaited_once_with(
            "j1", schedule_in={"seconds": follow_ups.BUSY_RETRY_SECONDS}
        )
        self.notify.assert_not_awaited()

    async def test_failure_is_raised_so_the_queue_retries_it(self) -> None:
        self.run_job.side_effect = RuntimeError("db down")
        with self.assertRaises(RuntimeError):
            await self.run_follow_up(attempts=follow_ups.MAX_ATTEMPTS - 2)
        self.notify.assert_not_awaited()

    async def test_last_failure_gives_up_with_a_notification(self) -> None:
        self.run_job.side_effect = RuntimeError("db down")
        with self.assertLogs("src.background.follow_ups", level="ERROR"):
            await self.run_follow_up(attempts=follow_ups.MAX_ATTEMPTS - 1)
        kwargs = self.notify.await_args.kwargs
        self.assertEqual(kwargs["kind"], "scheduled_follow_up_failed")
        self.assertEqual(kwargs["job_id"], "j1")

    async def test_permanent_failure_gives_up_at_once(self) -> None:
        self.run_job.side_effect = scheduled_run.ScheduledRunFailed("Chat not found")
        with self.assertLogs("src.background.follow_ups", level="ERROR"):
            await self.run_follow_up()
        self.notify.assert_awaited_once()

    async def test_failed_notification_still_drops_the_job(self) -> None:
        self.run_job.side_effect = scheduled_run.ScheduledRunFailed("Chat not found")
        self.notify.side_effect = RuntimeError("fk")
        with self.assertLogs("src.background.follow_ups", level="ERROR"):
            await self.run_follow_up()
        self.delete_job.assert_awaited_once_with("j1")


class TestPendingFollowUps(unittest.IsolatedAsyncioTestCase):
    async def test_queues_rows_without_a_waiting_job(self) -> None:
        rows = [pending("a"), pending("b"), pending("c")]
        defer = AsyncMock(side_effect=[None, AlreadyEnqueued(), None])
        with (
            patch.object(
                follow_ups.ScheduledJobRepository,
                "list_pending",
                AsyncMock(return_value=rows),
            ),
            patch.object(follow_ups, "defer_follow_up", defer),
        ):
            self.assertEqual(await follow_ups.defer_pending_follow_ups(), 2)
        self.assertEqual([c.args[0] for c in defer.await_args_list], ["a", "b", "c"])
        self.assertEqual(
            defer.await_args_list[0].kwargs,
            {"schedule_at": datetime(2026, 1, 1, 9, 0, tzinfo=UTC)},
        )


class TestQueueing(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.connector = InMemoryConnector()
        replaced = app.replace_connector(self.connector)
        replaced.__enter__()
        self.addCleanup(replaced.__exit__, None, None, None)
        await app.open_async()
        self.addAsyncCleanup(app.close_async)

    async def test_follow_up_job_waits_for_its_time_and_is_queued_once(self) -> None:
        at = datetime(2030, 1, 1, 9, 0, tzinfo=UTC)
        await queueing.defer_follow_up("j1", schedule_at=at)
        (job,) = self.connector.jobs.values()
        self.assertEqual(job["task_name"], "follow_up.run")
        self.assertEqual(job["args"], {"job_id": "j1"})
        self.assertEqual(job["scheduled_at"], at)
        self.assertEqual(job["queueing_lock"], "follow-up:j1")
        with self.assertRaises(AlreadyEnqueued):
            await queueing.defer_follow_up("j1", schedule_at=at)
        await queueing.defer_follow_up("j2", schedule_at=at)
        self.assertEqual(len(self.connector.jobs), 2)

    async def test_chat_title_job_carries_the_text(self) -> None:
        await queueing.defer_chat_title(chat_id="c1", user_id="u1", text="Plan a trip")
        (job,) = self.connector.jobs.values()
        self.assertEqual(job["task_name"], "chat_title.generate")
        self.assertEqual(
            job["args"], {"chat_id": "c1", "user_id": "u1", "text": "Plan a trip"}
        )

    async def test_no_text_queues_nothing(self) -> None:
        await queueing.defer_chat_title(chat_id="c1", user_id="u1", text="")
        self.assertEqual(self.connector.jobs, {})

    async def test_a_chat_title_that_cannot_be_queued_is_only_logged(self) -> None:
        with (
            patch.object(
                queueing.app,
                "configure_task",
                side_effect=RuntimeError("db down"),
            ),
            self.assertLogs("src.background.queueing", level="ERROR"),
        ):
            await queueing.defer_chat_title(chat_id="c1", user_id="u1", text="hi")


class TestDoublingBackoff(unittest.TestCase):
    def decide(self, attempts: int) -> RetryDecision | None:
        strategy = DoublingBackoff(base_seconds=30, max_attempts=5)
        job = Job(id=1, queue="q", lock=None, queueing_lock=None, task_name="t",
                  task_kwargs={}, attempts=attempts)
        return strategy.get_retry_decision(exception=RuntimeError(), job=job)

    def test_delay_doubles_until_the_attempts_run_out(self) -> None:
        def delay(attempts: int) -> float:
            decision = self.decide(attempts)
            assert decision is not None and decision.retry_at is not None
            return (decision.retry_at - datetime.now(UTC)).total_seconds()

        for attempts, expected in enumerate([30, 60, 120, 240]):
            self.assertAlmostEqual(delay(attempts), expected, delta=2)
        self.assertIsNone(self.decide(4))


class TestNotificationBody(unittest.TestCase):
    def test_strips_markdown_and_truncates(self) -> None:
        body = scheduled_run.notification_body(
            [
                {"kind": "request", "parts": [{"part_kind": "text", "content": "no"}]},
                {
                    "kind": "response",
                    "parts": [{"part_kind": "text", "content": "# Title\n\n- *a* `b`"}],
                },
                {
                    "kind": "response",
                    "parts": [{"part_kind": "text", "content": "x" * 300}],
                },
            ]
        )
        assert body is not None
        self.assertTrue(body.startswith("Title\na b\n"))
        self.assertEqual(len(body), 240)

    def test_no_text_is_none(self) -> None:
        self.assertIsNone(scheduled_run.notification_body([]))


class TestMaintenance(unittest.IsolatedAsyncioTestCase):
    def test_env_parsing_falls_back(self) -> None:
        self.assertEqual(maintenance.ttl_hours(None), 24)
        self.assertEqual(maintenance.ttl_hours("-1"), 24)
        self.assertEqual(maintenance.ttl_hours("abc"), 24)
        self.assertEqual(maintenance.ttl_hours("6"), 6)
        self.assertEqual(maintenance.run_hour("25", 3), 3)
        self.assertEqual(maintenance.run_hour("7", 3), 7)

    def test_cutoff_is_naive_utc(self) -> None:
        now = datetime(2026, 1, 2, 12, 0, tzinfo=UTC)
        self.assertEqual(maintenance.cutoff("12", now), datetime(2026, 1, 2, 0, 0))


class TestMaintenanceSchedule(unittest.TestCase):
    def test_each_job_is_periodic_at_its_daily_utc_hour(self) -> None:
        hours = maintenance.maintenance_schedule()
        periodic = {
            pt.task.name: pt.cron
            for pt in app.periodic_registry.periodic_tasks.values()
            if pt.task.name.startswith("maintenance.")
        }
        self.assertEqual(
            periodic,
            {
                "maintenance.incognito-purge": f"0 {hours['incognito-purge']} * * *",
                "maintenance.file-cleanup": f"0 {hours['file-cleanup']} * * *",
            },
        )

    def test_purge_runs_before_the_cleanup_that_collects_its_files(self) -> None:
        hours = maintenance.maintenance_schedule()
        self.assertLess(hours["incognito-purge"], hours["file-cleanup"])


class TestMaintenanceTasks(unittest.IsolatedAsyncioTestCase):
    async def test_tasks_run_their_jobs(self) -> None:
        with (
            patch.object(maintenance_tasks, "incognito_purge", AsyncMock()) as purge,
            patch.object(maintenance_tasks, "file_cleanup", AsyncMock()) as cleanup,
        ):
            await maintenance_tasks.run_incognito_purge(0)
            await maintenance_tasks.run_file_cleanup(0)
        purge.assert_awaited_once()
        cleanup.assert_awaited_once()


class TestMaintenanceJobs(unittest.IsolatedAsyncioTestCase):
    async def test_incognito_purge_runs_batches_until_short(self) -> None:
        delete = AsyncMock(side_effect=[500, 3])
        with patch.object(
            incognito_purge_job.ChatRepository, "delete_incognito_older_than", delete
        ):
            result = await incognito_purge_job.incognito_purge()
        self.assertEqual(result["deleted"], 503)
        self.assertEqual(delete.await_count, 2)

    async def test_file_cleanup_sums_batches(self) -> None:
        delete = AsyncMock(side_effect=[(500, 10), (2, 1)])
        storage = Mock()
        with (
            patch.object(file_cleanup_job.FileRepository, "delete_orphaned", delete),
            patch.object(file_cleanup_job, "get_storage", return_value=storage),
        ):
            result = await file_cleanup_job.file_cleanup()
        self.assertEqual(result, {"deletedRows": 502, "deletedObjects": 11})
        self.assertIs(
            delete.await_args.kwargs["delete_objects"], storage.delete
        )


if __name__ == "__main__":
    unittest.main()
