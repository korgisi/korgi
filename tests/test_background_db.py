"""The queue against Postgres: follow-ups fire at their time through the real
worker, a busy chat is tried again, and rows the queue lost are queued."""

from __future__ import annotations

import asyncio
import contextlib
import unittest
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

from procrastinate import PsycopgConnector
from shared_db_case import SharedDbTestCase
from sqlalchemy import text

from src.background import follow_ups, queueing, worker
from src.background.app import app
from src.background.worker import run_worker
from src.db.models import ScheduledJob
from src.workflow.scheduled_run import ThreadBusy

ENGINE = object()


class QueueCase(SharedDbTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        # Daily maintenance tasks are registered on the shared app with a
        # catch-up window, so starting a worker on a fresh test DB within that
        # window defers them alongside the follow-up jobs under test.
        no_periodic = patch.object(app.periodic_registry, "periodic_tasks", {})
        no_periodic.start()
        self.addCleanup(no_periodic.stop)
        self.replaced = app.replace_connector(PsycopgConnector(conninfo=self.url))
        self.replaced.__enter__()
        await app.open_async()

    async def asyncTearDown(self) -> None:
        # The queue's connections must be gone before the database is dropped.
        await app.close_async()
        self.replaced.__exit__(None, None, None)
        await super().asyncTearDown()

    async def add_row(self, job_id: str, scheduled_for: datetime) -> None:
        async with self.Session.begin() as session:
            session.add(
                ScheduledJob(
                    id=f"row-{job_id}",
                    chat_id="c1",
                    job_id=job_id,
                    title="Check in",
                    instruction="Say hi",
                    scheduled_for=scheduled_for,
                )
            )

    async def queued(self) -> list[tuple[str, str, str | None]]:
        async with self.engine.connect() as conn:
            rows = await conn.execute(
                text(
                    "SELECT task_name, status::text, queueing_lock"
                    " FROM procrastinate_jobs ORDER BY id"
                )
            )
            return [tuple(row) for row in rows]

    @contextlib.asynccontextmanager
    async def worker(self):
        task = asyncio.create_task(
            app.run_worker_async(
                name="test",
                install_signal_handlers=False,
                fetch_job_polling_interval=0.1,
                delete_jobs="successful",
                additional_context={"run_engine": ENGINE},
            )
        )
        try:
            yield
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def until(self, condition, timeout: float = 15) -> None:
        """Wait until `condition()` (a value or an awaitable) is truthy."""
        async with asyncio.timeout(timeout):
            while True:
                result = condition()
                if asyncio.iscoroutine(result):
                    result = await result
                if result:
                    return
                await asyncio.sleep(0.05)


class TestFollowUpFires(QueueCase):
    async def test_runs_at_its_time_and_not_before(self) -> None:
        calls: list[datetime] = []

        async def run(job, engine):
            self.assertIs(engine, ENGINE)
            self.assertEqual(job.jobId, "j1")
            calls.append(datetime.now(UTC))
            return {"status": "completed"}

        at = datetime.now(UTC) + timedelta(seconds=2)
        await self.add_row("j1", at)
        await queueing.defer_follow_up("j1", schedule_at=at)
        with patch.object(follow_ups, "run_scheduled_job", run):
            async with self.worker():
                await asyncio.sleep(1)
                self.assertEqual(calls, [])
                await self.until(lambda: calls)
        self.assertGreaterEqual(calls[0], at)
        self.assertLess(calls[0] - at, timedelta(seconds=3))

    async def test_busy_chat_is_tried_again(self) -> None:
        run = AsyncMock(side_effect=[ThreadBusy("other"), {"status": "completed"}])
        at = datetime.now(UTC) + timedelta(seconds=0.5)
        await self.add_row("j1", at)
        await queueing.defer_follow_up("j1", schedule_at=at)
        with (
            patch.object(follow_ups, "run_scheduled_job", run),
            patch.object(follow_ups, "BUSY_RETRY_SECONDS", 1),
        ):
            async with self.worker():
                await self.until(lambda: run.await_count == 2)
                await self.until(self.nothing_queued)

    async def nothing_queued(self) -> bool:
        return not await self.queued()


class TestPendingFollowUpsQueued(QueueCase):
    async def test_rows_without_a_job_are_queued_once(self) -> None:
        at = datetime.now(UTC) + timedelta(days=1)
        await self.add_row("lost", at)
        await self.add_row("queued", at)
        await queueing.defer_follow_up("queued", schedule_at=at)

        self.assertEqual(await follow_ups.defer_pending_follow_ups(), 1)
        self.assertEqual(await follow_ups.defer_pending_follow_ups(), 0)
        self.assertEqual(
            sorted(lock for _, _, lock in await self.queued()),
            ["follow-up:lost", "follow-up:queued"],
        )

    async def test_the_worker_queues_lost_rows_before_it_starts(self) -> None:
        await self.add_row("lost", datetime.now(UTC) + timedelta(days=1))
        task = asyncio.create_task(run_worker(ENGINE))  # type: ignore[arg-type]
        try:
            await self.until(self.queued)
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self.assertEqual(
            await self.queued(), [("follow_up.run", "todo", "follow-up:lost")]
        )


class TestShutdownMidFollowUp(QueueCase):
    async def test_a_running_follow_up_goes_back_to_the_queue(self) -> None:
        started = asyncio.Event()

        async def hangs(job, engine):
            started.set()
            await asyncio.Event().wait()

        await self.add_row("j1", datetime.now(UTC))
        await queueing.defer_follow_up("j1", schedule_at=datetime.now(UTC))
        with (
            patch.object(follow_ups, "run_scheduled_job", hangs),
            patch.object(worker, "SHUTDOWN_GRACEFUL_SECONDS", 0.5),
        ):
            task = asyncio.create_task(run_worker(ENGINE))  # type: ignore[arg-type]
            await asyncio.wait_for(started.wait(), 15)
            task.cancel()
            async with asyncio.timeout(10):
                with contextlib.suppress(asyncio.CancelledError):
                    await task

        self.assertEqual(
            await self.queued(), [("follow_up.run", "todo", "follow-up:j1")]
        )
        self.assertEqual(await follow_ups.defer_pending_follow_ups(), 0)


if __name__ == "__main__":
    unittest.main()
