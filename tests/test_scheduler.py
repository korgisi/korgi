"""Scheduler: start/stop of background tasks and liveness."""

import asyncio
import unittest

from src.core.scheduler import Scheduler


async def run_forever() -> None:
    await asyncio.Event().wait()


async def crash() -> None:
    raise RuntimeError("boom")


class TestScheduler(unittest.IsolatedAsyncioTestCase):
    async def test_not_alive_before_start(self) -> None:
        self.assertFalse(Scheduler().is_alive())

    async def test_runs_tasks_until_stopped(self) -> None:
        scheduler = Scheduler()
        scheduler.add("loop", run_forever)
        await scheduler.start()
        self.assertTrue(scheduler.is_alive())
        self.assertEqual(scheduler.status(), {"loop": True})
        await scheduler.stop()
        self.assertFalse(scheduler.is_alive())
        self.assertEqual(scheduler.status(), {})

    async def test_crashed_task_makes_it_unhealthy(self) -> None:
        scheduler = Scheduler()
        scheduler.add("loop", run_forever)
        scheduler.add("bad", crash)
        await scheduler.start()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        self.assertFalse(scheduler.is_alive())
        self.assertEqual(scheduler.status(), {"loop": True, "bad": False})
        await scheduler.stop()

    async def test_stop_runs_cleanup_of_tasks(self) -> None:
        cleaned = asyncio.Event()

        async def task() -> None:
            try:
                await asyncio.Event().wait()
            finally:
                cleaned.set()

        scheduler = Scheduler()
        scheduler.add("t", task)
        await scheduler.start()
        await asyncio.sleep(0)
        await scheduler.stop()
        self.assertTrue(cleaned.is_set())

    async def test_rejects_duplicate_and_late_registration(self) -> None:
        scheduler = Scheduler()
        scheduler.add("a", run_forever)
        with self.assertRaises(ValueError):
            scheduler.add("a", run_forever)
        await scheduler.start()
        with self.assertRaises(RuntimeError):
            scheduler.add("b", run_forever)
        await scheduler.stop()


if __name__ == "__main__":
    unittest.main()
