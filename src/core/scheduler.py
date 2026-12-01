"""Supervisor for the process's long-running background tasks."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable, Coroutine
from typing import Any

logger = logging.getLogger(__name__)

TaskFactory = Callable[[], Coroutine[Any, Any, None]]


class Scheduler:
    """Runs named coroutines as asyncio tasks for the life of the app.

    A task that ends on its own (it should run until cancelled) is logged and
    makes `is_alive` false, which `/healthz` reports.
    """

    def __init__(self) -> None:
        self._factories: dict[str, TaskFactory] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._started = False

    def add(self, name: str, factory: TaskFactory) -> None:
        if self._started:
            raise RuntimeError("Cannot add tasks to a running scheduler")
        if name in self._factories:
            raise ValueError(f"Task '{name}' is already registered")
        self._factories[name] = factory

    async def start(self) -> None:
        if self._started:
            return
        self._started = True
        for name, factory in self._factories.items():
            task = asyncio.create_task(factory(), name=name)
            task.add_done_callback(self._log_end)
            self._tasks[name] = task

    async def stop(self) -> None:
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._tasks.clear()
        self._started = False

    def status(self) -> dict[str, bool]:
        return {name: not task.done() for name, task in self._tasks.items()}

    def is_alive(self) -> bool:
        return self._started and all(self.status().values())

    @staticmethod
    def _log_end(task: asyncio.Task[None]) -> None:
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            logger.error(
                "Background task '%s' crashed", task.get_name(), exc_info=error
            )
        else:
            logger.error("Background task '%s' ended unexpectedly", task.get_name())
