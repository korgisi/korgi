"""Test fault injectors for the run loop's named checkpoints (see `src.workflow.faults`)."""

from __future__ import annotations

import asyncio


class PauseAt:
    """Holds the run at one checkpoint until the test releases it.

    The first time the run reaches `point`, `reached` is set and the run waits.
    Shutting the engine down while it waits cancels the run the way a server
    restart does. Later checkpoints pass straight through.
    """

    def __init__(self, point: str) -> None:
        self.point = point
        self.reached = asyncio.Event()
        self.run_id: str | None = None
        self._released = asyncio.Event()
        self._armed = True

    async def checkpoint(self, point: str, run_id: str | None) -> None:
        if point != self.point or not self._armed:
            return
        self._armed = False
        self.run_id = run_id
        self.reached.set()
        await self._released.wait()

    def release(self) -> None:
        self._released.set()


class FailAt:
    """Raises an exception the first time a run reaches `point`."""

    def __init__(self, point: str, error: Exception | None = None) -> None:
        self.point = point
        self.error = error or RuntimeError(f"Injected failure at {point}")
        self.run_id: str | None = None
        self._armed = True

    async def checkpoint(self, point: str, run_id: str | None) -> None:
        if point != self.point or not self._armed:
            return
        self._armed = False
        self.run_id = run_id
        raise self.error
