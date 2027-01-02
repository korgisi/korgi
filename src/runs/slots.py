"""In-process priority execution slot limiter for `RunEngine`.

Admits runs immediately while bounding the number of step loops executing
concurrently against OpenRouter and Postgres:

- Priority 0: interactive user chat turns, question answers, and manual resumes.
- Priority 1: bot-to-bot handoffs (`target_bot_id` set).
- Priority 2: background runs (`scheduled_job` follow-ups/routines, `goal` segments).

Background runs stay capped below `max_concurrent` by `interactive_headroom`
(while always receiving at least 1 slot when `max_concurrent >= 1`) so
background bursts cannot starve interactive user turns.
"""

from __future__ import annotations

import asyncio
import contextlib
import heapq
from typing import Literal

from src.runs.models import RunJob

PRIORITY_INTERACTIVE = 0
PRIORITY_HANDOFF = 1
PRIORITY_BACKGROUND = 2
DEFAULT_INTERACTIVE_HEADROOM = 2

SlotAcquireOutcome = Literal["acquired", "aborted", "interrupted"]


def run_priority_for_job(job: RunJob) -> int:
    """Return the scheduling priority for `job` (lower runs first)."""
    if job.kind == "chat":
        return (
            PRIORITY_HANDOFF if job.target_bot_id is not None else PRIORITY_INTERACTIVE
        )
    return PRIORITY_BACKGROUND


class RunSlotLimiter:
    """Asyncio priority slot limiter with reserved headroom for non-background runs."""

    def __init__(
        self,
        max_concurrent: int | None = None,
        *,
        interactive_headroom: int = DEFAULT_INTERACTIVE_HEADROOM,
    ) -> None:
        self._max_concurrent = (
            max_concurrent if (max_concurrent is not None and max_concurrent > 0) else 0
        )
        self._effective_headroom = (
            min(max(0, interactive_headroom), max(0, self._max_concurrent - 1))
            if self._max_concurrent > 0
            else 0
        )
        self._background_limit = self._max_concurrent - self._effective_headroom
        self._in_use: int = 0
        self._seq: int = 0
        self._waiters: list[tuple[int, int, asyncio.Future[bool]]] = []

    @property
    def max_concurrent(self) -> int:
        return self._max_concurrent

    @property
    def background_limit(self) -> int:
        return self._background_limit

    @property
    def in_use(self) -> int:
        return self._in_use

    @property
    def waiting_count(self) -> int:
        return sum(1 for _, _, fut in self._waiters if not fut.done())

    def _can_acquire(self, priority: int) -> bool:
        if self._max_concurrent == 0:
            return True
        limit = (
            self._background_limit
            if priority >= PRIORITY_BACKGROUND
            else self._max_concurrent
        )
        return self._in_use < limit

    def try_acquire(self, priority: int) -> bool:
        """Acquire a slot immediately if capacity permits for `priority`."""
        if self._max_concurrent == 0:
            return True
        if self._can_acquire(priority):
            self._in_use += 1
            return True
        return False

    async def acquire_wait(
        self,
        priority: int,
        *,
        abort_event: asyncio.Event,
        interrupt_event: asyncio.Event,
    ) -> SlotAcquireOutcome:
        """Wait until a slot is acquired for `priority`, or abort/interrupt fires."""
        if abort_event.is_set():
            return "aborted"
        if interrupt_event.is_set():
            return "interrupted"
        if self.try_acquire(priority):
            return "acquired"

        slot_fut: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        heapq.heappush(self._waiters, (priority, self._seq, slot_fut))
        self._seq += 1

        abort_task = asyncio.create_task(abort_event.wait())
        interrupt_task = asyncio.create_task(interrupt_event.wait())
        try:
            await asyncio.wait(
                {slot_fut, abort_task, interrupt_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
        except asyncio.CancelledError:
            if (
                slot_fut.done()
                and not slot_fut.cancelled()
                and slot_fut.result() is True
            ):
                self.release()
            else:
                slot_fut.cancel()
            raise
        finally:
            for task in (abort_task, interrupt_task):
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

        if abort_event.is_set() or interrupt_event.is_set():
            if (
                slot_fut.done()
                and not slot_fut.cancelled()
                and slot_fut.result() is True
            ):
                self.release()
            else:
                slot_fut.cancel()
            return "aborted" if abort_event.is_set() else "interrupted"

        return "acquired"

    def release(self) -> None:
        """Release a held slot and wake eligible highest-priority waiters."""
        if self._max_concurrent == 0:
            return
        self._in_use = max(0, self._in_use - 1)
        self._dispatch()

    def _dispatch(self) -> None:
        while self._waiters:
            priority, _, fut = self._waiters[0]
            if fut.done():
                heapq.heappop(self._waiters)
                continue
            if not self._can_acquire(priority):
                break
            heapq.heappop(self._waiters)
            self._in_use += 1
            fut.set_result(True)
