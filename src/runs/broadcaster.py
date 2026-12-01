"""Fan-out of one run's output to every connected client.

The run publishes each UI-message chunk once; every subscriber reads it from
a shared, bounded ring buffer at its own pace. A subscriber that connects late
or reconnects starts at the oldest buffered chunk (the beginning of the run,
unless more than `max_chunks` were published) and then follows the live tail.
Publishing never waits for a reader, so a slow or stalled client can't hold up
the run.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator

# A turn is a few thousand chunks; this only guards memory against a runaway.
DEFAULT_MAX_CHUNKS = 50_000


class RunBroadcaster:
    def __init__(self, max_chunks: int = DEFAULT_MAX_CHUNKS) -> None:
        self._chunks: deque[str] = deque()
        self._max_chunks = max_chunks
        # Chunks pushed out of the buffer; `_dropped + index` is a chunk's
        # absolute position, which subscribers use as their cursor.
        self._dropped = 0
        self._closed = False
        self._waiters: set[asyncio.Future[None]] = set()
        self._subscribers = 0

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def last_chunk(self) -> str | None:
        return self._chunks[-1] if self._chunks else None

    @property
    def subscriber_count(self) -> int:
        return self._subscribers

    def publish(self, chunk: str) -> None:
        if self._closed:
            return
        self._chunks.append(chunk)
        if len(self._chunks) > self._max_chunks:
            self._chunks.popleft()
            self._dropped += 1
        self._wake()

    def close(self) -> None:
        """No more chunks: subscribers finish after draining the buffer."""
        self._closed = True
        self._wake()

    def _wake(self) -> None:
        for waiter in self._waiters:
            if not waiter.done():
                waiter.set_result(None)

    async def subscribe(
        self, idle_timeout: float | None = None
    ) -> AsyncIterator[str | None]:
        """Yield the buffered chunks, then live ones, until the run is closed.

        With `idle_timeout`, `None` is yielded whenever that many seconds pass
        without a new chunk, so callers can send a heartbeat.
        """
        self._subscribers += 1
        try:
            position = self._dropped
            while True:
                position = max(position, self._dropped)
                while position - self._dropped < len(self._chunks):
                    yield self._chunks[position - self._dropped]
                    position = max(position + 1, self._dropped)
                if self._closed:
                    return
                waiter: asyncio.Future[None] = asyncio.get_running_loop().create_future()
                self._waiters.add(waiter)
                try:
                    await asyncio.wait_for(waiter, idle_timeout)
                except TimeoutError:
                    yield None
                finally:
                    self._waiters.discard(waiter)
        finally:
            self._subscribers -= 1
