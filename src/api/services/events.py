from __future__ import annotations

from collections.abc import AsyncIterator

from src.core.realtime import UserEventHub
from src.runs.chunks import KEEPALIVE_FRAME, event_frame

KEEPALIVE_SECONDS = 25


class EventsService:
    def __init__(self, hub: UserEventHub) -> None:
        self._hub = hub

    async def frames(self, user_id: str) -> AsyncIterator[str]:
        """SSE frames of the user's events, with keepalive comments."""
        async for event in self._hub.subscribe(user_id, KEEPALIVE_SECONDS):
            yield KEEPALIVE_FRAME if event is None else event_frame(
                event.kind, event.data
            )
