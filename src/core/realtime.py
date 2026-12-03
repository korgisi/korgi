"""User-level realtime events (`GET /api/v1/events`).

One process serves everything, so events go straight from the code that causes
them to the user's open connections; nothing is stored or replayed, and
clients refetch after they reconnect. A subscriber that falls behind loses its
oldest events instead of holding anything up.
"""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

CHAT_UPDATED = "chat.updated"
BOT_UPDATED = "bot.updated"
GOAL_UPDATED = "goal.updated"
NOTIFICATION_CREATED = "notification.created"
RUN_STATUS = "run.status"

SUBSCRIBER_QUEUE_SIZE = 256


@dataclass(frozen=True)
class UserEvent:
    kind: str
    data: dict[str, Any]


class UserEventHub:
    def __init__(self, queue_size: int = SUBSCRIBER_QUEUE_SIZE) -> None:
        self._queue_size = queue_size
        self._subscribers: dict[str, set[asyncio.Queue[UserEvent]]] = defaultdict(set)

    def publish(self, user_id: str, kind: str, data: dict[str, Any]) -> None:
        event = UserEvent(kind, data)
        for queue in self._subscribers.get(user_id, ()):
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(event)

    def subscriber_count(self, user_id: str) -> int:
        return len(self._subscribers.get(user_id, ()))

    async def subscribe(
        self, user_id: str, keepalive_seconds: float | None = None
    ) -> AsyncIterator[UserEvent | None]:
        """Yield the user's events as they happen. With `keepalive_seconds`,
        `None` is yielded after that long without one."""
        queue: asyncio.Queue[UserEvent] = asyncio.Queue(self._queue_size)
        self._subscribers[user_id].add(queue)
        try:
            while True:
                try:
                    yield await asyncio.wait_for(queue.get(), keepalive_seconds)
                except TimeoutError:
                    yield None
        finally:
            subscribers = self._subscribers[user_id]
            subscribers.discard(queue)
            if not subscribers:
                del self._subscribers[user_id]


user_events = UserEventHub()


def publish_chat_updated(user_id: str, chat_id: str) -> None:
    """Tell the user's clients to refetch `chat_id`."""
    user_events.publish(user_id, CHAT_UPDATED, {"chatId": chat_id})


def publish_bot_updated(user_id: str, bot_id: str) -> None:
    """Tell the user's clients to refetch bots after create/update/delete."""
    user_events.publish(user_id, BOT_UPDATED, {"botId": bot_id})


def publish_goal_updated(user_id: str, goal: dict[str, Any]) -> None:
    """Tell the user's clients about a goal state/progress update."""
    user_events.publish(user_id, GOAL_UPDATED, {"goal": goal})


def publish_notification_created(user_id: str, notification: dict[str, Any]) -> None:
    """Tell the user's clients about a new notification (camelCase row, as
    the app's `Notification` type)."""
    user_events.publish(user_id, NOTIFICATION_CREATED, {"notification": notification})


def publish_run_status(
    user_id: str,
    chat_id: str,
    run_id: str,
    status: str,
    *,
    stop_reason: str | None = None,
) -> None:
    payload: dict[str, Any] = {"runId": run_id, "chatId": chat_id, "status": status}
    if stop_reason is not None:
        payload["stopReason"] = stop_reason
    user_events.publish(user_id, RUN_STATUS, payload)
