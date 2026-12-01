from __future__ import annotations

from src.api.schemas.notifications import Notification
from src.domain.notification.repository import NotificationRepository


class NotificationsService:
    async def list(self, user_id: str) -> list[Notification]:
        return [
            Notification.model_validate(row)
            for row in await NotificationRepository.list_for_user(user_id)
        ]

    async def mark_read(self, user_id: str, ids: list[str]) -> None:
        await NotificationRepository.mark_read(user_id, ids)
