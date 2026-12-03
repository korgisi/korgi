from __future__ import annotations

from src.api.errors import ApiError, ApiErrorCode
from src.api.schemas.memory import MemoryItem
from src.db.models import UserMemory
from src.domain.bot.repository import BotRepository
from src.domain.user_memory.models import MAX_MEMORIES_PER_USER
from src.domain.user_memory.repository import UserMemoryRepository


class MemoryService:
    """Manages persistent cross-chat facts for regular chats (`bot_id = None`)
    or for a specific Korgi bot (`bot_id = <id>`)."""

    @staticmethod
    def _to_schema(row: UserMemory) -> MemoryItem:
        return MemoryItem(
            id=row.id,
            content=row.content,
            source_chat_id=row.source_chat_id,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    @staticmethod
    async def _require_bot(bot_id: str | None, user_id: str) -> None:
        if bot_id is None:
            return
        if await BotRepository.get_owned(bot_id, user_id) is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, "Bot not found")

    async def list(
        self, user_id: str, *, bot_id: str | None = None
    ) -> list[MemoryItem]:
        await self._require_bot(bot_id, user_id)
        rows = await UserMemoryRepository.list_for_user(
            user_id, bot_id=bot_id, newest_first=True
        )
        return [self._to_schema(row) for row in rows]

    async def create(
        self, user_id: str, content: str, *, bot_id: str | None = None
    ) -> MemoryItem:
        await self._require_bot(bot_id, user_id)
        added = await UserMemoryRepository.add_if_absent(
            user_id=user_id,
            content=content,
            max_memories=MAX_MEMORIES_PER_USER,
            bot_id=bot_id,
        )
        if added.limit_reached or added.memory is None:
            raise ApiError(
                ApiErrorCode.CONFLICT,
                f"Memory limit ({MAX_MEMORIES_PER_USER}) reached",
            )
        return self._to_schema(added.memory)

    async def update(
        self,
        memory_id: str,
        user_id: str,
        content: str,
        *,
        bot_id: str | None = None,
    ) -> MemoryItem:
        await self._require_bot(bot_id, user_id)
        row = await UserMemoryRepository.update_owned(
            memory_id=memory_id,
            user_id=user_id,
            content=content,
            bot_id=bot_id,
        )
        if row is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, "Memory not found")
        return self._to_schema(row)

    async def delete(
        self, memory_id: str, user_id: str, *, bot_id: str | None = None
    ) -> None:
        await self._require_bot(bot_id, user_id)
        deleted = await UserMemoryRepository.delete_owned(
            memory_id, user_id, bot_id=bot_id
        )
        if not deleted:
            raise ApiError(ApiErrorCode.NOT_FOUND, "Memory not found")

    async def clear(self, user_id: str, *, bot_id: str | None = None) -> None:
        await self._require_bot(bot_id, user_id)
        await UserMemoryRepository.delete_all_for_user(user_id, bot_id=bot_id)
