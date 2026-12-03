from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import IntegrityError

from src.db.engine import session_scope
from src.db.models import Bot, Chat
from src.domain.bot.models import DuplicateBotNameError


class BotRepository:
    """Reads and writes over the `bot` table."""

    @staticmethod
    def _is_duplicate_name_error(exc: IntegrityError) -> bool:
        orig = exc.orig
        constraint = getattr(orig, "constraint_name", None)
        if constraint == "bot_user_id_lower_name_key":
            return True
        return "bot_user_id_lower_name_key" in str(orig or exc)

    @staticmethod
    async def list_for_user(user_id: str) -> list[Bot]:
        async with session_scope() as session:
            rows = await session.scalars(
                select(Bot)
                .where(Bot.user_id == user_id)
                .order_by(Bot.created_at.asc(), Bot.id.asc())
            )
            return list(rows)

    @staticmethod
    async def get_owned(bot_id: str, user_id: str) -> Bot | None:
        async with session_scope() as session:
            return await session.scalar(
                select(Bot).where(Bot.id == bot_id, Bot.user_id == user_id)
            )

    @staticmethod
    async def get_by_name(user_id: str, name: str) -> Bot | None:
        needle = name.strip().lower()
        if not needle:
            return None
        async with session_scope() as session:
            return await session.scalar(
                select(Bot).where(
                    Bot.user_id == user_id,
                    func.lower(Bot.name) == needle,
                )
            )

    @staticmethod
    async def list_chat_ids_for_bot(bot_id: str, user_id: str) -> list[str]:
        async with session_scope() as session:
            rows = await session.scalars(
                select(Chat.id).where(Chat.bot_id == bot_id, Chat.user_id == user_id)
            )
            return list(rows)

    @staticmethod
    async def create(
        *,
        user_id: str,
        name: str,
        description: str | None = None,
        avatar: str | None = None,
        persona: str | None = None,
        default_model_id: str | None = None,
        bot_id: str | None = None,
    ) -> Bot:
        now = datetime.now(UTC).replace(tzinfo=None)
        row = Bot(
            id=bot_id or str(uuid4()),
            user_id=user_id,
            name=name.strip(),
            description=description,
            avatar=avatar,
            persona=persona,
            default_model_id=default_model_id,
            created_at=now,
            updated_at=now,
        )
        try:
            async with session_scope() as session:
                session.add(row)
                await session.flush()
                return row
        except IntegrityError as exc:
            if BotRepository._is_duplicate_name_error(exc):
                raise DuplicateBotNameError(
                    f"Bot name '{name.strip()}' already exists"
                ) from exc
            raise

    @staticmethod
    async def update_owned(
        *, bot_id: str, user_id: str, fields: dict[str, Any]
    ) -> Bot | None:
        if not fields:
            return await BotRepository.get_owned(bot_id, user_id)
        values = {**fields, "updated_at": datetime.now(UTC).replace(tzinfo=None)}
        try:
            async with session_scope() as session:
                return await session.scalar(
                    update(Bot)
                    .where(Bot.id == bot_id, Bot.user_id == user_id)
                    .values(**values)
                    .returning(Bot)
                )
        except IntegrityError as exc:
            if BotRepository._is_duplicate_name_error(exc):
                raise DuplicateBotNameError("Bot name already exists") from exc
            raise

    @staticmethod
    async def delete_owned(bot_id: str, user_id: str) -> bool:
        """Delete a bot and cascade its chats and memories."""
        async with session_scope() as session:
            deleted = await session.scalar(
                delete(Bot)
                .where(Bot.id == bot_id, Bot.user_id == user_id)
                .returning(Bot.id)
            )
            return deleted is not None
