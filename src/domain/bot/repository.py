from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import case, delete, func, select, update
from sqlalchemy.exc import IntegrityError

from src.db.engine import session_scope
from src.db.models import (
    Bookmark,
    Bot,
    Chat,
    ChatRun,
    File,
    Goal,
    Message,
    Notification,
    ScheduledJob,
    Todo,
)
from src.domain.bot.models import BotWithChatState, DuplicateBotNameError
from src.domain.chat_run.models import RUN_WAITING_INPUT
from src.domain.goal.models import GOAL_ACTIVE_STATUSES, GOAL_NON_TERMINAL_STATUSES


class BotRepository:
    """Reads and writes over the `bot` table and each bot's canonical `chat`."""

    @staticmethod
    def _is_duplicate_name_error(exc: IntegrityError) -> bool:
        orig = exc.orig
        constraint = getattr(orig, "constraint_name", None)
        if constraint == "bot_user_id_lower_name_key":
            return True
        return "bot_user_id_lower_name_key" in str(orig or exc)

    @staticmethod
    def _chat_state_subqueries(user_id: str) -> tuple[Any, Any, Any]:
        unread = (
            select(Notification.chat_id, func.count().label("count"))
            .where(Notification.user_id == user_id, Notification.read_at.is_(None))
            .group_by(Notification.chat_id)
            .subquery()
        )
        waiting = (
            select(ChatRun.chat_id, ChatRun.id.label("run_id"))
            .where(
                ChatRun.user_id == user_id,
                ChatRun.parent_run_id.is_(None),
                ChatRun.status == RUN_WAITING_INPUT,
            )
            .subquery()
        )
        goal_priority = case((Goal.status.in_(GOAL_ACTIVE_STATUSES), 0), else_=1)
        ranked_goals = (
            select(
                Goal.chat_id,
                Goal.status.label("goal_status"),
                func.row_number()
                .over(
                    partition_by=Goal.chat_id,
                    order_by=(goal_priority, Goal.updated_at.desc(), Goal.id.desc()),
                )
                .label("rn"),
            )
            .where(
                Goal.user_id == user_id,
                Goal.status.in_(GOAL_NON_TERMINAL_STATUSES),
            )
            .subquery()
        )
        active_goal = (
            select(ranked_goals.c.chat_id, ranked_goals.c.goal_status)
            .where(ranked_goals.c.rn == 1)
            .subquery()
        )
        return unread, waiting, active_goal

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
    async def list_with_chat_state(user_id: str) -> list[BotWithChatState]:
        unread, waiting, active_goal = BotRepository._chat_state_subqueries(user_id)
        async with session_scope() as session:
            rows = list(
                await session.execute(
                    select(
                        Bot,
                        Chat,
                        func.coalesce(unread.c.count, 0),
                        waiting.c.run_id,
                        active_goal.c.goal_status,
                    )
                    .outerjoin(Chat, Chat.bot_id == Bot.id)
                    .outerjoin(unread, unread.c.chat_id == Chat.id)
                    .outerjoin(waiting, waiting.c.chat_id == Chat.id)
                    .outerjoin(active_goal, active_goal.c.chat_id == Chat.id)
                    .where(Bot.user_id == user_id)
                    .order_by(Bot.created_at.asc(), Bot.id.asc())
                )
            )
            results: list[BotWithChatState] = []
            for bot, chat, unread_count, waiting_id, goal_status in rows:
                if chat is None:
                    now = datetime.now(UTC).replace(tzinfo=None)
                    chat = Chat(
                        id=str(uuid4()),
                        user_id=user_id,
                        bot_id=bot.id,
                        title=bot.name,
                        is_incognito=False,
                        created_at=bot.created_at or now,
                        updated_at=bot.updated_at or now,
                    )
                    session.add(chat)
                    await session.flush()
                last_activity = max(bot.updated_at, chat.updated_at)
                results.append(
                    BotWithChatState(
                        bot=bot,
                        chat_id=chat.id,
                        unread_notification_count=int(unread_count),
                        waiting_run_id=waiting_id,
                        active_goal_status=goal_status,
                        last_activity_at=last_activity,
                    )
                )
            return results

    @staticmethod
    async def get_with_chat_state(
        bot_id: str, user_id: str
    ) -> BotWithChatState | None:
        unread, waiting, active_goal = BotRepository._chat_state_subqueries(user_id)
        async with session_scope() as session:
            row = (
                await session.execute(
                    select(
                        Bot,
                        Chat,
                        func.coalesce(unread.c.count, 0),
                        waiting.c.run_id,
                        active_goal.c.goal_status,
                    )
                    .outerjoin(Chat, Chat.bot_id == Bot.id)
                    .outerjoin(unread, unread.c.chat_id == Chat.id)
                    .outerjoin(waiting, waiting.c.chat_id == Chat.id)
                    .outerjoin(active_goal, active_goal.c.chat_id == Chat.id)
                    .where(Bot.id == bot_id, Bot.user_id == user_id)
                )
            ).first()
            if row is None:
                return None
            bot, chat, unread_count, waiting_id, goal_status = row
            if chat is None:
                now = datetime.now(UTC).replace(tzinfo=None)
                chat = Chat(
                    id=str(uuid4()),
                    user_id=user_id,
                    bot_id=bot.id,
                    title=bot.name,
                    is_incognito=False,
                    created_at=bot.created_at or now,
                    updated_at=bot.updated_at or now,
                )
                session.add(chat)
                await session.flush()
            last_activity = max(bot.updated_at, chat.updated_at)
            return BotWithChatState(
                bot=bot,
                chat_id=chat.id,
                unread_notification_count=int(unread_count),
                waiting_run_id=waiting_id,
                active_goal_status=goal_status,
                last_activity_at=last_activity,
            )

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
    async def get_chat_id_for_bot(bot_id: str, user_id: str) -> str | None:
        async with session_scope() as session:
            return await session.scalar(
                select(Chat.id).where(Chat.bot_id == bot_id, Chat.user_id == user_id)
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
        chat_id: str | None = None,
    ) -> Bot:
        now = datetime.now(UTC).replace(tzinfo=None)
        resolved_bot_id = bot_id or str(uuid4())
        cleaned_name = name.strip()
        row = Bot(
            id=resolved_bot_id,
            user_id=user_id,
            name=cleaned_name,
            description=description,
            avatar=avatar,
            persona=persona,
            default_model_id=default_model_id,
            created_at=now,
            updated_at=now,
        )
        chat = Chat(
            id=chat_id or str(uuid4()),
            user_id=user_id,
            bot_id=resolved_bot_id,
            title=cleaned_name,
            is_incognito=False,
            created_at=now,
            updated_at=now,
        )
        try:
            async with session_scope() as session:
                session.add(row)
                await session.flush()
                session.add(chat)
                await session.flush()
                return row
        except IntegrityError as exc:
            if BotRepository._is_duplicate_name_error(exc):
                raise DuplicateBotNameError(
                    f"Bot name '{cleaned_name}' already exists"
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
                updated = await session.scalar(
                    update(Bot)
                    .where(Bot.id == bot_id, Bot.user_id == user_id)
                    .values(**values)
                    .returning(Bot)
                )
                if updated is None:
                    return None
                chat_updates: dict[str, Any] = {}
                if "name" in fields:
                    chat_updates["title"] = updated.name
                if "default_model_id" in fields:
                    chat_updates["model_id"] = None
                if chat_updates:
                    await session.execute(
                        update(Chat)
                        .where(Chat.bot_id == bot_id, Chat.user_id == user_id)
                        .values(**chat_updates, updated_at=Chat.updated_at)
                    )
                return updated
        except IntegrityError as exc:
            if BotRepository._is_duplicate_name_error(exc):
                raise DuplicateBotNameError("Bot name already exists") from exc
            raise

    @staticmethod
    async def reset_conversation(bot_id: str, user_id: str) -> str | None:
        """Clear messages, runs, todos, goals, scheduled jobs, and notifications
        on the bot's canonical chat while preserving the bot and its memories."""
        now = datetime.now(UTC).replace(tzinfo=None)
        async with session_scope() as session:
            bot = await session.scalar(
                select(Bot).where(Bot.id == bot_id, Bot.user_id == user_id)
            )
            if bot is None:
                return None
            chat = await session.scalar(
                select(Chat).where(Chat.bot_id == bot_id, Chat.user_id == user_id)
            )
            if chat is None:
                chat = Chat(
                    id=str(uuid4()),
                    user_id=user_id,
                    bot_id=bot.id,
                    title=bot.name,
                    is_incognito=False,
                    created_at=now,
                    updated_at=now,
                )
                session.add(chat)
                await session.flush()
                return chat.id

            await session.execute(
                update(Bookmark)
                .where(Bookmark.chat_id == chat.id)
                .values(chat_id=None)
            )
            await session.execute(
                update(File)
                .where(File.chat_id == chat.id)
                .values(chat_id=None, message_id=None)
            )
            await session.execute(
                delete(Notification).where(Notification.chat_id == chat.id)
            )
            await session.execute(
                delete(ScheduledJob).where(ScheduledJob.chat_id == chat.id)
            )
            await session.execute(delete(Todo).where(Todo.chat_id == chat.id))
            await session.execute(delete(Goal).where(Goal.chat_id == chat.id))
            await session.execute(delete(ChatRun).where(ChatRun.chat_id == chat.id))
            await session.execute(delete(Message).where(Message.chat_id == chat.id))
            await session.execute(
                update(Chat)
                .where(Chat.id == chat.id)
                .values(title=bot.name, model_id=None, updated_at=now)
            )
            return chat.id

    @staticmethod
    async def delete_owned(bot_id: str, user_id: str) -> bool:
        """Delete a bot and cascade its canonical chat and memories."""
        async with session_scope() as session:
            chat_id = await session.scalar(
                select(Chat.id).where(Chat.bot_id == bot_id, Chat.user_id == user_id)
            )
            if chat_id is not None:
                await session.execute(
                    delete(ChatRun).where(ChatRun.chat_id == chat_id)
                )
            deleted = await session.scalar(
                delete(Bot)
                .where(Bot.id == bot_id, Bot.user_id == user_id)
                .returning(Bot.id)
            )
            return deleted is not None
