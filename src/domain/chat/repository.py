from datetime import datetime

from sqlalchemy import case, delete, func, select, text, update
from sqlalchemy.dialects.postgresql import insert

from src.db.engine import session_scope
from src.db.models import Chat, ChatRun, Goal, Notification
from src.domain.chat_run.models import RUN_WAITING_INPUT
from src.domain.goal.models import GOAL_ACTIVE_STATUSES, GOAL_NON_TERMINAL_STATUSES

# Copies the chat's messages up to and including the branch point's whole
# agent turn. `grp` numbers the UI messages the same way `starts_ui_message`
# does, so a tool call is never copied without its result. Ids are
# `{new chat}-{position}`; `run_id` is not carried over.
BRANCH_MESSAGES_SQL = text(
    """
    WITH ordered AS (
        SELECT
            m.*,
            row_number() OVER w AS rn,
            lag(role) OVER w AS prev_role,
            lag(run_id) OVER w AS prev_run_id,
            lag(seq) OVER w AS prev_seq
        FROM message m
        WHERE chat_id = :source_chat_id
          AND (queue_status IS NULL OR queue_status = 'delivered')
        WINDOW w AS (ORDER BY created_at, seq, id)
    ),
    grouped AS (
        SELECT
            *,
            sum(
                CASE
                    WHEN prev_role IS NULL
                        OR role <> prev_role
                        OR run_id IS DISTINCT FROM prev_run_id
                        OR seq <= prev_seq
                    THEN 1 ELSE 0
                END
            ) OVER (ORDER BY rn) AS grp
        FROM ordered
    )
    INSERT INTO message (
        id, chat_id, user_id, role, content, kind, seq,
        is_forked, is_summary, compacted, created_at
    )
    SELECT
        CAST(:new_chat_id AS text) || '-' || rn,
        :new_chat_id,
        :user_id,
        role,
        content,
        kind,
        seq,
        true,
        is_summary,
        compacted AND EXISTS (
            SELECT 1 FROM grouped g2
            WHERE g2.is_summary
                AND g2.grp <= (SELECT grp FROM grouped WHERE id = :until_message_id)
                AND g2.rn > grouped.rn
        ),
        created_at
    FROM grouped
    WHERE grp <= (SELECT grp FROM grouped WHERE id = :until_message_id)
    """
)

# The branch reads the same objects through its own `file` rows.
BRANCH_FILES_SQL = text(
    """
    INSERT INTO file (s3_key, user_id, chat_id, filename, media_type, size_bytes, created_at)
    SELECT DISTINCT ON (s3_key)
        s3_key, :user_id, :new_chat_id, filename, media_type, size_bytes, created_at
    FROM file
    WHERE chat_id = :source_chat_id
    ORDER BY s3_key, created_at
    """
)


class ChatRepository:
    """Chats are created by the API on a user's first turn; the app edits
    them afterwards (rename, pin, share, delete)."""

    @staticmethod
    async def get_chat(chat_id: str) -> Chat | None:
        async with session_scope() as session:
            return await session.scalar(select(Chat).where(Chat.id == chat_id))

    @staticmethod
    async def get_owned(chat_id: str, user_id: str) -> Chat | None:
        async with session_scope() as session:
            return await session.scalar(
                select(Chat).where(Chat.id == chat_id, Chat.user_id == user_id)
            )

    @staticmethod
    async def list_for_user(
        user_id: str, *, bot_filter: str | None = None
    ) -> list[tuple[Chat, int, str | None, str | None]]:
        """The user's chats with their unread notification count, any
        `waiting_input` run id, and any active/waiting/paused goal status,
        pinned first, then newest first. Incognito chats are never listed.

        `bot_filter`:
        - `None`: all chats (regular + bot chats)
        - `"none"`: regular chats only (`bot_id IS NULL`)
        - any other string: chats belonging to that bot id
        """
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
        filters = [Chat.user_id == user_id, Chat.is_incognito.is_(False)]
        if bot_filter == "none":
            filters.append(Chat.bot_id.is_(None))
        elif bot_filter is not None:
            filters.append(Chat.bot_id == bot_filter)
        async with session_scope() as session:
            rows = await session.execute(
                select(
                    Chat,
                    func.coalesce(unread.c.count, 0),
                    waiting.c.run_id,
                    active_goal.c.goal_status,
                )
                .outerjoin(unread, unread.c.chat_id == Chat.id)
                .outerjoin(waiting, waiting.c.chat_id == Chat.id)
                .outerjoin(active_goal, active_goal.c.chat_id == Chat.id)
                .where(*filters)
                .order_by(Chat.pinned_at.desc().nulls_last(), Chat.updated_at.desc())
            )
            return [
                (chat, int(count), waiting_id, goal_status)
                for chat, count, waiting_id, goal_status in rows
            ]

    @staticmethod
    async def rename(chat_id: str, user_id: str, title: str) -> Chat | None:
        """Keeps `updated_at`, so the chat stays in its list group."""
        async with session_scope() as session:
            return await session.scalar(
                update(Chat)
                .where(Chat.id == chat_id, Chat.user_id == user_id)
                .values(title=title, updated_at=Chat.updated_at)
                .returning(Chat)
            )

    @staticmethod
    async def set_pinned(chat_id: str, user_id: str, pinned: bool) -> Chat | None:
        """Pinning an already pinned chat keeps its first pin time."""
        async with session_scope() as session:
            return await session.scalar(
                update(Chat)
                .where(Chat.id == chat_id, Chat.user_id == user_id)
                .values(
                    pinned_at=func.coalesce(Chat.pinned_at, func.now())
                    if pinned
                    else None,
                    updated_at=Chat.updated_at,
                )
                .returning(Chat)
            )

    @staticmethod
    async def set_model_for_user(chat_id: str, user_id: str, model_id: str) -> bool:
        async with session_scope() as session:
            updated = await session.scalar(
                update(Chat)
                .where(Chat.id == chat_id, Chat.user_id == user_id)
                .values(model_id=model_id)
                .returning(Chat.id)
            )
        return updated is not None

    @staticmethod
    async def delete_owned(chat_id: str, user_id: str) -> bool:
        """Delete the user's chat with its messages and runs. Bookmarks keep
        their copy of the turn; files lose their chat and are cleaned up
        later. False when there is no such chat."""
        async with session_scope() as session:
            owned = await session.scalar(
                select(Chat.id).where(Chat.id == chat_id, Chat.user_id == user_id)
            )
            if owned is None:
                return False
            # Messages cascade with the chat; its runs are deleted explicitly
            # because `chat_run.chat_id` only sets null.
            await session.execute(delete(ChatRun).where(ChatRun.chat_id == chat_id))
            await session.execute(delete(Chat).where(Chat.id == chat_id))
            return True

    @staticmethod
    async def branch(
        *,
        source: Chat,
        new_chat_id: str,
        until_message_id: str,
    ) -> Chat:
        """Copy `source` into a new chat of the same user, up to and
        including the agent turn of `until_message_id`: its messages (keeping
        compaction summaries within the branch) and its file rows."""
        values = {
            "source_chat_id": source.id,
            "new_chat_id": new_chat_id,
            "user_id": source.user_id,
        }
        async with session_scope() as session:
            chat = Chat(
                id=new_chat_id,
                user_id=source.user_id,
                bot_id=source.bot_id,
                title=source.title,
                model_id=source.model_id,
            )
            session.add(chat)
            await session.flush()
            await session.execute(
                BRANCH_MESSAGES_SQL, {**values, "until_message_id": until_message_id}
            )
            await session.execute(BRANCH_FILES_SQL, values)
            await session.refresh(chat)
            return chat

    @staticmethod
    async def create_if_missing(
        *,
        chat_id: str,
        user_id: str,
        title: str,
        model_id: str | None,
        is_incognito: bool,
        bot_id: str | None = None,
    ) -> tuple[Chat, bool]:
        """Insert the chat unless a row with `chat_id` exists (whoever owns it).

        Returns the stored row and whether this call created it; concurrent
        first turns for the same id create it once.
        """
        async with session_scope() as session:
            created_id = await session.scalar(
                insert(Chat)
                .values(
                    id=chat_id,
                    user_id=user_id,
                    bot_id=bot_id,
                    title=title,
                    model_id=model_id,
                    is_incognito=is_incognito,
                )
                .on_conflict_do_nothing(index_elements=[Chat.id])
                .returning(Chat.id)
            )
            chat = await session.scalar(select(Chat).where(Chat.id == chat_id))
        if chat is None:
            raise LookupError(f"Chat '{chat_id}' vanished right after insert")
        return chat, created_id is not None

    @staticmethod
    async def set_model(chat_id: str, model_id: str) -> None:
        async with session_scope() as session:
            await session.execute(
                update(Chat).where(Chat.id == chat_id).values(model_id=model_id)
            )

    @staticmethod
    async def set_title_if_unchanged(
        chat_id: str, *, placeholder: str, title: str
    ) -> bool:
        """Replace the placeholder title; a title the user set meanwhile wins."""
        async with session_scope() as session:
            updated = await session.scalar(
                update(Chat)
                .where(Chat.id == chat_id, Chat.title == placeholder)
                .values(title=title)
                .returning(Chat.id)
            )
        return updated is not None

    @staticmethod
    async def delete_incognito_older_than(cutoff: datetime, *, limit: int) -> int:
        """Delete up to `limit` incognito chats last updated before `cutoff`
        with their bookmarks and runs (messages cascade, files lose
        their chat and are cleaned up later). Returns how many were deleted."""
        async with session_scope() as session:
            chat_ids = list(
                await session.scalars(
                    select(Chat.id)
                    .where(Chat.is_incognito.is_(True), Chat.updated_at < cutoff)
                    .order_by(Chat.updated_at)
                    .limit(limit)
                    .with_for_update(skip_locked=True)
                )
            )
            if not chat_ids:
                return 0
            # `bookmark` is app-owned and not mapped.
            await session.execute(
                text("DELETE FROM bookmark WHERE chat_id = ANY(:ids)"),
                {"ids": chat_ids},
            )
            await session.execute(delete(ChatRun).where(ChatRun.chat_id.in_(chat_ids)))
            await session.execute(delete(Chat).where(Chat.id.in_(chat_ids)))
            return len(chat_ids)
