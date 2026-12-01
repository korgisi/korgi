from datetime import datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert

from src.db.engine import session_scope
from src.db.models import Bookmark


class BookmarkRepository:
    """Bookmarks hold a copy of the bookmarked turn, so they survive deleting
    their chat."""

    @staticmethod
    async def list_for_user(user_id: str) -> list[Bookmark]:
        """The user's bookmarks, oldest first."""
        async with session_scope() as session:
            rows = await session.scalars(
                select(Bookmark)
                .where(Bookmark.user_id == user_id)
                .order_by(Bookmark.created_at, Bookmark.id)
            )
            return list(rows)

    @staticmethod
    async def created_at_by_message(chat_id: str, user_id: str) -> dict[str, datetime]:
        """When the user bookmarked each message of the chat, by message id."""
        async with session_scope() as session:
            rows = await session.execute(
                select(Bookmark.message_id, Bookmark.created_at).where(
                    Bookmark.chat_id == chat_id, Bookmark.user_id == user_id
                )
            )
            return {message_id: created_at for message_id, created_at in rows}

    @staticmethod
    async def save(
        *,
        user_id: str,
        message_id: str,
        run_id: str,
        chat_id: str,
        content: list[dict[str, Any]],
        meta: dict[str, Any] | None,
    ) -> Bookmark:
        """Bookmark the turn; bookmarking twice keeps the first bookmark."""
        async with session_scope() as session:
            await session.execute(
                insert(Bookmark)
                .values(
                    id=str(uuid4()),
                    user_id=user_id,
                    message_id=message_id,
                    run_id=run_id,
                    chat_id=chat_id,
                    content=content,
                    meta=meta,
                )
                .on_conflict_do_nothing(
                    index_elements=[Bookmark.user_id, Bookmark.message_id]
                )
            )
            return await session.scalar(
                select(Bookmark).where(
                    Bookmark.user_id == user_id, Bookmark.message_id == message_id
                )
            )

    @staticmethod
    async def delete(user_id: str, message_id: str) -> None:
        async with session_scope() as session:
            await session.execute(
                delete(Bookmark).where(
                    Bookmark.user_id == user_id, Bookmark.message_id == message_id
                )
            )
