from __future__ import annotations

from src.api.errors import ApiError, ApiErrorCode
from src.api.schemas.bookmarks import BookmarkResponse
from src.api.schemas.chats import ChatMessage
from src.core.ui_messages import bookmark_to_chat_message, run_message_metadata
from src.domain.bookmark.repository import BookmarkRepository
from src.domain.message.repository import MessageRepository


class BookmarksService:
    async def list(self, user_id: str) -> list[ChatMessage]:
        return [
            ChatMessage.model_validate(bookmark_to_chat_message(bookmark))
            for bookmark in await BookmarkRepository.list_for_user(user_id)
        ]

    async def add(self, message_id: str, user_id: str) -> BookmarkResponse:
        """Copy the agent turn shown as `message_id` and its run's usage into
        a bookmark, so it outlives the chat. Bookmarking twice keeps the
        first bookmark."""
        turn = await MessageRepository.get_assistant_turn(message_id, user_id)
        if turn is None or not turn.rows:
            raise ApiError(ApiErrorCode.NOT_FOUND, "Message not found")
        bookmark = await BookmarkRepository.save(
            user_id=user_id,
            message_id=turn.rows[0].id,
            run_id=turn.run.id,
            chat_id=turn.chat_id,
            content=[row.content for row in turn.rows],
            meta=run_message_metadata(turn.run),
        )
        return BookmarkResponse(id=bookmark.id, bookmarked_at=bookmark.created_at)

    async def remove(self, message_id: str, user_id: str) -> None:
        await BookmarkRepository.delete(user_id, message_id)
