from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from src.api.errors import ApiError, ApiErrorCode
from src.api.goal_mapping import goal_to_detail
from src.api.schemas.artifacts import ArtifactSummary
from src.api.schemas.chats import (
    DEFAULT_CHAT_MESSAGES_LIMIT,
    ChatDetail,
    ChatList,
    ChatListItem,
    ChatMessage,
    ChatMessagesPage,
    ChatSummary,
    PendingFollowUp,
    PinChatResponse,
    QueuedMessage,
    RenameChatResponse,
    SetChatModelResponse,
    TodoItem,
)
from src.api.schemas.runs import PendingRunRequest
from src.core.chat_groups import chat_group
from src.core.realtime import publish_chat_updated
from src.core.ui_messages import to_chat_messages, to_queued_messages
from src.db.models import Chat
from src.domain.artifact.repository import ArtifactRepository
from src.domain.bookmark.repository import BookmarkRepository
from src.domain.chat.repository import ChatRepository
from src.domain.goal.repository import GoalRepository
from src.domain.message.repository import MessageRepository
from src.domain.run_request.repository import RunRequestRepository
from src.domain.scheduled_job.repository import ScheduledJobRepository
from src.domain.todo.repository import TodoRepository
from src.runs.engine import RunEngine

CHAT_NOT_FOUND = "Chat not found"


class ChatsService:
    def __init__(self, engine: RunEngine) -> None:
        self._engine = engine

    async def list(self, user_id: str) -> ChatList:
        now = datetime.now(UTC).replace(tzinfo=None)
        groups: dict[str, list[ChatListItem]] = {
            name: [] for name in ChatList.model_fields
        }
        for (
            chat,
            unread,
            waiting_run_id,
            active_goal_status,
        ) in await ChatRepository.list_for_user(user_id):
            item = ChatListItem(
                **ChatSummary.model_validate(chat).model_dump(),
                unread_notification_count=unread,
                waiting_run_id=waiting_run_id,
                active_goal_status=active_goal_status,
            )
            groups[chat_group(chat.pinned_at, chat.updated_at, now)].append(item)
        return ChatList(**groups)

    async def get(
        self,
        chat_id: str,
        user_id: str,
        *,
        limit: int = DEFAULT_CHAT_MESSAGES_LIMIT,
    ) -> ChatDetail:
        chat = await self._owned(chat_id, user_id)
        page, queued_rows = await MessageRepository.list_chat_and_queued_rows_page(
            chat_id, user_id, limit=limit
        )
        bookmarks = await BookmarkRepository.created_at_by_message(chat_id, user_id)
        (
            pending_requests,
            answered_requests,
        ) = await RunRequestRepository.list_chat_requests_snapshot(chat_id, user_id)
        todos = await TodoRepository.list_for_user_chat(chat_id, user_id)
        artifacts = await ArtifactRepository.list_for_chat(chat_id, user_id)
        active_goal_row = await GoalRepository.get_active_for_chat(chat_id, user_id)
        pending_follow_ups = await ScheduledJobRepository.list_pending_for_chat(
            chat_id, user_id
        )
        return ChatDetail(
            **ChatSummary.model_validate(chat).model_dump(),
            messages=[
                ChatMessage.model_validate(message)
                for message in to_chat_messages(
                    page.rows,
                    bookmarks,
                    existing_assistant_run_ids=page.extra_assistant_run_ids,
                )
            ],
            has_more_messages=page.has_more,
            next_cursor=page.next_cursor,
            queued_messages=[
                QueuedMessage.model_validate(item)
                for item in to_queued_messages(queued_rows)
            ],
            pending_follow_ups=[
                PendingFollowUp.model_validate(item) for item in pending_follow_ups
            ],
            pending_requests=[
                PendingRunRequest.model_validate(item) for item in pending_requests
            ],
            answered_requests=[
                PendingRunRequest.model_validate(item) for item in answered_requests
            ],
            todos=[TodoItem.model_validate(item) for item in todos],
            artifacts=[ArtifactSummary.model_validate(item) for item in artifacts],
            active_goal=goal_to_detail(active_goal_row)
            if active_goal_row is not None
            else None,
        )

    async def list_messages(
        self,
        chat_id: str,
        user_id: str,
        *,
        before: str | None = None,
        limit: int = DEFAULT_CHAT_MESSAGES_LIMIT,
    ) -> ChatMessagesPage:
        await self._owned(chat_id, user_id)
        page = await MessageRepository.list_chat_messages_page(
            chat_id, before_message_id=before, limit=limit
        )
        if page is None:
            raise ApiError(ApiErrorCode.BAD_REQUEST, "Invalid message cursor")
        bookmarks = await BookmarkRepository.created_at_by_message(chat_id, user_id)
        return ChatMessagesPage(
            messages=[
                ChatMessage.model_validate(message)
                for message in to_chat_messages(
                    page.rows,
                    bookmarks,
                    existing_assistant_run_ids=page.extra_assistant_run_ids,
                )
            ],
            has_more=page.has_more,
            next_cursor=page.next_cursor,
        )

    async def rename(
        self, chat_id: str, user_id: str, title: str
    ) -> RenameChatResponse:
        existing = await self._owned(chat_id, user_id)
        if existing.bot_id is not None:
            raise ApiError(
                ApiErrorCode.BAD_REQUEST,
                "Bot conversations take their name from the bot",
            )
        chat = await ChatRepository.rename(chat_id, user_id, title)
        if chat is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, CHAT_NOT_FOUND)
        publish_chat_updated(user_id, chat_id)
        return RenameChatResponse(id=chat.id, title=chat.title)

    async def delete(self, chat_id: str, user_id: str) -> None:
        """Deleting a regular chat that does not exist is a no-op."""
        existing = await ChatRepository.get_owned(chat_id, user_id)
        if existing is not None and existing.bot_id is not None:
            raise ApiError(
                ApiErrorCode.BAD_REQUEST,
                "Cannot delete a bot's conversation; reset the conversation or delete the bot",
            )
        with self._engine.reserve_chat(chat_id) as reserved:
            if not reserved:
                raise ApiError(
                    ApiErrorCode.CONFLICT, "Stop the run before deleting the chat"
                )
            deleted = await ChatRepository.delete_owned(chat_id, user_id)
            if deleted:
                self._engine.clear_queued_state(chat_id)
        if deleted:
            publish_chat_updated(user_id, chat_id)

    async def set_pinned(
        self, chat_id: str, user_id: str, pinned: bool
    ) -> PinChatResponse:
        existing = await self._owned(chat_id, user_id)
        if existing.bot_id is not None:
            raise ApiError(
                ApiErrorCode.BAD_REQUEST,
                "Bot conversations live in the Bots roster and cannot be pinned as regular chats",
            )
        chat = await ChatRepository.set_pinned(chat_id, user_id, pinned)
        if chat is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, CHAT_NOT_FOUND)
        publish_chat_updated(user_id, chat_id)
        return PinChatResponse(pinned_at=chat.pinned_at)

    async def set_model(
        self, chat_id: str, user_id: str, model_id: str
    ) -> SetChatModelResponse:
        if not await ChatRepository.set_model_for_user(chat_id, user_id, model_id):
            raise ApiError(ApiErrorCode.NOT_FOUND, CHAT_NOT_FOUND)
        publish_chat_updated(user_id, chat_id)
        return SetChatModelResponse(model_id=model_id)

    async def branch(self, chat_id: str, user_id: str, message_id: str) -> ChatSummary:
        """Copy the chat up to and including the agent turn of an assistant
        message into a new chat."""
        source = await self._owned(chat_id, user_id)
        if source.is_incognito:
            raise ApiError(
                ApiErrorCode.BAD_REQUEST, "Incognito chats can't be branched"
            )
        message = await MessageRepository.get_in_chat(chat_id, message_id)
        if message is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, "Message not found")
        if message.role != "assistant":
            raise ApiError(
                ApiErrorCode.BAD_REQUEST, "Can only branch from assistant messages"
            )
        branch = await ChatRepository.branch(
            source=source, new_chat_id=str(uuid4()), until_message_id=message_id
        )
        publish_chat_updated(user_id, branch.id)
        return ChatSummary.model_validate(branch)

    async def list_follow_ups(
        self, chat_id: str, user_id: str
    ) -> list[PendingFollowUp]:
        await self._owned(chat_id, user_id)
        rows = await ScheduledJobRepository.list_pending_for_chat(chat_id, user_id)
        return [PendingFollowUp.model_validate(item) for item in rows]

    async def cancel_follow_up(
        self, chat_id: str, user_id: str, job_id: str
    ) -> None:
        await self._owned(chat_id, user_id)
        deleted = await ScheduledJobRepository.delete_owned(job_id, chat_id, user_id)
        if deleted:
            publish_chat_updated(user_id, chat_id)

    @staticmethod
    async def _owned(chat_id: str, user_id: str) -> Chat:
        chat = await ChatRepository.get_owned(chat_id, user_id)
        if chat is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, CHAT_NOT_FOUND)
        return chat
