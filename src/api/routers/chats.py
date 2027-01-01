from typing import Annotated

from fastapi import APIRouter, Depends, Query

from src.api.dependencies import CurrentUser, get_chats_service, require_user
from src.api.schemas.base import OkResponse
from src.api.schemas.chats import (
    DEFAULT_CHAT_MESSAGES_LIMIT,
    MAX_CHAT_MESSAGES_LIMIT,
    BranchChatRequest,
    ChatDetail,
    ChatList,
    ChatMessagesPage,
    ChatSummary,
    PendingFollowUp,
    PinChatResponse,
    RenameChatRequest,
    RenameChatResponse,
    SetChatModelRequest,
    SetChatModelResponse,
)
from src.api.schemas.errors import ErrorResponse
from src.api.services.chats import ChatsService

router = APIRouter(tags=["chats"])

UNAUTHORIZED = {401: {"model": ErrorResponse, "description": "`unauthorized`"}}
NOT_FOUND = {
    **UNAUTHORIZED,
    404: {
        "model": ErrorResponse,
        "description": "`not_found`: no such chat of the user's",
    },
}

CurrentUserDep = Annotated[CurrentUser, Depends(require_user)]
ChatsServiceDep = Annotated[ChatsService, Depends(get_chats_service)]


@router.get(
    "/chats",
    operation_id="listChats",
    summary="The user's regular chats",
    responses=UNAUTHORIZED,
)
async def list_chats(
    user: CurrentUserDep,
    service: ChatsServiceDep,
) -> ChatList:
    """Regular chats grouped by recency: pinned, today, this week, this month,
    older. Incognito chats and bot conversations are never listed here."""
    return await service.list(user.id)


@router.get(
    "/chats/{chat_id}",
    operation_id="getChat",
    summary="A chat with its latest messages",
    responses=NOT_FOUND,
)
async def get_chat(
    chat_id: str,
    user: CurrentUserDep,
    service: ChatsServiceDep,
    limit: Annotated[
        int,
        Query(
            ge=1,
            le=MAX_CHAT_MESSAGES_LIMIT,
            description="Maximum number of latest UI messages to return.",
        ),
    ] = DEFAULT_CHAT_MESSAGES_LIMIT,
) -> ChatDetail:
    return await service.get(chat_id, user.id, limit=limit)


@router.get(
    "/chats/{chat_id}/messages",
    operation_id="listChatMessages",
    summary="Paginated messages of a chat",
    responses={
        **NOT_FOUND,
        400: {
            "model": ErrorResponse,
            "description": "`bad_request`: invalid `before` cursor",
        },
    },
)
async def list_chat_messages(
    chat_id: str,
    user: CurrentUserDep,
    service: ChatsServiceDep,
    before: Annotated[
        str | None,
        Query(
            min_length=1,
            description="Cursor (`nextCursor` from a previous response) to fetch messages strictly older than this message.",
        ),
    ] = None,
    limit: Annotated[
        int,
        Query(
            ge=1,
            le=MAX_CHAT_MESSAGES_LIMIT,
            description="Maximum number of UI messages to return.",
        ),
    ] = DEFAULT_CHAT_MESSAGES_LIMIT,
) -> ChatMessagesPage:
    """Returns up to `limit` delivered UI messages in chronological order
    (oldest to newest). Pass `nextCursor` as `before` to page backward."""
    return await service.list_messages(chat_id, user.id, before=before, limit=limit)


@router.patch(
    "/chats/{chat_id}",
    operation_id="renameChat",
    summary="Rename a chat",
    responses=NOT_FOUND,
)
async def rename_chat(
    chat_id: str,
    body: RenameChatRequest,
    user: CurrentUserDep,
    service: ChatsServiceDep,
) -> RenameChatResponse:
    return await service.rename(chat_id, user.id, body.title)


@router.delete(
    "/chats/{chat_id}",
    operation_id="deleteChat",
    summary="Delete a chat",
    responses={
        **UNAUTHORIZED,
        409: {
            "model": ErrorResponse,
            "description": "`conflict`: the chat has an active run",
        },
    },
)
async def delete_chat(
    chat_id: str, user: CurrentUserDep, service: ChatsServiceDep
) -> OkResponse:
    """Deletes the chat with its messages and runs; bookmarks keep their copy
    of the turn. A chat that does not exist is a no-op."""
    await service.delete(chat_id, user.id)
    return OkResponse()


@router.post(
    "/chats/{chat_id}/pin",
    operation_id="pinChat",
    summary="Pin a chat",
    responses=NOT_FOUND,
)
async def pin_chat(
    chat_id: str, user: CurrentUserDep, service: ChatsServiceDep
) -> PinChatResponse:
    """Idempotent: pinning a pinned chat keeps its first pin time."""
    return await service.set_pinned(chat_id, user.id, True)


@router.delete(
    "/chats/{chat_id}/pin",
    operation_id="unpinChat",
    summary="Unpin a chat",
    responses=NOT_FOUND,
)
async def unpin_chat(
    chat_id: str, user: CurrentUserDep, service: ChatsServiceDep
) -> PinChatResponse:
    return await service.set_pinned(chat_id, user.id, False)


@router.put(
    "/chats/{chat_id}/model",
    operation_id="setChatModel",
    summary="Set the chat's model",
    responses=NOT_FOUND,
)
async def set_chat_model(
    chat_id: str,
    body: SetChatModelRequest,
    user: CurrentUserDep,
    service: ChatsServiceDep,
) -> SetChatModelResponse:
    """Any OpenRouter model id is accepted."""
    return await service.set_model(chat_id, user.id, body.model_id)


@router.post(
    "/chats/{chat_id}/branch",
    operation_id="branchChat",
    summary="Branch a chat at an assistant message",
    status_code=201,
    responses=NOT_FOUND,
)
async def branch_chat(
    chat_id: str,
    body: BranchChatRequest,
    user: CurrentUserDep,
    service: ChatsServiceDep,
) -> ChatSummary:
    """Copies the chat up to and including the message's whole agent turn into
    a new chat. Incognito chats can't be branched."""
    return await service.branch(chat_id, user.id, body.message_id)


@router.get(
    "/chats/{chat_id}/follow-ups",
    operation_id="listChatFollowUps",
    summary="List pending one-shot follow-ups in a chat",
    responses=NOT_FOUND,
)
async def list_chat_follow_ups(
    chat_id: str, user: CurrentUserDep, service: ChatsServiceDep
) -> list[PendingFollowUp]:
    """Pending one-shot scheduled follow-ups in this chat, soonest first."""
    return await service.list_follow_ups(chat_id, user.id)


@router.delete(
    "/chats/{chat_id}/follow-ups/{job_id}",
    operation_id="cancelChatFollowUp",
    summary="Cancel a pending one-shot follow-up in a chat",
    responses=NOT_FOUND,
)
async def cancel_chat_follow_up(
    chat_id: str, job_id: str, user: CurrentUserDep, service: ChatsServiceDep
) -> OkResponse:
    """Idempotently cancels a pending follow-up before it fires."""
    await service.cancel_follow_up(chat_id, user.id, job_id)
    return OkResponse()
