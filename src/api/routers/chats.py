from typing import Annotated

from fastapi import APIRouter, Depends, Query

from src.api.dependencies import CurrentUser, get_chats_service, require_user
from src.api.schemas.base import OkResponse
from src.api.schemas.chats import (
    BranchChatRequest,
    ChatDetail,
    ChatList,
    ChatSummary,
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
    404: {"model": ErrorResponse, "description": "`not_found`: no such chat of the user's"},
}

CurrentUserDep = Annotated[CurrentUser, Depends(require_user)]
ChatsServiceDep = Annotated[ChatsService, Depends(get_chats_service)]


@router.get(
    "/chats", operation_id="listChats", summary="The user's chats", responses=UNAUTHORIZED
)
async def list_chats(
    user: CurrentUserDep,
    service: ChatsServiceDep,
    bot_id: Annotated[
        str | None,
        Query(
            alias="botId",
            description="Optional filter: omit for all chats, `none` for regular chats only, or a bot id.",
        ),
    ] = None,
) -> ChatList:
    """Grouped by recency: pinned, today, this week, this month, older.
    Incognito chats are never listed."""
    return await service.list(user.id, bot_filter=bot_id)


@router.get(
    "/chats/{chat_id}",
    operation_id="getChat",
    summary="A chat with its messages",
    responses=NOT_FOUND,
)
async def get_chat(
    chat_id: str, user: CurrentUserDep, service: ChatsServiceDep
) -> ChatDetail:
    return await service.get(chat_id, user.id)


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
        409: {"model": ErrorResponse, "description": "`conflict`: the chat has an active run"},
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
