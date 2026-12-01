from typing import Annotated

from fastapi import APIRouter, Depends

from src.api.dependencies import CurrentUser, get_bookmarks_service, require_user
from src.api.schemas.base import OkResponse
from src.api.schemas.bookmarks import BookmarkResponse
from src.api.schemas.chats import ChatMessage
from src.api.schemas.errors import ErrorResponse
from src.api.services.bookmarks import BookmarksService

router = APIRouter(tags=["bookmarks"])

UNAUTHORIZED = {401: {"model": ErrorResponse, "description": "`unauthorized`"}}

CurrentUserDep = Annotated[CurrentUser, Depends(require_user)]
BookmarksServiceDep = Annotated[BookmarksService, Depends(get_bookmarks_service)]


@router.get(
    "/bookmarks",
    operation_id="listBookmarks",
    summary="The user's bookmarked assistant turns",
    responses=UNAUTHORIZED,
)
async def list_bookmarks(
    user: CurrentUserDep, service: BookmarksServiceDep
) -> list[ChatMessage]:
    """Oldest first. A bookmark holds its own copy of the turn, so it stays
    after its chat is deleted."""
    return await service.list(user.id)


@router.put(
    "/messages/{message_id}/bookmark",
    operation_id="addBookmark",
    summary="Bookmark an assistant message",
    responses={
        **UNAUTHORIZED,
        404: {
            "model": ErrorResponse,
            "description": "`not_found`: not an assistant turn of the user's, or incognito",
        },
    },
)
async def add_bookmark(
    message_id: str, user: CurrentUserDep, service: BookmarksServiceDep
) -> BookmarkResponse:
    """Idempotent: bookmarking twice keeps the first bookmark."""
    return await service.add(message_id, user.id)


@router.delete(
    "/messages/{message_id}/bookmark",
    operation_id="removeBookmark",
    summary="Remove a bookmark",
    responses=UNAUTHORIZED,
)
async def remove_bookmark(
    message_id: str, user: CurrentUserDep, service: BookmarksServiceDep
) -> OkResponse:
    """A no-op when there is no such bookmark."""
    await service.remove(message_id, user.id)
    return OkResponse()
