from typing import Annotated

from fastapi import APIRouter, Depends

from src.api.dependencies import CurrentUser, get_notifications_service, require_user
from src.api.schemas.base import OkResponse
from src.api.schemas.errors import ErrorResponse
from src.api.schemas.notifications import MarkNotificationsReadRequest, Notification
from src.api.services.notifications import NotificationsService

router = APIRouter(tags=["notifications"])

UNAUTHORIZED = {401: {"model": ErrorResponse, "description": "`unauthorized`"}}

CurrentUserDep = Annotated[CurrentUser, Depends(require_user)]
NotificationsServiceDep = Annotated[
    NotificationsService, Depends(get_notifications_service)
]


@router.get(
    "/notifications",
    operation_id="listNotifications",
    summary="The user's notifications",
    responses=UNAUTHORIZED,
)
async def list_notifications(
    user: CurrentUserDep, service: NotificationsServiceDep
) -> list[Notification]:
    """Unread first, newest first within each."""
    return await service.list(user.id)


@router.post(
    "/notifications/read",
    operation_id="markNotificationsRead",
    summary="Mark notifications as read",
    responses=UNAUTHORIZED,
)
async def mark_notifications_read(
    body: MarkNotificationsReadRequest,
    user: CurrentUserDep,
    service: NotificationsServiceDep,
) -> OkResponse:
    """Already read notifications keep their read time."""
    await service.mark_read(user.id, body.ids)
    return OkResponse()
