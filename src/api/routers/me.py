from typing import Annotated

from fastapi import APIRouter, Depends

from src.api.dependencies import (
    AuthenticatedSession,
    CurrentUser,
    get_auth_service,
    require_session,
    require_user,
)
from src.api.schemas.auth import ChangePasswordRequest, ChangePasswordResponse, Me
from src.api.schemas.errors import ErrorResponse
from src.api.services.auth import AuthService

router = APIRouter(tags=["me"])

UNAUTHORIZED = {401: {"model": ErrorResponse, "description": "`unauthorized`"}}

CurrentUserDep = Annotated[CurrentUser, Depends(require_user)]
SessionDep = Annotated[AuthenticatedSession, Depends(require_session)]
AuthServiceDep = Annotated[AuthService, Depends(get_auth_service)]


@router.get(
    "/me", operation_id="getMe", summary="The signed-in user", responses=UNAUTHORIZED
)
async def get_me(user: CurrentUserDep, service: AuthServiceDep) -> Me:
    return await service.me(user.id)


@router.put(
    "/me/password",
    operation_id="changePassword",
    summary="Change the password",
    responses={
        **UNAUTHORIZED,
        429: {"model": ErrorResponse, "description": "`rate_limited`"},
    },
)
async def change_password(
    body: ChangePasswordRequest, session: SessionDep, service: AuthServiceDep
) -> ChangePasswordResponse:
    """A wrong `currentPassword` is a 400 `validation_error` on that field.
    With `signOutOtherSessions` every session but this one ends. The password
    set in the app stays in effect across restarts until `ADMIN_PASSWORD` or
    `ADMIN_PASSWORD_HASH` changes."""
    return await service.change_password(session.user_id, session.id, body)
