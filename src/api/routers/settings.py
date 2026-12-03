from typing import Annotated

from fastapi import APIRouter, Depends

from src.api.dependencies import (
    CurrentUser,
    get_user_settings_service,
    require_user,
)
from src.api.schemas.errors import ErrorResponse
from src.api.schemas.settings import UpdateUserSettingsRequest, UserSettingsResponse
from src.api.services.settings import UserSettingsService

router = APIRouter(tags=["settings"])

UNAUTHORIZED = {401: {"model": ErrorResponse, "description": "`unauthorized`"}}

CurrentUserDep = Annotated[CurrentUser, Depends(require_user)]
SettingsServiceDep = Annotated[
    UserSettingsService, Depends(get_user_settings_service)
]


@router.get(
    "/settings",
    operation_id="getSettings",
    summary="Read default goal caps and server run limits",
    responses=UNAUTHORIZED,
)
async def get_settings(
    user: CurrentUserDep, service: SettingsServiceDep
) -> UserSettingsResponse:
    """Returns effective default goal caps (user overrides falling back to
    server env defaults) alongside the server's per-turn run limits."""
    return await service.get(user.id)


@router.patch(
    "/settings",
    operation_id="updateSettings",
    summary="Update default goal caps",
    responses={
        **UNAUTHORIZED,
        400: {"model": ErrorResponse, "description": "`validation_error`"},
    },
)
async def update_settings(
    body: UpdateUserSettingsRequest,
    user: CurrentUserDep,
    service: SettingsServiceDep,
) -> UserSettingsResponse:
    """Updates user-editable default goal caps applied to subsequent goals.
    Omitted fields remain unchanged; `null` resets a field to the server default."""
    return await service.update(user.id, body)
