from typing import Annotated

from fastapi import APIRouter, Depends

from src.api.dependencies import CurrentUser, get_devices_service, require_user
from src.api.schemas.base import OkResponse
from src.api.schemas.devices import Device, RegisterDeviceRequest, UnregisterDeviceRequest
from src.api.schemas.errors import ErrorResponse
from src.api.services.devices import DevicesService

router = APIRouter(tags=["devices"])

UNAUTHORIZED = {401: {"model": ErrorResponse, "description": "`unauthorized`"}}

CurrentUserDep = Annotated[CurrentUser, Depends(require_user)]
DevicesServiceDep = Annotated[DevicesService, Depends(get_devices_service)]


@router.post(
    "/devices",
    operation_id="registerDevice",
    summary="Register this device for push notifications",
    responses=UNAUTHORIZED,
)
async def register_device(
    body: RegisterDeviceRequest, user: CurrentUserDep, service: DevicesServiceDep
) -> Device:
    """Send the APNs token on every launch; it refreshes the row."""
    return await service.register(user.id, body)


@router.delete(
    "/devices",
    operation_id="unregisterDevice",
    summary="Stop push notifications to this device",
    responses=UNAUTHORIZED,
)
async def unregister_device(
    body: UnregisterDeviceRequest, user: CurrentUserDep, service: DevicesServiceDep
) -> OkResponse:
    """Call before signing out. A no-op when the token is not registered."""
    await service.unregister(user.id, body.token)
    return OkResponse()
