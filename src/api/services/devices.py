from __future__ import annotations

from src.api.schemas.devices import Device, RegisterDeviceRequest
from src.domain.device_token.repository import DeviceTokenRepository


class DevicesService:
    async def register(self, user_id: str, body: RegisterDeviceRequest) -> Device:
        row = await DeviceTokenRepository.upsert(
            user_id=user_id,
            token=body.token,
            environment=body.environment,
            locale=body.locale,
            encryption_key=body.encryption_key,
        )
        return Device.model_validate(row)

    async def unregister(self, user_id: str, token: str) -> None:
        await DeviceTokenRepository.delete_for_user(user_id, token)
