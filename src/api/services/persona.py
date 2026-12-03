from __future__ import annotations

from src.api.errors import ApiError, ApiErrorCode
from src.api.schemas.persona import PersonaResponse
from src.domain.user.repository import UserRepository


class PersonaService:
    """Reads and writes the regular-chat editable persona stored on `user`."""

    async def get(self, user_id: str) -> PersonaResponse:
        content, updated_at = await UserRepository.get_persona(user_id)
        return PersonaResponse(content=content, updated_at=updated_at)

    async def update(self, user_id: str, content: str) -> PersonaResponse:
        saved = await UserRepository.set_persona(user_id, content)
        if saved is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, "User not found")
        saved_content, updated_at = saved
        return PersonaResponse(content=saved_content, updated_at=updated_at)
