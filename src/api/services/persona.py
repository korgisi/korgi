from __future__ import annotations

from src.api.errors import ApiError, ApiErrorCode
from src.api.schemas.persona import PersonaResponse
from src.core.persona import PersonaStore


class PersonaService:
    """Reads and writes the assistant's editable persona instructions."""

    def __init__(self, store: PersonaStore) -> None:
        self._store = store

    async def get(self, user_id: str) -> PersonaResponse:
        doc = await self._store.get(user_id)
        return PersonaResponse(content=doc.content, updated_at=doc.updated_at)

    async def update(self, user_id: str, content: str) -> PersonaResponse:
        try:
            doc = await self._store.put(user_id, content)
        except LookupError as error:
            raise ApiError(ApiErrorCode.NOT_FOUND, "User not found") from error
        return PersonaResponse(content=doc.content, updated_at=doc.updated_at)
