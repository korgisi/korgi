from pydantic import Field, field_validator

from src.api.schemas.base import ApiModel
from src.api.serialization import UtcDateTime
from src.domain.user_memory.models import MAX_MEMORY_CONTENT_CHARS


class MemoryItem(ApiModel):
    id: str
    content: str
    source_chat_id: str | None = None
    created_at: UtcDateTime
    updated_at: UtcDateTime


class CreateMemoryRequest(ApiModel):
    content: str = Field(min_length=1, max_length=MAX_MEMORY_CONTENT_CHARS)

    @field_validator("content")
    @classmethod
    def _strip_and_check_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must not be blank")
        return cleaned


class UpdateMemoryRequest(ApiModel):
    content: str = Field(min_length=1, max_length=MAX_MEMORY_CONTENT_CHARS)

    @field_validator("content")
    @classmethod
    def _strip_and_check_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must not be blank")
        return cleaned
