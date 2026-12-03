from pydantic import Field

from src.api.schemas.base import ApiModel
from src.api.serialization import UtcDateTime
from src.domain.user.models import MAX_PERSONA_CHARS


class PersonaResponse(ApiModel):
    content: str
    updated_at: UtcDateTime | None = None


class UpdatePersonaRequest(ApiModel):
    content: str = Field(max_length=MAX_PERSONA_CHARS)
