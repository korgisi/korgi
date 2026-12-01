from pydantic import Field

from src.api.schemas.base import ApiModel
from src.api.serialization import UtcDateTime
from src.core.auth import MAX_PASSWORD_LENGTH, MIN_PASSWORD_LENGTH


class Me(ApiModel):
    id: str
    username: str


class LoginRequest(ApiModel):
    username: str = Field(min_length=1, max_length=256)
    password: str = Field(min_length=1, max_length=MAX_PASSWORD_LENGTH)


class LoginResponse(ApiModel):
    token: str = Field(
        description="Opaque bearer token; send it as `Authorization: Bearer <token>`."
    )
    expires_at: UtcDateTime = Field(
        description="When the session ends unless it is used again; every use after an hour renews it."
    )
    user: Me


class ChangePasswordRequest(ApiModel):
    current_password: str = Field(min_length=1, max_length=MAX_PASSWORD_LENGTH)
    new_password: str = Field(
        min_length=MIN_PASSWORD_LENGTH, max_length=MAX_PASSWORD_LENGTH
    )
    sign_out_other_sessions: bool = False


class ChangePasswordResponse(ApiModel):
    ok: bool = True
    signed_out_sessions: int = Field(
        description="How many other sessions were signed out."
    )
