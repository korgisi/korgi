from typing import Annotated, Literal

from pydantic import Field, StringConstraints, field_validator

from src.api.schemas.base import ApiModel
from src.api.serialization import UtcDateTime
from src.core.push import validate_encryption_key

PushEnvironment = Literal["sandbox", "production"]

# Opaque relay token issued by the push relay (base64url-safe characters, case-sensitive).
DeviceToken = Annotated[
    str,
    StringConstraints(strip_whitespace=True, pattern=r"^[A-Za-z0-9_.-]{32,1024}$"),
]


class RegisterDeviceRequest(ApiModel):
    token: DeviceToken = Field(
        description="Relay token returned by the push relay's `POST /register` endpoint."
    )
    environment: PushEnvironment = Field(
        description="`sandbox` for development builds, `production` for TestFlight and the App Store."
    )
    platform: Literal["ios"] = "ios"
    locale: (
        Annotated[
            str, StringConstraints(strip_whitespace=True, min_length=2, max_length=35)
        ]
        | None
    ) = Field(default=None, description="Device language (BCP 47, e.g. `en-US`).")
    encryption_key: str | None = Field(
        default=None,
        description=(
            "Optional base64-encoded 32-byte AES-256-GCM key used by the server to "
            "encrypt notification previews for the app's Notification Service Extension."
        ),
    )

    @field_validator("encryption_key")
    @classmethod
    def _check_encryption_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_encryption_key(value)


class UnregisterDeviceRequest(ApiModel):
    token: DeviceToken


class Device(ApiModel):
    id: str
    platform: Literal["ios"]
    environment: PushEnvironment
    locale: str | None
    has_encryption_key: bool = False
    created_at: UtcDateTime
    last_seen_at: UtcDateTime
