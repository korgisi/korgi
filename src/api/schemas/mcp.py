from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, StringConstraints, field_validator

from src.api.schemas.base import ApiModel
from src.api.serialization import UtcDateTime
from src.mcp.helpers import validate_remote_url

McpTransport = Literal["streamable_http"]
McpAuthType = Literal["none", "headers", "oauth"]
McpAuthState = Literal["none", "authenticated", "needs_auth"]
McpServerStatus = Literal["connected", "failed", "needs_auth", "disabled"]
McpApprovalPolicy = Literal["auto", "allow", "ask"]

MAX_SERVER_NAME_LEN = 100
MAX_MAPPING_ENTRIES = 50

ServerName = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=MAX_SERVER_NAME_LEN
    ),
]


class McpToolInfo(ApiModel):
    name: str
    namespaced_name: str
    description: str | None = None
    enabled: bool = True
    read_only: bool = False
    destructive: bool = False
    schema_drifted: bool = False
    drift_reason: str | None = None
    pending_description: str | None = None


class McpServerResponse(ApiModel):
    id: str
    name: str
    slug: str
    transport: McpTransport
    url: str
    headers: dict[str, str] = Field(
        default_factory=dict,
        description="Display-safe masked header values (write-only; plaintext is never returned).",
    )
    enabled: bool
    auth_type: McpAuthType
    auth_state: McpAuthState
    approval_policy: McpApprovalPolicy = "auto"
    status: McpServerStatus
    error: str | None = None
    tool_count: int = 0
    enabled_tool_count: int = 0
    drifted_tool_count: int = 0
    created_at: UtcDateTime
    updated_at: UtcDateTime


class CreateMcpServerRequest(ApiModel):
    name: ServerName
    url: str
    transport: McpTransport = "streamable_http"
    headers: dict[str, str] = Field(default_factory=dict)
    enabled: bool = True
    auth_type: McpAuthType | None = None
    approval_policy: McpApprovalPolicy = "auto"

    @field_validator("url")
    @classmethod
    def _check_url(cls, value: str) -> str:
        return validate_remote_url(value)

    @field_validator("headers")
    @classmethod
    def _check_headers(cls, value: dict[str, str]) -> dict[str, str]:
        if len(value) > MAX_MAPPING_ENTRIES:
            raise ValueError(f"at most {MAX_MAPPING_ENTRIES} headers are allowed")
        cleaned: dict[str, str] = {}
        for raw_key, raw_val in value.items():
            key = raw_key.strip()
            if not key or any(ord(ch) < 32 or ord(ch) == 127 for ch in key):
                raise ValueError(
                    "header names must be non-empty without control characters"
                )
            if any(ch in raw_val for ch in ("\r", "\n", "\x00")):
                raise ValueError("header values must not contain CR, LF, or NUL")
            cleaned[key] = raw_val.strip()
        return cleaned


class UpdateMcpServerRequest(ApiModel):
    name: ServerName | None = None
    url: str | None = None
    headers: dict[str, str | None] | None = Field(
        default=None,
        description="Merge updates into encrypted headers: string sets a value, null removes the key.",
    )
    enabled: bool | None = None
    auth_type: McpAuthType | None = None
    approval_policy: McpApprovalPolicy | None = None

    @field_validator("url")
    @classmethod
    def _check_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_remote_url(value)

    @field_validator("headers")
    @classmethod
    def _check_headers(
        cls, value: dict[str, str | None] | None
    ) -> dict[str, str | None] | None:
        if value is None:
            return None
        if len(value) > MAX_MAPPING_ENTRIES:
            raise ValueError(f"at most {MAX_MAPPING_ENTRIES} headers are allowed")
        cleaned: dict[str, str | None] = {}
        for raw_key, raw_val in value.items():
            key = raw_key.strip()
            if not key or any(ord(ch) < 32 or ord(ch) == 127 for ch in key):
                raise ValueError(
                    "header names must be non-empty without control characters"
                )
            if raw_val is not None and any(
                ch in raw_val for ch in ("\r", "\n", "\x00")
            ):
                raise ValueError("header values must not contain CR, LF, or NUL")
            cleaned[key] = raw_val.strip() if raw_val is not None else None
        return cleaned


class SetMcpToolEnabledRequest(ApiModel):
    enabled: bool


class McpTestResponse(ApiModel):
    status: Literal["connected", "failed", "needs_auth"]
    error: str | None = None
    tool_count: int = 0
    tools: list[McpToolInfo] = Field(default_factory=list)


class StartMcpOAuthRequest(ApiModel):
    client_id: str | None = Field(
        default=None,
        description="Optional pre-registered OAuth client ID for providers that do not support dynamic client registration.",
    )
    client_secret: str | None = Field(
        default=None,
        description="Optional pre-registered OAuth client secret (write-only; never returned).",
    )
    scope: str | None = Field(
        default=None,
        description="Optional OAuth scope override.",
    )

    @field_validator("client_id", "client_secret", "scope")
    @classmethod
    def _clean_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if any(ch in cleaned for ch in ("\r", "\n", "\x00")):
            raise ValueError("must not contain CR, LF, or NUL")
        return cleaned


class McpOAuthStartResponse(ApiModel):
    authorization_url: str = Field(
        description="OAuth authorization URL to open in ASWebAuthenticationSession."
    )
    callback_url: str = Field(
        description="Server callback URL registered with the OAuth provider."
    )
    expires_at: UtcDateTime = Field(
        description="UTC timestamp when this pending OAuth authorization state expires."
    )


class McpCatalogHeaderTemplate(ApiModel):
    name: str
    description: str | None = None
    placeholder: str | None = None
    required: bool = False
    secret: bool = False


class McpCatalogUrlVariable(ApiModel):
    description: str | None = None
    default: str | None = None
    choices: list[str] = Field(default_factory=list)
    required: bool = True


class McpCatalogCategory(ApiModel):
    id: str
    label: str


class McpCatalogServer(ApiModel):
    id: str
    name: str
    description: str = ""
    publisher: str = "Community"
    verified: bool = False
    featured: bool = False
    category: str = "other"
    icon_url: str | None = None
    website_url: str | None = None
    repository_url: str | None = None
    stars: int | None = None
    transport: McpTransport = "streamable_http"
    url: str
    url_variables: dict[str, McpCatalogUrlVariable] = Field(default_factory=dict)
    auth_type: McpAuthType = "none"
    headers: list[McpCatalogHeaderTemplate] = Field(default_factory=list)
    source: str = "registry"


class McpCatalogResponse(ApiModel):
    schema_version: int = 1
    generated_at: UtcDateTime | None = None
    enabled: bool = True
    stale: bool = False
    categories: list[McpCatalogCategory] = Field(default_factory=list)
    servers: list[McpCatalogServer] = Field(default_factory=list)


class ProbeMcpServerRequest(ApiModel):
    url: str

    @field_validator("url")
    @classmethod
    def _check_url(cls, value: str) -> str:
        return validate_remote_url(value)


class McpProbeResponse(ApiModel):
    reachable: bool
    detected_auth_type: McpAuthType | None = None
    oauth_supported: bool = False
    supports_dcr: bool | None = None
    status_code: int | None = None
    error: str | None = None
