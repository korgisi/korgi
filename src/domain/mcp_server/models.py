from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

UNSET: Any = object()

MCP_TRANSPORT_STREAMABLE_HTTP = "streamable_http"

MCP_AUTH_NONE = "none"
MCP_AUTH_HEADERS = "headers"
MCP_AUTH_OAUTH = "oauth"

MCP_AUTH_STATE_NONE = "none"
MCP_AUTH_STATE_AUTHENTICATED = "authenticated"
MCP_AUTH_STATE_NEEDS_AUTH = "needs_auth"

MCP_STATUS_CONNECTED = "connected"
MCP_STATUS_FAILED = "failed"
MCP_STATUS_NEEDS_AUTH = "needs_auth"
MCP_STATUS_DISABLED = "disabled"

MCP_APPROVAL_AUTO = "auto"
MCP_APPROVAL_ALLOW = "allow"
MCP_APPROVAL_ASK = "ask"
MCP_APPROVAL_POLICIES = (MCP_APPROVAL_AUTO, MCP_APPROVAL_ALLOW, MCP_APPROVAL_ASK)


@dataclass(frozen=True)
class DiscoveredTool:
    name: str
    description: str | None = None
    read_only: bool = False
    destructive: bool = False
    open_world: bool = False
    input_schema: dict[str, Any] | None = None


@dataclass(frozen=True)
class McpServerCreate:
    id: str
    user_id: str
    name: str
    slug: str
    url: str
    transport: str = MCP_TRANSPORT_STREAMABLE_HTTP
    headers: dict[str, str] = field(default_factory=dict)
    enabled: bool = True
    auth_type: str = MCP_AUTH_NONE
    auth_state: str = MCP_AUTH_STATE_NONE
    approval_policy: str = MCP_APPROVAL_AUTO


@dataclass(frozen=True)
class McpServerUpdate:
    name: str | Any = UNSET
    slug: str | Any = UNSET
    url: str | Any = UNSET
    headers: dict[str, str] | Any = UNSET
    enabled: bool | Any = UNSET
    auth_type: str | Any = UNSET
    auth_state: str | Any = UNSET
    oauth_tokens: str | None | Any = UNSET
    approval_policy: str | Any = UNSET
    last_error: str | None | Any = UNSET
