"""Lightweight remote MCP endpoint probe for auth auto-detection.

Probes a remote Streamable HTTP MCP URL to detect whether it accepts
unauthenticated requests, requires OAuth 2.1 (RFC 9728 / RFC 8414), or
requires custom request headers / API keys.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import httpx

from mcp.client.auth.utils import (
    build_oauth_authorization_server_metadata_discovery_urls,
    build_protected_resource_metadata_discovery_urls,
    create_oauth_metadata_request,
    extract_resource_metadata_from_www_auth,
    handle_auth_metadata_response,
    handle_protected_resource_response,
)
from mcp.client.streamable_http import MCP_PROTOCOL_VERSION
from mcp.shared.auth import OAuthMetadata, ProtectedResourceMetadata
from mcp.shared.auth_utils import check_resource_allowed, resource_url_from_server_url
from mcp.types import LATEST_PROTOCOL_VERSION
from src.mcp.helpers import format_mcp_error, validate_remote_url
from src.mcp.oauth import OAUTH_CLIENT_NAME

PROBE_TIMEOUT_SECONDS = 8.0


@dataclass(frozen=True)
class McpProbeResult:
    reachable: bool
    detected_auth_type: Literal["none", "headers", "oauth"] | None
    oauth_supported: bool = False
    supports_dcr: bool | None = None
    status_code: int | None = None
    error: str | None = None


async def _discover_oauth_metadata(
    client: httpx.AsyncClient,
    server_url: str,
    www_auth_prm_url: str | None,
) -> tuple[ProtectedResourceMetadata | None, OAuthMetadata | None]:
    prm: ProtectedResourceMetadata | None = None
    auth_server_urls: list[str] = []
    default_resource = resource_url_from_server_url(server_url)

    for prm_url in build_protected_resource_metadata_discovery_urls(
        www_auth_prm_url, server_url
    ):
        try:
            resp = await client.send(create_oauth_metadata_request(prm_url))
        except httpx.HTTPError:
            continue
        discovered = await handle_protected_resource_response(resp)
        if discovered is None:
            continue
        prm_resource = str(discovered.resource) if discovered.resource else None
        if prm_resource and not check_resource_allowed(
            requested_resource=default_resource,
            configured_resource=prm_resource,
        ):
            continue
        prm = discovered
        auth_server_urls = [str(u) for u in discovered.authorization_servers]
        break

    asm: OAuthMetadata | None = None
    candidates: list[str | None] = list(auth_server_urls) if auth_server_urls else [None]
    for auth_server in candidates:
        for asm_url in build_oauth_authorization_server_metadata_discovery_urls(
            auth_server, server_url
        ):
            try:
                resp = await client.send(create_oauth_metadata_request(asm_url))
            except httpx.HTTPError:
                continue
            ok, metadata = await handle_auth_metadata_response(resp)
            if not ok:
                break
            if metadata is not None:
                asm = metadata
                break
        if asm is not None:
            break

    return prm, asm


async def probe_remote_mcp(
    url: str,
    *,
    http_transport: httpx.AsyncBaseTransport | None = None,
    timeout: float = PROBE_TIMEOUT_SECONDS,
) -> McpProbeResult:
    """Probe `url` and detect whether it uses open access, OAuth 2.1, or headers."""
    validated_url = validate_remote_url(url)

    probe_payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": LATEST_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": OAUTH_CLIENT_NAME, "version": "1.0.0"},
        },
    }

    async with httpx.AsyncClient(
        timeout=timeout,
        transport=http_transport,
        follow_redirects=True,
    ) as client:
        try:
            async with client.stream(
                "POST",
                validated_url,
                json=probe_payload,
                headers={
                    "Accept": "application/json, text/event-stream",
                    MCP_PROTOCOL_VERSION: LATEST_PROTOCOL_VERSION,
                },
            ) as response:
                status = response.status_code
                www_auth_prm_url = (
                    extract_resource_metadata_from_www_auth(response)
                    if status in (401, 403)
                    else None
                )
        except httpx.HTTPError as exc:
            return McpProbeResult(
                reachable=False,
                detected_auth_type=None,
                error=format_mcp_error(exc),
            )

        if 200 <= status < 300:
            return McpProbeResult(
                reachable=True,
                detected_auth_type="none",
                oauth_supported=False,
                status_code=status,
            )

        if status in (401, 403):
            prm, asm = await _discover_oauth_metadata(
                client, validated_url, www_auth_prm_url
            )
            if prm is not None or asm is not None:
                supports_dcr = (
                    asm.registration_endpoint is not None if asm is not None else None
                )
                return McpProbeResult(
                    reachable=True,
                    detected_auth_type="oauth",
                    oauth_supported=True,
                    supports_dcr=supports_dcr,
                    status_code=status,
                )
            return McpProbeResult(
                reachable=True,
                detected_auth_type="headers",
                oauth_supported=False,
                status_code=status,
            )

        if status in (400, 405, 406, 415, 422):
            prm, asm = await _discover_oauth_metadata(client, validated_url, None)
            if prm is not None or asm is not None:
                supports_dcr = (
                    asm.registration_endpoint is not None if asm is not None else None
                )
                return McpProbeResult(
                    reachable=True,
                    detected_auth_type="oauth",
                    oauth_supported=True,
                    supports_dcr=supports_dcr,
                    status_code=status,
                )
            return McpProbeResult(
                reachable=True,
                detected_auth_type="none",
                oauth_supported=False,
                status_code=status,
            )

        return McpProbeResult(
            reachable=False,
            detected_auth_type=None,
            status_code=status,
            error=f"Server responded with HTTP {status}",
        )
