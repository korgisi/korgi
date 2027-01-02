"""Stateless response mappers for MCP server and tool API schemas."""

from __future__ import annotations

from collections.abc import Sequence

from src.api.schemas.mcp import (
    McpCatalogCategory,
    McpCatalogHeaderTemplate,
    McpCatalogResponse,
    McpCatalogServer,
    McpCatalogUrlVariable,
    McpProbeResponse,
    McpServerResponse,
    McpToolInfo,
)
from src.db.models import McpServer, McpToolConfig
from src.mcp.catalog import CatalogSnapshot
from src.mcp.helpers import mask_encrypted_headers, namespaced_tool_name
from src.mcp.pool import PoolSnapshot
from src.mcp.probe import McpProbeResult


def mcp_tool_info(slug: str, row: McpToolConfig) -> McpToolInfo:
    """Convert one stored `McpToolConfig` row into its API `McpToolInfo` shape."""
    schema_drifted = bool(getattr(row, "schema_drifted", False))
    return McpToolInfo(
        name=row.tool_name,
        namespaced_name=namespaced_tool_name(slug, row.tool_name),
        description=row.description,
        enabled=row.enabled,
        read_only=bool(getattr(row, "read_only_hint", False)) and not schema_drifted,
        destructive=bool(getattr(row, "destructive", False)),
        schema_drifted=schema_drifted,
        drift_reason=getattr(row, "drift_reason", None),
        pending_description=getattr(row, "pending_description", None),
    )


def mcp_tool_infos(slug: str, tools: Sequence[McpToolConfig]) -> list[McpToolInfo]:
    """Convert stored tool configs into sorted API `McpToolInfo` items."""
    active_rows = [
        row for row in tools if getattr(row, "discovered", None) is not False
    ]
    return [
        mcp_tool_info(slug, row)
        for row in sorted(active_rows, key=lambda item: item.tool_name)
    ]


def mcp_server_response(
    server: McpServer,
    snapshot: PoolSnapshot,
    tools: Sequence[McpToolConfig],
) -> McpServerResponse:
    """Convert an `McpServer` ORM row + live pool snapshot into its API shape."""
    tool_list = [
        row for row in tools if getattr(row, "discovered", None) is not False
    ]
    return McpServerResponse(
        id=server.id,
        name=server.name,
        slug=server.slug,
        transport=server.transport,  # type: ignore[arg-type]
        url=server.url,
        headers=mask_encrypted_headers(server.id, server.headers or {}),
        enabled=server.enabled,
        auth_type=server.auth_type,  # type: ignore[arg-type]
        auth_state=server.auth_state,  # type: ignore[arg-type]
        approval_policy=getattr(server, "approval_policy", "auto") or "auto",  # type: ignore[arg-type]
        status=snapshot.status,
        error=snapshot.error,
        tool_count=len(tool_list),
        enabled_tool_count=sum(1 for t in tool_list if t.enabled),
        drifted_tool_count=sum(
            1 for t in tool_list if getattr(t, "schema_drifted", False)
        ),
        created_at=server.created_at,
        updated_at=server.updated_at,
    )


def mcp_catalog_response(snapshot: CatalogSnapshot) -> McpCatalogResponse:
    """Convert an in-memory `CatalogSnapshot` into its API response shape."""
    return McpCatalogResponse(
        schema_version=snapshot.schema_version,
        generated_at=snapshot.generated_at,
        enabled=snapshot.enabled,
        stale=snapshot.stale,
        categories=[
            McpCatalogCategory(id=cat.id, label=cat.label)
            for cat in snapshot.categories
        ],
        servers=[
            McpCatalogServer(
                id=srv.id,
                name=srv.name,
                description=srv.description,
                publisher=srv.publisher,
                verified=srv.verified,
                featured=srv.featured,
                category=srv.category,
                icon_url=srv.icon_url,
                website_url=srv.website_url,
                repository_url=srv.repository_url,
                stars=srv.stars,
                transport=srv.transport,  # type: ignore[arg-type]
                url=srv.url,
                url_variables={
                    key: McpCatalogUrlVariable(
                        description=var.description,
                        default=var.default,
                        choices=list(var.choices),
                        required=var.required,
                    )
                    for key, var in srv.url_variables.items()
                },
                auth_type=srv.auth_type,  # type: ignore[arg-type]
                headers=[
                    McpCatalogHeaderTemplate(
                        name=hdr.name,
                        description=hdr.description,
                        placeholder=hdr.placeholder,
                        required=hdr.required,
                        secret=hdr.secret,
                    )
                    for hdr in srv.headers
                ],
                source=srv.source,
            )
            for srv in snapshot.servers
        ],
    )


def mcp_probe_response(result: McpProbeResult) -> McpProbeResponse:
    """Convert a `McpProbeResult` into its API response shape."""
    return McpProbeResponse(
        reachable=result.reachable,
        detected_auth_type=result.detected_auth_type,
        oauth_supported=result.oauth_supported,
        supports_dcr=result.supports_dcr,
        status_code=result.status_code,
        error=result.error,
    )
