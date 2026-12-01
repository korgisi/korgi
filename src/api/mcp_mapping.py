"""Stateless response mappers for MCP server and tool API schemas."""

from __future__ import annotations

from collections.abc import Sequence

from src.api.schemas.mcp import McpServerResponse, McpToolInfo
from src.db.models import McpServer, McpToolConfig
from src.mcp.helpers import mask_encrypted_headers, namespaced_tool_name
from src.mcp.pool import PoolSnapshot


def mcp_tool_infos(slug: str, tools: Sequence[McpToolConfig]) -> list[McpToolInfo]:
    """Convert stored tool configs into sorted API `McpToolInfo` items."""
    return [
        McpToolInfo(
            name=row.tool_name,
            namespaced_name=namespaced_tool_name(slug, row.tool_name),
            description=row.description,
            enabled=row.enabled,
        )
        for row in sorted(tools, key=lambda item: item.tool_name)
    ]


def mcp_server_response(
    server: McpServer,
    snapshot: PoolSnapshot,
    tools: Sequence[McpToolConfig],
) -> McpServerResponse:
    """Convert an `McpServer` ORM row + live pool snapshot into its API shape."""
    tool_list = list(tools)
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
        status=snapshot.status,
        error=snapshot.error,
        tool_count=len(tool_list),
        enabled_tool_count=sum(1 for t in tool_list if t.enabled),
        created_at=server.created_at,
        updated_at=server.updated_at,
    )
