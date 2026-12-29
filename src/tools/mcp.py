"""Static built-in tools for KV-cache-safe lazy MCP tool discovery and invocation.

Exposed only when a run enters lazy MCP mode (`ctx.deps.mcp_registry is not None`,
i.e. when active enabled MCP tools exceed `MCP_EAGER_TOOL_THRESHOLD`).
"""

from __future__ import annotations

from typing import Any

from pydantic_ai import ModelRetry, RunContext

from src.deps import RunDeps
from src.mcp.discovery import DEFAULT_SEARCH_LIMIT


async def mcp_search_tools(
    ctx: RunContext[RunDeps],
    query: str,
    server: str | None = None,
    limit: int = DEFAULT_SEARCH_LIMIT,
) -> dict[str, Any]:
    """Search available MCP tools by keyword or regex and return their full JSON
    `inputSchema` so you can invoke them with `mcp_call_tool`.

    Args:
        query: Keywords, tool name fragment, or regex pattern (e.g. `"create issue"`,
            `"prometheus"`, or `"*"` with a `server` filter).
        server: Optional MCP server slug or name from `<available_mcp_servers>` to
            narrow the search (e.g. `"linear"`, `"grafana"`).
        limit: Maximum number of matching tools to return (default 6, max 15).
    """
    registry = ctx.deps.mcp_registry
    if registry is None:
        return {
            "matches": [],
            "message": "Lazy MCP discovery is not active for this run.",
        }
    matches = registry.search(query, server=server, limit=limit)
    return {
        "query": query,
        "server": server,
        "count": len(matches),
        "matches": matches,
    }


async def mcp_call_tool(
    ctx: RunContext[RunDeps],
    server: str,
    tool: str,
    arguments: dict[str, Any] | None = None,
) -> Any:
    """Invoke a discovered MCP tool on a connected MCP server.

    Always inspect the tool's `inputSchema` with `mcp_search_tools` first so your
    `arguments` object matches its required parameters.

    Args:
        server: MCP server slug from `<available_mcp_servers>` (e.g. `"linear"`).
        tool: Tool name on that server (e.g. `"CreateIssue"`).
        arguments: JSON object of arguments matching the tool's `inputSchema`.
    """
    registry = ctx.deps.mcp_registry
    if registry is None:
        raise ModelRetry(
            "Lazy MCP proxy is not active for this run; call available tools directly."
        )
    if arguments is not None and not isinstance(arguments, dict):
        raise ModelRetry(
            "'arguments' must be a JSON object matching the target tool's inputSchema."
        )
    return await registry.call_tool(
        ctx,
        server=server,
        tool=tool,
        arguments=dict(arguments or {}),
    )
