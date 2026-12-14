from typing import Annotated

from fastapi import APIRouter, Body, Depends, Query, Request, status
from fastapi.responses import RedirectResponse

from src.api.dependencies import (
    CurrentUser,
    get_mcp_service,
    get_settings,
    require_user,
)
from src.api.schemas.base import OkResponse
from src.api.schemas.errors import ErrorResponse
from src.api.schemas.mcp import (
    CreateMcpServerRequest,
    McpCatalogResponse,
    McpOAuthStartResponse,
    McpProbeResponse,
    McpServerResponse,
    McpTestResponse,
    McpToolInfo,
    ProbeMcpServerRequest,
    SetMcpToolEnabledRequest,
    StartMcpOAuthRequest,
    UpdateMcpServerRequest,
)
from src.api.services.mcp import McpServersService
from src.core.settings import Settings
from src.mcp.oauth import resolve_oauth_callback_url

router = APIRouter(tags=["mcp"])

UNAUTHORIZED = {401: {"model": ErrorResponse, "description": "`unauthorized`"}}
NOT_FOUND = {
    **UNAUTHORIZED,
    404: {"model": ErrorResponse, "description": "`not_found`: no such MCP server"},
}
OAUTH_START_ERRORS = {
    **NOT_FOUND,
    502: {
        "model": ErrorResponse,
        "description": "`upstream_error`: OAuth discovery or registration failed",
    },
}

CurrentUserDep = Annotated[CurrentUser, Depends(require_user)]
McpServiceDep = Annotated[McpServersService, Depends(get_mcp_service)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


@router.get(
    "/mcp-catalog",
    operation_id="getMcpCatalog",
    summary="Discoverable remote MCP servers catalog",
    responses=UNAUTHORIZED,
)
async def get_mcp_catalog(
    _user: CurrentUserDep, service: McpServiceDep
) -> McpCatalogResponse:
    """Fetches and caches the remote MCP catalog with graceful offline fallback."""
    return await service.get_catalog()


@router.post(
    "/mcp-servers/probe",
    operation_id="probeMcpServer",
    summary="Probe a remote MCP URL to detect its authentication mode",
    responses=UNAUTHORIZED,
)
async def probe_mcp_server(
    body: ProbeMcpServerRequest, _user: CurrentUserDep, service: McpServiceDep
) -> McpProbeResponse:
    """Detects whether a remote Streamable HTTP MCP endpoint uses OAuth 2.1,
    custom headers/API keys, or open unauthenticated access."""
    return await service.probe(body)


@router.get(
    "/mcp-servers",
    operation_id="listMcpServers",
    summary="Configured MCP servers",
    responses=UNAUTHORIZED,
)
async def list_mcp_servers(
    user: CurrentUserDep, service: McpServiceDep
) -> list[McpServerResponse]:
    return await service.list_servers(user.id)


@router.post(
    "/mcp-servers",
    operation_id="createMcpServer",
    summary="Add a remote MCP server",
    status_code=status.HTTP_201_CREATED,
    responses=UNAUTHORIZED,
)
async def create_mcp_server(
    body: CreateMcpServerRequest, user: CurrentUserDep, service: McpServiceDep
) -> McpServerResponse:
    """Header values are encrypted at rest and returned masked."""
    return await service.create(user.id, body)


@router.patch(
    "/mcp-servers/{server_id}",
    operation_id="updateMcpServer",
    summary="Update a remote MCP server",
    responses=NOT_FOUND,
)
async def update_mcp_server(
    server_id: str,
    body: UpdateMcpServerRequest,
    user: CurrentUserDep,
    service: McpServiceDep,
) -> McpServerResponse:
    return await service.update(server_id, user.id, body)


@router.delete(
    "/mcp-servers/{server_id}",
    operation_id="deleteMcpServer",
    summary="Delete an MCP server",
    responses=UNAUTHORIZED,
)
async def delete_mcp_server(
    server_id: str, user: CurrentUserDep, service: McpServiceDep
) -> OkResponse:
    """Stops any live connection and deletes the server. A missing server is a no-op."""
    await service.delete(server_id, user.id)
    return OkResponse()


@router.get(
    "/mcp-servers/{server_id}/tools",
    operation_id="listMcpServerTools",
    summary="List tools exposed by an MCP server",
    responses=NOT_FOUND,
)
async def list_mcp_server_tools(
    server_id: str, user: CurrentUserDep, service: McpServiceDep
) -> list[McpToolInfo]:
    return await service.list_tools(server_id, user.id)


@router.put(
    "/mcp-servers/{server_id}/tools/{tool_name}",
    operation_id="setMcpServerToolEnabled",
    summary="Enable or disable a tool on an MCP server",
    responses=NOT_FOUND,
)
async def set_mcp_server_tool_enabled(
    server_id: str,
    tool_name: str,
    body: SetMcpToolEnabledRequest,
    user: CurrentUserDep,
    service: McpServiceDep,
) -> McpToolInfo:
    return await service.set_tool_enabled(
        server_id, user.id, tool_name, enabled=body.enabled
    )


@router.post(
    "/mcp-servers/{server_id}/test",
    operation_id="testMcpServer",
    summary="Test connection to an MCP server and list its tools",
    responses=NOT_FOUND,
)
async def test_mcp_server(
    server_id: str, user: CurrentUserDep, service: McpServiceDep
) -> McpTestResponse:
    return await service.test(server_id, user.id)


@router.post(
    "/mcp-servers/{server_id}/auth",
    operation_id="startMcpServerAuth",
    summary="Start OAuth sign-in for a remote MCP server",
    responses=OAUTH_START_ERRORS,
)
async def start_mcp_server_auth(
    server_id: str,
    request: Request,
    user: CurrentUserDep,
    service: McpServiceDep,
    settings: SettingsDep,
    body: Annotated[StartMcpOAuthRequest | None, Body()] = None,
) -> McpOAuthStartResponse:
    """Runs OAuth metadata discovery, dynamic client registration when
    supported, and PKCE setup, returning the authorization URL to open in
    `ASWebAuthenticationSession`."""
    callback_url = resolve_oauth_callback_url(
        settings.public_url,
        request_base_url=str(request.base_url),
        forwarded_proto=request.headers.get("x-forwarded-proto"),
        forwarded_host=request.headers.get("x-forwarded-host"),
    )
    return await service.start_oauth(
        server_id,
        user.id,
        callback_url=callback_url,
        body=body,
    )


@router.delete(
    "/mcp-servers/{server_id}/auth",
    operation_id="revokeMcpServerAuth",
    summary="Sign out of an OAuth MCP server and revoke its tokens when supported",
    responses=NOT_FOUND,
)
async def revoke_mcp_server_auth(
    server_id: str, user: CurrentUserDep, service: McpServiceDep
) -> McpServerResponse:
    """Disconnects the server, revokes tokens at the provider's RFC 7009
    revocation endpoint when advertised, and clears stored encrypted tokens."""
    return await service.revoke_oauth(server_id, user.id)


@router.get(
    "/mcp-oauth/callback",
    operation_id="mcpOAuthCallback",
    summary="OAuth authorization callback for remote MCP servers",
    status_code=status.HTTP_302_FOUND,
    responses={
        302: {
            "description": "Redirects to `korgi://mcp-auth?...` so the app closes the auth sheet."
        }
    },
)
async def mcp_oauth_callback(
    service: McpServiceDep,
    code: Annotated[str | None, Query()] = None,
    state: Annotated[str | None, Query()] = None,
    error: Annotated[str | None, Query()] = None,
    error_description: Annotated[str | None, Query()] = None,
) -> RedirectResponse:
    """Public browser redirect target for MCP OAuth providers. Exchanges the
    authorization code, stores encrypted tokens, and redirects to the app's
    custom URL scheme."""
    redirect_url = await service.handle_oauth_callback(
        code=code,
        state=state,
        error=error,
        error_description=error_description,
    )
    return RedirectResponse(
        url=redirect_url,
        status_code=status.HTTP_302_FOUND,
        headers={"Cache-Control": "no-store"},
    )
