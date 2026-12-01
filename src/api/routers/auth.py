from typing import Annotated

from fastapi import APIRouter, Depends, Request

from src.api.dependencies import (
    AuthenticatedSession,
    get_auth_service,
    require_session,
)
from src.api.schemas.auth import LoginRequest, LoginResponse
from src.api.schemas.base import OkResponse
from src.api.schemas.errors import ErrorResponse
from src.api.services.auth import AuthService

router = APIRouter(tags=["auth"])

SessionDep = Annotated[AuthenticatedSession, Depends(require_session)]
AuthServiceDep = Annotated[AuthService, Depends(get_auth_service)]


@router.post(
    "/auth/login",
    operation_id="login",
    summary="Sign in",
    responses={
        401: {
            "model": ErrorResponse,
            "description": "`unauthorized`: wrong username or password",
        },
        429: {
            "model": ErrorResponse,
            "description": "`rate_limited`: too many failed attempts; `Retry-After` says how long to wait",
        },
    },
)
async def login(
    body: LoginRequest, request: Request, service: AuthServiceDep
) -> LoginResponse:
    """Public. Exchanges the server's username and password for a bearer
    session that lasts 60 days from its last use."""
    return await service.login(
        body,
        ip_address=request.client.host if request.client else None,
        user_agent=request.headers.get("user-agent"),
    )


@router.post(
    "/auth/logout",
    operation_id="logout",
    summary="Sign out",
    responses={401: {"model": ErrorResponse, "description": "`unauthorized`"}},
)
async def logout(session: SessionDep, service: AuthServiceDep) -> OkResponse:
    """Ends the session the request is authenticated with."""
    await service.logout(session.id)
    return OkResponse()
