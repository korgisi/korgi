from __future__ import annotations

from datetime import UTC, datetime

from src.api.errors import ApiError, ApiErrorCode
from src.api.schemas.auth import (
    ChangePasswordRequest,
    ChangePasswordResponse,
    LoginRequest,
    LoginResponse,
    Me,
)
from src.core.auth import SESSION_TTL
from src.core.login_throttle import LoginThrottle
from src.core.passwords import hash_password_async, verify_password_async
from src.core.tokens import hash_token, new_token
from src.domain.auth_session.repository import AuthSessionRepository
from src.domain.user.repository import UserRepository

INVALID_CREDENTIALS = "Invalid username or password"


class AuthService:
    def __init__(self, throttle: LoginThrottle) -> None:
        self._throttle = throttle

    def _check_not_locked(self, keys: list[str]) -> None:
        wait = self._throttle.retry_after(keys)
        if wait:
            raise ApiError(
                ApiErrorCode.RATE_LIMITED,
                "Too many failed attempts",
                details={"retryAfterSeconds": wait},
                headers={"Retry-After": str(wait)},
            )

    async def login(
        self, body: LoginRequest, *, ip_address: str | None, user_agent: str | None
    ) -> LoginResponse:
        username = body.username.strip()
        keys = [f"ip:{ip_address}", f"user:{username.lower()}"]
        self._check_not_locked(keys)
        account = await UserRepository.get_by_username(username)
        valid = await verify_password_async(
            account.password_hash if account else None, body.password
        )
        if account is None or not valid:
            self._throttle.record_failure(keys)
            raise ApiError(ApiErrorCode.UNAUTHORIZED, INVALID_CREDENTIALS)
        self._throttle.record_success(keys)
        token = new_token()
        session = await AuthSessionRepository.create(
            user_id=account.id,
            token_hash=hash_token(token),
            now=datetime.now(UTC).replace(tzinfo=None),
            ttl=SESSION_TTL,
            ip_address=ip_address,
            user_agent=user_agent,
        )
        return LoginResponse(
            token=token,
            expires_at=session.expires_at,
            user=Me(id=account.id, username=account.username),
        )

    async def logout(self, session_id: str) -> None:
        await AuthSessionRepository.delete(session_id)

    async def me(self, user_id: str) -> Me:
        account = await UserRepository.get_by_id(user_id)
        if account is None:
            raise ApiError(ApiErrorCode.UNAUTHORIZED)
        return Me(id=account.id, username=account.username)

    async def change_password(
        self, user_id: str, session_id: str, body: ChangePasswordRequest
    ) -> ChangePasswordResponse:
        keys = [f"password:{user_id}"]
        self._check_not_locked(keys)
        account = await UserRepository.get_by_id(user_id)
        if account is None:
            raise ApiError(ApiErrorCode.UNAUTHORIZED)
        if not await verify_password_async(
            account.password_hash, body.current_password
        ):
            self._throttle.record_failure(keys)
            raise ApiError(
                ApiErrorCode.VALIDATION_ERROR,
                details=[
                    {
                        "path": "body.currentPassword",
                        "message": "Incorrect password",
                    }
                ],
            )
        self._throttle.record_success(keys)
        signed_out = await UserRepository.set_password(
            user_id,
            await hash_password_async(body.new_password),
            keep_session_id=session_id if body.sign_out_other_sessions else None,
        )
        return ChangePasswordResponse(signed_out_sessions=signed_out)
