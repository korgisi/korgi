"""Error codes of the `/api/v1` error envelope. Clients branch on `code`;
`message` is for logs and debugging only and may change."""

from __future__ import annotations

from enum import StrEnum
from http import HTTPStatus
from typing import Any


class ApiErrorCode(StrEnum):
    BAD_REQUEST = "bad_request"
    VALIDATION_ERROR = "validation_error"
    UNAUTHORIZED = "unauthorized"
    FORBIDDEN = "forbidden"
    NOT_FOUND = "not_found"
    METHOD_NOT_ALLOWED = "method_not_allowed"
    CONFLICT = "conflict"
    PAYLOAD_TOO_LARGE = "payload_too_large"
    RATE_LIMITED = "rate_limited"
    APP_OUTDATED = "app_outdated"
    INTERNAL_ERROR = "internal_error"
    UPSTREAM_ERROR = "upstream_error"


DEFAULT_STATUS: dict[ApiErrorCode, int] = {
    ApiErrorCode.BAD_REQUEST: 400,
    ApiErrorCode.VALIDATION_ERROR: 400,
    ApiErrorCode.UNAUTHORIZED: 401,
    ApiErrorCode.FORBIDDEN: 403,
    ApiErrorCode.NOT_FOUND: 404,
    ApiErrorCode.METHOD_NOT_ALLOWED: 405,
    ApiErrorCode.CONFLICT: 409,
    ApiErrorCode.PAYLOAD_TOO_LARGE: 413,
    ApiErrorCode.RATE_LIMITED: 429,
    ApiErrorCode.APP_OUTDATED: 426,
    ApiErrorCode.INTERNAL_ERROR: 500,
    ApiErrorCode.UPSTREAM_ERROR: 502,
}

DEFAULT_MESSAGE: dict[ApiErrorCode, str] = {
    ApiErrorCode.BAD_REQUEST: "Bad request",
    ApiErrorCode.VALIDATION_ERROR: "Invalid request",
    ApiErrorCode.UNAUTHORIZED: "Authentication required",
    ApiErrorCode.FORBIDDEN: "Forbidden",
    ApiErrorCode.NOT_FOUND: "Not found",
    ApiErrorCode.METHOD_NOT_ALLOWED: "Method not allowed",
    ApiErrorCode.CONFLICT: "Conflict",
    ApiErrorCode.PAYLOAD_TOO_LARGE: "Request body too large",
    ApiErrorCode.RATE_LIMITED: "Too many requests",
    ApiErrorCode.APP_OUTDATED: "This version of the app is no longer supported",
    ApiErrorCode.INTERNAL_ERROR: "Internal server error",
    ApiErrorCode.UPSTREAM_ERROR: "A service the server depends on failed",
}


class ApiError(Exception):
    """Raised anywhere in a request; rendered as the error envelope."""

    def __init__(
        self,
        code: ApiErrorCode,
        message: str | None = None,
        *,
        status: int | None = None,
        details: Any = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.code = code
        self.message = message or DEFAULT_MESSAGE[code]
        self.status = status or DEFAULT_STATUS[code]
        self.details = details
        self.headers = headers
        super().__init__(self.message)

    def to_body(self) -> dict[str, Any]:
        error: dict[str, Any] = {"code": self.code.value, "message": self.message}
        if self.details is not None:
            error["details"] = self.details
        return {"error": error}


def error_code_for_status(status: int) -> ApiErrorCode:
    """Maps a status raised as a bare HTTP exception to a code."""
    for code, default in DEFAULT_STATUS.items():
        if default == status:
            return code
    return ApiErrorCode.INTERNAL_ERROR if status >= 500 else ApiErrorCode.BAD_REQUEST


def is_standard_phrase(status: int, detail: str) -> bool:
    """Whether `detail` is just the HTTP reason phrase (`Not Found`), which
    carries nothing beyond the code's own default message."""
    try:
        return HTTPStatus(status).phrase == detail
    except ValueError:
        return False
