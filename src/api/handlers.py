"""Exception handlers that render every error as the `/api/v1` envelope."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.api.errors import (
    DEFAULT_MESSAGE,
    ApiError,
    ApiErrorCode,
    error_code_for_status,
    is_standard_phrase,
)

logger = logging.getLogger(__name__)


def _render(error: ApiError, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse(error.to_body(), status_code=error.status, headers=headers)


def _validation_error(exc: RequestValidationError) -> ApiError:
    return ApiError(
        ApiErrorCode.VALIDATION_ERROR,
        details=[
            {"path": ".".join(str(part) for part in issue["loc"]), "message": issue["msg"]}
            for issue in exc.errors()
        ],
    )


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def handle_api_error(_: Request, exc: ApiError) -> JSONResponse:
        return _render(exc, exc.headers)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return _render(_validation_error(exc))

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        _: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        code = error_code_for_status(exc.status_code)
        detail = exc.detail if isinstance(exc.detail, str) else ""
        message = (
            DEFAULT_MESSAGE[code]
            if not detail or is_standard_phrase(exc.status_code, detail)
            else detail
        )
        error = ApiError(code, message, status=exc.status_code)
        return _render(error, dict(exc.headers) if exc.headers else None)

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.error(
            "Unhandled error on %s %s",
            request.method,
            request.url.path,
            exc_info=exc,
        )
        return _render(ApiError(ApiErrorCode.INTERNAL_ERROR))
