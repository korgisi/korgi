"""ASGI middleware of the HTTP app."""

from __future__ import annotations

from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from src.api.errors import ApiError, ApiErrorCode
from src.api.schemas.files import MAX_UPLOAD_FILES
from src.api.routers.v1 import API_V1_PREFIX
from src.core.uploads import MAX_ATTACHMENT_BYTES

UPLOAD_PATH = f"{API_V1_PREFIX}/files"
# The files plus room for the multipart framing.
MAX_UPLOAD_REQUEST_BYTES = MAX_UPLOAD_FILES * MAX_ATTACHMENT_BYTES + 1024 * 1024


class UploadSizeLimitMiddleware:
    """Refuses an oversized upload from its `Content-Length`, before the
    multipart body is read into memory."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] == "http"
            and scope["method"] == "POST"
            and scope["path"] == UPLOAD_PATH
        ):
            headers = dict(scope["headers"])
            length = headers.get(b"content-length", b"")
            if length.isdigit() and int(length) > MAX_UPLOAD_REQUEST_BYTES:
                error = ApiError(ApiErrorCode.PAYLOAD_TOO_LARGE)
                response = JSONResponse(error.to_body(), status_code=error.status)
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)
