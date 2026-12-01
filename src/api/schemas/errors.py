from typing import Any

from pydantic import BaseModel

from src.api.errors import ApiErrorCode


class ErrorBody(BaseModel):
    code: ApiErrorCode
    message: str
    details: Any | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody
