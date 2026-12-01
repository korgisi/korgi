"""OpenAPI document of `/api/v1`, generated from the route and pydantic models."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from fastapi.openapi.utils import get_openapi

from src.api.routers.v1 import API_V1_PREFIX
from src.core.version import server_version

OPENAPI_URL = f"{API_V1_PREFIX}/openapi.json"
FASTAPI_VALIDATION_SCHEMAS = ("HTTPValidationError", "ValidationError")


def build_openapi(app: FastAPI) -> dict[str, Any]:
    """Cached document. Request validation errors are rendered as the `400`
    `validation_error` envelope, so FastAPI's own `422` entries are dropped."""
    if app.openapi_schema is None:
        schema = get_openapi(
            title="Korgi API",
            version=server_version(),
            routes=app.routes,
        )
        for path in schema["paths"].values():
            for operation in path.values():
                operation.get("responses", {}).pop("422", None)
        for name in FASTAPI_VALIDATION_SCHEMAS:
            schema.get("components", {}).get("schemas", {}).pop(name, None)
        app.openapi_schema = schema
    return app.openapi_schema
