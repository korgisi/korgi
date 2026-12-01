from typing import Literal

from pydantic import BaseModel


class HealthChecks(BaseModel):
    database: bool
    scheduler: bool


class HealthResponse(BaseModel):
    status: Literal["ok", "unavailable"]
    checks: HealthChecks
