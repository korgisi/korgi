from __future__ import annotations

import logging

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from src.api.schemas.health import HealthChecks, HealthResponse
from src.core.scheduler import Scheduler

logger = logging.getLogger(__name__)


class HealthService:
    def __init__(self, engine: AsyncEngine, scheduler: Scheduler) -> None:
        self._engine = engine
        self._scheduler = scheduler

    async def check(self) -> HealthResponse:
        checks = HealthChecks(
            database=await self._database_reachable(),
            scheduler=self._scheduler.is_alive(),
        )
        healthy = checks.database and checks.scheduler
        return HealthResponse(status="ok" if healthy else "unavailable", checks=checks)

    async def _database_reachable(self) -> bool:
        try:
            async with self._engine.connect() as connection:
                await connection.execute(text("SELECT 1"))
        except Exception:
            logger.exception("Health check: database unreachable")
            return False
        return True
