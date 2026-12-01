from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncEngine

from src.api.dependencies import get_engine, get_scheduler
from src.api.services.health import HealthService
from src.core.scheduler import Scheduler

router = APIRouter()


@router.get("/healthz", include_in_schema=False)
async def healthz(
    engine: Annotated[AsyncEngine, Depends(get_engine)],
    scheduler: Annotated[Scheduler, Depends(get_scheduler)],
) -> JSONResponse:
    result = await HealthService(engine, scheduler).check()
    return JSONResponse(
        result.model_dump(), status_code=200 if result.status == "ok" else 503
    )
