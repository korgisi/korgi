from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, Query

from src.api.dependencies import CurrentUser, get_usage_service, require_user
from src.api.schemas.errors import ErrorResponse
from src.api.schemas.usage import Usage
from src.api.services.usage import UsageService

router = APIRouter(tags=["usage"])

CurrentUserDep = Annotated[CurrentUser, Depends(require_user)]
UsageServiceDep = Annotated[UsageService, Depends(get_usage_service)]


@router.get(
    "/usage",
    operation_id="getUsage",
    summary="Tokens and cost per day and model",
    responses={401: {"model": ErrorResponse, "description": "`unauthorized`"}},
)
async def get_usage(
    user: CurrentUserDep,
    service: UsageServiceDep,
    from_date: Annotated[
        date | None,
        Query(alias="from", description="First UTC day. Default: 29 days before `to`."),
    ] = None,
    to_date: Annotated[
        date | None,
        Query(alias="to", description="Last UTC day, inclusive. Default: today."),
    ] = None,
) -> Usage:
    """What the model calls of the user's runs used and cost (OpenRouter's
    reported cost), summed per UTC day and model. Nothing is charged. A run
    counts on the day it ended."""
    return await service.get(user.id, from_date, to_date)
