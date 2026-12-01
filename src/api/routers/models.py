from typing import Annotated

from fastapi import APIRouter, Depends

from src.api.dependencies import CurrentUser, get_models_service, require_user
from src.api.schemas.errors import ErrorResponse
from src.api.schemas.models import ModelList
from src.api.services.models import ModelsService

router = APIRouter(tags=["models"])

CurrentUserDep = Annotated[CurrentUser, Depends(require_user)]
ModelsServiceDep = Annotated[ModelsService, Depends(get_models_service)]


@router.get(
    "/models",
    operation_id="listModels",
    summary="Models the server can run",
    responses={
        401: {"model": ErrorResponse, "description": "`unauthorized`"},
        502: {"model": ErrorResponse, "description": "`upstream_error`"},
    },
)
async def list_models(_: CurrentUserDep, service: ModelsServiceDep) -> ModelList:
    """OpenRouter's live model list with context length, pricing and
    capabilities, cached by the server for an hour. Any id in it can be set as
    a chat's model."""
    return await service.list()
