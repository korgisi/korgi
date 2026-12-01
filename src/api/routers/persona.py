from typing import Annotated

from fastapi import APIRouter, Depends

from src.api.dependencies import CurrentUser, get_persona_service, require_user
from src.api.schemas.errors import ErrorResponse
from src.api.schemas.persona import PersonaResponse, UpdatePersonaRequest
from src.api.services.persona import PersonaService

router = APIRouter(prefix="/persona", tags=["persona"])

UNAUTHORIZED = {401: {"model": ErrorResponse, "description": "`unauthorized`"}}

CurrentUserDep = Annotated[CurrentUser, Depends(require_user)]
PersonaServiceDep = Annotated[PersonaService, Depends(get_persona_service)]


@router.get(
    "",
    operation_id="getPersona",
    summary="Read the assistant persona instructions",
    responses=UNAUTHORIZED,
)
async def get_persona(
    user: CurrentUserDep, service: PersonaServiceDep
) -> PersonaResponse:
    """Returns the editable `SOUL.md`-style instructions loaded into every run."""
    return await service.get(user.id)


@router.put(
    "",
    operation_id="updatePersona",
    summary="Replace the assistant persona instructions",
    responses=UNAUTHORIZED,
)
async def update_persona(
    body: UpdatePersonaRequest,
    user: CurrentUserDep,
    service: PersonaServiceDep,
) -> PersonaResponse:
    """Saves updated persona instructions. Takes effect on the next run."""
    return await service.update(user.id, body.content)
