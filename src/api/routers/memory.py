from typing import Annotated

from fastapi import APIRouter, Depends, status

from src.api.dependencies import CurrentUser, get_memory_service, require_user
from src.api.schemas.base import OkResponse
from src.api.schemas.errors import ErrorResponse
from src.api.schemas.memory import (
    CreateMemoryRequest,
    MemoryItem,
    UpdateMemoryRequest,
)
from src.api.services.memory import MemoryService

router = APIRouter(prefix="/memory", tags=["memory"])

UNAUTHORIZED = {401: {"model": ErrorResponse, "description": "`unauthorized`"}}
NOT_FOUND = {
    **UNAUTHORIZED,
    404: {"model": ErrorResponse, "description": "`not_found`: no such memory"},
}

CurrentUserDep = Annotated[CurrentUser, Depends(require_user)]
MemoryServiceDep = Annotated[MemoryService, Depends(get_memory_service)]


@router.get(
    "",
    operation_id="listMemories",
    summary="List persistent user memories",
    responses=UNAUTHORIZED,
)
async def list_memories(
    user: CurrentUserDep, service: MemoryServiceDep
) -> list[MemoryItem]:
    """Newest first. These facts are loaded into non-incognito runs."""
    return await service.list(user.id)


@router.post(
    "",
    operation_id="createMemory",
    summary="Add a persistent user memory",
    status_code=status.HTTP_201_CREATED,
    responses={
        **UNAUTHORIZED,
        409: {
            "model": ErrorResponse,
            "description": "`conflict`: memory limit reached",
        },
    },
)
async def create_memory(
    body: CreateMemoryRequest,
    user: CurrentUserDep,
    service: MemoryServiceDep,
) -> MemoryItem:
    return await service.create(user.id, body.content)


@router.patch(
    "/{memory_id}",
    operation_id="updateMemory",
    summary="Edit a persistent user memory",
    responses=NOT_FOUND,
)
async def update_memory(
    memory_id: str,
    body: UpdateMemoryRequest,
    user: CurrentUserDep,
    service: MemoryServiceDep,
) -> MemoryItem:
    return await service.update(memory_id, user.id, body.content)


@router.delete(
    "/{memory_id}",
    operation_id="deleteMemory",
    summary="Delete a persistent user memory",
    responses=NOT_FOUND,
)
async def delete_memory(
    memory_id: str, user: CurrentUserDep, service: MemoryServiceDep
) -> OkResponse:
    await service.delete(memory_id, user.id)
    return OkResponse()


@router.delete(
    "",
    operation_id="clearMemories",
    summary="Delete all persistent user memories",
    responses=UNAUTHORIZED,
)
async def clear_memories(
    user: CurrentUserDep, service: MemoryServiceDep
) -> OkResponse:
    await service.clear(user.id)
    return OkResponse()
