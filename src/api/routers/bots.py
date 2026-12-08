from typing import Annotated

from fastapi import APIRouter, Depends

from src.api.dependencies import (
    CurrentUser,
    get_bots_service,
    get_memory_service,
    get_routines_service,
    require_user,
)
from src.api.schemas.base import OkResponse
from src.api.schemas.bots import BotResponse, CreateBotRequest, UpdateBotRequest
from src.api.schemas.errors import ErrorResponse
from src.api.schemas.memory import (
    CreateMemoryRequest,
    MemoryItem,
    UpdateMemoryRequest,
)
from src.api.schemas.routines import (
    CreateRoutineRequest,
    RoutineResponse,
    UpdateRoutineRequest,
)
from src.api.services.bots import BotsService
from src.api.services.memory import MemoryService
from src.api.services.routines import RoutinesService

router = APIRouter(tags=["bots"])

UNAUTHORIZED = {401: {"model": ErrorResponse, "description": "`unauthorized`"}}
NOT_FOUND = {
    **UNAUTHORIZED,
    404: {"model": ErrorResponse, "description": "`not_found`"},
}
CONFLICT = {
    **UNAUTHORIZED,
    409: {"model": ErrorResponse, "description": "`conflict`"},
}

CurrentUserDep = Annotated[CurrentUser, Depends(require_user)]
BotsServiceDep = Annotated[BotsService, Depends(get_bots_service)]
MemoryServiceDep = Annotated[MemoryService, Depends(get_memory_service)]
RoutinesServiceDep = Annotated[RoutinesService, Depends(get_routines_service)]


@router.get(
    "/bots",
    operation_id="listBots",
    summary="List the user's Korgi bots",
    responses=UNAUTHORIZED,
)
async def list_bots(
    user: CurrentUserDep, service: BotsServiceDep
) -> list[BotResponse]:
    return await service.list(user.id)


@router.post(
    "/bots",
    operation_id="createBot",
    summary="Create a Korgi bot",
    status_code=201,
    responses=CONFLICT,
)
async def create_bot(
    body: CreateBotRequest, user: CurrentUserDep, service: BotsServiceDep
) -> BotResponse:
    return await service.create(user.id, body)


@router.get(
    "/bots/{bot_id}",
    operation_id="getBot",
    summary="Get a Korgi bot",
    responses=NOT_FOUND,
)
async def get_bot(
    bot_id: str, user: CurrentUserDep, service: BotsServiceDep
) -> BotResponse:
    return await service.get(bot_id, user.id)


@router.patch(
    "/bots/{bot_id}",
    operation_id="updateBot",
    summary="Update a Korgi bot",
    responses={**NOT_FOUND, **CONFLICT},
)
async def update_bot(
    bot_id: str,
    body: UpdateBotRequest,
    user: CurrentUserDep,
    service: BotsServiceDep,
) -> BotResponse:
    return await service.update(bot_id, user.id, body)


@router.delete(
    "/bots/{bot_id}",
    operation_id="deleteBot",
    summary="Delete a Korgi bot",
    responses=CONFLICT,
)
async def delete_bot(
    bot_id: str, user: CurrentUserDep, service: BotsServiceDep
) -> OkResponse:
    """Deletes the bot and cascades its canonical conversation and isolated memories."""
    await service.delete(bot_id, user.id)
    return OkResponse()


@router.post(
    "/bots/{bot_id}/reset",
    operation_id="resetBotConversation",
    summary="Reset a Korgi bot's conversation",
    responses={**NOT_FOUND, **CONFLICT},
)
async def reset_bot_conversation(
    bot_id: str, user: CurrentUserDep, service: BotsServiceDep
) -> BotResponse:
    """Clears messages, runs, todos, and active goals on the bot's single
    conversation while preserving its persona and persistent memories."""
    return await service.reset_conversation(bot_id, user.id)


@router.get(
    "/bots/{bot_id}/memory",
    operation_id="listBotMemories",
    summary="List a bot's persistent memories",
    responses=NOT_FOUND,
)
async def list_bot_memories(
    bot_id: str, user: CurrentUserDep, service: MemoryServiceDep
) -> list[MemoryItem]:
    return await service.list(user.id, bot_id=bot_id)


@router.post(
    "/bots/{bot_id}/memory",
    operation_id="createBotMemory",
    summary="Add a persistent memory for a bot",
    status_code=201,
    responses={**NOT_FOUND, **CONFLICT},
)
async def create_bot_memory(
    bot_id: str,
    body: CreateMemoryRequest,
    user: CurrentUserDep,
    service: MemoryServiceDep,
) -> MemoryItem:
    return await service.create(user.id, body.content, bot_id=bot_id)


@router.patch(
    "/bots/{bot_id}/memory/{memory_id}",
    operation_id="updateBotMemory",
    summary="Update one of a bot's memories",
    responses=NOT_FOUND,
)
async def update_bot_memory(
    bot_id: str,
    memory_id: str,
    body: UpdateMemoryRequest,
    user: CurrentUserDep,
    service: MemoryServiceDep,
) -> MemoryItem:
    return await service.update(memory_id, user.id, body.content, bot_id=bot_id)


@router.delete(
    "/bots/{bot_id}/memory/{memory_id}",
    operation_id="deleteBotMemory",
    summary="Delete one of a bot's memories",
    responses=NOT_FOUND,
)
async def delete_bot_memory(
    bot_id: str,
    memory_id: str,
    user: CurrentUserDep,
    service: MemoryServiceDep,
) -> OkResponse:
    await service.delete(memory_id, user.id, bot_id=bot_id)
    return OkResponse()


@router.delete(
    "/bots/{bot_id}/memory",
    operation_id="clearBotMemories",
    summary="Clear all memories of a bot",
    responses=NOT_FOUND,
)
async def clear_bot_memories(
    bot_id: str, user: CurrentUserDep, service: MemoryServiceDep
) -> OkResponse:
    await service.clear(user.id, bot_id=bot_id)
    return OkResponse()


@router.get(
    "/bots/{bot_id}/routines",
    operation_id="listBotRoutines",
    summary="List a bot's recurring routines",
    responses=NOT_FOUND,
)
async def list_bot_routines(
    bot_id: str, user: CurrentUserDep, service: RoutinesServiceDep
) -> list[RoutineResponse]:
    return await service.list(user.id, bot_id)


@router.post(
    "/bots/{bot_id}/routines",
    operation_id="createBotRoutine",
    summary="Create a recurring routine for a bot",
    status_code=201,
    responses={**NOT_FOUND, **CONFLICT},
)
async def create_bot_routine(
    bot_id: str,
    body: CreateRoutineRequest,
    user: CurrentUserDep,
    service: RoutinesServiceDep,
) -> RoutineResponse:
    return await service.create(user.id, bot_id, body)


@router.patch(
    "/bots/{bot_id}/routines/{routine_id}",
    operation_id="updateBotRoutine",
    summary="Update one of a bot's recurring routines",
    responses=NOT_FOUND,
)
async def update_bot_routine(
    bot_id: str,
    routine_id: str,
    body: UpdateRoutineRequest,
    user: CurrentUserDep,
    service: RoutinesServiceDep,
) -> RoutineResponse:
    return await service.update(routine_id, user.id, bot_id, body)


@router.post(
    "/bots/{bot_id}/routines/{routine_id}/pause",
    operation_id="pauseBotRoutine",
    summary="Pause one of a bot's recurring routines",
    responses=NOT_FOUND,
)
async def pause_bot_routine(
    bot_id: str,
    routine_id: str,
    user: CurrentUserDep,
    service: RoutinesServiceDep,
) -> RoutineResponse:
    return await service.pause(routine_id, user.id, bot_id)


@router.post(
    "/bots/{bot_id}/routines/{routine_id}/resume",
    operation_id="resumeBotRoutine",
    summary="Resume one of a bot's paused routines",
    responses=NOT_FOUND,
)
async def resume_bot_routine(
    bot_id: str,
    routine_id: str,
    user: CurrentUserDep,
    service: RoutinesServiceDep,
) -> RoutineResponse:
    return await service.resume(routine_id, user.id, bot_id)


@router.delete(
    "/bots/{bot_id}/routines/{routine_id}",
    operation_id="deleteBotRoutine",
    summary="Delete one of a bot's recurring routines",
    responses=NOT_FOUND,
)
async def delete_bot_routine(
    bot_id: str,
    routine_id: str,
    user: CurrentUserDep,
    service: RoutinesServiceDep,
) -> OkResponse:
    await service.delete(routine_id, user.id, bot_id)
    return OkResponse()
