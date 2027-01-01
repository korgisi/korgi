from typing import Annotated

from fastapi import APIRouter, Body, Depends, Header, Query

from src.api.dependencies import CurrentUser, get_goals_service, require_user
from src.api.schemas.errors import ErrorResponse
from src.api.schemas.goals import (
    CreateGoalRequest,
    GoalDetail,
    GoalStatus,
    ResumeGoalRequest,
)
from src.api.services.goals import GoalsService

router = APIRouter(tags=["goals"])

UNAUTHORIZED = {401: {"model": ErrorResponse, "description": "`unauthorized`"}}
NOT_FOUND = {
    **UNAUTHORIZED,
    404: {"model": ErrorResponse, "description": "`not_found`"},
}
CONFLICT_AND_NOT_FOUND = {
    **NOT_FOUND,
    409: {"model": ErrorResponse, "description": "`conflict`"},
}

CurrentUserDep = Annotated[CurrentUser, Depends(require_user)]
GoalsServiceDep = Annotated[GoalsService, Depends(get_goals_service)]


@router.post(
    "/chats/{chat_id}/goals",
    operation_id="createGoal",
    summary="Start an autonomous goal in a chat",
    status_code=201,
    responses={
        **UNAUTHORIZED,
        400: {"model": ErrorResponse, "description": "`bad_request` or `validation_error`"},
        404: {"model": ErrorResponse, "description": "`not_found`"},
        409: {"model": ErrorResponse, "description": "`conflict`: chat already has an active goal"},
        429: {
            "model": ErrorResponse,
            "description": "`rate_limited`: per-minute rate limit or concurrency cap reached",
        },
    },
)
async def create_goal(
    chat_id: str,
    body: CreateGoalRequest,
    user: CurrentUserDep,
    service: GoalsServiceDep,
    x_timezone: Annotated[
        str | None,
        Header(description="IANA timezone of the user, e.g. `Europe/Ljubljana`."),
    ] = None,
) -> GoalDetail:
    """Starts a new autonomous goal in `chat_id` using the user's configured
    Settings caps and launches its first segment."""
    return await service.create(chat_id, user.id, body, x_timezone)


@router.get(
    "/goals",
    operation_id="listGoals",
    summary="List the user's goals",
    responses=UNAUTHORIZED,
)
async def list_goals(
    user: CurrentUserDep,
    service: GoalsServiceDep,
    status: Annotated[
        GoalStatus | None,
        Query(description="Optional goal status filter."),
    ] = None,
    bot_id: Annotated[
        str | None,
        Query(
            alias="botId",
            description="Optional filter: omit for all, `none` for regular chats, or a bot id.",
        ),
    ] = None,
    chat_id: Annotated[
        str | None,
        Query(alias="chatId", description="Optional chat id filter."),
    ] = None,
) -> list[GoalDetail]:
    """Lists goals owned by the signed-in user, newest updated first."""
    return await service.list(
        user.id, status=status, bot_id=bot_id, chat_id=chat_id
    )


@router.get(
    "/goals/{goal_id}",
    operation_id="getGoal",
    summary="Get a goal's status, counters, and caps",
    responses=NOT_FOUND,
)
async def get_goal(
    goal_id: str, user: CurrentUserDep, service: GoalsServiceDep
) -> GoalDetail:
    return await service.get(goal_id, user.id)


@router.post(
    "/goals/{goal_id}/pause",
    operation_id="pauseGoal",
    summary="Pause an active or waiting goal",
    responses=CONFLICT_AND_NOT_FOUND,
)
async def pause_goal(
    goal_id: str, user: CurrentUserDep, service: GoalsServiceDep
) -> GoalDetail:
    """Pauses the goal and stops any currently running or waiting segment."""
    return await service.pause(goal_id, user.id)


@router.post(
    "/goals/{goal_id}/resume",
    operation_id="resumeGoal",
    summary="Resume a paused goal",
    responses=CONFLICT_AND_NOT_FOUND,
)
async def resume_goal(
    goal_id: str,
    user: CurrentUserDep,
    service: GoalsServiceDep,
    body: Annotated[ResumeGoalRequest | None, Body()] = None,
) -> GoalDetail:
    """Resumes a paused goal from where it stopped, optionally extending its
    budget caps by another Settings window or explicit increments."""
    return await service.resume(goal_id, user.id, body)


@router.post(
    "/goals/{goal_id}/cancel",
    operation_id="cancelGoal",
    summary="Cancel a goal",
    responses=CONFLICT_AND_NOT_FOUND,
)
async def cancel_goal(
    goal_id: str, user: CurrentUserDep, service: GoalsServiceDep
) -> GoalDetail:
    """Cancels the goal and stops any currently running or waiting segment."""
    return await service.cancel(goal_id, user.id)
