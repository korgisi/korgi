from typing import Annotated

from fastapi import APIRouter, Depends

from src.api.dependencies import CurrentUser, get_events_service, require_user
from src.api.schemas.errors import ErrorResponse
from src.api.services.events import EventsService
from src.api.sse import sse_response

router = APIRouter(tags=["events"])


@router.get(
    "/events",
    operation_id="streamEvents",
    summary="Realtime events",
    responses={
        200: {
            "description": (
                "Server-sent events: `chat.updated` (`{chatId}`), "
                "`bot.updated` (`{botId}`), "
                "`goal.updated` (`{goal}`), "
                "`notification.created` (`{notification}`) and `run.status` "
                "(`{runId, chatId, status}`), with `: keepalive` comments. "
                "Events are not replayed: refetch after reconnecting."
            ),
            "content": {"text/event-stream": {"schema": {"type": "string"}}},
        },
        401: {"model": ErrorResponse, "description": "`unauthorized`"},
    },
)
async def stream_events(
    user: Annotated[CurrentUser, Depends(require_user)],
    service: Annotated[EventsService, Depends(get_events_service)],
):
    return sse_response(service.frames(user.id))
