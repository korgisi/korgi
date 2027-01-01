from typing import Annotated

from fastapi import APIRouter, Depends, Header, Query

from src.api.dependencies import CurrentUser, get_runs_service, require_user
from src.api.schemas.base import OkResponse
from src.api.schemas.chats import QueuedMessage
from src.api.schemas.errors import ErrorResponse
from src.api.schemas.runs import (
    RunAnswerRequest,
    RunDetail,
    SendMessageRequest,
    StopRunResponse,
)
from src.api.services.runs import RunsService
from src.api.sse import run_stream_response

router = APIRouter(tags=["runs"])

UNAUTHORIZED = {401: {"model": ErrorResponse, "description": "`unauthorized`"}}
STREAM_RESPONSE = {
    200: {
        "description": (
            "AI SDK UI message stream (`data: <json chunk>` frames, heartbeat "
            "comments, ends with `data: [DONE]`). Disconnecting does not stop the run."
        ),
        "content": {"text/event-stream": {"schema": {"type": "string"}}},
    },
    **UNAUTHORIZED,
}


@router.post(
    "/chats/{chat_id}/messages",
    operation_id="sendMessage",
    summary="Send a message and stream the run",
    responses={
        **STREAM_RESPONSE,
        429: {
            "model": ErrorResponse,
            "description": "`rate_limited`: per-minute rate limit, concurrency cap, or daily spend limit reached",
        },
        502: {"model": ErrorResponse, "description": "`upstream_error`"},
    },
)
async def send_message(
    chat_id: str,
    body: SendMessageRequest,
    user: Annotated[CurrentUser, Depends(require_user)],
    service: Annotated[RunsService, Depends(get_runs_service)],
    x_timezone: Annotated[
        str | None, Header(description="IANA timezone of the user, e.g. `Europe/Ljubljana`.")
    ] = None,
    x_korgi_capabilities: Annotated[
        str | None,
        Header(
            description="Comma-separated client UI capabilities, e.g. `openui-v1`."
        ),
    ] = None,
):
    """Starts a run in the chat (created on its first message) and streams its
    output. While another run owns the chat, the message is queued (`steer`
    injects it at the next step; `queue` runs it once the current run finishes)
    and the active run's stream is returned (`x-active-run-id`,
    `x-queued-message-id`). If a pending question is open, the message answers
    it and resumes the run."""
    return run_stream_response(
        await service.send(chat_id, user.id, body, x_timezone, x_korgi_capabilities)
    )


@router.get(
    "/chats/{chat_id}/queue",
    operation_id="listQueuedMessages",
    summary="List queued messages waiting to run in a chat",
    responses={
        **UNAUTHORIZED,
        404: {"model": ErrorResponse, "description": "`not_found`: no such chat"},
    },
)
async def list_queued_messages(
    chat_id: str,
    user: Annotated[CurrentUser, Depends(require_user)],
    service: Annotated[RunsService, Depends(get_runs_service)],
) -> list[QueuedMessage]:
    """Queued messages (including any currently starting) in FIFO order,
    visible until delivered or cancelled."""
    return await service.list_queue(chat_id, user.id)


@router.delete(
    "/chats/{chat_id}/queue/{message_id}",
    operation_id="cancelQueuedMessage",
    summary="Cancel a queued message before it runs",
    responses={
        **UNAUTHORIZED,
        404: {"model": ErrorResponse, "description": "`not_found`"},
        409: {"model": ErrorResponse, "description": "`conflict`: already delivered"},
    },
)
async def cancel_queued_message(
    chat_id: str,
    message_id: str,
    user: Annotated[CurrentUser, Depends(require_user)],
    service: Annotated[RunsService, Depends(get_runs_service)],
) -> OkResponse:
    """Cancels a queued message if it has not yet been injected or started."""
    await service.cancel_queued(chat_id, message_id, user.id)
    return OkResponse()


@router.get(
    "/chats/{chat_id}/stream",
    operation_id="streamChat",
    summary="Attach to the chat's active run",
    responses=STREAM_RESPONSE,
)
async def stream_chat(
    chat_id: str,
    user: Annotated[CurrentUser, Depends(require_user)],
    service: Annotated[RunsService, Depends(get_runs_service)],
    run_id: Annotated[
        str | None,
        Query(alias="runId", description="Only attach when this run is the active one."),
    ] = None,
):
    """Replays the active run from its start, then follows it live. With no
    active run the stream is empty and ends with `[DONE]`; load the stored
    chat instead."""
    return run_stream_response(service.attach(chat_id, user.id, run_id))


@router.get(
    "/runs/{run_id}",
    operation_id="getRun",
    summary="A run's status, usage and cost",
    responses={**UNAUTHORIZED, 404: {"model": ErrorResponse, "description": "`not_found`"}},
)
async def get_run(
    run_id: str,
    user: Annotated[CurrentUser, Depends(require_user)],
    service: Annotated[RunsService, Depends(get_runs_service)],
) -> RunDetail:
    return await service.get(run_id, user.id)


@router.post(
    "/runs/{run_id}/stop",
    operation_id="stopRun",
    summary="Stop a run",
    responses=UNAUTHORIZED,
)
async def stop_run(
    run_id: str,
    user: Annotated[CurrentUser, Depends(require_user)],
    service: Annotated[RunsService, Depends(get_runs_service)],
) -> StopRunResponse:
    """Asks the run to stop. The stream ends once it has stored what it had."""
    return StopRunResponse(run_id=run_id, stopped=service.stop(run_id, user.id))


@router.post(
    "/runs/{run_id}/answers",
    operation_id="answerRunRequest",
    summary="Answer a pending question request and resume the run",
    responses={
        **STREAM_RESPONSE,
        400: {"model": ErrorResponse, "description": "`validation_error`"},
        404: {"model": ErrorResponse, "description": "`not_found`"},
        409: {"model": ErrorResponse, "description": "`conflict`"},
    },
)
async def answer_run_request(
    run_id: str,
    body: RunAnswerRequest,
    user: Annotated[CurrentUser, Depends(require_user)],
    service: Annotated[RunsService, Depends(get_runs_service)],
    x_timezone: Annotated[
        str | None,
        Header(description="IANA timezone of the user, e.g. `Europe/Ljubljana`."),
    ] = None,
    x_korgi_capabilities: Annotated[
        str | None,
        Header(
            description="Comma-separated client UI capabilities, e.g. `openui-v1`."
        ),
    ] = None,
):
    """Records the answer for a pending `question` `run_request`. Once every
    pending request of the run is answered, resumes the run and streams its
    output."""
    return run_stream_response(
        await service.answer(
            run_id, user.id, body, x_timezone, x_korgi_capabilities
        )
    )


@router.post(
    "/runs/{run_id}/resume",
    operation_id="resumeRun",
    summary="Resume an interrupted run",
    responses={
        **STREAM_RESPONSE,
        404: {"model": ErrorResponse, "description": "`not_found`"},
        409: {"model": ErrorResponse, "description": "`conflict`"},
    },
)
async def resume_run(
    run_id: str,
    user: Annotated[CurrentUser, Depends(require_user)],
    service: Annotated[RunsService, Depends(get_runs_service)],
    x_timezone: Annotated[
        str | None,
        Header(description="IANA timezone of the user, e.g. `Europe/Ljubljana`."),
    ] = None,
    x_korgi_capabilities: Annotated[
        str | None,
        Header(
            description="Comma-separated client UI capabilities, e.g. `openui-v1`."
        ),
    ] = None,
):
    """Continues an `interrupted` run from its stored steps and streams its
    output."""
    return run_stream_response(
        await service.resume(run_id, user.id, x_timezone, x_korgi_capabilities)
    )
