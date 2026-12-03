"""Server-sent event responses."""

from __future__ import annotations

from collections.abc import AsyncIterator

from fastapi.responses import StreamingResponse

from src.api.services.runs import RunStream
from src.runs.chunks import STREAM_HEADER, STREAM_HEADER_VALUE

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def sse_response(
    frames: AsyncIterator[str], headers: dict[str, str] | None = None
) -> StreamingResponse:
    return StreamingResponse(
        frames,
        media_type="text/event-stream",
        headers={**SSE_HEADERS, **(headers or {})},
    )


def run_stream_response(stream: RunStream) -> StreamingResponse:
    """The AI SDK UI message stream of a run, with the headers the app reads."""
    headers = {STREAM_HEADER: STREAM_HEADER_VALUE}
    if stream.run_id:
        headers["x-stream-id"] = stream.run_id
    if stream.active_run_id:
        headers["x-active-run-id"] = stream.active_run_id
    if stream.queued_message_id:
        headers["x-queued-message-id"] = stream.queued_message_id
    if stream.queue_mode:
        headers["x-queue-mode"] = stream.queue_mode
    if stream.goal_id:
        headers["x-goal-id"] = stream.goal_id
    return sse_response(stream.frames, headers)
