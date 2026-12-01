"""Framing of the AI SDK UI message stream (`x-vercel-ai-ui-message-stream: v1`).

Chunks are JSON strings the workflow produces; `DONE` ends a stream.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

DONE = "[DONE]"
STREAM_HEADER = "x-vercel-ai-ui-message-stream"
STREAM_HEADER_VALUE = "v1"
HEARTBEAT_FRAME = ": heartbeat\n\n"
KEEPALIVE_FRAME = ": keepalive\n\n"


def data_frame(chunk: str) -> str:
    return f"data: {chunk}\n\n"


def event_frame(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def error_chunks(text: str) -> list[str]:
    """A UI stream that ends with an `error` chunk."""
    return [json.dumps({"type": "error", "errorText": text}), DONE]


async def data_frames(
    chunks: AsyncIterator[str | None],
) -> AsyncIterator[str]:
    """SSE frames of a run's chunks; `None` (an idle moment) becomes a
    heartbeat comment so proxies keep the connection open."""
    async for chunk in chunks:
        yield HEARTBEAT_FRAME if chunk is None else data_frame(chunk)


async def finished_frames() -> AsyncIterator[str]:
    """The stream of a run that is not running: it ends at once."""
    yield data_frame(DONE)
