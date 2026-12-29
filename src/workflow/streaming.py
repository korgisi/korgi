"""Streaming text helper for `ModelRequestNode` with TTFT measurement."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable

from pydantic_ai.messages import (
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
)


def _event_text_delta(event: object) -> str:
    if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
        return event.part.content or ""
    if isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta):
        return event.delta.content_delta or ""
    return ""


async def stream_model_text(
    node,
    run_ctx,
    *,
    abort_event,
    on_text_start: Callable[[str], Awaitable[None]] | None = None,
    on_text_delta: Callable[[str, str], Awaitable[None]] | None = None,
    on_text_end: Callable[[str], Awaitable[None]] | None = None,
    collected: list[str] | None = None,
    clock: Callable[[], float] = time.monotonic,
    on_ttft_ms: Callable[[float], None] | None = None,
) -> list[str]:
    """Stream text deltas from a `ModelRequestNode`, emitting start/delta/end."""
    parts = collected if collected is not None else []
    if on_text_delta is None:
        return parts
    request_started, ttft_recorded = clock(), False
    async with node.stream(run_ctx) as request_stream:
        text_id, started = str(uuid.uuid4()), False
        try:
            async for event in request_stream:
                if not ttft_recorded:
                    ttft_recorded = True
                    if on_ttft_ms is not None:
                        on_ttft_ms(max(0.0, (clock() - request_started) * 1000.0))
                delta = _event_text_delta(event)
                if not delta:
                    continue
                if abort_event.is_set():
                    raise asyncio.CancelledError
                parts.append(delta)
                if not started:
                    started = True
                    if on_text_start:
                        await on_text_start(text_id)
                await on_text_delta(text_id, delta)
        finally:
            if started and on_text_end:
                await on_text_end(text_id)
    return parts
