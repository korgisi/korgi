"""
Model text / reasoning stream helpers used by the agent step loop.

Separates `ModelRequestNode` delta streaming (`stream_model_text`), notice
emission (`emit_text_notice`), and response text aggregation
(`collect_response_text`) from the custom UI `data-*` payload helpers in
`src.workflow.events`.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
)

from src.workflow.history import ATTACHMENT_MARKER

DEFAULT_STREAM_DEBOUNCE_SECONDS = 0.012


@dataclass
class _StreamingPartState:
    kind: Literal["text", "reasoning"]
    part_id: str
    started: bool = False
    ended: bool = False
    pending: list[str] = field(default_factory=list)
    last_flush: float = 0.0


async def _next_stream_event(
    iterator: AsyncIterator[object],
) -> tuple[bool, object]:
    try:
        return True, await anext(iterator)
    except StopAsyncIteration:
        return False, None


async def emit_text_notice(
    notice: str,
    *,
    final_text_collector: list[str],
    on_text_start: Callable[[str], Awaitable[None]] | None = None,
    on_text_delta: Callable[[str, str], Awaitable[None]] | None = None,
    on_text_end: Callable[[str], Awaitable[None]] | None = None,
) -> str:
    """Stream a readable notice to the client and return the rendered text."""
    has_prior_text = bool("".join(final_text_collector).strip())
    rendered = f"\n\n{notice}" if has_prior_text else notice
    if on_text_delta is not None:
        text_id = str(uuid.uuid4())
        if on_text_start is not None:
            await on_text_start(text_id)
        await on_text_delta(text_id, rendered)
        if on_text_end is not None:
            await on_text_end(text_id)
    else:
        final_text_collector.append(rendered)
    return rendered


def collect_response_text(messages: Sequence[ModelMessage]) -> str:
    """Concatenate `TextPart`s across `ModelResponse` steps with paragraph breaks."""
    result = ""
    for msg in messages:
        if not isinstance(msg, ModelResponse):
            continue
        chunk = "".join(
            cleaned
            for part in msg.parts
            if isinstance(part, TextPart)
            and part.content
            and (
                cleaned := (
                    ATTACHMENT_MARKER.sub("", part.content).strip()
                    if ATTACHMENT_MARKER.search(part.content)
                    else part.content
                )
            )
        )
        if not chunk:
            continue
        if not result:
            result = chunk
        elif not result.strip() or not chunk.strip():
            result += chunk
        else:
            result = f"{result.rstrip()}\n\n{chunk.lstrip('\n')}"
    return result


async def stream_model_text(
    node,
    run_ctx,
    *,
    abort_event,
    on_text_start: Callable[[str], Awaitable[None]] | None = None,
    on_text_delta: Callable[[str, str], Awaitable[None]] | None = None,
    on_text_end: Callable[[str], Awaitable[None]] | None = None,
    on_reasoning_start: Callable[[str], Awaitable[None]] | None = None,
    on_reasoning_delta: Callable[[str, str], Awaitable[None]] | None = None,
    on_reasoning_end: Callable[[str], Awaitable[None]] | None = None,
    collected: list[str] | None = None,
    collected_reasoning: list[str] | None = None,
    debounce_by: float = DEFAULT_STREAM_DEBOUNCE_SECONDS,
    clock: Callable[[], float] = time.monotonic,
    on_ttft_ms: Callable[[float], None] | None = None,
) -> list[str]:
    """Stream text and reasoning deltas from a `ModelRequestNode`, emitting start/delta/end."""
    parts = collected if collected is not None else []
    reasoning_parts = collected_reasoning if collected_reasoning is not None else []
    if on_text_delta is None and on_reasoning_delta is None:
        return parts

    active: dict[int, _StreamingPartState] = {}

    async def flush_part(state: _StreamingPartState) -> None:
        if not state.pending:
            return
        chunk = "".join(state.pending)
        if not chunk:
            state.pending.clear()
            return
        if state.kind == "reasoning" and not state.started and not chunk.strip():
            # Hold leading whitespace until non-whitespace arrives so a
            # whitespace-only ThinkingPart never emits an empty reasoning block.
            return
        state.pending.clear()
        if state.kind == "text":
            if on_text_delta is None:
                return
            parts.append(chunk)
            if not state.started:
                if on_text_start is not None:
                    await on_text_start(state.part_id)
                state.started = True
            await on_text_delta(state.part_id, chunk)
        else:
            if on_reasoning_delta is None:
                return
            reasoning_parts.append(chunk)
            if not state.started:
                if on_reasoning_start is not None:
                    await on_reasoning_start(state.part_id)
                state.started = True
            await on_reasoning_delta(state.part_id, chunk)
        state.last_flush = clock()

    async def end_part(state: _StreamingPartState) -> None:
        if state.ended:
            return
        state.pending.clear()
        state.ended = True
        if not state.started:
            return
        if state.kind == "text":
            if on_text_end is not None:
                await on_text_end(state.part_id)
        elif on_reasoning_end is not None:
            await on_reasoning_end(state.part_id)

    async def queue_delta(state: _StreamingPartState, delta: str) -> None:
        if abort_event.is_set():
            raise asyncio.CancelledError
        if not delta:
            return
        state.pending.append(delta)
        if (
            not state.started
            or debounce_by <= 0
            or (clock() - state.last_flush) >= debounce_by
        ):
            await flush_part(state)

    def next_flush_delay() -> float | None:
        if debounce_by <= 0:
            return None
        now_ts = clock()
        delays = [
            max(0.0, debounce_by - (now_ts - state.last_flush))
            for state in active.values()
            if state.started and not state.ended and state.pending
        ]
        return min(delays) if delays else None

    request_started, ttft_recorded = clock(), False
    async with node.stream(run_ctx) as request_stream:
        iterator = aiter(request_stream)
        next_task: asyncio.Task[tuple[bool, object]] | None = None
        try:
            while True:
                if next_task is None:
                    next_task = asyncio.create_task(_next_stream_event(iterator))
                delay = next_flush_delay()
                if delay is not None:
                    done, _ = await asyncio.wait({next_task}, timeout=delay)
                    if not done:
                        for state in active.values():
                            if state.started and not state.ended and state.pending:
                                await flush_part(state)
                        continue
                has_event, event = await next_task
                next_task = None
                if not has_event:
                    break
                if not ttft_recorded:
                    ttft_recorded = True
                    if on_ttft_ms is not None:
                        on_ttft_ms(max(0.0, (clock() - request_started) * 1000.0))

                if isinstance(event, PartStartEvent):
                    if isinstance(event.part, TextPart) and on_text_delta is not None:
                        state = _StreamingPartState(
                            kind="text", part_id=str(uuid.uuid4())
                        )
                        active[event.index] = state
                        if event.part.content:
                            await queue_delta(state, event.part.content)
                    elif (
                        isinstance(event.part, ThinkingPart)
                        and on_reasoning_delta is not None
                    ):
                        state = _StreamingPartState(
                            kind="reasoning", part_id=str(uuid.uuid4())
                        )
                        active[event.index] = state
                        if event.part.content:
                            await queue_delta(state, event.part.content)
                elif isinstance(event, PartDeltaEvent):
                    if (
                        isinstance(event.delta, TextPartDelta)
                        and on_text_delta is not None
                    ):
                        state = active.get(event.index)
                        if state is None:
                            state = _StreamingPartState(
                                kind="text", part_id=str(uuid.uuid4())
                            )
                            active[event.index] = state
                        if event.delta.content_delta:
                            await queue_delta(state, event.delta.content_delta)
                    elif (
                        isinstance(event.delta, ThinkingPartDelta)
                        and on_reasoning_delta is not None
                    ):
                        state = active.get(event.index)
                        if state is None:
                            state = _StreamingPartState(
                                kind="reasoning", part_id=str(uuid.uuid4())
                            )
                            active[event.index] = state
                        if event.delta.content_delta:
                            await queue_delta(state, event.delta.content_delta)
                elif isinstance(event, PartEndEvent):
                    state = active.get(event.index)
                    if state is not None and not state.ended:
                        await flush_part(state)
                        await end_part(state)

            for state in active.values():
                if not state.ended:
                    await flush_part(state)
                    await end_part(state)
        finally:
            if next_task is not None and not next_task.done():
                next_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await next_task
            task = asyncio.current_task()
            externally_cancelled = task is not None and task.cancelling() > 0
            for state in active.values():
                if not state.ended:
                    if not externally_cancelled and state.pending:
                        await flush_part(state)
                    await end_part(state)
    return parts
