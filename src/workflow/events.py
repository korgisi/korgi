"""
Event / payload helpers used by the chat workflow.

These are pure (or nearly pure) functions that shape data pushed onto the
per-request SSE `event_queue` and normalise pydantic_ai tool-call payloads
into JSON-friendly shapes. They live here — not in `chat.py` — so they can
be unit-tested in isolation without spinning up a workflow run.

Contract:
- `emit_data` and `step_marker` put strings onto an `asyncio.Queue` using
  `await queue.put(...)` so a slow consumer applies backpressure to the
  workflow producer instead of letting the queue grow without bound (see
  `workflow.runner.EVENT_QUEUE_MAXSIZE`). The string is always the UTF-8
  JSON of a single AI-SDK v5 data part.
- `jsonable_*` helpers must always return a value that `json.dumps` can
  serialise — callers encode the envelope, so returning a non-jsonable
  value will break the stream.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic_ai.messages import (
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelMessage,
    ModelResponse,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    RetryPromptPart,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolReturnPart,
)


def _data_payload(name: str, data: dict) -> str:
    payload = {"type": f"data-{name}", "data": data}
    if "id" in data:
        payload["id"] = data["id"]
    return json.dumps(payload)


async def emit_data(
    queue,  # noqa: ANN001 — asyncio.Queue parametrisation noisy here
    name: str,
    data: dict,
) -> None:
    """Push a custom `data-{name}` AI-SDK part onto the SSE event queue."""
    await queue.put(_data_payload(name, data))


async def emit_run_status(
    queue,  # noqa: ANN001 — asyncio.Queue
    *,
    run_id: str,
    status: str,
    stop_reason: str | None = None,
) -> None:
    """Stream a `data-run-status` part when the run's state or stop reason changes."""
    data: dict[str, object] = {"runId": run_id, "status": status}
    if stop_reason is not None:
        data["stopReason"] = stop_reason
    await emit_data(queue, "run-status", data)


async def emit_subagent_status(
    queue,
    *,
    run_id: str,
    parent_run_id: str | None,
    agent_type: str,
    description: str,
    status: str,
    stop_reason: str | None = None,
) -> None:
    """Stream a `data-subagent` part when a child run starts or finishes."""
    data: dict[str, object] = {
        "id": run_id,
        "runId": run_id,
        "agentType": agent_type,
        "description": description,
        "status": status,
    }
    if parent_run_id is not None:
        data["parentRunId"] = parent_run_id
    if stop_reason is not None:
        data["stopReason"] = stop_reason
    await emit_data(queue, "subagent", data)


async def emit_bot_call(
    queue,
    *,
    run_id: str,
    parent_run_id: str | None,
    bot_id: str,
    bot_name: str,
    bot_avatar: str | None,
    prompt: str,
    status: str,
    answer: str | None = None,
    stop_reason: str | None = None,
) -> None:
    """Stream a `data-bot-call` part when an `ask_bot` consultation starts or finishes."""
    data: dict[str, object] = {
        "id": run_id,
        "runId": run_id,
        "botId": bot_id,
        "botName": bot_name,
        "botAvatar": bot_avatar,
        "prompt": prompt,
        "status": status,
        "answer": answer,
    }
    if parent_run_id is not None:
        data["parentRunId"] = parent_run_id
    if stop_reason is not None:
        data["stopReason"] = stop_reason
    await emit_data(queue, "bot-call", data)


async def emit_compaction(
    queue,  # noqa: ANN001 — asyncio.Queue
    *,
    status: str,
    run_id: str | None = None,
    summary: str | None = None,
    message_id: str | None = None,
) -> None:
    """Stream a `data-compaction` part when in-loop compaction starts or ends."""
    data: dict[str, object] = {"status": status}
    if run_id is not None:
        data["runId"] = run_id
    if summary is not None:
        data["summary"] = summary
    if message_id is not None:
        data["messageId"] = message_id
    await emit_data(queue, "compaction", data)


def _queued_message_data(
    *,
    message_id: str,
    run_id: str,
    mode: str,
    status: str,
    parts: list[dict] | None = None,
) -> dict[str, object]:
    data: dict[str, object] = {
        "id": message_id,
        "messageId": message_id,
        "runId": run_id,
        "mode": mode,
        "status": status,
    }
    if parts is not None:
        data["parts"] = parts
    return data


def queued_message_chunk(
    *,
    message_id: str,
    run_id: str,
    mode: str,
    status: str,
    parts: list[dict] | None = None,
) -> str:
    """Build a `data-queued-message` AI-SDK payload string."""
    return _data_payload(
        "queued-message",
        _queued_message_data(
            message_id=message_id,
            run_id=run_id,
            mode=mode,
            status=status,
            parts=parts,
        ),
    )


async def emit_queued_message(
    queue,  # noqa: ANN001 — asyncio.Queue
    *,
    message_id: str,
    run_id: str,
    mode: str,
    status: str,
    parts: list[dict] | None = None,
) -> None:
    """Stream a `data-queued-message` part onto the SSE event queue."""
    await emit_data(
        queue,
        "queued-message",
        _queued_message_data(
            message_id=message_id,
            run_id=run_id,
            mode=mode,
            status=status,
            parts=parts,
        ),
    )


async def emit_question_request(
    queue,
    *,
    request_id: str,
    run_id: str,
    tool_call_id: str | None,
    tool_name: str | None,
    payload: dict,
) -> None:
    """Stream a `data-question` part asking the user one or more questions."""
    await emit_data(
        queue,
        "question",
        {
            "id": request_id,
            "requestId": request_id,
            "runId": run_id,
            "toolCallId": tool_call_id,
            "toolName": tool_name,
            **payload,
        },
    )


async def emit_permission_request(
    queue,  # noqa: ANN001 — asyncio.Queue
    *,
    request_id: str,
    run_id: str,
    tool_call_id: str | None,
    tool_name: str | None,
    payload: dict,
) -> None:
    """Stream a `data-permission` part asking the user to approve a tool call."""
    await emit_data(
        queue,
        "permission",
        {
            "id": request_id,
            "requestId": request_id,
            "runId": run_id,
            "toolCallId": tool_call_id,
            "toolName": tool_name,
            **payload,
        },
    )


async def emit_todo_list(
    queue,
    *,
    chat_id: str,
    todos: Sequence[dict[str, object]],
    run_id: str | None = None,
) -> None:
    """Stream a `data-todo` part carrying the chat's latest todo list."""
    data: dict[str, object] = {
        "id": f"todo:{chat_id}",
        "chatId": chat_id,
        "todos": list(todos),
    }
    if run_id is not None:
        data["runId"] = run_id
    await emit_data(queue, "todo", data)


async def emit_goal_status(
    queue,
    *,
    goal: dict[str, object],
    run_id: str | None = None,
) -> None:
    """Stream a `data-goal` part (`id: "goal:<id>"`) carrying the latest goal state."""
    goal_id = str(goal.get("id") or goal.get("goalId") or "")
    data: dict[str, object] = {
        **goal,
        "id": f"goal:{goal_id}",
        "goalId": goal_id,
    }
    if run_id is not None:
        data["runId"] = run_id
    await emit_data(queue, "goal", data)


async def emit_routine_event(
    queue,
    *,
    action: str,
    routine: dict[str, object],
    run_id: str | None = None,
) -> None:
    """Stream a `data-routine` part when a bot creates, updates, pauses,
    resumes, or deletes a recurring routine."""
    routine_id = str(routine.get("id") or "")
    data: dict[str, object] = {
        "id": f"routine:{routine_id}",
        "action": action,
        "routine": routine,
    }
    if run_id is not None:
        data["runId"] = run_id
    await emit_data(queue, "routine", data)


def artifact_data_part(
    *,
    artifact_id: str,
    title: str,
    kind: str,
    version: int,
    language: str | None = None,
    summary: str | None = None,
    bot_id: str | None = None,
    bot_name: str | None = None,
) -> dict[str, object]:
    """Build a `data-artifact` UI part dict suitable for SSE and `metadata.dataParts`."""
    part_id = f"artifact:{artifact_id}"
    data: dict[str, object] = {
        "id": part_id,
        "artifactId": artifact_id,
        "title": title,
        "kind": kind,
        "language": language,
        "version": version,
        "summary": summary,
        "botId": bot_id,
        "botName": bot_name,
    }
    return {"type": "data-artifact", "id": part_id, "data": data}


def record_data_part(
    collector: list[dict[str, object]] | None,
    part: dict[str, object],
) -> None:
    """Append `part` to `collector`, reconciling in place when `part["id"]` matches."""
    if collector is None:
        return
    part_id = part.get("id")
    if isinstance(part_id, str) and part_id:
        for idx, existing in enumerate(collector):
            if existing.get("id") == part_id:
                collector[idx] = part
                return
    collector.append(part)


async def emit_artifact(
    queue,
    *,
    artifact_id: str,
    title: str,
    kind: str,
    version: int,
    language: str | None = None,
    summary: str | None = None,
    bot_id: str | None = None,
    bot_name: str | None = None,
) -> None:
    """Stream a `data-artifact` part (`id: "artifact:<id>"`) so clients
    reconcile version updates in place on the same card."""
    part = artifact_data_part(
        artifact_id=artifact_id,
        title=title,
        kind=kind,
        version=version,
        language=language,
        summary=summary,
        bot_id=bot_id,
        bot_name=bot_name,
    )
    data = part["data"]
    assert isinstance(data, dict)
    await emit_data(queue, "artifact", data)


@contextlib.asynccontextmanager
async def step_marker(
    queue,  # noqa: ANN001 — asyncio.Queue
    step: str,
) -> AsyncIterator[None]:
    """
    Bracket a workflow step with `data-step` start/end events on a single shared
    channel. The `finally` ensures the `end` marker fires even if the step
    raises or is cancelled mid-flight, so the UI never sees a step stuck
    "in progress".
    """
    await emit_data(queue, "step", {"step": step, "status": "start"})
    try:
        yield
    finally:
        await emit_data(queue, "step", {"step": step, "status": "end"})


def jsonable_tool_args(args: str | dict | None) -> dict | str:
    """
    Normalise tool-call args for the SSE payload (JSON-encode-friendly).

    pydantic_ai may hand us args as a dict (most providers) or as a raw JSON
    string (OpenAI-style tool calls). The UI wants a structured `input`, so
    we parse strings when they look like JSON and fall back to the raw string
    otherwise so malformed args still render instead of getting swallowed.
    """
    if args is None:
        return {}
    if isinstance(args, dict):
        return args
    try:
        return json.loads(args)
    except (ValueError, TypeError):
        return args


def jsonable_tool_output(part: ToolReturnPart | RetryPromptPart) -> object:
    """
    Turn a tool's return/retry into something JSON-serialisable for the UI.

    - `ToolReturnPart` carries arbitrary Python content (str/dict/list/files);
      `content_items(mode="jsonable")` gives us a list of json-ready values.
    - `RetryPromptPart` is a validation retry; surface its message so the UI
      can show the failure instead of silently dropping it.
    """
    if isinstance(part, RetryPromptPart):
        return {"retry": True, "content": part.model_response()}
    try:
        items = part.content_items(mode="jsonable")
    except Exception:  # noqa: BLE001 — fall back to a string on any serialiser issue
        return part.model_response_str()
    # Unwrap single-item lists to match how the model sees the return.
    if len(items) == 1:
        return items[0]
    return items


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
            part.content
            for part in msg.parts
            if isinstance(part, TextPart) and part.content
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


DEFAULT_STREAM_DEBOUNCE_SECONDS = 0.012


@dataclass
class _StreamingPartState:
    kind: Literal["text", "reasoning"]
    part_id: str
    started: bool = False
    ended: bool = False
    pending: list[str] = field(default_factory=list)
    last_flush: float = 0.0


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
    debounce_by: float = DEFAULT_STREAM_DEBOUNCE_SECONDS,
    clock: Callable[[], float] = time.monotonic,
) -> list[str]:
    """Stream text and reasoning deltas from a `ModelRequestNode`, emitting start/delta/end."""
    parts = collected if collected is not None else []
    if on_text_delta is None and on_reasoning_delta is None:
        return parts

    active: dict[int, _StreamingPartState] = {}

    async def flush_part(state: _StreamingPartState) -> None:
        if not state.pending:
            return
        chunk = "".join(state.pending)
        state.pending.clear()
        if not chunk:
            return
        if state.kind == "text":
            if on_text_delta is None:
                return
            if not state.started:
                if on_text_start is not None:
                    await on_text_start(state.part_id)
                state.started = True
            await on_text_delta(state.part_id, chunk)
        else:
            if on_reasoning_delta is None:
                return
            if not state.started:
                if on_reasoning_start is not None:
                    await on_reasoning_start(state.part_id)
                state.started = True
            await on_reasoning_delta(state.part_id, chunk)
        state.last_flush = clock()

    async def end_part(state: _StreamingPartState) -> None:
        if state.ended:
            return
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
        if state.kind == "text":
            parts.append(delta)
        state.pending.append(delta)
        if not state.started or debounce_by <= 0 or (clock() - state.last_flush) >= debounce_by:
            await flush_part(state)

    async with node.stream(run_ctx) as request_stream:
        try:
            async for event in request_stream:
                if isinstance(event, PartStartEvent):
                    if isinstance(event.part, TextPart) and on_text_delta is not None:
                        state = _StreamingPartState(kind="text", part_id=str(uuid.uuid4()))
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
                    if isinstance(event.delta, TextPartDelta) and on_text_delta is not None:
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
            for state in active.values():
                if not state.ended:
                    await end_part(state)
    return parts


async def stream_tool_events(
    node,  # noqa: ANN001 — CallToolsNode has a generic deps/output type
    run_ctx,  # noqa: ANN001 — agent run context with generic deps/output
    queue,  # noqa: ANN001 — asyncio.Queue[str | None]
    collector: dict[str, dict],
) -> None:
    """
    Drain a `CallToolsNode` event stream and do two things in lockstep:

    1. forward tool call/result events to the SSE queue in AI-SDK v5 format
       (`tool-input-available` / `tool-output-available`) so the UI can render
       the live tool-invocation cards.
    2. merge the same info into `collector` keyed by `toolCallId`, so the
       runner can persist the final set to the message's `meta` column.
    """
    async with node.stream(run_ctx) as event_stream:
        async for event in event_stream:
            if isinstance(event, FunctionToolCallEvent):
                input_payload = jsonable_tool_args(event.part.args)
                entry = collector.setdefault(
                    event.tool_call_id,
                    {
                        "toolCallId": event.tool_call_id,
                        "toolName": event.part.tool_name,
                        "input": input_payload,
                    },
                )
                # If the entry was already created by a result event, populate its input/toolName
                entry["input"] = input_payload
                entry["toolName"] = event.part.tool_name

                await queue.put(
                    json.dumps(
                        {
                            "type": "tool-input-available",
                            "toolCallId": event.tool_call_id,
                            "toolName": event.part.tool_name,
                            "input": input_payload,
                        }
                    )
                )
            elif isinstance(event, FunctionToolResultEvent):
                output_payload = jsonable_tool_output(event.result)
                entry = collector.setdefault(
                    event.tool_call_id,
                    {
                        "toolCallId": event.tool_call_id,
                        "toolName": event.result.tool_name,
                        "input": {},
                    },
                )
                entry["output"] = output_payload
                await queue.put(
                    json.dumps(
                        {
                            "type": "tool-output-available",
                            "toolCallId": event.tool_call_id,
                            "output": output_payload,
                        }
                    )
                )


