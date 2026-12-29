from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Awaitable, Callable
from typing import TypeVar

from pydantic_ai import Agent

from src.workflow.loop import run_step_loop
from src.workflow.state import WorkflowDeps

_T = TypeVar("_T")


async def emit_text_delta(
    deps: WorkflowDeps,
    *,
    text_id: str,
    delta: str,
) -> None:
    deps.final_text_collector.append(delta)
    await deps.event_queue.put(
        json.dumps(
            {
                "type": "text-delta",
                "id": text_id,
                "delta": delta,
            }
        )
    )


async def emit_reasoning_delta(
    deps: WorkflowDeps,
    *,
    reasoning_id: str,
    delta: str,
) -> None:
    deps.final_reasoning_collector.append(delta)
    await deps.event_queue.put(
        json.dumps(
            {
                "type": "reasoning-delta",
                "id": reasoning_id,
                "delta": delta,
            }
        )
    )


async def run_tool_capable_agent(
    deps: WorkflowDeps,
    *,
    agent_factory: Callable[[], Agent],
    prompt: str | None,
    usage_agent_name: str,
    usage_model_name: str,
    on_text_start: Callable[[str], Awaitable[None]] | None = None,
    on_text_delta: Callable[[str, str], Awaitable[None]] | None = None,
    on_text_end: Callable[[str], Awaitable[None]] | None = None,
    on_reasoning_start: Callable[[str], Awaitable[None]] | None = None,
    on_reasoning_delta: Callable[[str, str], Awaitable[None]] | None = None,
    on_reasoning_end: Callable[[str], Awaitable[None]] | None = None,
) -> str:
    """Drive a tool-capable pydantic_ai agent through the controlled step loop."""
    result = await run_step_loop(
        deps,
        agent_factory=agent_factory,
        prompt=prompt,
        usage_agent_name=usage_agent_name,
        usage_model_name=usage_model_name,
        on_text_start=on_text_start,
        on_text_delta=on_text_delta,
        on_text_end=on_text_end,
        on_reasoning_start=on_reasoning_start,
        on_reasoning_delta=on_reasoning_delta,
        on_reasoning_end=on_reasoning_end,
    )
    deps.run_status = result.status
    deps.stop_reason = result.stop_reason
    deps.pending_requests[:] = list(result.pending_requests)
    return result.output


async def run_with_abort_listener(
    deps: WorkflowDeps,
    *,
    operation: Awaitable[_T],
    task_name: str,
    abort_task_name: str,
) -> _T | None:
    work_task = asyncio.create_task(operation, name=task_name)
    abort_task = asyncio.create_task(
        deps.abort_event.wait(),
        name=abort_task_name,
    )

    done, pending = await asyncio.wait(
        {work_task, abort_task},
        return_when=asyncio.FIRST_COMPLETED,
    )
    for task in pending:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    if abort_task in done and deps.abort_event.is_set():
        work_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await work_task
        return None

    return await work_task
