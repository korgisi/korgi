"""
Single-stage chat turn: stream the answer using the chat agent (with tools).

Pushes structured `data-*` SSE payloads onto `deps.event_queue` as it runs,
so the outer SSE generator can fan them out to the client.
"""

from __future__ import annotations

import json
import logging

from src.core.chat_model import default_chat_model
from src.workflow.agents import chat_agent
from src.workflow.events import step_marker
from src.workflow.state import WorkflowDeps
from src.workflow.utils import (
    emit_reasoning_delta,
    emit_text_delta,
    run_tool_capable_agent,
    run_with_abort_listener,
)

logger = logging.getLogger(__name__)


async def emit_text_start(deps: WorkflowDeps, text_id: str) -> None:
    await deps.event_queue.put(json.dumps({"type": "text-start", "id": text_id}))


async def emit_text_end(deps: WorkflowDeps, text_id: str) -> None:
    await deps.event_queue.put(json.dumps({"type": "text-end", "id": text_id}))


async def emit_reasoning_start(deps: WorkflowDeps, reasoning_id: str) -> None:
    await deps.event_queue.put(
        json.dumps({"type": "reasoning-start", "id": reasoning_id})
    )


async def emit_reasoning_end(deps: WorkflowDeps, reasoning_id: str) -> None:
    await deps.event_queue.put(
        json.dumps({"type": "reasoning-end", "id": reasoning_id})
    )


async def run_chat_turn(deps: WorkflowDeps) -> None:
    async with step_marker(deps.event_queue, "chat"):
        chat_model = deps.chat_model or default_chat_model()

        logger.info(
            "Running chat turn: thread_id=%s model=%s requested_model=%s default_model=%s",
            deps.thread_id,
            chat_model,
            deps.chat_model,
            default_chat_model(),
        )

        async def run_chat_pass() -> None:
            await run_tool_capable_agent(
                deps,
                agent_factory=chat_agent,
                prompt=deps.prompt,
                usage_agent_name="chat",
                usage_model_name=chat_model,
                on_text_start=lambda tid: emit_text_start(deps, tid),
                on_text_delta=lambda tid, delta: emit_text_delta(
                    deps,
                    text_id=tid,
                    delta=delta,
                ),
                on_text_end=lambda tid: emit_text_end(deps, tid),
                on_reasoning_start=lambda rid: emit_reasoning_start(deps, rid),
                on_reasoning_delta=lambda rid, delta: emit_reasoning_delta(
                    deps,
                    reasoning_id=rid,
                    delta=delta,
                ),
                on_reasoning_end=lambda rid: emit_reasoning_end(deps, rid),
            )

        await run_with_abort_listener(
            deps,
            operation=run_chat_pass(),
            task_name=f"chat-pass:{deps.thread_id}",
            abort_task_name=f"chat-abort-watch:{deps.thread_id}",
        )
