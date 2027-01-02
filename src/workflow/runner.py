"""
Stream source that runs (or resumes) the chat workflow.

The workflow doesn't yield SSE chunks itself — it pushes raw payload strings
onto an `asyncio.Queue` in its deps, and `workflow_sse_source` drains that
queue.

Why a queue + background task instead of yielding from the agent run:
- The chat agent streams many text-deltas during a single turn.
  `agent.iter()` yields per-node, not per inner event, so it can't carry
  per-token output directly.
- A queue lets the turn emit at any granularity without changing the outer
  protocol.

Contract:
- Yields raw JSON payload strings (no `data:` framing — that's the SSE layer).
- Inserts the `chat_run` row (`running`) before a new run starts; writes each
  completed step (`ModelResponse` / tool-return `ModelRequest`) to `message` as
  soon as it completes; finalises the run once (messages, status, stop_reason,
  usage and cost) in one transaction before `finish`.
- Streams `data-run-status` whenever the run's state or stop reason changes.
- When `resume=True`, continues an `interrupted` run from its stored steps
  without re-running completed tool calls or silently repeating side effects.
- Honors the run's `abort_event` (a stop request) and, when the consumer is
  cancelled, stores the run as `aborted` (or `interrupted` when the server is
  shutting down, see `interrupt_event`).
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from datetime import UTC, datetime
from typing import Any

from pydantic_ai import DeferredToolResults
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    ToolReturnPart,
    UserPromptPart,
)

from src.core.generated_files import (
    GeneratedFileRef,
    merge_generated_files,
    record_generated_file,
)
from src.core.observability import record_run_usage, record_span_error
from src.core.run_limits import RunLimits, default_run_limits, merge_run_limits
from src.domain.artifact.repository import ArtifactRepository
from src.domain.bot.repository import BotRepository
from src.domain.chat.repository import ChatRepository
from src.domain.chat_run.models import (
    RUN_ABORTED,
    RUN_FAILED,
    RUN_RUNNING,
    RUN_WAITING_INPUT,
    STOP_BUDGET,
    STOP_END_TURN,
    STOP_ERROR,
    STOP_USER_ABORT,
    TRIGGER_USER,
    MessageRecord,
    RunRecord,
    RunStart,
)
from src.domain.chat_run.repository import ChatRunRepository
from src.domain.goal.models import GOAL_ACTIVE
from src.domain.goal.repository import GoalRepository
from src.domain.message.models import QUEUE_MODE_STEER
from src.domain.message.repository import MessageRepository
from src.domain.run_request.models import REQUEST_KIND_QUESTION, RunRequestRecord
from src.domain.todo.repository import TodoRepository
from src.domain.user.repository import UserRepository
from src.domain.user_memory.repository import UserMemoryRepository
from src.mcp.pool import get_mcp_pool
from src.workflow.chat import run_chat_turn
from src.workflow.context import build_chat_instructions
from src.workflow.error_utils import stream_error_explanation
from src.workflow.events import (
    emit_artifact,
    emit_goal_status,
    emit_permission_request,
    emit_question_request,
    emit_queued_message,
    emit_run_status,
    jsonable_tool_output,
    record_data_part,
)
from src.workflow.faults import NO_FAULTS, FaultInjector
from src.workflow.goal_progress import (
    compute_segment_limits,
    serialize_goal,
    todo_snapshot,
)
from src.workflow.goal_run import settle_goal_segment
from src.workflow.history import (
    dump_model_message,
    load_model_message,
    order_tool_returns_before_user_prompts,
    prepare_chat_history,
    rows_to_model_messages,
    run_is_incognito_from_rows,
    user_parts_from_content,
    with_ui_data_parts,
    with_ui_files,
)
from src.workflow.payloads import extract_generated_files
from src.workflow.resume import (
    cutoff_artifact_idempotency_keys,
    plan_resume,
    reconciled_artifact_mutation,
    tool_calls_from_messages,
)
from src.workflow.run_record import (
    build_run_record,
    build_step_records,
    build_user_message,
    run_cost_usd,
)
from src.workflow.state import SteeringMessage, WorkflowDeps
from src.workflow.step_decision import PendingToolRequest
from src.workflow.todo_lifecycle import settle_run_todos

logger = logging.getLogger(__name__)

# Cap the SSE event queue so a slow client (or one that disconnects before
# abort propagates) can't let the workflow producer balloon memory by
# accumulating thousands of token deltas. Sized to absorb normal bursts
# without blocking; once full, producers `await queue.put(...)` and pause
# until the consumer drains.
EVENT_QUEUE_MAXSIZE = 1024

# Shown to the client as an AI SDK `error` chunk. The run is not stored in
# either case.
RUN_START_FAILED_TEXT = "The run could not be started. Please try again."
RUN_PERSIST_FAILED_TEXT = "The answer could not be saved. Please try again."


class RunPersistError(RuntimeError):
    """The final run transaction failed; the run is marked `failed`."""


async def mark_run_failed(
    run_id: str, error: str, user_message: MessageRecord | None = None
) -> None:
    """
    Mark the run `failed` in its own transaction, keeping the user's request
    with it so a turn is never lost; failures are logged.
    """
    try:
        await ChatRunRepository.mark_failed(run_id, error, user_message)
    except Exception:
        logger.exception("Failed to mark chat run run_id=%s as failed", run_id)


def _prompt_from_messages(messages: Sequence[Any]) -> str:
    for msg in messages:
        for part in getattr(msg, "parts", ()):
            if isinstance(part, UserPromptPart):
                if isinstance(part.content, str):
                    return part.content
                if isinstance(part.content, list):
                    return "\n".join(
                        item for item in part.content if isinstance(item, str)
                    )
    return ""


async def workflow_sse_source(
    *,
    stream_id: str,
    prompt: str,
    thread_id: str,
    user_id: str,
    user_message_parts: list[dict] | None,
    user_message_role: str = "user",
    assistant_message_id: str | None = None,
    incognito: bool = False,
    bot_id: str | None = None,
    bot_name: str | None = None,
    bot_persona: str | None = None,
    goal_id: str | None = None,
    timezone: str | None = None,
    chat_model: str | None = None,
    trigger: str = TRIGGER_USER,
    abort_event: asyncio.Event | None = None,
    interrupt_event: asyncio.Event | None = None,
    steer_event: asyncio.Event | None = None,
    on_run_started: Callable[[], None] | None = None,
    enqueue_bot_handoff: Callable[..., Awaitable[Any]] | None = None,
    initial_events: Sequence[str] = (),
    limits: RunLimits | None = None,
    resume: bool = False,
    deferred_tool_results: DeferredToolResults | None = None,
    tool_metadata: dict[str, dict[str, Any]] | None = None,
    toolsets: Sequence[Any] | None = None,
    faults: FaultInjector = NO_FAULTS,
    client_capabilities: Sequence[str] = (),
    run_already_started: bool = False,
) -> AsyncIterator[str]:
    """Run (or resume) the workflow for `thread_id` and yield each AI-SDK SSE
    payload string.

    The run's id is `stream_id`. The API is the only writer of `message`
    rows: the user's request is stored with the `chat_run` row before the
    agent starts (id `stream_id`, seq 0, role `user_message_role`),
    `user_message_parts` being its UI shape, so a crash never loses the turn.
    The run's id is also `deps.run_id`, so rows the tools write (scheduled
    jobs) reference it.

    `abort_event` is set to stop the run; `interrupt_event` tells a cancelled
    run that the server is shutting down.
    """
    abort_event = abort_event or asyncio.Event()
    run_id = stream_id
    started_at = datetime.now(UTC).replace(tzinfo=None)
    message_history: list = []

    stored_run_messages: list = []
    uncompacted_run_messages: list = []
    run_compacted = False
    completed_steps: list = []
    step_identities: dict[int, tuple[str, str]] = {}
    compacted_step_count = 0
    usage: list[dict] = []
    tool_calls: dict[str, dict] = {}
    data_parts: list[dict[str, Any]] = []
    generated_files: list[GeneratedFileRef] = []
    user_message: MessageRecord | None = None
    model_msg_id = assistant_message_id or str(uuid.uuid4())
    before_message_id: str | None = None

    if resume:
        run_row, run_rows = await asyncio.gather(
            ChatRunRepository.get_for_user(run_id, user_id),
            MessageRepository.list_run_rows(run_id),
        )
        if run_row is not None:
            started_at = run_row.started_at
            if chat_model is None:
                chat_model = run_row.model
            if bot_id is None and getattr(run_row, "bot_id", None) is not None:
                bot_id = run_row.bot_id
            if goal_id is None and getattr(run_row, "goal_id", None) is not None:
                goal_id = run_row.goal_id
            trigger = run_row.trigger
            prior_calls = (run_row.usage or {}).get("calls")
            if isinstance(prior_calls, list):
                usage.extend(prior_calls)
        incognito = incognito or run_is_incognito_from_rows(run_rows)
        user_rows = [row for row in run_rows if row.seq == 0]
        step_rows = [row for row in run_rows if row.seq > 0]
        if user_rows:
            before_message_id = user_rows[0].id
        run_compacted = any(bool(getattr(row, "compacted", False)) for row in run_rows)
        stored_run_messages = rows_to_model_messages(run_rows)
        uncompacted_run_messages = rows_to_model_messages(
            [row for row in run_rows if not getattr(row, "compacted", False)]
        )
        for row in step_rows:
            msgs = rows_to_model_messages([row])
            if not msgs:
                continue
            idx = len(completed_steps)
            completed_steps.append(msgs[0])
            step_identities[idx] = (row.id, row.role)
            if getattr(row, "compacted", False):
                compacted_step_count = idx + 1
        first_assistant = next(
            (row for row in step_rows if row.role == "assistant"), None
        )
        if first_assistant is not None:
            model_msg_id = first_assistant.id
        if completed_steps:
            tool_calls.update(tool_calls_from_messages(completed_steps))
            for step in completed_steps:
                meta = getattr(step, "metadata", None)
                if isinstance(meta, dict):
                    for part in meta.get("dataParts") or ():
                        if isinstance(part, dict):
                            record_data_part(data_parts, part)
                    for part in meta.get("files") or ():
                        if isinstance(part, dict) and isinstance(part.get("url"), str):
                            raw_size = part.get("sizeBytes")
                            record_generated_file(
                                generated_files,
                                GeneratedFileRef(
                                    s3_key=part["url"],
                                    filename=str(part.get("filename") or "file"),
                                    media_type=str(
                                        part.get("mediaType")
                                        or "application/octet-stream"
                                    ),
                                    size_bytes=(
                                        raw_size
                                        if isinstance(raw_size, int)
                                        and not isinstance(raw_size, bool)
                                        and raw_size >= 0
                                        else 0
                                    ),
                                ),
                            )
        if not prompt:
            prompt = _prompt_from_messages(stored_run_messages)

    pool = get_mcp_pool() if (toolsets is None and user_id) else None
    will_load_mcp = pool is not None

    async def _load_history() -> list[Any]:
        if incognito:
            return []
        if resume and run_compacted:
            return await MessageRepository.list_history_rows(thread_id)
        if resume or run_already_started:
            return await MessageRepository.list_history_rows(
                thread_id,
                before_message_id=before_message_id,
                exclude_run_id=run_id,
            )
        return await MessageRepository.list_history_rows(thread_id)

    async def _load_bot() -> Any:
        if bot_id is None or not user_id or (bot_persona is not None and not will_load_mcp):
            return None
        try:
            return await BotRepository.get_owned(bot_id, user_id)
        except Exception:
            logger.warning(
                "Failed to load bot persona for bot_id=%s user_id=%s run_id=%s",
                bot_id,
                user_id,
                run_id,
                exc_info=True,
            )
            return None

    async def _load_user_persona() -> str | None:
        if bot_id is not None or not user_id:
            return None
        try:
            loaded_persona, _ = await UserRepository.get_persona(user_id)
            return loaded_persona
        except Exception:
            logger.warning(
                "Failed to load persona for user_id=%s run_id=%s",
                user_id,
                run_id,
                exc_info=True,
            )
            return None

    async def _load_memories() -> list[Any]:
        if incognito or not user_id:
            return []
        try:
            return await UserMemoryRepository.list_for_user(user_id, bot_id=bot_id)
        except Exception:
            logger.warning(
                "Failed to load user memory for user_id=%s bot_id=%s run_id=%s",
                user_id,
                bot_id,
                run_id,
                exc_info=True,
            )
            return []

    async def _load_goal() -> Any:
        if goal_id is None:
            return None
        return await GoalRepository.get(goal_id)

    async def _load_todos() -> list[Any] | None:
        if goal_id is None or incognito:
            return None
        try:
            return await TodoRepository.list_for_chat(thread_id)
        except Exception:
            logger.warning(
                "Failed to snapshot todos for goal_id=%s run_id=%s",
                goal_id,
                run_id,
                exc_info=True,
            )
            return None

    async def _load_run_settings() -> Any:
        if goal_id is not None or limits is not None or not user_id:
            return None
        return await UserRepository.get_run_settings(user_id)

    async def _load_retrieval_model() -> str | None:
        if not user_id:
            return None
        try:
            return await UserRepository.get_retrieval_model(user_id)
        except Exception:
            logger.warning(
                "Failed to load retrieval_model setting for user=%s run_id=%s",
                user_id,
                run_id,
                exc_info=True,
            )
            return None

    async def _load_chat_for_trust() -> Any:
        if not will_load_mcp or not thread_id:
            return None
        try:
            return await ChatRepository.get_chat(thread_id)
        except Exception:
            logger.warning(
                "Failed to load trusted MCP servers for run_id=%s",
                run_id,
                exc_info=True,
            )
            return None

    (
        history_rows,
        bot_row,
        user_persona,
        user_memories,
        goal_row,
        todos_rows,
        run_settings,
        effective_retrieval_model,
        chat_row_for_trust,
    ) = await asyncio.gather(
        _load_history(),
        _load_bot(),
        _load_user_persona(),
        _load_memories(),
        _load_goal(),
        _load_todos(),
        _load_run_settings(),
        _load_retrieval_model(),
        _load_chat_for_trust(),
    )

    if not incognito:
        message_history = prepare_chat_history(
            rows_to_model_messages(
                history_rows,
                speaker_bot_id=bot_id,
                attribute_other_bots=True,
            ),
            resume=resume,
            run_compacted=run_compacted,
        )

    persona_content: str | None = None
    if bot_id is not None:
        if bot_persona is not None:
            persona_content = bot_persona
        elif bot_row is not None:
            persona_content = bot_row.persona
            if bot_name is None:
                bot_name = bot_row.name
    elif user_id:
        persona_content = user_persona

    todos_before: tuple[tuple[str, str, str], ...] = ()
    if goal_row is not None and not incognito and todos_rows is not None:
        todos_before = todo_snapshot(todos_rows)
    effective_limits = limits
    goal_budget_exhausted = False
    goal_stopped_before_turn = False
    if goal_row is not None:
        if goal_row.status != GOAL_ACTIVE:
            goal_stopped_before_turn = True
        else:
            clamped = compute_segment_limits(goal_row, effective_limits)
            if clamped is None:
                goal_budget_exhausted = True
            else:
                effective_limits = clamped
    elif effective_limits is None:
        base_limits = default_run_limits()
        if user_id:
            overrides = (
                run_settings
                if goal_id is None
                else await UserRepository.get_run_settings(user_id)
            )
            effective_limits = merge_run_limits(base_limits, overrides)
        else:
            effective_limits = base_limits

    trusted_server_ids: list[str] = []
    if will_load_mcp:
        if bot_row is not None:
            trusted_server_ids.extend(
                getattr(bot_row, "approved_mcp_server_ids", None) or ()
            )
        if chat_row_for_trust is not None:
            for sid in (
                getattr(chat_row_for_trust, "approved_mcp_server_ids", None) or ()
            ):
                if sid not in trusted_server_ids:
                    trusted_server_ids.append(sid)

    normalized_capabilities = tuple(client_capabilities or ())
    context_instructions = build_chat_instructions(
        persona=persona_content,
        memories=user_memories,
        bot_name=bot_name,
        goal_objective=goal_row.objective if goal_row is not None else None,
        goal_segment=(goal_row.runs_count or 0) + 1 if goal_row is not None else None,
        client_capabilities=normalized_capabilities,
        trigger=trigger,
    )

    if not resume:
        user_message = build_user_message(
            message_id=stream_id,
            prompt=prompt,
            parts=user_message_parts,
            role=user_message_role,
            is_incognito=incognito,
        )
        if not run_already_started:
            try:
                await ChatRunRepository.start(
                    RunStart(
                        id=run_id,
                        chat_id=thread_id,
                        user_id=user_id,
                        bot_id=bot_id,
                        goal_id=goal_id,
                        model=chat_model,
                        started_at=started_at,
                        trigger=trigger,
                        user_message=user_message,
                    )
                )
            except Exception as e:
                # Without a `running` row nothing can be stored, so the run never
                # starts; the caller gets an explicit error chunk.
                logger.exception("Failed to start chat run for stream_id=%s", stream_id)
                record_span_error(e)
                yield json.dumps({"type": "error", "errorText": RUN_START_FAILED_TEXT})
                yield "[DONE]"
                return
    if on_run_started is not None:
        on_run_started()

    final_text: list[str] = []
    final_reasoning: list[str] = []
    new_messages: list = []
    queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=EVENT_QUEUE_MAXSIZE)
    step_text_offset = 0
    step_reasoning_offset = 0
    finish_reason = "error"
    stop_reason: str | None = None
    # Distinct from `finish_reason == "error"` because that also flips on
    # `CancelledError` when the consumer disconnects mid-stream. This flag
    # fires ONLY when the workflow itself raised an unhandled exception.
    workflow_error: str | None = None
    last_emitted_status: tuple[str, str | None] | None = (
        (RUN_RUNNING, None) if run_already_started else None
    )

    persisted = False
    persisted_status: str | None = None
    todos_settled = False

    async def _settle_todos_once(
        run_status: str, *, event_queue: Any = None
    ) -> None:
        nonlocal todos_settled
        if todos_settled:
            return
        todos_settled = await settle_run_todos(
            chat_id=thread_id,
            run_id=run_id,
            run_status=run_status,
            trigger=trigger,
            tool_calls=tool_calls.values(),
            goal_active=goal_row is not None,
            incognito=incognito,
            event_queue=event_queue,
        )

    def _cancelled_finish_reason() -> str:
        return (
            "interrupted"
            if interrupt_event is not None and interrupt_event.is_set()
            else "aborted"
        )

    async def send_run_status(status: str, reason: str | None = None) -> None:
        nonlocal last_emitted_status
        current = (status, reason)
        if current == last_emitted_status:
            return
        last_emitted_status = current
        await emit_run_status(queue, run_id=run_id, status=status, stop_reason=reason)

    async def persist_steps(messages: list) -> None:
        """Store the steps completed so far; best effort, the final record
        carries them again."""
        nonlocal step_text_offset, step_reasoning_offset
        steps = list(messages[1:])
        completed_steps[:] = steps
        step_text_offset = len("".join(final_text))
        step_reasoning_offset = len("".join(final_reasoning))
        checkpoint_steps = list(steps)
        if generated_files and checkpoint_steps:
            last_resp = max(
                (
                    i
                    for i, msg in enumerate(checkpoint_steps)
                    if isinstance(msg, ModelResponse)
                ),
                default=None,
            )
            if last_resp is not None:
                checkpoint_steps[last_resp] = with_ui_files(
                    checkpoint_steps[last_resp],
                    merge_generated_files(generated_files),
                )
        if data_parts and checkpoint_steps:
            checkpoint_steps[-1] = with_ui_data_parts(
                checkpoint_steps[-1], list(data_parts)
            )
        save_kwargs: dict[str, Any] = {
            "chat_id": thread_id,
            "user_id": user_id,
            "messages": build_step_records(
                assistant_message_id=model_msg_id,
                messages=checkpoint_steps,
                compacted_count=compacted_step_count,
                step_identities=step_identities,
            ),
        }
        if usage:
            save_kwargs["usage"] = list(usage)
            save_kwargs["provider_cost_usd"] = run_cost_usd(usage)
        try:
            await ChatRunRepository.save_steps(run_id, **save_kwargs)
        except Exception:
            logger.exception("Failed to store steps of run_id=%s", run_id)

    async def drain_steering(next_step_index: int) -> list[SteeringMessage]:
        """Claim pending `steer` messages at a step boundary in FIFO order."""
        rows: list[Any] = []
        while True:
            if steer_event is not None:
                if not steer_event.is_set():
                    return []
                steer_event.clear()
            try:
                rows = await MessageRepository.claim_steering_messages(
                    thread_id, run_id, start_seq=1 + next_step_index
                )
            except Exception:
                logger.exception(
                    "Failed to claim steering messages for run_id=%s", run_id
                )
                if steer_event is not None:
                    steer_event.set()
                return []
            if rows or steer_event is None or not steer_event.is_set():
                break
        steered: list[SteeringMessage] = []
        for offset, row in enumerate(rows):
            loaded = load_model_message(row.content)
            if not isinstance(loaded, ModelRequest):
                continue
            idx = next_step_index + len(steered)
            step_identities[idx] = (row.id, row.role)
            if idx == len(completed_steps):
                completed_steps.append(loaded)
            parts = user_parts_from_content(row.content)
            await emit_queued_message(
                queue,
                message_id=row.id,
                run_id=run_id,
                mode=row.queue_mode or QUEUE_MODE_STEER,
                status="injected",
                parts=parts,
            )
            steered.append(SteeringMessage(id=row.id, request=loaded, parts=parts))
        return steered

    async def persist_compaction(summary_message: Any, pre_flight: bool) -> str | None:
        nonlocal compacted_step_count
        if incognito:
            return None
        summary_id = f"compaction:{uuid.uuid4()}"
        await MessageRepository.record_compaction(
            chat_id=thread_id,
            user_id=user_id,
            summary_id=summary_id,
            summary_content=dump_model_message(summary_message),
            before_message_id=run_id if pre_flight else None,
        )
        if not pre_flight:
            compacted_step_count = max(compacted_step_count, len(completed_steps))
        return summary_id

    pending_request_records: list[RunRequestRecord] = []

    def prepare_pending_requests(
        requests: Sequence[PendingToolRequest],
    ) -> None:
        pending_request_records[:] = [
            RunRequestRecord(
                id=str(uuid.uuid4()),
                run_id=run_id,
                kind=req.kind,
                tool_call_id=req.tool_call_id,
                tool_name=req.tool_name,
                payload=req.payload,
                checkpoint=getattr(req, "checkpoint", None),
            )
            for req in requests
        ]

    async def emit_pending_requests(requests: Sequence[Any]) -> None:
        for row in requests:
            if row.kind == REQUEST_KIND_QUESTION:
                await emit_question_request(
                    queue,
                    request_id=row.id,
                    run_id=run_id,
                    tool_call_id=row.tool_call_id,
                    tool_name=row.tool_name,
                    payload=row.payload,
                )
            else:
                await emit_permission_request(
                    queue,
                    request_id=row.id,
                    run_id=run_id,
                    tool_call_id=row.tool_call_id,
                    tool_name=row.tool_name,
                    payload=row.payload,
                )

    try:
        deps = WorkflowDeps(
            event_queue=queue,
            abort_event=abort_event,
            thread_id=thread_id,
            resource_id=user_id,
            prompt=prompt,
            context_instructions=context_instructions,
            final_text_collector=final_text,
            final_reasoning_collector=final_reasoning,
            tool_calls_collector=tool_calls,
            usage_collector=usage,
            message_history=message_history,
            new_messages=new_messages,
            incognito=incognito,
            bot_id=bot_id,
            bot_name=bot_name,
            run_id=run_id,
            timezone=timezone,
            chat_model=chat_model,
            retrieval_model=effective_retrieval_model,
            persist_steps=persist_steps,
            persist_compaction=persist_compaction,
            drain_steering=drain_steering,
            limits=effective_limits,
            persist_child_runs=True,
            bot_call_chain=(bot_id,) if bot_id is not None else (),
            stream_event_queue=queue,
            enqueue_bot_handoff=enqueue_bot_handoff,
            resuming=resume,
            existing_steps=list(completed_steps),
            deferred_tool_results=deferred_tool_results,
            tool_metadata=tool_metadata,
            toolsets=list(toolsets) if toolsets is not None else [],
            faults=faults,
            goal_id=goal_id if goal_row is not None else None,
            trigger=trigger,
            goal_objective=goal_row.objective if goal_row is not None else None,
            goal_active=goal_row is not None,
            client_capabilities=normalized_capabilities,
            data_parts_collector=data_parts,
            generated_files_collector=generated_files,
        )

        async def persist_run() -> tuple[RunRecord, list[Any]] | None:
            """
            Finalise the run once: messages, any pending `run_request` rows,
            and `chat_run` (status, usage and cost) in one transaction. When
            that transaction fails the run is marked `failed` in a separate
            one and `RunPersistError` is raised so the caller can surface it.
            """
            nonlocal persisted, persisted_status
            if persisted:
                return None
            persisted = True
            record = build_run_record(
                run_id=run_id,
                chat_id=thread_id,
                user_id=user_id,
                model=chat_model,
                prompt=prompt,
                user_message=user_message,
                assistant_message_id=model_msg_id,
                final_text="".join(final_text),
                tool_calls=list(tool_calls.values()),
                usage=usage,
                new_messages=new_messages,
                finish_reason=finish_reason,
                error=workflow_error,
                stop_reason=stop_reason,
                started_at=started_at,
                trigger=trigger,
                completed_steps=completed_steps,
                step_text_offset=step_text_offset,
                final_reasoning="".join(final_reasoning),
                step_reasoning_offset=step_reasoning_offset,
                compacted_count=compacted_step_count,
                step_identities=step_identities,
                pending_requests=pending_request_records,
                data_parts=data_parts,
                generated_files=generated_files,
            )
            record_run_usage(record)
            try:
                saved_requests = await ChatRunRepository.save(record)
            except Exception as e:
                logger.exception(
                    "Failed to store chat run run_id=%s stream_id=%s",
                    run_id,
                    stream_id,
                )
                record_span_error(e)
                persisted_status = RUN_FAILED
                await mark_run_failed(
                    run_id,
                    f"persist failed: {type(e).__name__}: {e}",
                    user_message,
                )
                paused_child_ids = ChatRunRepository.checkpoint_child_run_ids(
                    [req.checkpoint for req in record.pending_requests]
                )
                if paused_child_ids:
                    with contextlib.suppress(Exception):
                        await ChatRunRepository.fail_paused_children(
                            paused_child_ids,
                            error=f"parent persist failed: {type(e).__name__}: {e}",
                        )
                raise RunPersistError(run_id) from e
            persisted_status = record.status
            logger.info(
                "Saved chat run run_id=%s stream_id=%s status=%s stop_reason=%s",
                run_id,
                stream_id,
                record.status,
                record.stop_reason,
            )
            emitted_requests = (
                list(saved_requests)
                if isinstance(saved_requests, Sequence) and saved_requests
                else list(record.pending_requests)
            )
            return record, emitted_requests

        async def run_chat() -> None:
            """Drive the chat turn; the queue carries everything user-visible.

            All puts are `await queue.put(...)` (not `put_nowait`) so a slow
            consumer applies backpressure to this task instead of letting the
            queue grow unboundedly. Terminal events (finish / `[DONE]` / the
            `None` sentinel) also `await` so they're guaranteed to land — the
            consumer is still draining at this point, so they only delay
            briefly until the buffer has room.
            """
            nonlocal finish_reason, persisted_status, stop_reason, tool_metadata, workflow_error
            try:
                await queue.put(
                    json.dumps({"type": "start", "messageId": model_msg_id})
                )
                await send_run_status(RUN_RUNNING)
                if goal_row is not None:
                    await emit_goal_status(
                        queue, goal=serialize_goal(goal_row), run_id=run_id
                    )
                for event_payload in initial_events:
                    await queue.put(event_payload)

                if pool is not None:
                    try:
                        mcp_ctx = (
                            await pool.load_run_toolsets(
                                user_id, trusted_server_ids=trusted_server_ids
                            )
                            if trusted_server_ids
                            else await pool.load_run_toolsets(user_id)
                        )
                    except Exception:
                        logger.warning(
                            "Failed to load MCP toolsets for user_id=%s run_id=%s",
                            user_id,
                            run_id,
                            exc_info=True,
                        )
                    else:
                        deps.toolsets = list(mcp_ctx.toolsets)
                        deps.mcp_registry = mcp_ctx.lazy_registry
                        deps.trusted_mcp_server_ids = frozenset(trusted_server_ids)
                        if mcp_ctx.tool_metadata:
                            merged_meta = dict(mcp_ctx.tool_metadata)
                            if tool_metadata:
                                merged_meta.update(tool_metadata)
                            tool_metadata = merged_meta
                            deps.tool_metadata = tool_metadata

                should_run_turn = True
                if goal_stopped_before_turn:
                    should_run_turn = False
                    finish_reason = "aborted"
                    stop_reason = STOP_USER_ABORT
                elif goal_budget_exhausted:
                    should_run_turn = False
                    new_messages[:] = stored_run_messages or [
                        ModelRequest(parts=[UserPromptPart(content=prompt)])
                    ]
                    finish_reason = "stop"
                    stop_reason = STOP_BUDGET
                elif resume:
                    deferred_ids = (
                        {*deferred_tool_results.calls, *deferred_tool_results.approvals}
                        if deferred_tool_results is not None
                        else None
                    )
                    plan_messages = (
                        uncompacted_run_messages
                        if run_compacted
                        else stored_run_messages
                    )
                    reconciled_returns: dict[str, Any] = {}
                    artifact_keys = cutoff_artifact_idempotency_keys(
                        plan_messages,
                        run_id=run_id,
                        deferred_tool_call_ids=deferred_ids,
                    )
                    if artifact_keys and user_id:
                        try:
                            committed_artifacts = (
                                await ArtifactRepository.get_by_idempotency_keys(
                                    list(artifact_keys.values()),
                                    user_id,
                                    incognito=incognito,
                                )
                            )
                        except Exception:
                            logger.warning(
                                "Failed to reconcile cut-off artifacts for run_id=%s",
                                run_id,
                                exc_info=True,
                            )
                            committed_artifacts = {}
                        for call_id, idem_key in artifact_keys.items():
                            committed = committed_artifacts.get(idem_key)
                            if committed is None:
                                continue
                            return_payload, ui_part = reconciled_artifact_mutation(
                                committed, fallback_bot_name=bot_name
                            )
                            reconciled_returns[call_id] = return_payload
                            record_data_part(data_parts, ui_part)
                            await emit_artifact(
                                queue,
                                artifact_id=committed.artifact_id,
                                title=committed.title,
                                kind=committed.kind,
                                version=committed.version,
                                language=committed.language,
                                summary=committed.summary,
                                bot_id=committed.bot_id,
                                bot_name=committed.bot_name or bot_name,
                            )
                    plan = plan_resume(
                        plan_messages,
                        tool_metadata=tool_metadata,
                        deferred_tool_call_ids=deferred_ids,
                        reconciled_tool_returns=reconciled_returns or None,
                    )
                    if plan.already_completed:
                        should_run_turn = False
                        new_messages[:] = stored_run_messages
                        finish_reason = "stop"
                        stop_reason = STOP_END_TURN
                    elif plan.mcp_ask_requests:
                        should_run_turn = False
                        prepare_pending_requests(plan.mcp_ask_requests)
                        finish_reason = "waiting_input"
                        stop_reason = None
                    else:
                        resumed_messages = (
                            [] if run_compacted else list(stored_run_messages)
                        )
                        if plan.interrupted_request is not None:
                            completed_steps.append(plan.interrupted_request)
                            resumed_messages.append(plan.interrupted_request)
                            if stored_run_messages:
                                await persist_steps(
                                    [stored_run_messages[0], *completed_steps]
                                )
                            for part in plan.interrupted_request.parts:
                                if isinstance(part, ToolReturnPart):
                                    output_payload = jsonable_tool_output(part)
                                    entry = tool_calls.setdefault(
                                        part.tool_call_id,
                                        {
                                            "toolCallId": part.tool_call_id,
                                            "toolName": part.tool_name,
                                            "input": {},
                                        },
                                    )
                                    entry["output"] = output_payload
                                    await queue.put(
                                        json.dumps(
                                            {
                                                "type": "tool-output-available",
                                                "toolCallId": part.tool_call_id,
                                                "output": output_payload,
                                            }
                                        )
                                    )
                        if deferred_tool_results is None and resumed_messages:
                            resumed_messages = order_tool_returns_before_user_prompts(
                                resumed_messages
                            )
                        deps.message_history = [*message_history, *resumed_messages]
                        deps.existing_steps = list(completed_steps)

                if should_run_turn:
                    await run_chat_turn(deps)

                    if deps.run_status == RUN_WAITING_INPUT or deps.pending_requests:
                        prepare_pending_requests(deps.pending_requests)
                        finish_reason = "waiting_input"
                        stop_reason = None
                    elif abort_event.is_set() or deps.run_status == RUN_ABORTED:
                        finish_reason = "aborted"
                        stop_reason = STOP_USER_ABORT
                    else:
                        finish_reason = "stop"
                        stop_reason = deps.stop_reason or STOP_END_TURN

                # Persist before emitting pending requests / `finish` so the
                # `waiting_input` status and `run_request` rows commit
                # atomically before the client can act on `data-question` or
                # read the stored turn. A failure raises `RunPersistError` and
                # is streamed below instead.
                persisted_result = await persist_run()
                if persisted_result is not None:
                    record, stored_requests = persisted_result
                    persisted_status = record.status
                    if stored_requests:
                        await emit_pending_requests(stored_requests)
                    await _settle_todos_once(record.status, event_queue=queue)
                    await send_run_status(record.status, record.stop_reason)
                    if goal_row is not None:
                        updated_goal, _ = await settle_goal_segment(
                            goal_row.id,
                            run_id,
                            run_status=record.status,
                            stop_reason=record.stop_reason,
                            error=record.error,
                            messages=list(completed_steps),
                            todos_before=todos_before,
                            files_after=len(
                                merge_generated_files(
                                    generated_files,
                                    extract_generated_files(list(tool_calls.values())),
                                )
                            ),
                            verified_summary=(
                                deps.goal_completion_summary
                                if deps.goal_verified
                                else None
                            ),
                            incognito=incognito,
                        )
                        if updated_goal is not None:
                            await emit_goal_status(
                                queue,
                                goal=serialize_goal(updated_goal),
                                run_id=run_id,
                            )

                stream_finish_reason = (
                    "stop" if finish_reason == "waiting_input" else finish_reason
                )
                await queue.put(
                    json.dumps({"type": "finish", "finishReason": stream_finish_reason})
                )
                await queue.put("[DONE]")
            except asyncio.CancelledError:
                # The run's task was cancelled (server shutdown) — the run is
                # stored as interrupted; don't push more events.
                finish_reason = _cancelled_finish_reason()
                stop_reason = (
                    None if finish_reason == "interrupted" else STOP_USER_ABORT
                )
                raise
            except RunPersistError as e:
                # The turn finished but could not be stored: the run is marked
                # failed. Tell the client instead of pretending
                # the answer was saved.
                if goal_row is not None:
                    try:
                        updated_goal, _ = await settle_goal_segment(
                            goal_row.id,
                            run_id,
                            run_status=RUN_FAILED,
                            stop_reason=STOP_ERROR,
                            error=f"persist failed: {type(e).__name__}: {e}",
                            messages=list(completed_steps),
                            todos_before=todos_before,
                            incognito=incognito,
                        )
                        if updated_goal is not None:
                            await emit_goal_status(
                                queue,
                                goal=serialize_goal(updated_goal),
                                run_id=run_id,
                            )
                    except Exception:
                        logger.exception(
                            "Failed to settle goal %s after persist error on run %s",
                            goal_row.id,
                            run_id,
                        )
                persisted_status = RUN_FAILED
                await _settle_todos_once(RUN_FAILED, event_queue=queue)
                await send_run_status(RUN_FAILED, STOP_ERROR)
                await queue.put(
                    json.dumps({"type": "error", "errorText": RUN_PERSIST_FAILED_TEXT})
                )
                await stream_error_explanation(queue=queue, prompt=prompt, error=e)
                await queue.put(json.dumps({"type": "finish", "finishReason": "error"}))
                await queue.put("[DONE]")
            except Exception as e:
                finish_reason = "error"
                stop_reason = STOP_ERROR
                workflow_error = f"{type(e).__name__}: {e}"[:1000]
                logger.exception("Chat workflow run failed for stream_id=%s", stream_id)
                record_span_error(e)
                try:
                    failed_result = await persist_run()
                except RunPersistError:
                    failed_result = None
                    await queue.put(
                        json.dumps(
                            {"type": "error", "errorText": RUN_PERSIST_FAILED_TEXT}
                        )
                    )
                if goal_row is not None and failed_result is not None:
                    failed_record, _ = failed_result
                    updated_goal, _ = await settle_goal_segment(
                        goal_row.id,
                        run_id,
                        run_status=failed_record.status,
                        stop_reason=failed_record.stop_reason,
                        error=failed_record.error,
                        messages=list(completed_steps),
                        todos_before=todos_before,
                        incognito=incognito,
                    )
                    if updated_goal is not None:
                        await emit_goal_status(
                            queue, goal=serialize_goal(updated_goal), run_id=run_id
                        )
                persisted_status = (
                    failed_result[0].status
                    if failed_result is not None
                    else RUN_FAILED
                )
                await _settle_todos_once(persisted_status, event_queue=queue)
                await send_run_status(RUN_FAILED, STOP_ERROR)
                # Stream a friendly explanation as `text-*` deltas. The
                # failed run is stored without it.
                await stream_error_explanation(queue=queue, prompt=prompt, error=e)
                await queue.put(json.dumps({"type": "finish", "finishReason": "error"}))
                await queue.put("[DONE]")
            finally:
                # Sentinel for the consumer loop below.
                await queue.put(None)

        # `asyncio.create_task` copies context implicitly, but the copy is
        # taken *after* the parent HTTP span's OTel token was attached to
        # the parent context — so any span pydantic_ai opens inside the
        # task (which detaches its token on span close) ends up trying to
        # reset a token created in a different Context, logging
        # "ValueError: Token was created in a different Context" on every
        # run. Passing an explicit `contextvars.copy_context()` snapshot
        # keeps OTel's ContextVar bookkeeping in the same Context object
        # for the whole task lifetime and silences the error.
        task_context = contextvars.copy_context()
        runner = asyncio.create_task(
            run_chat(),
            name=f"workflow-runner:{stream_id}",
            context=task_context,
        )

        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield item
        finally:
            if not runner.done():
                # The consumer was cancelled mid-run.
                finish_reason = _cancelled_finish_reason()
                stop_reason = (
                    None if finish_reason == "interrupted" else STOP_USER_ABORT
                )
                runner.cancel()
                try:
                    await runner
                except (asyncio.CancelledError, Exception):
                    pass

            if not persisted:
                try:
                    cancelled_result = await persist_run()
                except RunPersistError:
                    # No client is left to tell; the run is already marked
                    # failed and the error logged by `persist_run`.
                    cancelled_result = None
                persisted_status = (
                    cancelled_result[0].status
                    if cancelled_result is not None
                    else RUN_FAILED
                )
                if goal_row is not None and cancelled_result is not None:
                    cancelled_record, _ = cancelled_result
                    try:
                        await settle_goal_segment(
                            goal_row.id,
                            run_id,
                            run_status=cancelled_record.status,
                            stop_reason=cancelled_record.stop_reason,
                            error=cancelled_record.error,
                            messages=list(completed_steps),
                            todos_before=todos_before,
                            incognito=incognito,
                        )
                    except Exception:
                        logger.exception(
                            "Failed to settle goal %s after cancellation of run %s",
                            goal_row.id,
                            run_id,
                        )
            if not todos_settled and persisted_status is not None:
                await _settle_todos_once(persisted_status, event_queue=None)
    finally:
        if not persisted:
            # The run ended before it could be finalised (e.g. the abort
            # watcher failed); never leave it `running`.
            await mark_run_failed(
                run_id, "run ended before it was stored", user_message
            )
            persisted_status = RUN_FAILED
        if not todos_settled and persisted_status is not None:
            await _settle_todos_once(persisted_status, event_queue=None)
