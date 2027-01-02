"""Child sub-agent execution (`run_subagent`) driven by the production step loop.

Profile definitions and restricted toolsets live in `src.workflow.subagent_profiles`;
DB lifecycle, retry/recovery, and status helpers live in `src.workflow.subagent_lifecycle`.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from pydantic_ai import Agent, ApprovalRequired, DeferredToolRequests, RunContext

from src.core.chat_model import default_chat_model
from src.core.run_limits import default_child_run_limits
from src.deps import RunDeps
from src.domain.chat_run.models import (
    RUN_ABORTED,
    RUN_COMPLETED,
    RUN_FAILED,
    RUN_INTERRUPTED,
    RUN_WAITING_INPUT,
    STOP_END_TURN,
    STOP_ERROR,
    STOP_USER_ABORT,
)
from src.tools.task import SubagentType, TaskResult
from src.workflow.child_approvals import (
    build_bubbled_permission_approval,
    extract_resumed_child_state,
)
from src.workflow.loop import run_step_loop
from src.workflow.state import WorkflowDeps
from src.workflow.step_decision import StepLoopResult
from src.workflow.streaming import collect_response_text
from src.workflow.subagent_lifecycle import (
    PERSIST_FINALIZE_ERROR,
    ChildRunLifecycle,
    extract_questions,
    is_child_run_active,
    partial_answer_without_notice,
)
from src.workflow.subagent_profiles import (
    SUBAGENT_SPECS,
    BorrowedToolset,
    ChildRunReport,
    McpAccessMode,
    SubagentSpec,
    filter_child_toolsets,
    subagent_for,
)

logger = logging.getLogger(__name__)

__all__ = [
    "SUBAGENT_SPECS",
    "BorrowedToolset",
    "ChildRunReport",
    "McpAccessMode",
    "SubagentSpec",
    "filter_child_toolsets",
    "is_child_run_active",
    "run_subagent",
    "subagent_for",
]


async def _finalize_persist_failure(
    lifecycle: ChildRunLifecycle,
    *,
    messages: list[Any],
    answer: str | None,
    questions: list[dict[str, Any]] | None = None,
) -> TaskResult:
    await lifecycle.emit_status("failed", STOP_ERROR)
    lifecycle.report(
        status="failed",
        stop_reason=STOP_ERROR,
        messages=messages,
        questions=questions or (),
        error=PERSIST_FINALIZE_ERROR,
    )
    return TaskResult(
        success=False,
        run_id=lifecycle.child_run_id,
        agent_type=lifecycle.agent_type,
        description=lifecycle.description,
        status="failed",
        stop_reason=STOP_ERROR,
        answer=answer,
        questions=questions,
        error=PERSIST_FINALIZE_ERROR,
    )


async def run_subagent(
    ctx: RunContext[RunDeps],
    *,
    description: str,
    prompt: str,
    agent_type: SubagentType,
    agent_factory: Callable[
        [SubagentType], Agent[RunDeps, str | DeferredToolRequests]
    ]
    | None = None,
    model_override: Any = None,
    on_child_finished: Callable[[ChildRunReport], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> TaskResult:
    """Execute a child sub-agent run in its own isolated context and return its result."""
    spec = SUBAGENT_SPECS[agent_type]
    parent_deps = ctx.deps
    parent_run_id = parent_deps.run_id
    resumed_state = extract_resumed_child_state(
        tool_call_approved=bool(getattr(ctx, "tool_call_approved", False)),
        tool_call_metadata=getattr(ctx, "tool_call_metadata", None),
        prompt=prompt,
    )
    child_run_id = (
        resumed_state.child_run_id
        if resumed_state is not None
        else str(uuid.uuid4())
    )
    abort_event = parent_deps.abort_event or asyncio.Event()
    limits = parent_deps.child_limits or default_child_run_limits()
    model_name = parent_deps.chat_model or default_chat_model()
    started_at = (
        resumed_state.started_at
        if resumed_state is not None
        else datetime.now(UTC).replace(tzinfo=None)
    )

    if abort_event.is_set():
        return TaskResult(
            success=False,
            run_id=child_run_id,
            agent_type=agent_type,
            description=description,
            status="aborted",
            stop_reason=STOP_USER_ABORT,
            error="Sub-agent run was aborted.",
        )

    usage: list[dict[str, Any]] = (
        list(resumed_state.usage) if resumed_state is not None else []
    )
    tool_calls: dict[str, dict[str, Any]] = {}
    final_text: list[str] = []
    lifecycle = ChildRunLifecycle(
        child_run_id=child_run_id,
        parent_run_id=parent_run_id,
        thread_id=parent_deps.thread_id,
        user_id=parent_deps.resource_id,
        agent_type=agent_type,
        description=description,
        model_name=model_name,
        started_at=started_at,
        should_persist=bool(parent_deps.persist_child_runs and parent_run_id),
        event_queue=parent_deps.event_queue,
        usage=usage,
        on_child_finished=on_child_finished,
        resuming_in_db=resumed_state is not None,
    )

    start_err = await lifecycle.start()
    if start_err is not None:
        return TaskResult(
            success=False,
            run_id=child_run_id,
            agent_type=agent_type,
            description=description,
            status="failed",
            stop_reason=STOP_ERROR,
            error=f"Failed to start sub-agent run: {type(start_err).__name__}",
        )

    lifecycle.mark_active()
    try:
        child_toolsets = filter_child_toolsets(parent_deps.toolsets, spec.mcp_mode)
        child_mcp_registry = None
        if parent_deps.mcp_registry is not None and spec.mcp_mode != "none":
            if spec.mcp_mode == "read_only":
                ro_view = parent_deps.mcp_registry.read_only_view()
                child_mcp_registry = None if ro_view.is_empty() else ro_view
            else:
                child_mcp_registry = parent_deps.mcp_registry
        child_deps = WorkflowDeps(
            event_queue=asyncio.Queue(),
            abort_event=abort_event,
            thread_id=parent_deps.thread_id,
            resource_id=parent_deps.resource_id,
            prompt=prompt,
            context_instructions="",
            final_text_collector=final_text,
            tool_calls_collector=tool_calls,
            usage_collector=usage,
            timezone=parent_deps.timezone,
            message_history=(
                list(resumed_state.message_history)
                if resumed_state is not None
                else []
            ),
            new_messages=[],
            incognito=parent_deps.incognito,
            run_id=child_run_id,
            chat_model=model_name,
            retrieval_model=parent_deps.retrieval_model,
            persist_steps=lifecycle.persist_usage if lifecycle.started_in_db else None,
            persist_compaction=None,
            drain_steering=None,
            limits=limits,
            child_limits=limits,
            persist_child_runs=False,
            is_child_run=True,
            resuming=resumed_state is not None,
            existing_steps=(
                list(resumed_state.existing_steps)
                if resumed_state is not None
                else []
            ),
            deferred_tool_results=(
                resumed_state.deferred_tool_results
                if resumed_state is not None
                else None
            ),
            goal_id=parent_deps.goal_id,
            trigger=parent_deps.trigger,
            toolsets=child_toolsets,
            mcp_registry=child_mcp_registry,
            trusted_mcp_server_ids=parent_deps.trusted_mcp_server_ids,
            stream_event_queue=parent_deps.stream_event_queue or parent_deps.event_queue,
            generated_files_collector=parent_deps.generated_files_collector,
            tool_output_buffer=parent_deps.tool_output_buffer,
            tool_output_max_chars=parent_deps.tool_output_max_chars,
        )

        resolve_agent = agent_factory or subagent_for
        agent = resolve_agent(agent_type)
        await lifecycle.emit_status("running")

        override_ctx = (
            agent.override(model=model_override)
            if model_override is not None
            else contextlib.nullcontext()
        )
        with override_ctx:
            result: StepLoopResult = await run_step_loop(
                child_deps,
                agent_factory=lambda: agent,
                prompt=prompt,
                usage_agent_name=f"subagent:{agent_type}",
                usage_model_name=model_name,
                on_text_start=None,
                on_text_delta=None,
                on_text_end=None,
                clock=clock,
            )

        if result.status == RUN_WAITING_INPUT:
            bubbled_approval = build_bubbled_permission_approval(
                parent_tool_call_id=getattr(ctx, "tool_call_id", None),
                child_run_id=child_run_id,
                prompt=prompt,
                started_at=started_at,
                usage=usage,
                messages=result.messages,
                pending_requests=result.pending_requests,
                delegated_by="subagent",
                bot_id=parent_deps.bot_id,
                bot_name=parent_deps.bot_name,
                subagent_type=agent_type,
                subagent_description=description,
            )
            if bubbled_approval is not None:
                if not await lifecycle.pause():
                    return await _finalize_persist_failure(
                        lifecycle, messages=result.messages, answer=None
                    )
                await lifecycle.emit_status("needs_input")
                raise bubbled_approval
            questions = extract_questions(result.pending_requests)
            partial = collect_response_text(result.messages).strip() or None
            finalized = await lifecycle.finish(
                status=RUN_COMPLETED,
                stop_reason=STOP_END_TURN,
                recovery_status=RUN_FAILED,
                recovery_stop_reason=STOP_ERROR,
                recovery_error=PERSIST_FINALIZE_ERROR,
            )
            if not finalized:
                return await _finalize_persist_failure(
                    lifecycle,
                    messages=result.messages,
                    answer=partial,
                    questions=questions,
                )
            await lifecycle.emit_status("needs_input", STOP_END_TURN)
            lifecycle.report(
                status="needs_input",
                stop_reason=STOP_END_TURN,
                messages=result.messages,
                questions=questions,
            )
            return TaskResult(
                success=True,
                run_id=child_run_id,
                agent_type=agent_type,
                description=description,
                status="needs_input",
                stop_reason=STOP_END_TURN,
                answer=partial,
                questions=questions,
            )

        if result.status == RUN_ABORTED or abort_event.is_set():
            await lifecycle.finish(status=RUN_ABORTED, stop_reason=STOP_USER_ABORT)
            await lifecycle.emit_status("aborted", STOP_USER_ABORT)
            lifecycle.report(
                status="aborted",
                stop_reason=STOP_USER_ABORT,
                messages=result.messages,
            )
            return TaskResult(
                success=False,
                run_id=child_run_id,
                agent_type=agent_type,
                description=description,
                status="aborted",
                stop_reason=STOP_USER_ABORT,
                error="Sub-agent run was aborted.",
            )

        stop_reason = result.stop_reason or STOP_END_TURN
        finalized = await lifecycle.finish(
            status=RUN_COMPLETED,
            stop_reason=stop_reason,
            recovery_status=RUN_FAILED,
            recovery_stop_reason=STOP_ERROR,
            recovery_error=PERSIST_FINALIZE_ERROR,
        )
        if not finalized:
            answer_so_far = (
                result.output.strip() or collect_response_text(result.messages).strip()
                if stop_reason == STOP_END_TURN
                else partial_answer_without_notice(result.messages)
            )
            return await _finalize_persist_failure(
                lifecycle,
                messages=result.messages,
                answer=answer_so_far or None,
            )

        carried_qs = (
            list(resumed_state.carried_questions)
            if resumed_state is not None and resumed_state.carried_questions
            else None
        )
        await lifecycle.emit_status("completed", stop_reason)
        if stop_reason == STOP_END_TURN:
            answer = result.output.strip() or collect_response_text(result.messages).strip()
            lifecycle.report(
                status="completed",
                stop_reason=STOP_END_TURN,
                messages=result.messages,
                questions=carried_qs or (),
            )
            return TaskResult(
                success=True,
                run_id=child_run_id,
                agent_type=agent_type,
                description=description,
                status="completed",
                stop_reason=STOP_END_TURN,
                answer=answer,
                questions=carried_qs,
            )

        partial = partial_answer_without_notice(result.messages)
        error_msg = f"Sub-agent stopped before finishing ({stop_reason})."
        lifecycle.report(
            status="completed",
            stop_reason=stop_reason,
            messages=result.messages,
            error=error_msg,
        )
        return TaskResult(
            success=False,
            run_id=child_run_id,
            agent_type=agent_type,
            description=description,
            status="completed",
            stop_reason=stop_reason,
            answer=partial,
            error=error_msg,
        )
    except asyncio.CancelledError:
        if abort_event.is_set():
            await lifecycle.finish(
                status=RUN_ABORTED, stop_reason=STOP_USER_ABORT, allow_sleep=False
            )
            await lifecycle.emit_status("aborted", STOP_USER_ABORT, bounded=True)
            lifecycle.report(status="aborted", stop_reason=STOP_USER_ABORT)
        else:
            await lifecycle.finish(
                status=RUN_INTERRUPTED,
                stop_reason=None,
                error="Sub-agent run was interrupted",
                allow_sleep=False,
            )
            await lifecycle.emit_status("interrupted", None, bounded=True)
            lifecycle.report(
                status="interrupted",
                stop_reason=None,
                error="Sub-agent run was interrupted",
            )
        raise
    except ApprovalRequired:
        raise
    except Exception as exc:
        error_text = f"{type(exc).__name__}: {exc}"[:1000]
        logger.warning(
            "Sub-agent run failed child_run_id=%s parent_run_id=%s agent_type=%s: %s",
            child_run_id,
            parent_run_id,
            agent_type,
            error_text,
            exc_info=True,
        )
        await lifecycle.finish(
            status=RUN_FAILED,
            stop_reason=STOP_ERROR,
            error=error_text,
        )
        await lifecycle.emit_status("failed", STOP_ERROR)
        lifecycle.report(
            status="failed",
            stop_reason=STOP_ERROR,
            error=error_text,
        )
        return TaskResult(
            success=False,
            run_id=child_run_id,
            agent_type=agent_type,
            description=description,
            status="failed",
            stop_reason=STOP_ERROR,
            error=error_text[:500],
        )
    finally:
        lifecycle.release_active()
