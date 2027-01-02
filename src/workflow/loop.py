"""Controlled agent step loop: one model call per step with per-step
persistence, explicit post-step decisions, and limit enforcement.

Step-decision policy lives in `src.workflow.step_decision`, crash-safe resume
and tool-recovery helpers live in `src.workflow.resume`, usage helpers live in
`src.workflow.payloads`, custom UI event helpers live in `src.workflow.events`,
and model text/reasoning stream helpers live in `src.workflow.streaming`.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

from opentelemetry import trace
from pydantic_ai import (
    Agent,
    DeferredToolRequests,
    ModelRequestNode,
    UsageLimitExceeded,
    UsageLimits,
)
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    UserPromptPart,
)
from pydantic_ai.usage import RunUsage

from src.core.chat_model import (
    agent_run_model,
    merge_openrouter_model_settings,
    openrouter_model_settings,
    resolve_multimodal_model_settings,
    resolve_reasoning_model_settings,
)
from src.core.observability import (
    llm_step_span,
    record_llm_cache_read,
    record_llm_ttft,
)
from src.core.run_limits import default_run_limits
from src.core.tool_output_bounding import spill_and_bound_tool_outputs
from src.core.tool_output_spill import ToolOutputSpillBuffer
from src.deps import RunDeps
from src.domain.chat_run.models import (
    RUN_ABORTED,
    RUN_COMPLETED,
    RUN_WAITING_INPUT,
    STOP_BUDGET,
    STOP_END_TURN,
    STOP_ERROR,
    STOP_MAX_STEPS,
    STOP_TIMEOUT,
    STOP_USER_ABORT,
)
from src.workflow.compaction import (
    compact_messages,
    context_threshold_tokens,
    effective_prune_protect_tokens,
    estimate_message_tokens,
    estimate_messages_tokens,
    needs_context_management,
    prune_tool_outputs,
    resolve_context_length,
    response_context_tokens,
)
from src.workflow.events import (
    emit_compaction,
    stream_tool_events,
)
from src.workflow.faults import AFTER_TOOL_BEFORE_STORE, MID_MODEL_STREAM
from src.workflow.history import split_trailing_user_prompts_for_deferred_resume
from src.workflow.multimodal_inputs import build_in_memory_user_prompt
from src.workflow.multimodal_outputs import (
    process_response_file_parts,
    response_has_file_parts,
    response_is_non_image_file_only,
)
from src.workflow.payloads import (
    build_step_call_usage,
    build_usage_delta_record,
    usage_totals,
)
from src.workflow.prompts import GOAL_CONTINUE_NUDGE
from src.workflow.resume import skipped_tool_request
from src.workflow.run_record import run_cost_usd
from src.workflow.run_requests import extract_pending_requests
from src.workflow.state import WorkflowDeps
from src.workflow.step_decision import (
    TIMEOUT_NOTICE,
    TOOL_FAILURES_NOTICE,
    CompactContext,
    StepLoopResult,
    StepState,
    StopRun,
    WaitForUser,
    check_pre_step_limits,
    check_tool_execution_limits,
    classify_usage_limit_error,
    decide_next_step,
)
from src.workflow.streaming import (
    collect_response_text,
    emit_text_notice,
    stream_model_text,
)
from src.workflow.tool_guards import repeats_identical_tool_call

logger = logging.getLogger(__name__)

# Cap consecutive plain-text nudges inside a single goal segment so a model
# that refuses to call tools ends the segment cleanly and triggers stagnation.
MAX_GOAL_NUDGES_PER_SEGMENT = 3
_GOAL_SEGMENT_BOUNDARY_STOPS = frozenset({STOP_MAX_STEPS, STOP_TIMEOUT, STOP_BUDGET})


async def run_step_loop(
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
    clock: Callable[[], float] = time.monotonic,
) -> StepLoopResult:
    """Drive the agent one model step at a time with per-step persistence and
    limit enforcement."""
    limits = deps.limits or default_run_limits()
    started_mono = clock()

    prompt_request = ModelRequest(parts=[UserPromptPart(content=deps.prompt)])
    completed_steps: list[ModelMessage] = list(deps.existing_steps)
    steps = sum(1 for msg in completed_steps if isinstance(msg, ModelResponse))

    async def persist_now() -> None:
        if deps.persist_steps is not None:
            await deps.persist_steps([prompt_request, *completed_steps])

    async def inject_steering() -> list[ModelRequest]:
        if deps.drain_steering is None:
            return []
        steered = await deps.drain_steering(len(completed_steps))
        if not steered:
            return []
        requests = [item.request for item in steered]
        completed_steps.extend(requests)
        return requests

    def elapsed() -> float:
        return max(0.0, clock() - started_mono)

    async def delta_checkpoint(text_id: str, delta: str) -> None:
        await on_text_delta(text_id, delta)
        await deps.faults.checkpoint(MID_MODEL_STREAM, deps.run_id)

    async def reasoning_delta_checkpoint(reasoning_id: str, delta: str) -> None:
        await on_reasoning_delta(reasoning_id, delta)
        await deps.faults.checkpoint(MID_MODEL_STREAM, deps.run_id)

    def remaining_timeout() -> float | None:
        if limits.timeout_seconds is None:
            return None
        return max(0.0, limits.timeout_seconds - elapsed())

    async def stop_with_notice(
        stop_reason: str,
        notice: str | None,
        *,
        partial_text: str = "",
        partial_reasoning: str = "",
    ) -> StepLoopResult:
        if stop_reason == STOP_USER_ABORT:
            return StepLoopResult(
                status=RUN_ABORTED,
                stop_reason=STOP_USER_ABORT,
                messages=list(completed_steps),
            )
        if deps.goal_active and stop_reason in _GOAL_SEGMENT_BOUNDARY_STOPS:
            if deps.goal_verified:
                stop_reason = STOP_END_TURN
            notice = None
        response_parts: list[Any] = []
        if partial_reasoning.strip():
            response_parts.append(ThinkingPart(content=partial_reasoning))
        if notice:
            rendered = await emit_text_notice(
                notice,
                final_text_collector=deps.final_text_collector,
                on_text_start=on_text_start,
                on_text_delta=on_text_delta,
                on_text_end=on_text_end,
            )
            text = (
                f"{partial_text}{rendered}" if partial_text else rendered.lstrip("\n")
            )
            response_parts.append(TextPart(content=text))
        elif partial_text:
            response_parts.append(TextPart(content=partial_text))
        if response_parts:
            completed_steps.append(ModelResponse(parts=response_parts))
            await persist_now()
        deps.new_messages[:] = [prompt_request, *completed_steps]
        return StepLoopResult(
            status=RUN_COMPLETED,
            stop_reason=stop_reason,
            messages=list(completed_steps),
            output=collect_response_text(completed_steps),
        )

    initial_history: list[ModelMessage] = list(
        getattr(deps, "message_history", None) or []
    )
    spill_buffer = (
        deps.tool_output_buffer
        if deps.tool_output_buffer is not None
        else ToolOutputSpillBuffer()
    )
    deps.tool_output_buffer = spill_buffer

    def on_tool_pruned(part: Any, rendered: str) -> None:
        spill_buffer.record_pruned(
            tool_call_id=getattr(part, "tool_call_id", None),
            tool_name=getattr(part, "tool_name", None),
            text=rendered,
        )

    # Check limits before opening an agent run (e.g. a resumed run that already
    # exhausted its step or cost budget).
    initial_stop = check_pre_step_limits(
        steps=steps,
        cost_usd=run_cost_usd(deps.usage_collector),
        elapsed_seconds=elapsed(),
        limits=limits,
        aborted=deps.abort_event.is_set(),
    )
    if initial_stop is not None:
        return await stop_with_notice(initial_stop.stop_reason, initial_stop.notice)

    context_length = await resolve_context_length(
        usage_model_name, override=deps.context_length
    )
    protect_tokens = effective_prune_protect_tokens(
        context_length,
        deps.prune_protect_tokens,
        max_context_tokens=deps.max_context_tokens,
    )
    threshold = context_threshold_tokens(
        context_length,
        max_context_tokens=deps.max_context_tokens,
    )
    last_step_tokens = 0
    compacted_since_last_step = False

    async def run_compaction(
        messages: list[ModelMessage],
        *,
        pre_flight: bool,
        continuation: bool,
    ) -> ModelRequest | None:
        await emit_compaction(deps.event_queue, status="start", run_id=deps.run_id)
        try:
            async with asyncio.timeout(remaining_timeout()):
                result = await compact_messages(messages, continuation=continuation)
        except (TimeoutError, asyncio.CancelledError):
            await emit_compaction(deps.event_queue, status="error", run_id=deps.run_id)
            raise
        except Exception:
            logger.warning(
                "Context compaction failed for run_id=%s", deps.run_id, exc_info=True
            )
            await emit_compaction(deps.event_queue, status="error", run_id=deps.run_id)
            return None
        if result is None:
            await emit_compaction(deps.event_queue, status="error", run_id=deps.run_id)
            return None
        if result.usage is not None:
            deps.usage_collector.append(result.usage)
        summary_id: str | None = None
        if deps.persist_compaction is not None:
            try:
                summary_id = await deps.persist_compaction(
                    result.summary_message, pre_flight
                )
            except Exception:
                logger.exception(
                    "Failed to persist compaction summary for run_id=%s", deps.run_id
                )
        await emit_compaction(
            deps.event_queue,
            status="end",
            run_id=deps.run_id,
            summary=result.summary,
            message_id=summary_id,
        )
        return result.summary_message

    deferred_trailing_user_requests: list[ModelRequest] = []
    if initial_history and deps.deferred_tool_results is not None:
        (
            initial_history,
            deferred_trailing_user_requests,
        ) = split_trailing_user_prompts_for_deferred_resume(initial_history)

    if initial_history and deps.deferred_tool_results is None:
        prompt_tokens = 0 if deps.resuming else estimate_message_tokens(prompt_request)
        initial_tokens = estimate_messages_tokens(initial_history) + prompt_tokens
        if initial_tokens >= threshold:
            pruned = prune_tool_outputs(
                initial_history,
                protect_tokens=protect_tokens,
                protect_last_request=deps.resuming,
                on_prune=on_tool_pruned,
            )
            if pruned.pruned_count:
                initial_history = pruned.messages
                initial_tokens = (
                    estimate_messages_tokens(initial_history) + prompt_tokens
                )
                logger.info(
                    "Pre-flight pruned %d old tool output(s) (~%d tokens) for run_id=%s",
                    pruned.pruned_count,
                    pruned.tokens_saved,
                    deps.run_id,
                )
            if initial_tokens >= threshold:
                try:
                    summary_msg = await run_compaction(
                        initial_history,
                        pre_flight=not deps.resuming,
                        continuation=deps.resuming,
                    )
                except TimeoutError:
                    return await stop_with_notice(STOP_TIMEOUT, TIMEOUT_NOTICE)
                if summary_msg is not None:
                    initial_history = [summary_msg]
                    compacted_since_last_step = True

    agent = agent_factory()
    prior_in, prior_out, prior_cr, prior_cw = usage_totals(deps.usage_collector)
    iter_kwargs: dict[str, Any] = {
        "usage": RunUsage(
            requests=steps,
            input_tokens=prior_in,
            output_tokens=prior_out,
            cache_read_tokens=prior_cr,
            cache_write_tokens=prior_cw,
        ),
        "usage_limits": UsageLimits(
            request_limit=limits.max_steps,
        ),
        "model_settings": openrouter_model_settings(
            session_id=deps.thread_id,
            parallel_tool_calls=True,
            cache_control=True,
        ),
    }
    if usage_model_name:
        resolved_model = agent_run_model(agent, usage_model_name)
        if resolved_model is not None:
            iter_kwargs["model"] = resolved_model
        try:
            async with asyncio.timeout(remaining_timeout()):
                reasoning_settings = await resolve_reasoning_model_settings(
                    usage_model_name
                )
        except TimeoutError:
            reasoning_settings = None
        if reasoning_settings is not None:
            iter_kwargs["model_settings"] = merge_openrouter_model_settings(
                iter_kwargs["model_settings"], reasoning_settings
            )
        if not deps.is_child_run:
            try:
                async with asyncio.timeout(remaining_timeout()):
                    multimodal_settings = await resolve_multimodal_model_settings(
                        usage_model_name
                    )
            except TimeoutError:
                multimodal_settings = None
            if multimodal_settings is not None:
                iter_kwargs["model_settings"] = merge_openrouter_model_settings(
                    iter_kwargs["model_settings"], multimodal_settings
                )
    if deps.deferred_tool_results is not None:
        iter_kwargs["deferred_tool_results"] = deps.deferred_tool_results
    if deps.toolsets:
        iter_kwargs["toolsets"] = list(deps.toolsets)

    def on_goal_verified(summary: str) -> None:
        deps.goal_verified = True
        deps.goal_completion_summary = summary

    consecutive_goal_nudges = 0
    outer_span = trace.get_current_span()
    first_ttft_recorded = False

    run_deps = RunDeps(
        thread_id=deps.thread_id,
        resource_id=getattr(deps, "resource_id", None),
        bot_id=getattr(deps, "bot_id", None),
        bot_name=getattr(deps, "bot_name", None),
        incognito=getattr(deps, "incognito", False),
        run_id=getattr(deps, "run_id", None),
        context_instructions=getattr(deps, "context_instructions", None),
        usage_collector=deps.usage_collector,
        timezone=getattr(deps, "timezone", None),
        event_queue=getattr(deps, "event_queue", None),
        chat_model=usage_model_name or getattr(deps, "chat_model", None),
        retrieval_model=getattr(deps, "retrieval_model", None),
        input_modalities=getattr(deps, "input_modalities", None),
        max_inline_media_bytes=getattr(deps, "max_inline_media_bytes", None),
        abort_event=deps.abort_event,
        toolsets=list(deps.toolsets),
        mcp_registry=getattr(deps, "mcp_registry", None),
        trusted_mcp_server_ids=getattr(deps, "trusted_mcp_server_ids", None),
        child_limits=getattr(deps, "child_limits", None),
        persist_child_runs=bool(getattr(deps, "persist_child_runs", False)),
        is_child_run=bool(getattr(deps, "is_child_run", False)),
        subagent_runner=getattr(deps, "subagent_runner", None),
        bot_call_chain=tuple(getattr(deps, "bot_call_chain", ()) or ()),
        stream_event_queue=getattr(deps, "stream_event_queue", None),
        bot_consult_runner=getattr(deps, "bot_consult_runner", None),
        enqueue_bot_handoff=getattr(deps, "enqueue_bot_handoff", None),
        goal_id=getattr(deps, "goal_id", None),
        trigger=getattr(deps, "trigger", "user"),
        goal_objective=getattr(deps, "goal_objective", None),
        goal_verifier=getattr(deps, "goal_verifier", None),
        on_goal_verified=on_goal_verified
        if getattr(deps, "goal_active", False)
        else None,
        client_capabilities=tuple(getattr(deps, "client_capabilities", ()) or ()),
        data_parts_collector=deps.data_parts_collector,
        generated_files_collector=deps.generated_files_collector,
        tool_output_buffer=spill_buffer,
        tool_output_max_chars=deps.tool_output_max_chars,
    )

    model_prompt: str | list[Any] | None = None
    if not deps.resuming and prompt:
        model_prompt = await build_in_memory_user_prompt(
            prompt=prompt,
            history=initial_history,
            model_id=usage_model_name,
            deps=deps,
            run_deps=run_deps,
        )

    async with agent.iter(
        None if deps.resuming else model_prompt,
        message_history=initial_history or None,
        deps=run_deps,
        **iter_kwargs,
    ) as agent_run:
        node = agent_run.next_node
        while not Agent.is_end_node(node):
            if deps.abort_event.is_set():
                return await stop_with_notice(STOP_USER_ABORT, None)

            if Agent.is_user_prompt_node(node):
                node = await agent_run.next(node)
                continue

            if Agent.is_model_request_node(node):
                pre_stop = check_pre_step_limits(
                    steps=steps,
                    cost_usd=run_cost_usd(deps.usage_collector),
                    elapsed_seconds=elapsed(),
                    limits=limits,
                    aborted=deps.abort_event.is_set(),
                )
                if pre_stop is not None:
                    return await stop_with_notice(pre_stop.stop_reason, pre_stop.notice)

                steered = await inject_steering()
                if steered:
                    if node.request.parts:
                        agent_run.ctx.state.message_history.append(node.request)
                    agent_run.ctx.state.message_history.extend(steered[:-1])
                    node = ModelRequestNode(request=steered[-1])

                step_text_parts: list[str] = []
                step_reasoning_parts: list[str] = []
                usage_before = (
                    agent_run.usage().input_tokens,
                    agent_run.usage().output_tokens,
                    agent_run.usage().cache_read_tokens,
                    agent_run.usage().cache_write_tokens,
                )
                with llm_step_span(
                    step=steps + 1, model=usage_model_name
                ) as step_span:
                    def _on_ttft(ttft_ms: float) -> None:
                        nonlocal first_ttft_recorded
                        record_llm_ttft(ttft_ms, span=step_span)
                        if not first_ttft_recorded:
                            first_ttft_recorded = True
                            record_llm_ttft(ttft_ms, span=outer_span)

                    try:
                        async with asyncio.timeout(remaining_timeout()):
                            await stream_model_text(
                                node,
                                agent_run.ctx,
                                abort_event=deps.abort_event,
                                on_text_start=on_text_start,
                                on_text_delta=(
                                    delta_checkpoint
                                    if on_text_delta is not None
                                    else None
                                ),
                                on_text_end=on_text_end,
                                on_reasoning_start=on_reasoning_start,
                                on_reasoning_delta=(
                                    reasoning_delta_checkpoint
                                    if on_reasoning_delta is not None
                                    else None
                                ),
                                on_reasoning_end=on_reasoning_end,
                                collected=step_text_parts,
                                collected_reasoning=step_reasoning_parts,
                                clock=clock,
                                on_ttft_ms=_on_ttft,
                            )
                            next_node = await agent_run.next(node)
                    except TimeoutError:
                        return await stop_with_notice(
                            STOP_TIMEOUT,
                            TIMEOUT_NOTICE,
                            partial_text="".join(step_text_parts),
                            partial_reasoning="".join(step_reasoning_parts),
                        )
                    except UsageLimitExceeded as exc:
                        delta_record = build_usage_delta_record(
                            agent_name=usage_agent_name,
                            model_name=usage_model_name,
                            before=usage_before,
                            after=agent_run.usage(),
                        )
                        if delta_record is not None:
                            deps.usage_collector.append(delta_record)
                        limit_stop = classify_usage_limit_error(exc)
                        return await stop_with_notice(
                            limit_stop.stop_reason,
                            limit_stop.notice,
                            partial_text="".join(step_text_parts),
                            partial_reasoning="".join(step_reasoning_parts),
                        )

                    response: ModelResponse | None = (
                        next_node.model_response
                        if Agent.is_call_tools_node(next_node)
                        else next(
                            (
                                msg
                                for msg in reversed(agent_run.ctx.state.message_history)
                                if isinstance(msg, ModelResponse)
                            ),
                            None,
                        )
                    )
                    if response is not None:
                        record_llm_cache_read(
                            response.usage.cache_read_tokens, span=step_span
                        )
                raw_response = response
                if response is not None:
                    steps += 1
                    last_step_tokens = response_context_tokens(response)
                    compacted_since_last_step = False
                    deps.usage_collector.append(
                        build_step_call_usage(
                            agent_name=usage_agent_name,
                            model_name=usage_model_name,
                            response=response,
                        )
                    )
                    if response_has_file_parts(response):
                        sanitized_response = await process_response_file_parts(
                            response, deps=deps
                        )
                        history_msgs = agent_run.ctx.state.message_history
                        for idx in range(len(history_msgs) - 1, -1, -1):
                            if history_msgs[idx] is response:
                                history_msgs[idx] = sanitized_response
                                break
                        response = sanitized_response
                    completed_steps.append(response)
                    await persist_now()

                if Agent.is_call_tools_node(next_node):
                    if not next_node.model_response.tool_calls:
                        is_non_image_only = (
                            raw_response is not None
                            and response_is_non_image_file_only(raw_response)
                        )
                        after_validate = (
                            None
                            if is_non_image_only
                            else await agent_run.next(next_node)
                        )
                        if is_non_image_only or Agent.is_end_node(after_validate):
                            if (
                                not deps.abort_event.is_set()
                                and check_pre_step_limits(
                                    steps=steps,
                                    cost_usd=run_cost_usd(deps.usage_collector),
                                    elapsed_seconds=elapsed(),
                                    limits=limits,
                                    aborted=False,
                                )
                                is None
                            ):
                                steered = await inject_steering()
                                if steered:
                                    agent_run.ctx.state.message_history.extend(
                                        steered[:-1]
                                    )
                                    node = ModelRequestNode(request=steered[-1])
                                    continue
                                if (
                                    deps.goal_active
                                    and not deps.goal_verified
                                    and consecutive_goal_nudges
                                    < MAX_GOAL_NUDGES_PER_SEGMENT
                                ):
                                    consecutive_goal_nudges += 1
                                    nudge_request = ModelRequest(
                                        parts=[
                                            UserPromptPart(content=GOAL_CONTINUE_NUDGE)
                                        ]
                                    )
                                    completed_steps.append(nudge_request)
                                    await persist_now()
                                    node = ModelRequestNode(request=nudge_request)
                                    continue
                            decision = decide_next_step(
                                StepState(
                                    steps=steps,
                                    cost_usd=run_cost_usd(deps.usage_collector),
                                    elapsed_seconds=elapsed(),
                                    has_tool_calls=False,
                                    aborted=deps.abort_event.is_set(),
                                ),
                                limits,
                            )
                            deps.new_messages[:] = [prompt_request, *completed_steps]
                            final_output = (
                                agent_run.result.output
                                if agent_run.result is not None
                                and isinstance(agent_run.result.output, str)
                                else collect_response_text(completed_steps)
                            )
                            stop_reason = (
                                decision.stop_reason
                                if isinstance(decision, StopRun)
                                else STOP_END_TURN
                            )
                            return StepLoopResult(
                                status=RUN_ABORTED
                                if stop_reason == STOP_USER_ABORT
                                else RUN_COMPLETED,
                                stop_reason=stop_reason,
                                messages=list(completed_steps),
                                output=final_output,
                            )
                        if Agent.is_model_request_node(after_validate):
                            completed_steps.append(after_validate.request)
                            await persist_now()
                            decision = decide_next_step(
                                StepState(
                                    steps=steps,
                                    cost_usd=run_cost_usd(deps.usage_collector),
                                    elapsed_seconds=elapsed(),
                                    has_tool_calls=True,
                                    aborted=deps.abort_event.is_set(),
                                ),
                                limits,
                            )
                            if isinstance(decision, StopRun):
                                return await stop_with_notice(
                                    decision.stop_reason, decision.notice
                                )
                        node = after_validate
                        continue

                    consecutive_goal_nudges = 0
                    hard_stop = check_tool_execution_limits(
                        cost_usd=run_cost_usd(deps.usage_collector),
                        elapsed_seconds=elapsed(),
                        limits=limits,
                        aborted=deps.abort_event.is_set(),
                        doom_loop=repeats_identical_tool_call(completed_steps),
                    )
                    if hard_stop is not None:
                        if hard_stop.stop_reason != STOP_USER_ABORT:
                            skipped = skipped_tool_request(
                                next_node.model_response,
                                deps.tool_calls_collector,
                                reason=hard_stop.stop_reason,
                            )
                            if skipped is not None:
                                completed_steps.append(skipped)
                                await persist_now()
                        return await stop_with_notice(
                            hard_stop.stop_reason, hard_stop.notice
                        )

                    node = next_node
                    continue

                if Agent.is_model_request_node(next_node):
                    completed_steps.append(next_node.request)
                    await persist_now()
                node = next_node
                continue

            if Agent.is_call_tools_node(node):
                history_len_before = len(agent_run.ctx.state.message_history)
                try:
                    async with asyncio.timeout(remaining_timeout()):
                        await stream_tool_events(
                            node,
                            agent_run.ctx,
                            deps.event_queue,
                            deps.tool_calls_collector,
                        )
                        next_node = await agent_run.next(node)
                except TimeoutError:
                    skipped = skipped_tool_request(
                        node.model_response,
                        deps.tool_calls_collector,
                        reason=STOP_TIMEOUT,
                    )
                    if skipped is not None:
                        bounded_skipped, _ = await spill_and_bound_tool_outputs(
                            skipped,
                            max_chars=deps.tool_output_max_chars,
                            chat_id=deps.thread_id,
                            user_id=deps.resource_id,
                            incognito=deps.incognito,
                            buffer=spill_buffer,
                            persist_timeout_seconds=2.0,
                        )
                        completed_steps.append(bounded_skipped)
                        await persist_now()
                    return await stop_with_notice(STOP_TIMEOUT, TIMEOUT_NOTICE)
                except UnexpectedModelBehavior:
                    logger.warning(
                        "Tool retries exhausted for run_id=%s",
                        deps.run_id,
                        exc_info=True,
                    )
                    skipped = skipped_tool_request(
                        node.model_response,
                        deps.tool_calls_collector,
                        reason=STOP_ERROR,
                    )
                    if skipped is not None:
                        bounded_skipped, _ = await spill_and_bound_tool_outputs(
                            skipped,
                            max_chars=deps.tool_output_max_chars,
                            chat_id=deps.thread_id,
                            user_id=deps.resource_id,
                            incognito=deps.incognito,
                            buffer=spill_buffer,
                        )
                        completed_steps.append(bounded_skipped)
                        await persist_now()
                    return await stop_with_notice(STOP_ERROR, TOOL_FAILURES_NOTICE)

                if Agent.is_end_node(next_node):
                    end_output = getattr(next_node.data, "output", None)
                    if isinstance(end_output, DeferredToolRequests):
                        history_after = agent_run.ctx.state.message_history
                        if len(history_after) > history_len_before and isinstance(
                            history_after[-1], ModelRequest
                        ):
                            bounded_request, truncated_count = (
                                await spill_and_bound_tool_outputs(
                                    history_after[-1],
                                    max_chars=deps.tool_output_max_chars,
                                    chat_id=deps.thread_id,
                                    user_id=deps.resource_id,
                                    incognito=deps.incognito,
                                    buffer=spill_buffer,
                                )
                            )
                            if truncated_count:
                                history_after[-1] = bounded_request
                            completed_steps.append(history_after[-1])
                            await persist_now()
                        pending_requests = extract_pending_requests(end_output)
                        decision = decide_next_step(
                            StepState(
                                steps=steps,
                                cost_usd=run_cost_usd(deps.usage_collector),
                                elapsed_seconds=elapsed(),
                                has_tool_calls=True,
                                aborted=deps.abort_event.is_set(),
                                pending_requests=pending_requests,
                            ),
                            limits,
                        )
                        if isinstance(decision, StopRun):
                            return await stop_with_notice(
                                decision.stop_reason, decision.notice
                            )
                        if isinstance(decision, WaitForUser):
                            deps.new_messages[:] = [prompt_request, *completed_steps]
                            return StepLoopResult(
                                status=RUN_WAITING_INPUT,
                                stop_reason=None,
                                messages=list(completed_steps),
                                pending_requests=decision.requests,
                            )

                if Agent.is_model_request_node(next_node):
                    await deps.faults.checkpoint(AFTER_TOOL_BEFORE_STORE, deps.run_id)
                    bounded_request, truncated_count = (
                        await spill_and_bound_tool_outputs(
                            next_node.request,
                            max_chars=deps.tool_output_max_chars,
                            chat_id=deps.thread_id,
                            user_id=deps.resource_id,
                            incognito=deps.incognito,
                            buffer=spill_buffer,
                        )
                    )
                    if truncated_count:
                        next_node = ModelRequestNode(request=bounded_request)
                        logger.info(
                            "Truncated %d oversized tool output(s) for run_id=%s",
                            truncated_count,
                            deps.run_id,
                        )
                    completed_steps.append(next_node.request)
                    await persist_now()
                    if deferred_trailing_user_requests:
                        if next_node.request.parts:
                            agent_run.ctx.state.message_history.append(
                                next_node.request
                            )
                        agent_run.ctx.state.message_history.extend(
                            deferred_trailing_user_requests[:-1]
                        )
                        next_node = ModelRequestNode(
                            request=deferred_trailing_user_requests[-1]
                        )
                        deferred_trailing_user_requests = []

                    full_context = [
                        *agent_run.ctx.state.message_history,
                        next_node.request,
                    ]
                    over_threshold, projected_tokens = needs_context_management(
                        last_step_tokens=last_step_tokens,
                        pending_request_tokens=estimate_message_tokens(
                            next_node.request
                        ),
                        estimated_history_tokens=estimate_messages_tokens(full_context),
                        context_length=context_length,
                        max_context_tokens=deps.max_context_tokens,
                    )
                    needs_compaction = False
                    if over_threshold:
                        pruned = prune_tool_outputs(
                            full_context,
                            protect_tokens=protect_tokens,
                            protect_last_request=True,
                            on_prune=on_tool_pruned,
                        )
                        if pruned.pruned_count:
                            agent_run.ctx.state.message_history[:] = pruned.messages[
                                :-1
                            ]
                            next_node = ModelRequestNode(request=pruned.messages[-1])
                            projected_tokens = max(
                                0, projected_tokens - pruned.tokens_saved
                            )
                            last_step_tokens = max(
                                0, last_step_tokens - pruned.tokens_saved
                            )
                            logger.info(
                                "Pruned %d old tool output(s) (~%d tokens) for run_id=%s",
                                pruned.pruned_count,
                                pruned.tokens_saved,
                                deps.run_id,
                            )
                        if (
                            projected_tokens >= threshold
                            and not compacted_since_last_step
                        ):
                            needs_compaction = True

                    decision = decide_next_step(
                        StepState(
                            steps=steps,
                            cost_usd=run_cost_usd(deps.usage_collector),
                            elapsed_seconds=elapsed(),
                            has_tool_calls=True,
                            aborted=deps.abort_event.is_set(),
                            needs_compaction=needs_compaction,
                        ),
                        limits,
                    )
                    if isinstance(decision, StopRun):
                        return await stop_with_notice(
                            decision.stop_reason, decision.notice
                        )
                    if isinstance(decision, WaitForUser):
                        deps.new_messages[:] = [prompt_request, *completed_steps]
                        return StepLoopResult(
                            status=RUN_WAITING_INPUT,
                            stop_reason=None,
                            messages=list(completed_steps),
                            pending_requests=decision.requests,
                        )
                    if isinstance(decision, CompactContext):
                        try:
                            summary_msg = await run_compaction(
                                [
                                    *agent_run.ctx.state.message_history,
                                    next_node.request,
                                ],
                                pre_flight=False,
                                continuation=True,
                            )
                        except TimeoutError:
                            return await stop_with_notice(STOP_TIMEOUT, TIMEOUT_NOTICE)
                        if summary_msg is not None:
                            agent_run.ctx.state.message_history[:] = []
                            next_node = ModelRequestNode(request=summary_msg)
                            last_step_tokens = 0
                            compacted_since_last_step = True
                node = next_node
                continue

            node = await agent_run.next(node)

        deps.new_messages[:] = [prompt_request, *completed_steps]
        final_output = (
            agent_run.result.output
            if agent_run.result is not None and isinstance(agent_run.result.output, str)
            else collect_response_text(completed_steps)
        )
        return StepLoopResult(
            status=RUN_COMPLETED,
            stop_reason=STOP_END_TURN,
            messages=list(completed_steps),
            output=final_output,
        )
