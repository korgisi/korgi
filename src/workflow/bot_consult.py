"""In-turn bot consultation (`run_bot_consult`) driven by the production step
loop and the generalized `ChildRunLifecycle`.

Runs a target Korgi bot in an isolated context with its own persona, isolated
`bot_memory`, `default_model_id`, bot-scoped `memory` and `search_chats` tools,
`list_bots`/`ask_bot`, `ask_parent` (instead of `question`), and borrowed MCP
toolsets. Persists a `chat_run` (`trigger="bot_consult"`, `bot_id=target.id`)
and streams live `data-bot-call` status cards.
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

from pydantic_ai import Agent, DeferredToolRequests, RunContext

from src.core.chat_model import (
    default_chat_model,
    openrouter_model_settings,
    to_openrouter_model,
)
from src.core.run_limits import default_child_run_limits
from src.deps import RunDeps
from src.domain.bot.repository import BotRepository
from src.domain.chat.repository import ChatRepository
from src.domain.chat_run.models import (
    RUN_ABORTED,
    RUN_COMPLETED,
    RUN_FAILED,
    RUN_INTERRUPTED,
    RUN_WAITING_INPUT,
    STOP_END_TURN,
    STOP_ERROR,
    STOP_USER_ABORT,
    TRIGGER_BOT_CONSULT,
)
from src.domain.user_memory.repository import UserMemoryRepository
from src.tools.artifact import artifact_create, artifact_read, artifact_update
from src.tools.bots import AskBotResult, ask_bot, list_bots, next_bot_call_chain
from src.tools.calculator import calculate
from src.tools.clock import get_current_datetime
from src.tools.generic_http_fetch import generic_http_fetch
from src.tools.mcp import mcp_call_tool, mcp_search_tools
from src.tools.memory import memory
from src.tools.read_tool_output import read_tool_output
from src.tools.retrieve_attachment import retrieve_attachment
from src.tools.search_chats import search_chats
from src.tools.task import ask_parent
from src.workflow import prompts
from src.workflow.agents import (
    _context_instructions,
    _current_datetime_with_timezone_prompt,
    _mcp_directory_instructions,
    hide_incognito_tools,
)
from src.workflow.context import build_chat_instructions
from src.workflow.loop import run_step_loop
from src.workflow.state import WorkflowDeps
from src.workflow.step_decision import StepLoopResult
from src.workflow.streaming import collect_response_text
from src.workflow.subagent_lifecycle import (
    PERSIST_FINALIZE_ERROR,
    ChildRunLifecycle,
    extract_questions,
    partial_answer_without_notice,
)
from src.workflow.subagent_profiles import ChildRunReport, filter_child_toolsets
from src.workflow.tool_errors import ToolErrorRepair

logger = logging.getLogger(__name__)

BOT_CONSULT_TOOLS: tuple[Callable[..., Any], ...] = (
    calculate,
    get_current_datetime,
    generic_http_fetch,
    read_tool_output,
    retrieve_attachment,
    memory,
    search_chats,
    artifact_create,
    artifact_update,
    artifact_read,
    list_bots,
    ask_bot,
    ask_parent,
    mcp_search_tools,
    mcp_call_tool,
)

_bot_consult_agent_singleton: Agent[RunDeps, str | DeferredToolRequests] | None = None


def bot_consult_agent() -> Agent[RunDeps, str | DeferredToolRequests]:
    """Lazily-instantiated singleton pydantic-ai Agent for `ask_bot` runs."""
    global _bot_consult_agent_singleton
    if _bot_consult_agent_singleton is None:
        agent: Agent[RunDeps, str | DeferredToolRequests] = Agent(
            default_chat_model(),
            name="bot_consult",
            retries=3,
            output_retries=3,
            deps_type=RunDeps,
            output_type=[str, DeferredToolRequests],
            tools=list(BOT_CONSULT_TOOLS),
            prepare_tools=hide_incognito_tools,
            defer_model_check=True,
            capabilities=[ToolErrorRepair()],
            instructions=prompts.BOT_CONSULT,
            model_settings=openrouter_model_settings(
                parallel_tool_calls=True,
                cache_control=True,
            ),
        )
        agent.instructions(_current_datetime_with_timezone_prompt)
        agent.instructions(_context_instructions)
        agent.instructions(_mcp_directory_instructions)
        _bot_consult_agent_singleton = agent
    return _bot_consult_agent_singleton


async def _finalize_persist_failure(
    lifecycle: ChildRunLifecycle,
    *,
    messages: list[Any],
    answer: str | None,
    questions: list[dict[str, Any]] | None = None,
) -> AskBotResult:
    await lifecycle.emit_status("failed", STOP_ERROR, answer=answer)
    lifecycle.report(
        status="failed",
        stop_reason=STOP_ERROR,
        messages=messages,
        questions=questions or (),
        error=PERSIST_FINALIZE_ERROR,
        answer=answer,
    )
    return AskBotResult(
        success=False,
        run_id=lifecycle.child_run_id,
        bot_id=lifecycle.bot_id,
        bot_name=lifecycle.bot_name or "",
        status="failed",
        stop_reason=STOP_ERROR,
        answer=answer,
        questions=questions,
        error=PERSIST_FINALIZE_ERROR,
        error_code="persist_finalize_failed",
    )


async def run_bot_consult(
    ctx: RunContext[RunDeps],
    *,
    bot_name: str,
    prompt: str,
    agent_factory: Callable[[], Agent[RunDeps, str | DeferredToolRequests]]
    | None = None,
    model_override: Any = None,
    on_child_finished: Callable[[ChildRunReport], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> AskBotResult:
    """Resolve `bot_name` live, validate call guards, execute the bot in an
    isolated `run_step_loop`, persist a `bot_consult` child `chat_run`, and
    stream `data-bot-call` updates."""
    parent_deps = ctx.deps
    user_id = parent_deps.resource_id
    cleaned_name = bot_name.strip()
    if not user_id:
        return AskBotResult(
            success=False,
            bot_name=cleaned_name,
            status="failed",
            error_code="missing_user_id",
            error="Missing user id.",
        )
    if not cleaned_name:
        return AskBotResult(
            success=False,
            bot_name=bot_name,
            status="failed",
            error_code="bot_name_required",
            error="Provide a non-empty bot_name. Call list_bots to see available bots.",
        )

    target_bot = await BotRepository.get_by_name(user_id, cleaned_name)
    if target_bot is None:
        return AskBotResult(
            success=False,
            bot_name=cleaned_name,
            status="failed",
            error_code="bot_not_found",
            error=(
                f"No bot named '{cleaned_name}' was found. "
                "Call list_bots to discover the available bots and their exact names."
            ),
        )

    next_chain, guard_code, guard_error = next_bot_call_chain(
        caller_bot_id=parent_deps.bot_id,
        call_chain=parent_deps.bot_call_chain,
        target_bot_id=target_bot.id,
    )
    if next_chain is None:
        return AskBotResult(
            success=False,
            bot_id=target_bot.id,
            bot_name=target_bot.name,
            status="failed",
            error_code=guard_code,
            error=guard_error,
        )

    parent_run_id = parent_deps.run_id
    child_run_id = str(uuid.uuid4())
    abort_event = parent_deps.abort_event or asyncio.Event()
    limits = parent_deps.child_limits or default_child_run_limits()
    preferred_model = (target_bot.default_model_id or "").strip()
    model_name = (
        to_openrouter_model(preferred_model)
        if preferred_model
        else (parent_deps.chat_model or default_chat_model())
    )
    started_at = datetime.now(UTC).replace(tzinfo=None)

    if abort_event.is_set():
        return AskBotResult(
            success=False,
            run_id=child_run_id,
            bot_id=target_bot.id,
            bot_name=target_bot.name,
            status="aborted",
            stop_reason=STOP_USER_ABORT,
            error_code="aborted",
            error="Bot consultation was aborted.",
        )

    bot_memories: list[Any] = []
    if not parent_deps.incognito:
        try:
            bot_memories = await UserMemoryRepository.list_for_user(
                user_id, bot_id=target_bot.id
            )
        except Exception:
            logger.warning(
                "Failed to load bot memory for consult bot_id=%s user_id=%s child_run_id=%s",
                target_bot.id,
                user_id,
                child_run_id,
                exc_info=True,
            )

    context_instructions = build_chat_instructions(
        persona=target_bot.persona,
        memories=bot_memories,
        bot_name=target_bot.name,
    )

    stream_queue = parent_deps.stream_event_queue or parent_deps.event_queue
    usage: list[dict[str, Any]] = []
    tool_calls: dict[str, dict[str, Any]] = {}
    final_text: list[str] = []
    lifecycle = ChildRunLifecycle(
        child_run_id=child_run_id,
        parent_run_id=parent_run_id,
        thread_id=parent_deps.thread_id,
        user_id=user_id,
        agent_type=None,
        description=prompt[:160],
        model_name=model_name,
        started_at=started_at,
        should_persist=bool(parent_deps.persist_child_runs and parent_run_id),
        event_queue=stream_queue,
        usage=usage,
        on_child_finished=on_child_finished,
        bot_id=target_bot.id,
        bot_name=target_bot.name,
        bot_avatar=target_bot.avatar,
        prompt=prompt,
        trigger=TRIGGER_BOT_CONSULT,
    )

    start_err = await lifecycle.start()
    if start_err is not None:
        return AskBotResult(
            success=False,
            run_id=child_run_id,
            bot_id=target_bot.id,
            bot_name=target_bot.name,
            status="failed",
            stop_reason=STOP_ERROR,
            error_code="start_failed",
            error=f"Failed to start bot consultation: {type(start_err).__name__}",
        )

    lifecycle.mark_active()
    try:
        consult_trusted: set[str] = set(
            getattr(target_bot, "approved_mcp_server_ids", None) or ()
        )
        if (
            parent_deps.persist_child_runs
            and parent_deps.thread_id
            and not parent_deps.incognito
        ):
            try:
                chat_row = await ChatRepository.get_chat(parent_deps.thread_id)
                if chat_row is not None:
                    consult_trusted.update(
                        getattr(chat_row, "approved_mcp_server_ids", None) or ()
                    )
            except Exception:
                logger.warning(
                    "Failed to load chat MCP trust for consult thread_id=%s child_run_id=%s",
                    parent_deps.thread_id,
                    child_run_id,
                    exc_info=True,
                )
        child_toolsets = filter_child_toolsets(parent_deps.toolsets, "all")
        child_mcp_registry = parent_deps.mcp_registry
        child_deps = WorkflowDeps(
            event_queue=asyncio.Queue(),
            abort_event=abort_event,
            thread_id=parent_deps.thread_id,
            resource_id=user_id,
            prompt=prompt,
            context_instructions=context_instructions,
            final_text_collector=final_text,
            tool_calls_collector=tool_calls,
            usage_collector=usage,
            timezone=parent_deps.timezone,
            message_history=[],
            new_messages=[],
            incognito=parent_deps.incognito,
            bot_id=target_bot.id,
            bot_name=target_bot.name,
            run_id=child_run_id,
            chat_model=model_name,
            retrieval_model=parent_deps.retrieval_model,
            persist_steps=lifecycle.persist_usage if lifecycle.started_in_db else None,
            persist_compaction=None,
            drain_steering=None,
            limits=limits,
            child_limits=limits,
            persist_child_runs=parent_deps.persist_child_runs,
            is_child_run=True,
            goal_id=parent_deps.goal_id,
            trigger=parent_deps.trigger,
            subagent_runner=parent_deps.subagent_runner,
            bot_call_chain=next_chain,
            stream_event_queue=stream_queue,
            bot_consult_runner=parent_deps.bot_consult_runner,
            toolsets=child_toolsets,
            mcp_registry=child_mcp_registry,
            trusted_mcp_server_ids=frozenset(consult_trusted),
            data_parts_collector=parent_deps.data_parts_collector,
        )

        resolve_agent = agent_factory or bot_consult_agent
        agent = resolve_agent()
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
                usage_agent_name=f"bot_consult:{target_bot.id}",
                usage_model_name=model_name,
                on_text_start=None,
                on_text_delta=None,
                on_text_end=None,
                clock=clock,
            )

        if result.status == RUN_WAITING_INPUT:
            questions = extract_questions(result.pending_requests)
            permission_tools = [
                req.tool_name
                for req in result.pending_requests
                if getattr(req, "kind", None) == "permission" and req.tool_name
            ]
            if permission_tools and not questions:
                perm_msg = (
                    "Consulted bot paused because tool approval is required at "
                    f"the top level for: {', '.join(permission_tools)}."
                )
                await lifecycle.finish(
                    status=RUN_FAILED,
                    stop_reason=STOP_ERROR,
                    error=perm_msg,
                )
                await lifecycle.emit_status("failed", STOP_ERROR, error=perm_msg)
                lifecycle.report(
                    status="failed",
                    stop_reason=STOP_ERROR,
                    messages=result.messages,
                    error=perm_msg,
                )
                return AskBotResult(
                    success=False,
                    run_id=child_run_id,
                    bot_id=target_bot.id,
                    bot_name=target_bot.name,
                    status="failed",
                    stop_reason=STOP_ERROR,
                    error_code="permission_required",
                    error=perm_msg,
                )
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
            await lifecycle.emit_status("needs_input", STOP_END_TURN, answer=partial)
            lifecycle.report(
                status="needs_input",
                stop_reason=STOP_END_TURN,
                messages=result.messages,
                questions=questions,
                answer=partial,
            )
            return AskBotResult(
                success=True,
                run_id=child_run_id,
                bot_id=target_bot.id,
                bot_name=target_bot.name,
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
            return AskBotResult(
                success=False,
                run_id=child_run_id,
                bot_id=target_bot.id,
                bot_name=target_bot.name,
                status="aborted",
                stop_reason=STOP_USER_ABORT,
                error_code="aborted",
                error="Bot consultation was aborted.",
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

        if stop_reason == STOP_END_TURN:
            answer = (
                result.output.strip() or collect_response_text(result.messages).strip()
            )
            await lifecycle.emit_status("completed", STOP_END_TURN, answer=answer)
            lifecycle.report(
                status="completed",
                stop_reason=STOP_END_TURN,
                messages=result.messages,
                answer=answer,
            )
            return AskBotResult(
                success=True,
                run_id=child_run_id,
                bot_id=target_bot.id,
                bot_name=target_bot.name,
                status="completed",
                stop_reason=STOP_END_TURN,
                answer=answer,
            )

        partial = partial_answer_without_notice(result.messages)
        error_msg = f"Bot consultation stopped before finishing ({stop_reason})."
        await lifecycle.emit_status("completed", stop_reason, answer=partial)
        lifecycle.report(
            status="completed",
            stop_reason=stop_reason,
            messages=result.messages,
            error=error_msg,
            answer=partial,
        )
        return AskBotResult(
            success=False,
            run_id=child_run_id,
            bot_id=target_bot.id,
            bot_name=target_bot.name,
            status="completed",
            stop_reason=stop_reason,
            answer=partial,
            error=error_msg,
            error_code=stop_reason,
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
                error="Bot consultation was interrupted",
                allow_sleep=False,
            )
            await lifecycle.emit_status("interrupted", None, bounded=True)
            lifecycle.report(
                status="interrupted",
                stop_reason=None,
                error="Bot consultation was interrupted",
            )
        raise
    except Exception as exc:
        error_text = f"{type(exc).__name__}: {exc}"[:1000]
        logger.warning(
            "Bot consultation failed child_run_id=%s parent_run_id=%s bot_id=%s: %s",
            child_run_id,
            parent_run_id,
            target_bot.id,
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
        return AskBotResult(
            success=False,
            run_id=child_run_id,
            bot_id=target_bot.id,
            bot_name=target_bot.name,
            status="failed",
            stop_reason=STOP_ERROR,
            error=error_text[:500],
            error_code="consult_failed",
        )
    finally:
        lifecycle.release_active()
