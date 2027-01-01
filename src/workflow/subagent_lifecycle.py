"""Lifecycle helpers for sub-agent child runs: active tracking, DB persistence
with bounded retry/recovery, SSE status emission, and answer/question extraction."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelResponse

from src.domain.chat_run.models import (
    RUN_FAILED,
    STOP_ERROR,
    TRIGGER_BOT_CONSULT,
    TRIGGER_SUBAGENT,
    RunStart,
)
from src.domain.chat_run.repository import ChatRunRepository
from src.workflow.events import (
    emit_bot_call,
    emit_subagent_status,
)
from src.workflow.run_record import run_cost_usd
from src.workflow.step_decision import (
    DOOM_LOOP_NOTICE,
    MAX_COST_NOTICE,
    MAX_STEPS_NOTICE,
    TIMEOUT_NOTICE,
    TOOL_FAILURES_NOTICE,
    PendingToolRequest,
)
from src.workflow.streaming import collect_response_text
from src.workflow.subagent_profiles import ChildRunReport

logger = logging.getLogger(__name__)

_LIMIT_NOTICES = frozenset(
    {
        MAX_STEPS_NOTICE,
        MAX_COST_NOTICE,
        TIMEOUT_NOTICE,
        DOOM_LOOP_NOTICE,
        TOOL_FAILURES_NOTICE,
    }
)

# Child run ids currently executing (or finalizing) in this process (for run inspector `active`).
_active_child_run_ids: set[str] = set()
# Bounded background finalization tasks kept referenced until completion.
_pending_finalizations: set[asyncio.Task[None]] = set()

_FINISH_INLINE_ATTEMPTS = 3
_FINISH_INLINE_BACKOFF_SECONDS = 0.05
_FINISH_RECOVERY_ATTEMPTS = 5
_FINISH_RECOVERY_BACKOFF_SECONDS = 0.5
_CANCEL_EMIT_TIMEOUT_SECONDS = 1.0

PERSIST_FINALIZE_ERROR = (
    "Sub-agent finished but its run record could not be finalized."
)


def is_child_run_active(run_id: str) -> bool:
    """Whether `run_id` is a child sub-agent run currently executing in-process."""
    return run_id in _active_child_run_ids


def extract_questions(
    pending_requests: Sequence[PendingToolRequest],
) -> list[dict[str, Any]]:
    """Extract structured question payloads from deferred `ask_parent` requests."""
    questions: list[dict[str, Any]] = []
    for req in pending_requests:
        raw_questions = req.payload.get("questions")
        if isinstance(raw_questions, list):
            for item in raw_questions:
                if isinstance(item, dict):
                    questions.append(dict(item))
        elif isinstance(req.payload.get("question"), str):
            questions.append(dict(req.payload))
    return questions


def partial_answer_without_notice(messages: Sequence[ModelMessage]) -> str | None:
    """Return model text produced before a synthetic limit-stop notice, if any."""
    trimmed = list(messages)
    if trimmed and isinstance(trimmed[-1], ModelResponse):
        last_text = collect_response_text([trimmed[-1]]).strip()
        if any(last_text.endswith(notice) for notice in _LIMIT_NOTICES):
            trimmed.pop()
    text = collect_response_text(trimmed).strip()
    return text or None


def schedule_child_finalization_recovery(
    *,
    child_run_id: str,
    status: str,
    stop_reason: str | None,
    error: str | None,
    usage: list[dict[str, Any]],
) -> None:
    """Retry persisting a child run's terminal state in the background after
    inline attempts failed, keeping `child_run_id` marked active until it
    commits or retries are exhausted."""

    async def _recover() -> None:
        try:
            for attempt in range(1, _FINISH_RECOVERY_ATTEMPTS + 1):
                await asyncio.sleep(_FINISH_RECOVERY_BACKOFF_SECONDS * attempt)
                try:
                    await ChatRunRepository.finish_child(
                        child_run_id,
                        status=status,
                        stop_reason=stop_reason,
                        error=error,
                        usage=list(usage),
                        provider_cost_usd=run_cost_usd(usage),
                    )
                    logger.info(
                        "Recovered child run finalization child_run_id=%s status=%s attempt=%d",
                        child_run_id,
                        status,
                        attempt,
                    )
                    return
                except Exception:
                    logger.warning(
                        "Background finalization retry %d/%d failed for child_run_id=%s",
                        attempt,
                        _FINISH_RECOVERY_ATTEMPTS,
                        child_run_id,
                        exc_info=True,
                    )
            logger.error(
                "Exhausted background finalization retries for child_run_id=%s status=%s",
                child_run_id,
                status,
            )
        finally:
            _active_child_run_ids.discard(child_run_id)

    task = asyncio.create_task(
        _recover(), name=f"subagent-finalize:{child_run_id}"
    )
    _pending_finalizations.add(task)
    task.add_done_callback(_pending_finalizations.discard)


class ChildRunLifecycle:
    """Manages DB persistence, active state, SSE status events, and observer
    reporting for a single child run (`task` sub-agent or `ask_bot` consult)."""

    def __init__(
        self,
        *,
        child_run_id: str,
        parent_run_id: str | None,
        thread_id: str,
        user_id: str | None,
        agent_type: str | None,
        description: str,
        model_name: str,
        started_at: datetime,
        should_persist: bool,
        event_queue: asyncio.Queue[str | None] | None,
        usage: list[dict[str, Any]],
        on_child_finished: Callable[[ChildRunReport], None] | None = None,
        bot_id: str | None = None,
        bot_name: str | None = None,
        bot_avatar: str | None = None,
        prompt: str | None = None,
        trigger: str = TRIGGER_SUBAGENT,
        resuming_in_db: bool = False,
    ) -> None:
        self.child_run_id = child_run_id
        self.parent_run_id = parent_run_id
        self.thread_id = thread_id
        self.user_id = user_id
        self.agent_type = agent_type
        self.description = description
        self.model_name = model_name
        self.started_at = started_at
        self.should_persist = should_persist
        self.event_queue = event_queue
        self.usage = usage
        self.on_child_finished = on_child_finished
        self.bot_id = bot_id
        self.bot_name = bot_name
        self.bot_avatar = bot_avatar
        self.prompt = prompt
        self.trigger = trigger
        self.resuming_in_db = resuming_in_db
        self.started_in_db = False
        self.recovery_scheduled = False

    async def start(self) -> Exception | None:
        """Persist the initial `running` child row (or resume an existing
        `waiting_input` child row) when DB persistence is enabled."""
        if not self.should_persist:
            return None
        if self.resuming_in_db:
            try:
                resumed = await ChatRunRepository.resume_child(self.child_run_id)
                if not resumed:
                    logger.warning(
                        "Cannot resume child run not in waiting_input child_run_id=%s parent_run_id=%s",
                        self.child_run_id,
                        self.parent_run_id,
                    )
                    return RuntimeError(
                        f"Child run {self.child_run_id} is not waiting for input"
                    )
                self.started_in_db = True
                return None
            except Exception as exc:
                logger.exception(
                    "Failed to resume child run child_run_id=%s parent_run_id=%s",
                    self.child_run_id,
                    self.parent_run_id,
                )
                return exc
        try:
            await ChatRunRepository.start(
                RunStart(
                    id=self.child_run_id,
                    chat_id=self.thread_id,
                    user_id=self.user_id,
                    bot_id=self.bot_id,
                    parent_run_id=self.parent_run_id,
                    agent_type=self.agent_type,
                    description=self.description,
                    model=self.model_name,
                    started_at=self.started_at,
                    trigger=self.trigger,
                )
            )
            self.started_in_db = True
            return None
        except Exception as exc:
            logger.exception(
                "Failed to start child run child_run_id=%s parent_run_id=%s",
                self.child_run_id,
                self.parent_run_id,
            )
            return exc

    def mark_active(self) -> None:
        _active_child_run_ids.add(self.child_run_id)

    def release_active(self) -> None:
        if not self.recovery_scheduled:
            _active_child_run_ids.discard(self.child_run_id)

    async def persist_usage(self, _messages: list[Any]) -> None:
        if not self.started_in_db or not self.usage:
            return
        try:
            await ChatRunRepository.save_child_usage(
                self.child_run_id,
                usage=list(self.usage),
                provider_cost_usd=run_cost_usd(self.usage),
            )
        except Exception:
            logger.exception(
                "Failed to persist incremental usage for child_run_id=%s",
                self.child_run_id,
            )

    async def pause(self) -> bool:
        """Transition a persisted child run to `waiting_input` while its
        bubbled MCP approval waits on the parent run. On persistent failure,
        finalizes the child row as `failed` so it never remains stuck in `running`."""
        if not self.started_in_db:
            return True
        for attempt in range(1, _FINISH_INLINE_ATTEMPTS + 1):
            try:
                paused = await ChatRunRepository.pause_child(
                    self.child_run_id,
                    usage=list(self.usage),
                    provider_cost_usd=run_cost_usd(self.usage),
                )
                if paused:
                    return True
                logger.warning(
                    "Child run could not transition to waiting_input (not running) child_run_id=%s",
                    self.child_run_id,
                )
                break
            except Exception:
                logger.warning(
                    "Failed to mark child run waiting_input child_run_id=%s (attempt %d/%d)",
                    self.child_run_id,
                    attempt,
                    _FINISH_INLINE_ATTEMPTS,
                    exc_info=True,
                )
                if attempt < _FINISH_INLINE_ATTEMPTS:
                    await asyncio.sleep(_FINISH_INLINE_BACKOFF_SECONDS * attempt)
        await self.finish(
            status=RUN_FAILED,
            stop_reason=STOP_ERROR,
            error=PERSIST_FINALIZE_ERROR,
        )
        return False

    async def finish(
        self,
        *,
        status: str,
        stop_reason: str | None,
        error: str | None = None,
        allow_sleep: bool = True,
        recovery_status: str | None = None,
        recovery_stop_reason: str | None = None,
        recovery_error: str | None = None,
    ) -> bool:
        """Finalize the child `chat_run` row with bounded inline retries and
        background recovery fallback (including if cancelled mid-retry)."""
        if not self.started_in_db:
            return True
        attempts = _FINISH_INLINE_ATTEMPTS if allow_sleep else 1
        rec_status = recovery_status if recovery_status is not None else status
        rec_stop_reason = (
            recovery_stop_reason if recovery_status is not None else stop_reason
        )
        rec_error = recovery_error if recovery_status is not None else error
        try:
            for attempt in range(1, attempts + 1):
                try:
                    await ChatRunRepository.finish_child(
                        self.child_run_id,
                        status=status,
                        stop_reason=stop_reason,
                        error=error,
                        usage=list(self.usage),
                        provider_cost_usd=run_cost_usd(self.usage),
                    )
                    return True
                except Exception:
                    logger.warning(
                        "Failed to finalize child run child_run_id=%s status=%s (attempt %d/%d)",
                        self.child_run_id,
                        status,
                        attempt,
                        attempts,
                        exc_info=True,
                    )
                    if allow_sleep and attempt < attempts:
                        await asyncio.sleep(_FINISH_INLINE_BACKOFF_SECONDS * attempt)
        except asyncio.CancelledError:
            schedule_child_finalization_recovery(
                child_run_id=self.child_run_id,
                status=rec_status,
                stop_reason=rec_stop_reason,
                error=rec_error,
                usage=list(self.usage),
            )
            self.recovery_scheduled = True
            raise
        schedule_child_finalization_recovery(
            child_run_id=self.child_run_id,
            status=rec_status,
            stop_reason=rec_stop_reason,
            error=rec_error,
            usage=list(self.usage),
        )
        self.recovery_scheduled = True
        return False

    async def emit_status(
        self,
        status: str,
        stop_reason: str | None = None,
        *,
        answer: str | None = None,
        bounded: bool = False,
    ) -> None:
        if self.event_queue is None:
            return
        if self.trigger == TRIGGER_BOT_CONSULT and self.bot_id is not None:
            coro = emit_bot_call(
                self.event_queue,
                run_id=self.child_run_id,
                parent_run_id=self.parent_run_id,
                bot_id=self.bot_id,
                bot_name=self.bot_name or "",
                bot_avatar=self.bot_avatar,
                prompt=self.prompt if self.prompt is not None else self.description,
                status=status,
                answer=answer,
                stop_reason=stop_reason,
            )
        else:
            coro = emit_subagent_status(
                self.event_queue,
                run_id=self.child_run_id,
                parent_run_id=self.parent_run_id,
                agent_type=self.agent_type or "",
                description=self.description,
                status=status,
                stop_reason=stop_reason,
            )
        if bounded:
            with contextlib.suppress(TimeoutError, Exception):
                await asyncio.wait_for(coro, timeout=_CANCEL_EMIT_TIMEOUT_SECONDS)
            return
        await coro

    def report(
        self,
        *,
        status: str,
        stop_reason: str | None,
        messages: Sequence[ModelMessage] = (),
        questions: Sequence[dict[str, Any]] = (),
        error: str | None = None,
        answer: str | None = None,
    ) -> None:
        if self.on_child_finished is None:
            return
        self.on_child_finished(
            ChildRunReport(
                run_id=self.child_run_id,
                parent_run_id=self.parent_run_id,
                agent_type=self.agent_type,
                description=self.description,
                status=status,
                stop_reason=stop_reason,
                messages=tuple(messages),
                usage=tuple(self.usage),
                questions=tuple(questions),
                error=error,
                trigger=self.trigger,
                bot_id=self.bot_id,
                bot_name=self.bot_name,
                model_name=self.model_name,
                answer=answer,
            )
        )
