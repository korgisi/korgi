"""In-process run engine: agent runs are asyncio tasks of the server process.

- **One active run per chat.** The registry maps a chat to its run; a run is
  registered before anything is awaited, so two requests can't both start one.
  The partial unique index on `chat_run` backs it up in the database.
- **Steering and queueing.** A user message sent while a run is active is
  persisted as a queued `message` row tied to the run and returns the active
  run's stream (`steer` injects at the next step boundary; `queue` starts its
  own run once the current one finishes). When a run is paused in
  `waiting_input` with a pending question, a message answers it and resumes.
- **Live output.** Each run publishes its UI-message chunks to a
  `RunBroadcaster`; any number of clients subscribe, late joiners get the
  buffered chunks first. A client going away never stops the run.
- **Stop.** An `asyncio.Event` on the run.
- **Restarts.** A run still `running` after a restart lost its process;
  `recover` marks it `interrupted` and restores any queued messages left
  mid-launch so they survive restarts.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import logging
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Sequence
from datetime import UTC, datetime
from typing import Any

from pydantic_ai import DeferredToolResults
from sqlalchemy.exc import IntegrityError

from src.background.queueing import try_defer_goal_segment
from src.core.chat_model import chat_model_id, to_openrouter_model
from src.core.observability import run_span
from src.core.quotes import format_quoted_prompt
from src.core.realtime import (
    publish_bot_updated,
    publish_chat_updated,
    publish_goal_updated,
    publish_run_status,
)
from src.core.run_limits import RunLimits
from src.db.models import Chat, ChatRun, Message, RunRequest
from src.domain.bot.repository import BotRepository
from src.domain.chat.repository import ChatRepository
from src.domain.chat_run.models import (
    RUN_ABORTED,
    RUN_COMPLETED,
    RUN_INTERRUPTED,
    RUN_RUNNING,
    RUN_WAITING_INPUT,
    STOP_USER_ABORT,
    TRIGGER_GOAL,
    TRIGGER_SCHEDULED,
    ChatBusyError,
    DuplicateMessageIdError,
    RunStart,
)
from src.domain.chat_run.repository import ChatRunRepository
from src.domain.goal.models import GOAL_ACTIVE
from src.domain.goal.repository import GoalRepository
from src.domain.message.models import (
    QUEUE_MODE_QUEUE,
    QUEUE_MODE_STEER,
    QUEUE_STATUS_QUEUED,
    QUEUE_STATUS_STARTING,
    CancelQueuedOutcome,
)
from src.domain.message.repository import MessageRepository
from src.domain.run_request.models import (
    REQUEST_KIND_PERMISSION,
    REQUEST_KIND_QUESTION,
)
from src.domain.run_request.repository import RunRequestRepository
from src.runs.admission import Rejected, admit_run, prepare_user_prompt
from src.runs.chunks import DONE, error_chunks
from src.runs.models import (
    ActiveRun,
    AnswerResult,
    BotHandoffEnqueueResult,
    QueueMode,
    ResumeResult,
    RunJob,
    RunKind,
    RunOutcome,
    StartResult,
    UserMessage,
)
from src.runs.slots import (
    DEFAULT_INTERACTIVE_HEADROOM,
    PRIORITY_INTERACTIVE,
    RunSlotLimiter,
    run_priority_for_job,
)
from src.workflow import workflow_sse_source
from src.workflow.events import (
    goal_status_chunk,
    queued_message_chunk,
    run_status_chunk,
)
from src.workflow.goal_run import settle_goal_segment
from src.workflow.faults import (
    AFTER_ANSWER_COMMIT,
    AFTER_RESUME_COMMIT,
    NO_FAULTS,
    FaultInjector,
)
from src.workflow.goal_progress import serialize_goal
from src.workflow.history import (
    prompt_text_from_content,
    rows_to_model_messages,
    run_is_incognito_from_rows,
    user_parts_from_content,
)
from src.workflow.push_notifications import push_input_needed, push_reply_ready
from src.workflow.run_record import (
    STEER_PERMISSION_DENIAL_NOTE,
    build_permission_denial_tool_message,
    build_question_answer_tool_message,
    build_queued_message,
    build_user_message,
    permission_denial_text,
)
from src.workflow.run_requests import (
    build_deferred_tool_results,
    normalize_permission_answer,
    normalize_question_answer,
    request_push_preview,
    resolved_tool_call_ids,
)

logger = logging.getLogger(__name__)

RUN_FAILED_TEXT = "The run failed. Please try again."
INTERRUPTED_ERROR = "The server restarted while the run was in progress"

# `chat_run.trigger` per run kind.
RUN_TRIGGERS = {"chat": "user", "scheduled_job": "scheduled", "goal": "goal"}

RunSource = Callable[..., AsyncIterator[str]]


class RunEngine:
    def __init__(
        self,
        source: RunSource = workflow_sse_source,
        faults: FaultInjector = NO_FAULTS,
        max_concurrent_runs: int | None = None,
        interactive_headroom: int = DEFAULT_INTERACTIVE_HEADROOM,
    ) -> None:
        self._source = source
        self._faults = faults
        self._slots = RunSlotLimiter(
            max_concurrent=max_concurrent_runs,
            interactive_headroom=interactive_headroom,
        )
        self._by_chat: dict[str, ActiveRun] = {}
        self._by_id: dict[str, ActiveRun] = {}
        self._settling: set[asyncio.Task[None]] = set()
        self._settling_by_chat: dict[str, set[asyncio.Task[None]]] = {}
        self._reserved_chats: set[str] = set()
        self._shared_chat_ops: dict[str, int] = {}
        self._queued_chats: set[str] = set()
        self._handoff_queued_chats: set[str] = set()
        self._queue_gen: dict[str, int] = {}
        self._chat_drain_locks: dict[str, asyncio.Lock] = {}
        self._interrupt_event = asyncio.Event()

    def get(self, run_id: str) -> ActiveRun | None:
        return self._by_id.get(run_id)

    def active_for_chat(
        self, chat_id: str, run_id: str | None = None
    ) -> ActiveRun | None:
        """The run that owns `chat_id`; with `run_id`, only when it is that one."""
        run = self._by_chat.get(chat_id)
        if run is None or (run_id is not None and run.id != run_id):
            return None
        return run

    def is_chat_reserved(self, chat_id: str) -> bool:
        return chat_id in self._reserved_chats

    def clear_queued_state(self, chat_id: str) -> None:
        """Drop in-memory queue markers for a chat whose state was cleared."""
        self._queued_chats.discard(chat_id)
        self._handoff_queued_chats.discard(chat_id)
        self._queue_gen.pop(chat_id, None)

    @contextlib.contextmanager
    def enter_chat_mutation(self, chat_id: str) -> Iterator[bool]:
        """Acquire a shared guard for non-destructive chat mutations (goal
        creation, message queueing) so they cannot commit concurrently with an
        exclusive reset/delete reservation."""
        if chat_id in self._reserved_chats:
            yield False
            return
        self._shared_chat_ops[chat_id] = self._shared_chat_ops.get(chat_id, 0) + 1
        try:
            yield True
        finally:
            remaining = self._shared_chat_ops.get(chat_id, 1) - 1
            if remaining <= 0:
                self._shared_chat_ops.pop(chat_id, None)
            else:
                self._shared_chat_ops[chat_id] = remaining

    @contextlib.contextmanager
    def reserve_chat(self, chat_id: str) -> Iterator[bool]:
        """Exclusively reserve `chat_id` for a destructive operation (reset/delete).
        Yields False if a run is active, settling, draining, or another mutation
        or reservation already holds the chat."""
        with self.reserve_chats((chat_id,)) as reserved:
            yield reserved

    @contextlib.contextmanager
    def reserve_chats(self, chat_ids: Iterable[str]) -> Iterator[bool]:
        """Atomically reserve all `chat_ids` or none."""
        unique_ids = list(dict.fromkeys(chat_ids))
        for cid in unique_ids:
            drain_lock = self._chat_drain_locks.get(cid)
            if (
                cid in self._by_chat
                or bool(self._settling_by_chat.get(cid))
                or cid in self._reserved_chats
                or bool(self._shared_chat_ops.get(cid))
                or (drain_lock is not None and drain_lock.locked())
            ):
                yield False
                return
        self._reserved_chats.update(unique_ids)
        try:
            yield True
        finally:
            for cid in unique_ids:
                self._reserved_chats.discard(cid)

    @property
    def slots(self) -> RunSlotLimiter:
        return self._slots

    def active_runs(self) -> Iterable[ActiveRun]:
        return list(self._by_id.values())

    async def recover(self) -> list[str]:
        """Mark runs a previous process left `running` as `interrupted`,
        restore queued messages left mid-launch, and advance queued messages
        for chats with either a `waiting_input` question or no non-terminal run."""
        ids = await ChatRunRepository.interrupt_running(INTERRUPTED_ERROR)
        if ids:
            logger.warning(
                "Marked %s run(s) interrupted by a restart: %s", len(ids), ids
            )
        reset_count = await MessageRepository.reset_starting_to_queued()
        if reset_count:
            logger.info("Restored %s queued message(s) after restart", reset_count)
        queued_chats = await MessageRepository.list_queued_chat_ids()
        if queued_chats:
            handoff_chats = await MessageRepository.list_handoff_queued_chat_ids()
            self._handoff_queued_chats.update(handoff_chats)
        for chat_id in queued_chats:
            self._mark_chat_queued(chat_id)
            await self._advance_chat_queue(chat_id, check_non_terminal=True)
        return ids

    async def start(self, job: RunJob) -> StartResult:
        while True:
            if job.chat_id in self._reserved_chats:
                return StartResult("busy")
            active = self._by_chat.get(job.chat_id)
            if active is not None:
                if active.id == job.id and active.user_id == job.user_id:
                    return StartResult("attached", active)
                if job.kind != "chat" or active.user_id != job.user_id:
                    return StartResult("busy", active)
                await self._wait_until_ready(active)
                if job.chat_id in self._reserved_chats:
                    return StartResult("busy")
                if (
                    active.finished.is_set()
                    and self._by_chat.get(job.chat_id) is not active
                ):
                    continue
                return await self._enqueue_for_run(job, active.id, active)

            if job.kind == "chat" and not job.from_queue:
                waiting = await ChatRunRepository.get_waiting_for_chat(
                    job.chat_id, job.user_id
                )
                if job.chat_id in self._reserved_chats:
                    return StartResult("busy")
                if waiting is not None:
                    return await self._handle_waiting_run(waiting, job)
                # Another caller may have claimed the chat while we awaited.
                if self._by_chat.get(job.chat_id) is not None:
                    continue

            if not job.from_queue:
                if await self._already_ran(job):
                    return StartResult("duplicate")
                if (
                    job.chat_id in self._reserved_chats
                    or self._by_chat.get(job.chat_id) is not None
                ):
                    continue

            run = ActiveRun(
                id=job.id,
                chat_id=job.chat_id,
                user_id=job.user_id,
                kind=job.kind,
                goal_id=job.goal_id,
            )
            self._register(run)

            run.task = asyncio.create_task(
                self._execute(run, job),
                name=f"run:{run.id}",
                context=contextvars.copy_context(),
            )
            return StartResult("started", run)

    async def resume(
        self,
        run_id: str,
        user_id: str,
        *,
        timezone: str | None = None,
        limits: RunLimits | None = None,
        client_capabilities: Sequence[str] = (),
    ) -> ResumeResult:
        """Continue an `interrupted` run from its stored steps."""
        existing = self._by_id.get(run_id)
        if existing is not None:
            if existing.user_id != user_id:
                return ResumeResult("not_found")
            return ResumeResult("attached", existing)

        chat_run = await ChatRunRepository.get_for_user(run_id, user_id)
        if chat_run is None or chat_run.chat_id is None:
            return ResumeResult("not_found")
        if chat_run.parent_run_id is not None or chat_run.status != RUN_INTERRUPTED:
            return ResumeResult("not_resumable", status=chat_run.status)

        if chat_run.chat_id in self._reserved_chats:
            return ResumeResult("busy")
        active = self._by_chat.get(chat_run.chat_id)
        if active is not None:
            if active.id == run_id and active.user_id == user_id:
                return ResumeResult("attached", active)
            return ResumeResult("busy", active)

        chat = await ChatRepository.get_chat(chat_run.chat_id)
        if chat is None or chat.user_id != user_id:
            return ResumeResult("not_found")
        if chat.id in self._reserved_chats:
            return ResumeResult("busy")
        active = self._by_chat.get(chat.id)
        if active is not None:
            if active.id == run_id and active.user_id == user_id:
                return ResumeResult("attached", active)
            return ResumeResult("busy", active)

        kind: RunKind = (
            "goal"
            if chat_run.trigger == TRIGGER_GOAL
            else "scheduled_job"
            if chat_run.trigger == TRIGGER_SCHEDULED
            else "chat"
        )
        run = ActiveRun(
            id=run_id,
            chat_id=chat.id,
            user_id=user_id,
            kind=kind,
            goal_id=getattr(chat_run, "goal_id", None),
        )
        run.ready.set()
        run.steer_event.set()
        self._register(run)
        try:
            resumed = await ChatRunRepository.resume(run_id)
        except ChatBusyError:
            self._finish_unstarted(run)
            return ResumeResult("busy")
        except BaseException:
            self._finish_unstarted(run)
            raise
        if not resumed:
            self._finish_unstarted(run)
            return ResumeResult("not_resumable")

        try:
            await self._faults.checkpoint(AFTER_RESUME_COMMIT, run_id)
            deferred_results: DeferredToolResults | None = None
            run_rows = await MessageRepository.list_run_rows(run_id)
            effective_incognito = bool(chat.is_incognito) or run_is_incognito_from_rows(
                run_rows
            )
            answered = await RunRequestRepository.list_answered(run_id)
            if answered:
                resolved = resolved_tool_call_ids(rows_to_model_messages(run_rows))
                deferred_results = build_deferred_tool_results(
                    answered,
                    resolved,
                    include_approved_permissions=False,
                )
        except BaseException:
            self._finish_unstarted(run)
            await self._recover_unstarted_running(
                run_id, "Run resume failed before starting"
            )
            raise

        run.task = asyncio.create_task(
            self._execute_resumed(
                run,
                chat_run,
                chat,
                incognito=effective_incognito,
                timezone=timezone,
                limits=limits,
                deferred_tool_results=deferred_results,
                client_capabilities=tuple(client_capabilities),
            ),
            name=f"run-resume:{run.id}",
            context=contextvars.copy_context(),
        )
        return ResumeResult("resumed", run)

    async def answer_request(
        self,
        run_id: str,
        user_id: str,
        *,
        request_id: str,
        answer: Any,
        timezone: str | None = None,
        limits: RunLimits | None = None,
        client_capabilities: Sequence[str] = (),
    ) -> AnswerResult:
        """Record an answer for a pending `question` `run_request` and resume
        the run once every pending request of the run has been answered."""
        existing = self._by_id.get(run_id)
        if existing is not None:
            if existing.user_id != user_id:
                return AnswerResult("run_not_found")
            return AnswerResult("run_not_waiting", status="running")

        precheck_run = await ChatRunRepository.get_for_user(run_id, user_id)
        if precheck_run is not None and precheck_run.chat_id in self._reserved_chats:
            return AnswerResult("busy")

        def normalize(req: RunRequest) -> dict[str, Any]:
            if req.kind == REQUEST_KIND_QUESTION:
                return normalize_question_answer(req.payload, answer)
            if req.kind == REQUEST_KIND_PERMISSION:
                return normalize_permission_answer(answer)
            raise ValueError(
                f"Answering '{req.kind}' requests is not supported by this endpoint"
            )

        try:
            (
                outcome,
                chat_run,
                answered,
                status_detail,
            ) = await ChatRunRepository.answer_waiting_request(
                run_id,
                user_id=user_id,
                request_id=request_id,
                normalize_answer=normalize,
            )
        except ValueError as exc:
            return AnswerResult("invalid_answer", error=str(exc))

        if outcome == "run_not_found" or chat_run is None or chat_run.chat_id is None:
            return AnswerResult("run_not_found")
        if outcome == "request_not_found":
            return AnswerResult("request_not_found")
        if outcome == "run_not_waiting":
            return AnswerResult("run_not_waiting", status=status_detail)
        if outcome == "request_not_pending":
            return AnswerResult("request_not_pending", status=status_detail)
        granted_bot_reqs = [
            req
            for req in answered
            if req.id == request_id
            and req.kind == REQUEST_KIND_PERMISSION
            and isinstance(req.answer, dict)
            and req.answer.get("approved") is True
            and req.answer.get("scope") == "bot"
        ]
        payload_bot_id: str | None = None
        for req in granted_bot_reqs:
            if isinstance(req.payload, dict):
                raw_bid = req.payload.get("botId")
                if isinstance(raw_bid, str) and raw_bid.strip():
                    payload_bot_id = raw_bid.strip()
                    break
        granted_bot_scope = bool(granted_bot_reqs)

        if outcome == "answered":
            if granted_bot_scope:
                target_bot_id = payload_bot_id or chat_run.bot_id
                if target_bot_id is None:
                    chat_for_bot = await ChatRepository.get_chat(chat_run.chat_id)
                    if chat_for_bot is not None and chat_for_bot.user_id == user_id:
                        target_bot_id = chat_for_bot.bot_id
                if target_bot_id is not None:
                    publish_bot_updated(user_id, target_bot_id)
            publish_chat_updated(user_id, chat_run.chat_id)
            return AnswerResult("answered", status=RUN_WAITING_INPUT)

        run: ActiveRun | None = None
        try:
            await self._faults.checkpoint(AFTER_ANSWER_COMMIT, run_id)
            chat = await ChatRepository.get_chat(chat_run.chat_id)
            if chat is None or chat.user_id != user_id:
                await ChatRunRepository.mark_failed(
                    run_id, "Chat not found while resuming answered run"
                )
                return AnswerResult("run_not_found")
            if granted_bot_scope:
                target_bot_id = payload_bot_id or chat_run.bot_id or chat.bot_id
                if target_bot_id is not None:
                    publish_bot_updated(user_id, target_bot_id)

            while True:
                if chat.id in self._reserved_chats:
                    await self._recover_unstarted_running(
                        run_id, "Chat was busy while resuming answered run"
                    )
                    return AnswerResult("busy")
                active = self._by_chat.get(chat.id)
                if active is not None:
                    if not active.ready.is_set() and not active.finished.is_set():
                        await self._wait_until_ready(active)
                        if (
                            active.finished.is_set()
                            and self._by_chat.get(chat.id) is not active
                        ):
                            continue
                    if active.id == run_id and active.user_id == user_id:
                        return AnswerResult("resumed", active)
                    await self._recover_unstarted_running(
                        run_id, "Chat was busy while resuming answered run"
                    )
                    return AnswerResult("busy", active)

                kind: RunKind = (
                    "goal"
                    if chat_run.trigger == TRIGGER_GOAL
                    else "scheduled_job"
                    if chat_run.trigger == TRIGGER_SCHEDULED
                    else "chat"
                )
                run = ActiveRun(
                    id=run_id,
                    chat_id=chat.id,
                    user_id=user_id,
                    kind=kind,
                    goal_id=getattr(chat_run, "goal_id", None),
                )
                run.ready.set()
                run.steer_event.set()
                self._register(run)
                break

            run_rows = await MessageRepository.list_run_rows(run_id)
            effective_incognito = bool(chat.is_incognito) or run_is_incognito_from_rows(
                run_rows
            )
            resolved = resolved_tool_call_ids(rows_to_model_messages(run_rows))
            deferred_results = build_deferred_tool_results(answered, resolved)
        except BaseException:
            if run is not None:
                self._finish_unstarted(run)
            await self._recover_unstarted_running(
                run_id, "Run answer resume failed before starting"
            )
            raise

        run.task = asyncio.create_task(
            self._execute_resumed(
                run,
                chat_run,
                chat,
                incognito=effective_incognito,
                timezone=timezone,
                limits=limits,
                deferred_tool_results=deferred_results,
                client_capabilities=tuple(client_capabilities),
            ),
            name=f"run-resume:{run.id}",
            context=contextvars.copy_context(),
        )
        return AnswerResult("resumed", run)

    async def enqueue_bot_handoff(
        self,
        *,
        message_id: str,
        chat_id: str,
        user_id: str,
        run_id: str,
        target_bot_id: str,
        target_bot_name: str,
        message: str,
        timezone: str | None = None,
        is_incognito: bool = False,
        max_consecutive: int = 4,
    ) -> BotHandoffEnqueueResult:
        """Persist a visible `hand_off_to_bot` turn onto the chat's queue and
        register the chat for queue draining once the active run finishes."""
        active = self._by_chat.get(chat_id)
        if active is not None and active.abort_event.is_set():
            return BotHandoffEnqueueResult(
                success=False,
                error_code="aborted",
                error="Run was aborted.",
            )
        record = build_queued_message(
            message_id=message_id,
            chat_id=chat_id,
            user_id=user_id,
            run_id=run_id,
            mode=QUEUE_MODE_QUEUE,
            prompt=message,
            parts=[{"type": "text", "text": message}],
            timezone=timezone,
            is_incognito=is_incognito,
            target_bot_id=target_bot_id,
        )
        enqueued = await MessageRepository.enqueue_bot_handoff(
            record, max_consecutive=max_consecutive
        )
        if enqueued.limit_reached or enqueued.row is None:
            return BotHandoffEnqueueResult(
                success=False,
                error_code="max_bot_handoffs_exceeded",
                error=(
                    f"Maximum consecutive bot handoffs ({max_consecutive}) reached "
                    "without a user message. Wait for the user to respond before "
                    "handing off again."
                ),
            )
        self._mark_chat_queued(chat_id)
        self._handoff_queued_chats.add(chat_id)
        if enqueued.created:
            publish_chat_updated(user_id, chat_id)
        return BotHandoffEnqueueResult(
            success=True,
            queued_message_id=enqueued.row.id,
            created=enqueued.created,
        )

    async def cancel_queued_message(
        self, chat_id: str, message_id: str, user_id: str
    ) -> CancelQueuedOutcome:
        """Cancel a pending queued message before it runs."""
        outcome, mode = await MessageRepository.cancel_queued(
            chat_id, message_id, user_id
        )
        if outcome == "cancelled":
            active = self._by_chat.get(chat_id)
            if active is not None:
                active.broadcaster.publish(
                    queued_message_chunk(
                        message_id=message_id,
                        run_id=active.id,
                        mode=mode or QUEUE_MODE_STEER,
                        status="cancelled",
                    )
                )
            publish_chat_updated(user_id, chat_id)
        return outcome

    def stop(self, run_id: str, user_id: str) -> bool:
        """Ask a run to stop. False when there is no such active run."""
        run = self._by_id.get(run_id)
        if run is None or run.user_id != user_id:
            return False
        run.abort_event.set()
        return True

    async def shutdown(self) -> None:
        """Interrupt every run in flight; each stores itself as `interrupted`."""
        self._interrupt_event.set()
        # Runs that already left the registry may still be storing their end;
        # wait for them too, and for any run a queue drain starts meanwhile.
        while True:
            live = [run.task for run in self._by_id.values() if run.task is not None]
            for task in live:
                task.cancel()
            pending = [task for task in (*live, *self._settling) if not task.done()]
            if not pending:
                return
            await asyncio.gather(*pending, return_exceptions=True)

    def _mark_chat_queued(self, chat_id: str) -> None:
        self._queue_gen[chat_id] = self._queue_gen.get(chat_id, 0) + 1
        self._queued_chats.add(chat_id)

    async def _restore_starting_row(self, message_id: str, chat_id: str) -> None:
        await MessageRepository.reset_starting_row(message_id)
        self._mark_chat_queued(chat_id)

    @staticmethod
    async def _wait_until_ready(active: ActiveRun) -> None:
        if active.ready.is_set() or active.finished.is_set():
            return
        ready_task = asyncio.create_task(active.ready.wait())
        done_task = asyncio.create_task(active.finished.wait())
        try:
            await asyncio.wait(
                {ready_task, done_task}, return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            for task in (ready_task, done_task):
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    @staticmethod
    def _is_missing_target_fk_error(exc: IntegrityError) -> bool:
        orig = exc.orig
        constraint = getattr(orig, "constraint_name", None)
        if constraint in ("message_run_id_fkey", "message_chat_id_fkey"):
            return True
        text = str(orig or exc)
        return "message_run_id_fkey" in text or "message_chat_id_fkey" in text

    async def _enqueue_for_run(
        self, job: RunJob, target_run_id: str, active: ActiveRun | None
    ) -> StartResult:
        with self.enter_chat_mutation(job.chat_id) as allowed:
            if not allowed:
                return StartResult("busy")
            existing = await MessageRepository.get_by_id(job.id)
            if existing is not None:
                if (
                    existing.queue_status == QUEUE_STATUS_QUEUED
                    and existing.chat_id == job.chat_id
                    and existing.user_id == job.user_id
                ):
                    mode: QueueMode = (
                        existing.queue_mode
                        if existing.queue_mode in ("steer", "queue")
                        else job.mode
                    )
                    return StartResult(
                        "queued",
                        active,
                        queued_message_id=job.id,
                        queue_mode=mode,
                        waiting_run_id=None if active is not None else target_run_id,
                    )
                return StartResult("duplicate")

            prompt = await prepare_user_prompt(job.messages, job.chat_id, job.user_id)
            if job.quote is not None:
                prompt = format_quoted_prompt(
                    prompt,
                    job.quote.to_turn(),
                    incognito=job.quote.chat_is_incognito or bool(job.is_incognito),
                )
            user_parts = job.user_message.parts if job.user_message else None
            record = build_queued_message(
                message_id=job.id,
                chat_id=job.chat_id,
                user_id=job.user_id,
                run_id=target_run_id,
                mode=job.mode,
                prompt=prompt,
                parts=user_parts,
                model_id=job.model_id,
                timezone=job.timezone,
                is_incognito=job.is_incognito,
                client_capabilities=job.client_capabilities,
            )
            try:
                row, created = await MessageRepository.enqueue(record)
            except IntegrityError as exc:
                if self._is_missing_target_fk_error(exc):
                    return StartResult("busy")
                raise
            self._mark_chat_queued(job.chat_id)
            if active is not None:
                if job.mode == QUEUE_MODE_STEER:
                    active.steer_event.set()
                if created:
                    active.broadcaster.publish(
                        queued_message_chunk(
                            message_id=job.id,
                            run_id=active.id,
                            mode=job.mode,
                            status="queued",
                            parts=user_parts_from_content(row.content),
                        )
                    )
            if created:
                publish_chat_updated(job.user_id, job.chat_id)
        if active is not None and active.finished.is_set():
            # The active run ended (completed or paused into `waiting_input`)
            # while we were preparing/persisting this queued row.
            await self._advance_chat_queue(job.chat_id)
        return StartResult(
            "queued",
            active,
            queued_message_id=job.id,
            queue_mode=job.mode,
            waiting_run_id=None if active is not None else target_run_id,
        )

    @staticmethod
    def _is_ui_prompt_request(req: Any) -> bool:
        return (
            getattr(req, "kind", None) == REQUEST_KIND_QUESTION
            and isinstance(getattr(req, "payload", None), dict)
            and bool(req.payload.get("ui"))
        )

    async def _handle_waiting_run(
        self,
        waiting: ChatRun,
        job: RunJob,
        *,
        queued_created_at: datetime | None = None,
    ) -> StartResult:
        if job.chat_id in self._reserved_chats:
            if job.from_queue:
                await self._restore_starting_row(job.id, job.chat_id)
            return StartResult("busy")
        pending = await RunRequestRepository.list_pending(waiting.id)
        questions = [req for req in pending if req.kind == REQUEST_KIND_QUESTION]
        permissions_only = (
            not questions
            and bool(pending)
            and all(req.kind == REQUEST_KIND_PERMISSION for req in pending)
        )
        if not questions and (not permissions_only or job.mode == QUEUE_MODE_QUEUE):
            if job.from_queue:
                await self._restore_starting_row(job.id, job.chat_id)
                return StartResult("busy", self._by_chat.get(job.chat_id))
            return await self._enqueue_for_run(job, waiting.id, None)

        existing: Message | None = None
        if not job.from_queue:
            existing = await MessageRepository.get_by_id(job.id)
            if existing is not None:
                if (
                    existing.chat_id != job.chat_id
                    or existing.user_id != job.user_id
                    or existing.queue_status
                    not in (QUEUE_STATUS_QUEUED, QUEUE_STATUS_STARTING)
                ):
                    return StartResult("duplicate")
                if queued_created_at is None:
                    queued_created_at = getattr(existing, "created_at", None)

        if permissions_only:
            eligible_permissions = [
                req
                for req in pending
                if queued_created_at is None
                or getattr(req, "created_at", None) is None
                or queued_created_at >= req.created_at
            ]
            if len(eligible_permissions) != len(pending):
                if job.from_queue:
                    await self._restore_starting_row(job.id, job.chat_id)
                    return StartResult("busy", self._by_chat.get(job.chat_id))
                if existing is not None:
                    existing_mode_perm: QueueMode = (
                        existing.queue_mode
                        if existing.queue_mode in ("steer", "queue")
                        else job.mode
                    )
                    return StartResult(
                        "queued",
                        None,
                        queued_message_id=existing.id,
                        queue_mode=existing_mode_perm,
                        waiting_run_id=waiting.id,
                    )
                return await self._enqueue_for_run(job, waiting.id, None)
            eligible_ids = [req.id for req in eligible_permissions]
        else:
            has_ordinary_question = any(
                not self._is_ui_prompt_request(req) for req in questions
            )
            if has_ordinary_question:
                # In a mixed wait (ordinary question + interactive form), an
                # untargeted chat message answers only the ordinary question(s) so
                # the user still gets to submit (or separately override) the form.
                eligible_questions = [
                    req for req in questions if not self._is_ui_prompt_request(req)
                ]
            else:
                eligible_questions = [
                    req
                    for req in questions
                    if queued_created_at is None
                    or getattr(req, "created_at", None) is None
                    or queued_created_at >= req.created_at
                ]
            if not eligible_questions:
                if job.from_queue:
                    await self._restore_starting_row(job.id, job.chat_id)
                    return StartResult("busy", self._by_chat.get(job.chat_id))
                if existing is not None:
                    existing_mode: QueueMode = (
                        existing.queue_mode
                        if existing.queue_mode in ("steer", "queue")
                        else job.mode
                    )
                    return StartResult(
                        "queued",
                        None,
                        queued_message_id=existing.id,
                        queue_mode=existing_mode,
                        waiting_run_id=waiting.id,
                    )
                return await self._enqueue_for_run(job, waiting.id, None)

            eligible_ids = [req.id for req in eligible_questions]

        chat = await ChatRepository.get_chat(job.chat_id)
        if chat is None or chat.user_id != job.user_id:
            if job.from_queue:
                await MessageRepository.delete_starting(job.id)
            return StartResult("duplicate")

        prompt = (
            job.prompt
            if job.from_queue and job.prompt is not None
            else await prepare_user_prompt(job.messages, job.chat_id, job.user_id)
        )
        if not job.from_queue and job.quote is not None:
            prompt = format_quoted_prompt(
                prompt,
                job.quote.to_turn(),
                incognito=bool(chat.is_incognito) or bool(job.is_incognito),
            )
        user_parts = job.user_message.parts if job.user_message else None
        user_msg = build_user_message(
            message_id=job.id,
            prompt=prompt,
            parts=user_parts,
            is_incognito=bool(chat.is_incognito) or bool(job.is_incognito),
        )
        try:
            if permissions_only:
                (
                    answered,
                    has_remaining,
                    resumed,
                ) = await ChatRunRepository.deny_waiting_permissions(
                    waiting.id,
                    chat_id=job.chat_id,
                    user_id=job.user_id,
                    note=STEER_PERMISSION_DENIAL_NOTE,
                    build_tool_return=lambda reqs, call_names: build_permission_denial_tool_message(
                        message_id=f"permission-denial:{job.id}",
                        requests=reqs,
                        call_tool_names=call_names,
                        note=STEER_PERMISSION_DENIAL_NOTE,
                    ),
                    user_message=user_msg,
                    request_ids=eligible_ids,
                )
            else:
                (
                    answered,
                    has_remaining,
                    resumed,
                ) = await ChatRunRepository.answer_waiting_questions(
                    waiting.id,
                    chat_id=job.chat_id,
                    user_id=job.user_id,
                    prompt=prompt,
                    build_tool_return=lambda reqs: build_question_answer_tool_message(
                        message_id=f"question-answer:{job.id}",
                        requests=reqs,
                        prompt=prompt,
                    ),
                    user_message=user_msg,
                    request_ids=eligible_ids,
                )
        except DuplicateMessageIdError:
            return StartResult("duplicate")
        if not answered:
            if job.from_queue:
                await self._restore_starting_row(job.id, job.chat_id)
                return StartResult("busy", self._by_chat.get(job.chat_id))
            active = self._by_chat.get(job.chat_id)
            if active is not None:
                return await self._enqueue_for_run(job, active.id, active)
            result = await self._enqueue_for_run(job, waiting.id, None)
            await self._advance_chat_queue(job.chat_id)
            return result

        initial_events: list[str] = []
        for req in answered:
            if req.tool_call_id:
                output_text = (
                    permission_denial_text(req, note=STEER_PERMISSION_DENIAL_NOTE)
                    if permissions_only
                    else f"The user replied instead: {prompt}"
                )
                initial_events.append(
                    json.dumps(
                        {
                            "type": "tool-output-available",
                            "toolCallId": req.tool_call_id,
                            "output": output_text,
                        }
                    )
                )
        if job.from_queue:
            initial_events.append(
                queued_message_chunk(
                    message_id=job.id,
                    run_id=waiting.id,
                    mode=job.mode,
                    status="injected",
                    parts=user_parts,
                )
            )

        if has_remaining:
            publish_chat_updated(job.user_id, job.chat_id)
            return StartResult("answered", None, waiting_run_id=waiting.id)

        if not resumed:
            active = self._by_chat.get(job.chat_id)
            if active is not None:
                return StartResult("attached", active)
            return StartResult("duplicate")

        if job.chat_id in self._reserved_chats:
            await self._recover_unstarted_running(
                waiting.id, "Chat was busy while resuming waiting run"
            )
            return StartResult("busy")
        active = self._by_chat.get(job.chat_id)
        if active is not None:
            return StartResult("attached", active)

        kind: RunKind = (
            "goal"
            if waiting.trigger == TRIGGER_GOAL
            else "scheduled_job"
            if waiting.trigger == TRIGGER_SCHEDULED
            else "chat"
        )
        run = ActiveRun(
            id=waiting.id,
            chat_id=chat.id,
            user_id=job.user_id,
            kind=kind,
            goal_id=getattr(waiting, "goal_id", None),
        )
        run.ready.set()
        run.steer_event.set()
        self._register(run)

        try:
            run_rows = await MessageRepository.list_run_rows(waiting.id)
            effective_incognito = (
                bool(chat.is_incognito)
                or bool(job.is_incognito)
                or run_is_incognito_from_rows(run_rows)
            )
            resolved = resolved_tool_call_ids(rows_to_model_messages(run_rows))
            all_answered = await RunRequestRepository.list_answered(waiting.id)
            deferred_results = build_deferred_tool_results(all_answered, resolved)
        except BaseException:
            self._finish_unstarted(run)
            await self._recover_unstarted_running(
                waiting.id, "Run chat-reply resume failed before starting"
            )
            raise

        run.task = asyncio.create_task(
            self._execute_resumed(
                run,
                waiting,
                chat,
                incognito=effective_incognito,
                timezone=job.timezone,
                limits=job.limits,
                deferred_tool_results=deferred_results,
                initial_events=initial_events,
                client_capabilities=job.client_capabilities,
            ),
            name=f"run-resume:{run.id}",
            context=contextvars.copy_context(),
        )
        return StartResult("resumed", run)

    @staticmethod
    def _run_job_from_queued_row(row: Message) -> RunJob:
        metadata = (
            row.content.get("metadata") if isinstance(row.content, dict) else None
        )
        queued_run = (
            metadata.get("queuedRun")
            if isinstance(metadata, dict)
            and isinstance(metadata.get("queuedRun"), dict)
            else {}
        )
        parts = user_parts_from_content(row.content)
        prompt = prompt_text_from_content(row.content)
        mode: QueueMode = (
            row.queue_mode if row.queue_mode in ("steer", "queue") else "queue"
        )
        raw_caps = queued_run.get("clientCapabilities")
        caps = (
            tuple(str(c) for c in raw_caps if isinstance(c, str) and c)
            if isinstance(raw_caps, list)
            else ()
        )
        return RunJob(
            id=row.id,
            chat_id=row.chat_id,
            user_id=row.user_id,
            messages=[],
            user_message=UserMessage(parts=parts),
            model_id=queued_run.get("modelId"),
            target_bot_id=getattr(row, "target_bot_id", None),
            timezone=queued_run.get("timezone"),
            is_incognito=bool(queued_run.get("isIncognito")),
            mode=mode,
            from_queue=True,
            prompt=prompt,
            client_capabilities=caps,
        )

    async def _advance_chat_queue(
        self, chat_id: str, *, check_non_terminal: bool = False
    ) -> ActiveRun | None:
        """Serialize queue claims for `chat_id` through run registration so
        concurrent callers never break FIFO order or miss a `waiting_input`
        question."""
        lock = self._chat_drain_locks.setdefault(chat_id, asyncio.Lock())
        async with lock:
            while True:
                if (
                    self._interrupt_event.is_set()
                    or chat_id in self._reserved_chats
                    or self._by_chat.get(chat_id) is not None
                ):
                    return None

                waiting = await ChatRunRepository.get_waiting_for_chat(chat_id)
                if waiting is not None:
                    pending = await RunRequestRepository.list_pending(waiting.id)
                    question_reqs = [
                        req for req in pending if req.kind == REQUEST_KIND_QUESTION
                    ]
                    if not question_reqs:
                        return None
                    has_ordinary_question = any(
                        not self._is_ui_prompt_request(req) for req in question_reqs
                    )
                    if has_ordinary_question:
                        min_created_at = None
                    else:
                        ui_prompt_times = [
                            req.created_at
                            for req in question_reqs
                            if getattr(req, "created_at", None) is not None
                        ]
                        min_created_at = (
                            min(ui_prompt_times) if ui_prompt_times else None
                        )
                    gen = self._queue_gen.get(chat_id, 0)
                    row = (
                        await MessageRepository.claim_next_queued_human(
                            chat_id, created_after=min_created_at
                        )
                        if min_created_at is not None
                        else await MessageRepository.claim_next_queued_human(chat_id)
                    )
                    if row is None:
                        if (
                            min_created_at is None
                            and self._queue_gen.get(chat_id, 0) == gen
                            and chat_id not in self._handoff_queued_chats
                        ):
                            self._queued_chats.discard(chat_id)
                        return None
                    queued_job = self._run_job_from_queued_row(row)
                    try:
                        result = await self._handle_waiting_run(
                            waiting,
                            queued_job,
                            queued_created_at=getattr(row, "created_at", None),
                        )
                    except BaseException:
                        # Only restores if the row is still `starting` (before commit).
                        await self._restore_starting_row(row.id, chat_id)
                        raise
                    if result.kind == "busy" and result.run is None:
                        # Another request answered the question concurrently and
                        # our claim was restored to `queued`; recheck current state.
                        continue
                    if result.kind == "answered" and result.run is None:
                        # Answering all ordinary questions in a mixed wait leaves
                        # only untargeted interactive forms (or permissions)
                        # pending; stop draining so a second queued message
                        # cannot auto-close the remaining form.
                        return None
                    return result.run

                if check_non_terminal and await ChatRunRepository.has_non_terminal_run(
                    chat_id
                ):
                    return None

                gen = self._queue_gen.get(chat_id, 0)
                row = await MessageRepository.claim_next_queued(chat_id)
                if row is None:
                    if self._queue_gen.get(chat_id, 0) == gen:
                        self._queued_chats.discard(chat_id)
                        self._handoff_queued_chats.discard(chat_id)
                        return None
                    continue
                if (
                    self._interrupt_event.is_set()
                    or chat_id in self._reserved_chats
                    or self._by_chat.get(chat_id) is not None
                ):
                    await self._restore_starting_row(row.id, chat_id)
                    return None
                job = self._run_job_from_queued_row(row)
                result = await self.start(job)
                return result.run

    async def _already_ran(self, job: RunJob) -> bool:
        """A resubmission of a run that already ran (e.g. a scheduled retry
        after the first attempt completed) is not run again."""
        for message_id in {job.id, job.assistant_message_id or job.id}:
            if await MessageRepository.message_exists(message_id):
                return True
        return False

    def _register(self, run: ActiveRun) -> None:
        self._by_chat[run.chat_id] = run
        self._by_id[run.id] = run

    def _unregister(self, run: ActiveRun) -> None:
        # Track the task as settling before releasing `_by_chat` so exclusive
        # chat reservations (reset/delete) cannot slip in while `_finish` runs.
        if run.task is not None and not run.task.done():
            self._settling.add(run.task)
            chat_tasks = self._settling_by_chat.setdefault(run.chat_id, set())
            chat_tasks.add(run.task)

            def _on_settled(task: asyncio.Task[None], cid: str = run.chat_id) -> None:
                self._settling.discard(task)
                tasks = self._settling_by_chat.get(cid)
                if tasks is not None:
                    tasks.discard(task)
                    if not tasks:
                        self._settling_by_chat.pop(cid, None)

            run.task.add_done_callback(_on_settled)
        if self._by_chat.get(run.chat_id) is run:
            del self._by_chat[run.chat_id]
        if self._by_id.get(run.id) is run:
            del self._by_id[run.id]

    @staticmethod
    async def _recover_unstarted_running(run_id: str, error: str) -> None:
        """Restore a committed `running` status back to `interrupted` when
        preparation fails before launching the task, preserving stored steps
        and committed answers so `/resume` can retry without a restart."""
        try:
            await ChatRunRepository.mark_interrupted(run_id, error)
        except Exception:
            logger.exception(
                "Failed to restore run %s to interrupted after prep failure", run_id
            )

    def _finish_unstarted(self, run: ActiveRun) -> None:
        """Release a registered run that never started; readers that already
        attached get an empty stream."""
        run.ready.set()
        self._unregister(run)
        run.broadcaster.publish(DONE)
        run.broadcaster.close()
        run.finished.set()

    async def _execute(self, run: ActiveRun, job: RunJob) -> None:
        outcome = RunOutcome("failed")
        try:
            with run_span(run.id, job.kind):
                outcome = await self._drive(run, job)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Run %s failed", run.id)
            for chunk in error_chunks(RUN_FAILED_TEXT):
                run.broadcaster.publish(chunk)
        finally:
            await self._finish(run, job, outcome)

    async def _abort_queued_run(
        self,
        run: ActiveRun,
        *,
        goal_id: str | None,
        incognito: bool,
        activate_waiting_goal: bool = False,
    ) -> None:
        """Abort a run stopped before acquiring a slot, settling its goal when present."""
        await ChatRunRepository.abort_unstarted(run.id)
        run.broadcaster.publish(
            run_status_chunk(
                run_id=run.id,
                status=RUN_ABORTED,
                stop_reason=STOP_USER_ABORT,
            )
        )
        if goal_id is None:
            return
        if activate_waiting_goal:
            resumed_goal = await GoalRepository.mark_active_from_waiting(goal_id)
            if resumed_goal is not None:
                publish_goal_updated(run.user_id, serialize_goal(resumed_goal))
        run_rows = await MessageRepository.list_run_rows(run.id)
        stored_steps = rows_to_model_messages(
            [row for row in run_rows if row.seq > 0]
        )
        updated_goal, _ = await settle_goal_segment(
            goal_id,
            run.id,
            run_status=RUN_ABORTED,
            stop_reason=STOP_USER_ABORT,
            messages=stored_steps,
            incognito=incognito,
        )
        if updated_goal is not None:
            run.broadcaster.publish(
                goal_status_chunk(goal=serialize_goal(updated_goal), run_id=run.id)
            )

    async def _drive(self, run: ActiveRun, job: RunJob) -> RunOutcome:
        admitted = await admit_run(job)
        if isinstance(admitted, Rejected):
            for chunk in error_chunks(admitted.text):
                run.broadcaster.publish(chunk)
            return RunOutcome("rejected", admitted.reason)

        user_message = job.user_message
        priority = run_priority_for_job(job)
        acquired = self._slots.try_acquire(priority)
        started_in_db = False
        if not acquired:
            started_at = datetime.now(UTC).replace(tzinfo=None)
            user_record = build_user_message(
                message_id=run.id,
                prompt=admitted.prompt,
                parts=user_message.parts if user_message else None,
                role=user_message.role if user_message else "user",
                is_incognito=admitted.incognito,
            )
            try:
                await ChatRunRepository.start(
                    RunStart(
                        id=run.id,
                        chat_id=job.chat_id,
                        user_id=job.user_id,
                        bot_id=admitted.bot_id,
                        goal_id=job.goal_id,
                        model=admitted.chat_model,
                        started_at=started_at,
                        trigger=RUN_TRIGGERS[job.kind],
                        user_message=user_record,
                    )
                )
            except Exception:
                logger.exception(
                    "Failed to persist queued chat run for run_id=%s", run.id
                )
                for chunk in error_chunks(RUN_FAILED_TEXT):
                    run.broadcaster.publish(chunk)
                return RunOutcome("failed", incognito=admitted.incognito)
            started_in_db = True
            run.ready.set()
            run.broadcaster.publish(run_status_chunk(run_id=run.id, status="queued"))
            publish_run_status(job.user_id, job.chat_id, run.id, "queued")
            try:
                slot_outcome = await self._slots.acquire_wait(
                    priority,
                    abort_event=run.abort_event,
                    interrupt_event=self._interrupt_event,
                )
            except asyncio.CancelledError:
                await self._recover_unstarted_running(run.id, INTERRUPTED_ERROR)
                raise
            if slot_outcome == "aborted":
                await self._abort_queued_run(
                    run,
                    goal_id=job.goal_id,
                    incognito=admitted.incognito,
                )
                return RunOutcome("completed", incognito=admitted.incognito)
            if slot_outcome == "interrupted":
                await self._recover_unstarted_running(run.id, INTERRUPTED_ERROR)
                return RunOutcome("completed", incognito=admitted.incognito)
            acquired = True
            run.broadcaster.publish(
                run_status_chunk(run_id=run.id, status=RUN_RUNNING)
            )

        try:
            publish_run_status(job.user_id, job.chat_id, run.id, "running")
            extra_kwargs: dict = {
                "steer_event": run.steer_event,
                "on_run_started": run.ready.set,
                "enqueue_bot_handoff": self.enqueue_bot_handoff,
            }
            if started_in_db:
                extra_kwargs["run_already_started"] = True
            if job.limits is not None:
                extra_kwargs["limits"] = job.limits
            if job.goal_id is not None:
                extra_kwargs["goal_id"] = job.goal_id
            if admitted.bot_id is not None:
                extra_kwargs["bot_id"] = admitted.bot_id
                extra_kwargs["bot_name"] = admitted.bot_name
                extra_kwargs["bot_persona"] = admitted.bot_persona
            if job.client_capabilities:
                extra_kwargs["client_capabilities"] = job.client_capabilities
            async for chunk in self._source(
                stream_id=run.id,
                prompt=admitted.prompt,
                thread_id=job.chat_id,
                user_id=job.user_id,
                user_message_parts=user_message.parts if user_message else None,
                user_message_role=user_message.role if user_message else "user",
                assistant_message_id=job.assistant_message_id,
                incognito=admitted.incognito,
                timezone=job.timezone,
                chat_model=admitted.chat_model,
                trigger=RUN_TRIGGERS[job.kind],
                abort_event=run.abort_event,
                interrupt_event=self._interrupt_event,
                faults=self._faults,
                **extra_kwargs,
            ):
                if not run.ready.is_set():
                    run.ready.set()
                run.broadcaster.publish(chunk)
        except asyncio.CancelledError:
            if started_in_db:
                await self._recover_unstarted_running(run.id, INTERRUPTED_ERROR)
            raise
        except Exception as exc:
            if started_in_db:
                await ChatRunRepository.mark_failed(
                    run.id, str(exc) or RUN_FAILED_TEXT
                )
            raise
        finally:
            self._slots.release()
        return RunOutcome("completed", incognito=admitted.incognito)

    async def _execute_resumed(
        self,
        run: ActiveRun,
        chat_run: ChatRun,
        chat: Chat,
        *,
        incognito: bool | None = None,
        timezone: str | None,
        limits: RunLimits | None,
        initial_events: Sequence[str] = (),
        deferred_tool_results: DeferredToolResults | None = None,
        client_capabilities: Sequence[str] = (),
    ) -> None:
        effective_incognito = (
            bool(chat.is_incognito) if incognito is None else bool(incognito)
        )
        outcome = RunOutcome("failed", incognito=effective_incognito)
        try:
            with run_span(run.id, run.kind):
                outcome = await self._drive_resumed(
                    run,
                    chat_run,
                    chat,
                    incognito=effective_incognito,
                    timezone=timezone,
                    limits=limits,
                    initial_events=initial_events,
                    deferred_tool_results=deferred_tool_results,
                    client_capabilities=client_capabilities,
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Resumed run %s failed", run.id)
            for chunk in error_chunks(RUN_FAILED_TEXT):
                run.broadcaster.publish(chunk)
        finally:
            await self._finish(
                run,
                RunJob(
                    id=run.id,
                    chat_id=run.chat_id,
                    user_id=run.user_id,
                    messages=[],
                    kind=run.kind,
                    goal_id=run.goal_id,
                    is_incognito=effective_incognito,
                ),
                outcome,
            )

    async def _drive_resumed(
        self,
        run: ActiveRun,
        chat_run: ChatRun,
        chat: Chat,
        *,
        incognito: bool | None = None,
        timezone: str | None,
        limits: RunLimits | None,
        initial_events: Sequence[str] = (),
        deferred_tool_results: DeferredToolResults | None = None,
        client_capabilities: Sequence[str] = (),
    ) -> RunOutcome:
        effective_incognito = (
            bool(chat.is_incognito) if incognito is None else bool(incognito)
        )
        priority = PRIORITY_INTERACTIVE
        acquired = self._slots.try_acquire(priority)
        if not acquired:
            run.broadcaster.publish(run_status_chunk(run_id=run.id, status="queued"))
            publish_run_status(run.user_id, run.chat_id, run.id, "queued")
            try:
                slot_outcome = await self._slots.acquire_wait(
                    priority,
                    abort_event=run.abort_event,
                    interrupt_event=self._interrupt_event,
                )
            except asyncio.CancelledError:
                await self._recover_unstarted_running(run.id, INTERRUPTED_ERROR)
                raise
            if slot_outcome == "aborted":
                await self._abort_queued_run(
                    run,
                    goal_id=getattr(chat_run, "goal_id", None),
                    incognito=effective_incognito,
                    activate_waiting_goal=True,
                )
                return RunOutcome("completed", incognito=effective_incognito)
            if slot_outcome == "interrupted":
                await self._recover_unstarted_running(run.id, INTERRUPTED_ERROR)
                return RunOutcome("completed", incognito=effective_incognito)
            run.broadcaster.publish(
                run_status_chunk(run_id=run.id, status=RUN_RUNNING)
            )

        try:
            publish_run_status(run.user_id, run.chat_id, run.id, "running")
            goal_id = getattr(chat_run, "goal_id", None)
            if goal_id is not None:
                resumed_goal = await GoalRepository.mark_active_from_waiting(goal_id)
                if resumed_goal is not None:
                    publish_goal_updated(run.user_id, serialize_goal(resumed_goal))
            effective_bot_id = (
                chat_run.bot_id if chat_run.bot_id is not None else chat.bot_id
            )
            bot = (
                await BotRepository.get_owned(effective_bot_id, run.user_id)
                if effective_bot_id is not None
                else None
            )
            model = chat_run.model or to_openrouter_model(
                chat_model_id(
                    chat.model_id or (bot.default_model_id if bot is not None else None)
                )
            )
            extra_kwargs: dict = {
                "resume": True,
                "steer_event": run.steer_event,
                "on_run_started": run.ready.set,
                "enqueue_bot_handoff": self.enqueue_bot_handoff,
            }
            if effective_bot_id is not None:
                extra_kwargs["bot_id"] = effective_bot_id
                extra_kwargs["bot_name"] = bot.name if bot is not None else None
                extra_kwargs["bot_persona"] = bot.persona if bot is not None else None
            if initial_events:
                extra_kwargs["initial_events"] = initial_events
            if deferred_tool_results is not None:
                extra_kwargs["deferred_tool_results"] = deferred_tool_results
            if limits is not None:
                extra_kwargs["limits"] = limits
            if goal_id is not None:
                extra_kwargs["goal_id"] = goal_id
            if client_capabilities:
                extra_kwargs["client_capabilities"] = tuple(client_capabilities)
            async for chunk in self._source(
                stream_id=run.id,
                prompt="",
                thread_id=run.chat_id,
                user_id=run.user_id,
                user_message_parts=None,
                user_message_role="user",
                assistant_message_id=None,
                incognito=effective_incognito,
                timezone=timezone,
                chat_model=model,
                trigger=chat_run.trigger,
                abort_event=run.abort_event,
                interrupt_event=self._interrupt_event,
                faults=self._faults,
                **extra_kwargs,
            ):
                if not run.ready.is_set():
                    run.ready.set()
                run.broadcaster.publish(chunk)
        except asyncio.CancelledError:
            await self._recover_unstarted_running(run.id, INTERRUPTED_ERROR)
            raise
        except Exception as exc:
            await ChatRunRepository.mark_failed(run.id, str(exc) or RUN_FAILED_TEXT)
            raise
        finally:
            self._slots.release()
        return RunOutcome("completed", incognito=effective_incognito)

    async def _cancel_pending_bot_handoffs(
        self, run: ActiveRun, user_id: str, *, publish_chunks: bool
    ) -> None:
        if run.chat_id not in self._handoff_queued_chats:
            return
        self._handoff_queued_chats.discard(run.chat_id)
        try:
            cancelled_ids = await MessageRepository.cancel_queued_bot_handoffs(
                run.chat_id
            )
        except Exception:
            logger.exception(
                "Failed to cancel pending bot handoffs for chat %s", run.chat_id
            )
            return
        if not cancelled_ids:
            return
        if publish_chunks:
            for msg_id in cancelled_ids:
                run.broadcaster.publish(
                    queued_message_chunk(
                        message_id=msg_id,
                        run_id=run.id,
                        mode=QUEUE_MODE_QUEUE,
                        status="cancelled",
                    )
                )
        publish_chat_updated(user_id, run.chat_id)

    async def _finish(self, run: ActiveRun, job: RunJob, outcome: RunOutcome) -> None:
        run.ready.set()
        broadcaster = run.broadcaster
        if run.abort_event.is_set():
            await self._cancel_pending_bot_handoffs(
                run, job.user_id, publish_chunks=broadcaster.last_chunk != DONE
            )
        if broadcaster.last_chunk != DONE:
            broadcaster.publish(DONE)
        watched = broadcaster.subscriber_count > 0
        # Unregister before the stream ends, so a client that sees `[DONE]`
        # can start the next turn right away (or attach to the next queued run).
        self._unregister(run)
        run.outcome = outcome
        status: str | None = None
        if outcome.status != "rejected":
            try:
                status = await ChatRunRepository.get_status(run.id)
            except Exception:
                logger.exception("Failed to read final status of run %s", run.id)
        if status == RUN_ABORTED:
            await self._cancel_pending_bot_handoffs(
                run, job.user_id, publish_chunks=False
            )

        restored_failed_claim = False
        if job.from_queue and outcome.status == "rejected":
            try:
                await MessageRepository.delete_starting(job.id)
            except Exception:
                logger.exception("Failed to drop rejected queued message %s", job.id)
        elif job.from_queue and outcome.status == "failed" and status is None:
            # Launch failed before `ChatRunRepository.start` delivered the row;
            # restore it from `starting` back to `queued` so it stays visible
            # and recoverable without spinning in an immediate retry loop.
            try:
                await self._restore_starting_row(job.id, run.chat_id)
                restored_failed_claim = True
            except Exception:
                logger.exception("Failed to restore queued message %s", job.id)

        should_drain = (
            not self._interrupt_event.is_set()
            and not restored_failed_claim
            and run.chat_id in self._queued_chats
            and status not in (RUN_ABORTED, RUN_INTERRUPTED)
            and (
                outcome.status != "rejected"
                or (job.from_queue and outcome.reason != "chat_not_found")
            )
        )
        if should_drain:
            try:
                await self._advance_chat_queue(run.chat_id)
            except Exception:
                logger.exception(
                    "Failed to drain queued messages for chat %s", run.chat_id
                )
        if not self._interrupt_event.is_set():
            for other_chat_id in list(self._queued_chats):
                if other_chat_id == run.chat_id:
                    continue
                try:
                    await self._advance_chat_queue(other_chat_id)
                except Exception:
                    logger.exception(
                        "Failed to drain queued messages for chat %s", other_chat_id
                    )
        if (
            outcome.status == "rejected"
            and run.goal_id is not None
            and outcome.reason != "goal_not_active"
        ):
            try:
                if await GoalRepository.delete_unstarted(run.goal_id, job.user_id):
                    publish_chat_updated(job.user_id, job.chat_id)
            except Exception:
                logger.exception(
                    "Failed to remove unstarted goal %s after rejected run %s",
                    run.goal_id,
                    run.id,
                )
        if (
            run.goal_id is not None
            and not self._interrupt_event.is_set()
            and status == RUN_COMPLETED
        ):
            try:
                goal = await GoalRepository.get(run.goal_id)
                if goal is not None and goal.status == GOAL_ACTIVE:
                    await try_defer_goal_segment(goal.id)
            except Exception:
                logger.exception(
                    "Failed to queue next segment for goal %s", run.goal_id
                )
        broadcaster.close()
        run.finished.set()
        try:
            await self._announce(run, job, outcome, status=status, watched=watched)
        except Exception:
            logger.exception("Failed to announce the end of run %s", run.id)

    async def _announce(
        self,
        run: ActiveRun,
        job: RunJob,
        outcome: RunOutcome,
        *,
        status: str | None,
        watched: bool,
    ) -> None:
        if outcome.status == "rejected":
            return
        # If the same run already resumed (or even completed) after a queued or
        # direct reply answered its `waiting_input` question, verify the stored
        # status so we never publish a stale waiting status or push.
        still_waiting = False
        if status == RUN_WAITING_INPUT and self._by_id.get(run.id) is None:
            persisted_status = await ChatRunRepository.get_status(run.id)
            still_waiting = (
                persisted_status == RUN_WAITING_INPUT
                and self._by_id.get(run.id) is None
            )
        if status is not None and (status != RUN_WAITING_INPUT or still_waiting):
            publish_run_status(job.user_id, job.chat_id, run.id, status)
            publish_chat_updated(job.user_id, job.chat_id)
        if still_waiting and not outcome.incognito:
            pending = await RunRequestRepository.list_pending(run.id)
            if pending:
                first = pending[0]
                await push_input_needed(
                    user_id=job.user_id,
                    chat_id=job.chat_id,
                    run_id=run.id,
                    request_id=first.id,
                    body=request_push_preview(first),
                )
        # Scheduled runs push their stored notification instead; when a
        # scheduled follow-up paused in `waiting_input` and later resumed to a
        # terminal status, settle its notification here idempotently.
        if (
            job.kind == "scheduled_job"
            and status not in (RUN_RUNNING, RUN_WAITING_INPUT)
        ):
            from src.workflow.scheduled_run import settle_scheduled_run_with_retry

            await settle_scheduled_run_with_retry(
                run.id, incognito=outcome.incognito
            )
        if (
            job.kind == "chat"
            and outcome.status == "completed"
            and status == "completed"
            and not outcome.incognito
            and not watched
        ):
            await push_reply_ready(
                user_id=job.user_id, chat_id=job.chat_id, run_id=run.id
            )
