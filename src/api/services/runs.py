from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass

from src.api.errors import ApiError, ApiErrorCode
from src.api.schemas.chats import QueuedMessage
from src.api.schemas.runs import (
    ChildRunSummary,
    PendingRunRequest,
    RunAnswerRequest,
    RunDetail,
    SendMessageRequest,
)
from src.api.services.goals import GoalsService
from src.core.messages import AttachmentNotAllowed
from src.core.openui import parse_client_capabilities
from src.core.quotes import (
    QUOTE_PART_TYPE,
    build_quote_metadata,
    extract_quote_message_id_from_parts,
    make_quote_ui_part,
)
from src.core.run_rate_limit import RunRateLimiter
from src.core.settings import Settings
from src.core.ui_messages import to_queued_messages
from src.domain.chat.repository import ChatRepository
from src.domain.chat_run.models import RUN_WAITING_INPUT
from src.domain.chat_run.repository import ChatRunRepository
from src.domain.goal.repository import GoalRepository
from src.domain.message.models import QUEUE_STATUS_QUEUED, QUEUE_STATUS_STARTING
from src.domain.message.repository import MessageRepository
from src.domain.run_request.repository import RunRequestRepository
from src.runs.admission import (
    ATTACHMENT_FAILED_TEXT,
    ATTACHMENT_NOT_FOUND_TEXT,
    AttachmentProcessingFailed,
)
from src.runs.chunks import data_frames, finished_frames
from src.runs.engine import RunEngine
from src.runs.models import ActiveRun, QuoteContext, RunJob, UserMessage
from src.workflow.chat_title import message_text
from src.workflow.goal_progress import compute_segment_limits
from src.workflow.subagents import is_child_run_active

HEARTBEAT_SECONDS = 10


@dataclass(frozen=True)
class RunStream:
    """The SSE frames of a run, and which run they belong to."""

    frames: AsyncIterator[str]
    # None for an empty stream (nothing is running).
    run_id: str | None = None
    # Set when the request attached to or queued onto an already-active run.
    active_run_id: str | None = None
    # Set when the message was queued onto an active or waiting run.
    queued_message_id: str | None = None
    queue_mode: str | None = None
    # Set when the request started a new Goal Mode run.
    goal_id: str | None = None


class RunsService:
    def __init__(
        self,
        engine: RunEngine,
        settings: Settings | None = None,
        rate_limiter: RunRateLimiter | None = None,
    ) -> None:
        self._engine = engine
        self._settings = settings
        self._rate_limiter = rate_limiter

    async def send(
        self,
        chat_id: str,
        user_id: str,
        body: SendMessageRequest,
        timezone: str | None,
        capabilities_header: str | None = None,
    ) -> RunStream:
        """Start a run for the user's message. While another run owns the chat
        the message is queued (`steer` or `queue`) and the active run's stream
        is returned; if a pending question is open it answers and resumes that
        run; a message id that already ran gets an empty stream."""
        message = body.message
        # Idempotent reconnect to the same active run bypasses rate/spend/concurrency caps.
        active_same = self._engine.active_for_chat(chat_id, message.id)
        if active_same is not None:
            if active_same.user_id != user_id:
                raise ApiError(ApiErrorCode.NOT_FOUND, "Chat not found")
            return RunStream(
                self._frames(active_same),
                run_id=active_same.id,
                goal_id=active_same.goal_id,
            )

        # Idempotent retry of a completed message returns an empty stream
        # without consuming rate-limit budget or tripping spend/concurrency caps.
        existing_msg = await MessageRepository.get_by_id(message.id)
        if existing_msg is not None and existing_msg.queue_status not in (
            QUEUE_STATUS_QUEUED,
            QUEUE_STATUS_STARTING,
        ):
            return RunStream(finished_frames())

        if self._rate_limiter is not None:
            retry_after = self._rate_limiter.check_and_record(user_id)
            if retry_after > 0:
                raise ApiError(
                    ApiErrorCode.RATE_LIMITED,
                    "Too many messages sent; please wait before trying again",
                    headers={"Retry-After": str(retry_after)},
                )

        if (
            self._settings is not None
            and self._settings.daily_spend_limit_usd > 0
        ):
            spent_today = await ChatRunRepository.daily_spend_usd(user_id)
            if spent_today >= self._settings.daily_spend_limit_usd:
                raise ApiError(
                    ApiErrorCode.RATE_LIMITED,
                    f"Daily spend limit of ${self._settings.daily_spend_limit_usd:.2f} reached; "
                    "try again tomorrow or raise DAILY_SPEND_LIMIT_USD",
                )

        max_concurrent = (
            self._settings.max_concurrent_runs
            if self._settings is not None and self._settings.max_concurrent_runs > 0
            else None
        )

        reply_to_id = body.reply_to_message_id or extract_quote_message_id_from_parts(
            message.parts
        )
        quote_context: QuoteContext | None = None
        sanitized_parts = [
            part
            for part in message.parts
            if not (isinstance(part, dict) and part.get("type") == QUOTE_PART_TYPE)
        ]
        if reply_to_id is not None:
            quote_turn = await MessageRepository.get_quotable_turn(
                chat_id, user_id, reply_to_id
            )
            if quote_turn is None:
                raise ApiError(
                    ApiErrorCode.BAD_REQUEST,
                    "Quoted message not found in this chat",
                )
            quote_context = QuoteContext(
                chat_id=quote_turn.chat_id,
                message_id=quote_turn.message_id,
                role=quote_turn.role,
                full_text=quote_turn.full_text,
                compacted=quote_turn.compacted,
                created_at=quote_turn.created_at,
                bot_id=quote_turn.bot_id,
                bot_name=quote_turn.bot_name,
                chat_is_incognito=quote_turn.chat_is_incognito,
            )
            sanitized_parts.append(make_quote_ui_part(build_quote_metadata(quote_turn)))

        goal_id: str | None = None
        goal_limits = None
        if body.goal:
            if await MessageRepository.message_exists(message.id):
                return RunStream(finished_frames())
            active_other = self._engine.active_for_chat(chat_id)
            if active_other is not None:
                if active_other.user_id != user_id:
                    raise ApiError(ApiErrorCode.NOT_FOUND, "Chat not found")
                raise ApiError(
                    ApiErrorCode.CONFLICT,
                    "Another run is already active in this chat; wait for it to finish before starting a goal",
                )
            if (
                max_concurrent is not None
                and len(list(self._engine.active_runs())) >= max_concurrent
            ):
                raise ApiError(
                    ApiErrorCode.RATE_LIMITED,
                    "Too many concurrent runs in progress; wait for an active run to finish",
                )
            if await ChatRunRepository.get_waiting_for_chat(chat_id, user_id) is not None:
                raise ApiError(
                    ApiErrorCode.CONFLICT,
                    "A run in this chat is waiting for input; answer it before starting a goal",
                )
            if self._settings is None:
                raise ApiError(
                    ApiErrorCode.INTERNAL_ERROR, "Server settings unavailable"
                )
            goals_service = GoalsService(self._engine, self._settings)
            objective = message_text(message.parts)
            goal = await goals_service.create_for_message(
                chat_id=chat_id,
                user_id=user_id,
                objective=objective,
                model_id=body.model_id,
                bot_id=body.bot_id,
                is_incognito=body.is_incognito,
            )
            goal_id = goal.id
            goal_limits = compute_segment_limits(goal)
        try:
            result = await self._engine.start(
                RunJob(
                    id=message.id,
                    chat_id=chat_id,
                    user_id=user_id,
                    messages=[message.model_dump()],
                    user_message=UserMessage(parts=sanitized_parts),
                    kind="goal" if goal_id is not None else "chat",
                    goal_id=goal_id,
                    model_id=body.model_id,
                    bot_id=body.bot_id,
                    timezone=timezone,
                    is_incognito=body.is_incognito,
                    limits=goal_limits,
                    mode=body.mode,
                    quote=quote_context,
                    client_capabilities=parse_client_capabilities(
                        capabilities_header
                    ),
                    max_concurrent_runs=max_concurrent,
                )
            )
        except AttachmentNotAllowed as exc:
            if goal_id is not None:
                await GoalRepository.delete_unstarted(goal_id, user_id)
            raise ApiError(
                ApiErrorCode.BAD_REQUEST, ATTACHMENT_NOT_FOUND_TEXT
            ) from exc
        except AttachmentProcessingFailed as exc:
            if goal_id is not None:
                await GoalRepository.delete_unstarted(goal_id, user_id)
            raise ApiError(
                ApiErrorCode.UPSTREAM_ERROR, ATTACHMENT_FAILED_TEXT
            ) from exc

        if result.kind == "concurrency_limit":
            if goal_id is not None:
                await GoalRepository.delete_unstarted(goal_id, user_id)
            raise ApiError(
                ApiErrorCode.RATE_LIMITED,
                "Too many concurrent runs in progress; wait for an active run to finish",
            )
        if result.kind == "busy" and result.run is None:
            if goal_id is not None:
                await GoalRepository.delete_unstarted(goal_id, user_id)
            raise ApiError(
                ApiErrorCode.CONFLICT,
                "This conversation is currently resetting or being deleted; please try again",
            )
        if goal_id is not None and result.kind == "busy":
            await GoalRepository.delete_unstarted(goal_id, user_id)
            raise ApiError(
                ApiErrorCode.CONFLICT,
                "Another run is already active in this chat; wait for it to finish before starting a goal",
            )
        if result.kind == "duplicate":
            if goal_id is not None:
                await GoalRepository.delete_unstarted(goal_id, user_id)
            return RunStream(finished_frames())

        run = result.run
        if run is not None and run.user_id != user_id:
            raise ApiError(ApiErrorCode.NOT_FOUND, "Chat not found")
        if run is None:
            return RunStream(
                finished_frames(),
                active_run_id=result.waiting_run_id,
                queued_message_id=result.queued_message_id,
                queue_mode=result.queue_mode,
                goal_id=goal_id,
            )
        return RunStream(
            self._frames(run),
            run_id=run.id,
            active_run_id=run.id
            if result.kind in ("busy", "queued", "resumed")
            else None,
            queued_message_id=result.queued_message_id,
            queue_mode=result.queue_mode,
            goal_id=goal_id,
        )

    async def list_queue(self, chat_id: str, user_id: str) -> list[QueuedMessage]:
        """Pending queued messages for `chat_id`, in FIFO order."""
        chat = await ChatRepository.get_owned(chat_id, user_id)
        if chat is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, "Chat not found")
        rows = await MessageRepository.list_queued(chat_id, user_id)
        return [
            QueuedMessage.model_validate(item) for item in to_queued_messages(rows)
        ]

    async def cancel_queued(
        self, chat_id: str, message_id: str, user_id: str
    ) -> None:
        """Cancel a queued message before it runs."""
        chat = await ChatRepository.get_owned(chat_id, user_id)
        if chat is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, "Chat not found")
        outcome = await self._engine.cancel_queued_message(
            chat_id, message_id, user_id
        )
        if outcome == "not_found":
            raise ApiError(ApiErrorCode.NOT_FOUND, "Queued message not found")
        if outcome == "already_delivered":
            raise ApiError(
                ApiErrorCode.CONFLICT,
                "Queued message has already been delivered",
            )

    def attach(self, chat_id: str, user_id: str, run_id: str | None) -> RunStream:
        """Replay the chat's active run from its start and follow it live.
        Nothing running: an empty stream."""
        run = self._engine.active_for_chat(chat_id, run_id)
        if run is None or run.user_id != user_id:
            return RunStream(finished_frames())
        return RunStream(self._frames(run), run_id=run.id)

    async def get(self, run_id: str, user_id: str) -> RunDetail:
        run = await ChatRunRepository.get_for_user(run_id, user_id)
        if run is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, "Run not found")
        pending = (
            await RunRequestRepository.list_pending(run_id)
            if run.status == RUN_WAITING_INPUT
            else []
        )
        children = await ChatRunRepository.list_children_for_user(run_id, user_id)
        return RunDetail(
            id=run.id,
            chat_id=run.chat_id,
            parent_run_id=run.parent_run_id,
            bot_id=run.bot_id,
            bot_name=run.bot.name if getattr(run, "bot", None) is not None else None,
            bot_avatar=run.bot.avatar
            if getattr(run, "bot", None) is not None
            else None,
            goal_id=getattr(run, "goal_id", None),
            status=run.status,
            stop_reason=run.stop_reason,
            trigger=run.trigger,
            agent_type=run.agent_type,
            description=run.description,
            error=run.error,
            model=run.model,
            input_tokens=run.input_tokens,
            output_tokens=run.output_tokens,
            cache_read_tokens=run.cache_read_tokens,
            cache_write_tokens=run.cache_write_tokens,
            total_tokens=run.total_tokens,
            requests=run.requests,
            tool_calls=run.tool_calls,
            cost_usd=float(run.provider_cost_usd)
            if run.provider_cost_usd is not None
            else None,
            started_at=run.started_at,
            completed_at=run.completed_at,
            active=(
                self._engine.get(run_id) is not None or is_child_run_active(run_id)
            ),
            pending_requests=[
                PendingRunRequest.model_validate(item) for item in pending
            ],
            child_runs=[
                ChildRunSummary(
                    id=child.id,
                    parent_run_id=child.parent_run_id or run.id,
                    trigger=child.trigger,
                    bot_id=child.bot_id,
                    bot_name=child.bot.name
                    if getattr(child, "bot", None) is not None
                    else None,
                    bot_avatar=child.bot.avatar
                    if getattr(child, "bot", None) is not None
                    else None,
                    agent_type=child.agent_type,
                    description=child.description,
                    status=child.status,
                    stop_reason=child.stop_reason,
                    error=child.error,
                    model=child.model,
                    input_tokens=child.input_tokens,
                    output_tokens=child.output_tokens,
                    cache_read_tokens=child.cache_read_tokens,
                    cache_write_tokens=child.cache_write_tokens,
                    total_tokens=child.total_tokens,
                    requests=child.requests,
                    tool_calls=child.tool_calls,
                    cost_usd=float(child.provider_cost_usd)
                    if child.provider_cost_usd is not None
                    else None,
                    started_at=child.started_at,
                    completed_at=child.completed_at,
                    active=is_child_run_active(child.id),
                )
                for child in children
            ],
        )

    def stop(self, run_id: str, user_id: str) -> bool:
        return self._engine.stop(run_id, user_id)

    async def answer(
        self,
        run_id: str,
        user_id: str,
        body: RunAnswerRequest,
        timezone: str | None = None,
        capabilities_header: str | None = None,
    ) -> RunStream:
        """Record an answer for a pending `question` `run_request` and resume the
        run once all pending requests have been answered."""
        result = await self._engine.answer_request(
            run_id,
            user_id,
            request_id=body.request_id,
            answer=body.answer,
            timezone=timezone,
            client_capabilities=parse_client_capabilities(capabilities_header),
        )
        if result.kind == "run_not_found":
            raise ApiError(ApiErrorCode.NOT_FOUND, "Run not found")
        if result.kind == "request_not_found":
            raise ApiError(ApiErrorCode.NOT_FOUND, "Request not found")
        if result.kind == "invalid_answer":
            raise ApiError(
                ApiErrorCode.VALIDATION_ERROR,
                result.error or "Invalid answer",
            )
        if result.kind == "run_not_waiting":
            status = result.status or "unknown"
            raise ApiError(
                ApiErrorCode.CONFLICT,
                f"Run is not waiting for input (status '{status}')",
            )
        if result.kind == "request_not_pending":
            status = result.status or "unknown"
            raise ApiError(
                ApiErrorCode.CONFLICT,
                f"Request is already '{status}'",
            )
        if result.kind == "busy":
            raise ApiError(
                ApiErrorCode.CONFLICT, "Another run is already active in this chat"
            )
        if result.kind == "answered" or result.run is None:
            return RunStream(finished_frames(), active_run_id=run_id)
        return RunStream(self._frames(result.run), run_id=result.run.id)

    async def resume(
        self,
        run_id: str,
        user_id: str,
        timezone: str | None = None,
        capabilities_header: str | None = None,
    ) -> RunStream:
        """Continue an `interrupted` run from its stored steps."""
        result = await self._engine.resume(
            run_id,
            user_id,
            timezone=timezone,
            client_capabilities=parse_client_capabilities(capabilities_header),
        )
        if result.kind == "not_found":
            raise ApiError(ApiErrorCode.NOT_FOUND, "Run not found")
        if result.kind == "busy":
            raise ApiError(
                ApiErrorCode.CONFLICT, "Another run is already active in this chat"
            )
        if result.kind == "not_resumable" or result.run is None:
            status = result.status or "unknown"
            raise ApiError(
                ApiErrorCode.CONFLICT,
                f"Run cannot be resumed from status '{status}'",
            )
        return RunStream(self._frames(result.run), run_id=result.run.id)

    @staticmethod
    def _frames(run: ActiveRun) -> AsyncIterator[str]:
        return data_frames(run.broadcaster.subscribe(HEARTBEAT_SECONDS))
