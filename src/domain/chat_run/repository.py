from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    BigInteger,
    ColumnElement,
    Date,
    Numeric,
    cast,
    column,
    delete,
    distinct,
    exists,
    func,
    select,
    true,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB, insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import joinedload

from src.db.engine import session_scope
from src.db.models import (
    Bot,
    Chat,
    ChatRun,
    File,
    McpServer,
    McpToolConfig,
    Message,
    RunRequest,
    ScheduledJob,
    Todo,
)
from src.domain.chat_run.models import (
    RUN_ABORTED,
    RUN_FAILED,
    RUN_INTERRUPTED,
    RUN_RUNNING,
    RUN_WAITING_INPUT,
    STOP_ERROR,
    STOP_TIMEOUT,
    STOP_USER_ABORT,
    TRIGGER_SCHEDULED,
    ChatBusyError,
    DuplicateMessageIdError,
    MessageRecord,
    RunNotRunningError,
    RunRecord,
    RunStart,
    UsageRow,
)
from src.domain.mcp_server.models import MCP_APPROVAL_ALLOW
from src.domain.message.models import (
    QUEUE_STATUS_DELIVERED,
    QUEUE_STATUS_QUEUED,
    QUEUE_STATUS_STARTING,
)
from src.domain.run_request.models import (
    REQUEST_KIND_PERMISSION,
    REQUEST_KIND_QUESTION,
    REQUEST_STATUS_ANSWERED,
    REQUEST_STATUS_CANCELLED,
    REQUEST_STATUS_PENDING,
)
from src.domain.todo.models import TODO_STATUS_IN_PROGRESS, TODO_STATUS_PENDING

DELIVERED_MESSAGE_FILTER = Message.queue_status.is_(None) | (
    Message.queue_status == QUEUE_STATUS_DELIVERED
)


class ChatRunRepository:
    """Lifecycle of a `chat_run`: start, finalise (messages + usage), fail."""

    @staticmethod
    async def start(run: RunStart) -> None:
        """Insert the run with `status = running` before any work happens,
        together with the request that started it."""
        started_at = run.started_at or datetime.now(UTC).replace(tzinfo=None)
        async with session_scope() as session:
            session.add(
                ChatRun(
                    id=run.id,
                    chat_id=run.chat_id,
                    parent_run_id=run.parent_run_id,
                    user_id=run.user_id,
                    bot_id=run.bot_id,
                    goal_id=run.goal_id,
                    status=RUN_RUNNING,
                    trigger=run.trigger,
                    agent_type=run.agent_type,
                    description=run.description,
                    model=run.model,
                    provider="openrouter",
                    started_at=started_at,
                )
            )
            # The run row must exist before the message that references it.
            await session.flush()
            if (
                run.user_message is not None
                and run.chat_id is not None
                and run.user_id is not None
            ):
                await ChatRunRepository._insert_user_message(
                    session,
                    run.user_message,
                    run_id=run.id,
                    chat_id=run.chat_id,
                    user_id=run.user_id,
                    created_at=started_at,
                )

    @staticmethod
    async def get_for_user(run_id: str, user_id: str) -> ChatRun | None:
        async with session_scope() as session:
            return await session.scalar(
                select(ChatRun)
                .options(joinedload(ChatRun.bot))
                .where(ChatRun.id == run_id, ChatRun.user_id == user_id)
            )

    @staticmethod
    async def get_by_id(run_id: str) -> ChatRun | None:
        async with session_scope() as session:
            return await session.get(ChatRun, run_id)

    @staticmethod
    async def get_latest_for_goal(goal_id: str) -> ChatRun | None:
        """Most recent top-level segment run recorded for `goal_id`."""
        async with session_scope() as session:
            return await session.scalar(
                select(ChatRun)
                .where(ChatRun.goal_id == goal_id, ChatRun.parent_run_id.is_(None))
                .order_by(
                    ChatRun.started_at.desc(),
                    ChatRun.created_at.desc(),
                    ChatRun.id.desc(),
                )
                .limit(1)
            )

    @staticmethod
    async def abort_waiting_for_goal(goal_id: str) -> str | None:
        """Abort any `waiting_input` run owned by `goal_id` and cancel its
        pending `run_request` rows so the chat's active-run slot is released."""
        now = datetime.now(UTC).replace(tzinfo=None)
        async with session_scope() as session:
            run_id = await session.scalar(
                update(ChatRun)
                .where(
                    ChatRun.goal_id == goal_id,
                    ChatRun.parent_run_id.is_(None),
                    ChatRun.status == RUN_WAITING_INPUT,
                )
                .values(
                    status=RUN_ABORTED,
                    stop_reason=STOP_USER_ABORT,
                    completed_at=now,
                )
                .returning(ChatRun.id)
            )
            if run_id is not None:
                await session.execute(
                    update(ChatRun)
                    .where(
                        ChatRun.parent_run_id.is_not(None),
                        ChatRun.chat_id
                        == select(ChatRun.chat_id)
                        .where(ChatRun.id == run_id)
                        .scalar_subquery(),
                        ChatRun.status == RUN_WAITING_INPUT,
                    )
                    .values(
                        status=RUN_ABORTED,
                        stop_reason=STOP_USER_ABORT,
                        completed_at=now,
                    )
                )
                await session.execute(
                    update(RunRequest)
                    .where(
                        RunRequest.run_id == run_id,
                        RunRequest.status == REQUEST_STATUS_PENDING,
                    )
                    .values(status=REQUEST_STATUS_CANCELLED)
                )
            return run_id

    @staticmethod
    async def abort_waiting_run(run_id: str) -> bool:
        """Abort a `waiting_input` run by `run_id`, cancel its pending
        `run_request` rows, and settle any todos owned by the run so the chat's
        active-run slot is released cleanly."""
        now = datetime.now(UTC).replace(tzinfo=None)
        async with session_scope() as session:
            aborted = (
                await session.execute(
                    update(ChatRun)
                    .where(
                        ChatRun.id == run_id,
                        ChatRun.status == RUN_WAITING_INPUT,
                    )
                    .values(
                        status=RUN_ABORTED,
                        stop_reason=STOP_TIMEOUT,
                        completed_at=now,
                    )
                    .returning(
                        ChatRun.id,
                        ChatRun.chat_id,
                        ChatRun.trigger,
                        ChatRun.goal_id,
                    )
                )
            ).one_or_none()
            if aborted is None:
                return False
            if aborted.chat_id is not None:
                await session.execute(
                    update(ChatRun)
                    .where(
                        ChatRun.chat_id == aborted.chat_id,
                        ChatRun.parent_run_id.is_not(None),
                        ChatRun.status == RUN_WAITING_INPUT,
                    )
                    .values(
                        status=RUN_ABORTED,
                        stop_reason=STOP_TIMEOUT,
                        completed_at=now,
                    )
                )
            await session.execute(
                update(RunRequest)
                .where(
                    RunRequest.run_id == run_id,
                    RunRequest.status == REQUEST_STATUS_PENDING,
                )
                .values(status=REQUEST_STATUS_CANCELLED)
            )
            if aborted.goal_id is None:
                if aborted.trigger == TRIGGER_SCHEDULED:
                    await session.execute(
                        delete(Todo).where(
                            Todo.chat_id == aborted.chat_id,
                            Todo.run_id == run_id,
                        )
                    )
                else:
                    await session.execute(
                        update(Todo)
                        .where(
                            Todo.chat_id == aborted.chat_id,
                            Todo.run_id == run_id,
                            Todo.status == TODO_STATUS_IN_PROGRESS,
                        )
                        .values(status=TODO_STATUS_PENDING)
                    )
            return True

    @staticmethod
    async def list_children_for_user(parent_run_id: str, user_id: str) -> list[ChatRun]:
        """Child sub-agent and bot-consultation runs spawned by `parent_run_id`, oldest first."""
        async with session_scope() as session:
            rows = await session.scalars(
                select(ChatRun)
                .options(joinedload(ChatRun.bot))
                .where(
                    ChatRun.parent_run_id == parent_run_id,
                    ChatRun.user_id == user_id,
                )
                .order_by(ChatRun.started_at, ChatRun.id)
            )
            return list(rows)

    @staticmethod
    async def save_child_usage(
        run_id: str,
        *,
        usage: Sequence[dict],
        provider_cost_usd: Decimal | None = None,
    ) -> None:
        """Persist incremental usage and cost for a running child run."""
        if not usage:
            return
        async with session_scope() as session:
            await session.execute(
                update(ChatRun)
                .where(
                    ChatRun.id == run_id,
                    ChatRun.status.in_((RUN_RUNNING, RUN_WAITING_INPUT)),
                )
                .values(**ChatRunRepository._usage_columns(usage, provider_cost_usd))
            )

    @staticmethod
    async def pause_child(
        run_id: str,
        *,
        usage: Sequence[dict] = (),
        provider_cost_usd: Decimal = Decimal(0),
    ) -> bool:
        """Transition a running child `chat_run` row to `waiting_input` when a
        child MCP approval bubbles up to the parent turn."""
        async with session_scope() as session:
            updated = await session.scalar(
                update(ChatRun)
                .where(
                    ChatRun.id == run_id,
                    ChatRun.status.in_((RUN_RUNNING, RUN_WAITING_INPUT)),
                )
                .values(
                    status=RUN_WAITING_INPUT,
                    stop_reason=None,
                    completed_at=None,
                    **ChatRunRepository._usage_columns(usage, provider_cost_usd),
                )
                .returning(ChatRun.id)
            )
            return updated is not None

    @staticmethod
    async def resume_child(run_id: str) -> bool:
        """Transition a `waiting_input` child `chat_run` row back to `running`."""
        async with session_scope() as session:
            updated = await session.scalar(
                update(ChatRun)
                .where(
                    ChatRun.id == run_id,
                    ChatRun.status == RUN_WAITING_INPUT,
                )
                .values(
                    status=RUN_RUNNING,
                    stop_reason=None,
                    completed_at=None,
                )
                .returning(ChatRun.id)
            )
            return updated is not None

    @staticmethod
    def checkpoint_child_run_ids(
        checkpoints: Sequence[Mapping[str, Any] | None],
    ) -> list[str]:
        """Collect every `childRunId` (including nested checkpoints) referenced by
        a sequence of `run_request.checkpoint` mappings, deduplicated in order."""
        seen: set[str] = set()
        result: list[str] = []
        stack: list[Mapping[str, Any]] = [
            cp for cp in checkpoints if isinstance(cp, Mapping)
        ]
        while stack:
            cp = stack.pop()
            raw_id = cp.get("childRunId")
            if isinstance(raw_id, str) and raw_id.strip():
                cid = raw_id.strip()
                if cid not in seen:
                    seen.add(cid)
                    result.append(cid)
            nested = cp.get("nestedCheckpoints")
            if isinstance(nested, Mapping):
                for child_cp in nested.values():
                    if isinstance(child_cp, Mapping):
                        stack.append(child_cp)
        return result

    @staticmethod
    async def fail_paused_children(
        child_run_ids: Sequence[str],
        *,
        error: str,
    ) -> int:
        """Mark paused child `chat_run` rows `failed` when their parent run could
        not persist its approval requests, preserving recorded usage/cost."""
        ids = [cid for cid in child_run_ids if isinstance(cid, str) and cid]
        if not ids:
            return 0
        now = datetime.now(UTC).replace(tzinfo=None)
        async with session_scope() as session:
            updated = list(
                await session.scalars(
                    update(ChatRun)
                    .where(
                        ChatRun.id.in_(ids),
                        ChatRun.parent_run_id.is_not(None),
                        ChatRun.status == RUN_WAITING_INPUT,
                    )
                    .values(
                        status=RUN_FAILED,
                        stop_reason=STOP_ERROR,
                        error=error[:1000],
                        completed_at=now,
                    )
                    .returning(ChatRun.id)
                )
            )
            return len(updated)

    @staticmethod
    async def finish_child(
        run_id: str,
        *,
        status: str,
        stop_reason: str | None,
        error: str | None = None,
        usage: Sequence[dict] = (),
        provider_cost_usd: Decimal = Decimal(0),
    ) -> bool:
        """Finalise a running or paused child `chat_run` row without writing chat messages."""
        now = datetime.now(UTC).replace(tzinfo=None)
        async with session_scope() as session:
            updated = await session.scalar(
                update(ChatRun)
                .where(
                    ChatRun.id == run_id,
                    ChatRun.status.in_((RUN_RUNNING, RUN_WAITING_INPUT)),
                )
                .values(
                    status=status,
                    stop_reason=stop_reason,
                    error=error[:1000] if error else None,
                    **ChatRunRepository._usage_columns(usage, provider_cost_usd),
                    completed_at=now,
                )
                .returning(ChatRun.id)
            )
            return updated is not None

    @staticmethod
    async def get_waiting_for_chat(
        chat_id: str, user_id: str | None = None
    ) -> ChatRun | None:
        """The chat's top-level `waiting_input` run, if one is open (optionally scoped to `user_id`)."""
        filters = [
            ChatRun.chat_id == chat_id,
            ChatRun.parent_run_id.is_(None),
            ChatRun.status == RUN_WAITING_INPUT,
        ]
        if user_id is not None:
            filters.append(ChatRun.user_id == user_id)
        async with session_scope() as session:
            return await session.scalar(select(ChatRun).where(*filters))

    @staticmethod
    async def has_non_terminal_run(chat_id: str) -> bool:
        """Whether `chat_id` has a top-level `running`, `waiting_input` or `interrupted` run."""
        async with session_scope() as session:
            return bool(
                await session.scalar(
                    select(
                        exists().where(
                            ChatRun.chat_id == chat_id,
                            ChatRun.parent_run_id.is_(None),
                            ChatRun.status.in_(
                                (RUN_RUNNING, RUN_WAITING_INPUT, RUN_INTERRUPTED)
                            ),
                        )
                    )
                )
            )

    @staticmethod
    async def get_status(run_id: str) -> str | None:
        async with session_scope() as session:
            return await session.scalar(
                select(ChatRun.status).where(ChatRun.id == run_id)
            )

    @staticmethod
    async def get_state(run_id: str) -> tuple[str, str | None] | None:
        async with session_scope() as session:
            row = (
                await session.execute(
                    select(ChatRun.status, ChatRun.stop_reason).where(
                        ChatRun.id == run_id
                    )
                )
            ).first()
            return (row.status, row.stop_reason) if row is not None else None

    @staticmethod
    async def resume(run_id: str, *, from_status: str = RUN_INTERRUPTED) -> bool:
        """Transition an `interrupted` (or `waiting_input`) run back to `running`
        so it can continue from its stored steps. Raises `ChatBusyError` if
        another active run owns the same chat."""
        try:
            async with session_scope() as session:
                updated = await session.scalar(
                    update(ChatRun)
                    .where(ChatRun.id == run_id, ChatRun.status == from_status)
                    .values(
                        status=RUN_RUNNING,
                        stop_reason=None,
                        error=None,
                        completed_at=None,
                    )
                    .returning(ChatRun.id)
                )
                return updated is not None
        except IntegrityError as exc:
            raise ChatBusyError(
                f"Another active run owns the chat for {run_id}"
            ) from exc

    @staticmethod
    async def answer_waiting_questions(
        run_id: str,
        *,
        chat_id: str,
        user_id: str,
        prompt: str,
        build_tool_return,  # Callable[[Sequence[RunRequest]], MessageRecord | None]
        user_message: MessageRecord,
        request_ids: Sequence[str] | None = None,
    ) -> tuple[list[RunRequest], bool, bool]:
        """Atomically mark every eligible pending `question` request on `run_id`
        (restricted to `request_ids` when provided) as `answered`, append its
        synthetic tool-return row (if any) and the user reply row, and
        transition `run_id` from `waiting_input` to `running` when no other
        pending requests remain — all in ONE transaction.

        Returns `(answered_requests, has_remaining_pending, resumed)`.
        Raises `DuplicateMessageIdError` (rolling back the transaction) if
        `user_message.id` already belongs to another chat, user or delivered row.
        """
        if request_ids is not None and not request_ids:
            return [], False, False
        now = datetime.now(UTC).replace(tzinfo=None)
        async with session_scope() as session:
            # Lock the parent `chat_run` first so concurrent message replies and
            # `/answers` requests always acquire row locks in the same order.
            chat_run = await session.scalar(
                select(ChatRun)
                .where(
                    ChatRun.id == run_id,
                    ChatRun.chat_id == chat_id,
                    ChatRun.user_id == user_id,
                    ChatRun.status == RUN_WAITING_INPUT,
                )
                .with_for_update()
            )
            if chat_run is None:
                return [], False, False

            req_stmt = select(RunRequest).where(
                RunRequest.run_id == run_id,
                RunRequest.kind == REQUEST_KIND_QUESTION,
                RunRequest.status == REQUEST_STATUS_PENDING,
            )
            if request_ids is not None:
                req_stmt = req_stmt.where(RunRequest.id.in_(tuple(request_ids)))
            questions = list(
                await session.scalars(
                    req_stmt.order_by(
                        RunRequest.created_at, RunRequest.id
                    ).with_for_update()
                )
            )
            if not questions:
                return [], False, False

            answer = {
                "messageId": user_message.id,
                "text": prompt,
                "via": "message",
            }
            for req in questions:
                req.status = REQUEST_STATUS_ANSWERED
                req.answer = answer
                req.answered_at = now
            await session.flush()

            bounds = (
                await session.execute(
                    select(
                        func.max(Message.seq).label("max_seq"),
                        func.max(Message.created_at).label("max_ts"),
                    ).where(Message.run_id == run_id, DELIVERED_MESSAGE_FILTER)
                )
            ).first()
            next_seq = ((bounds.max_seq if bounds else None) or 0) + 1
            max_ts = bounds.max_ts if bounds else None
            stamp = max(now, max_ts) if max_ts is not None else now

            tool_return_message = build_tool_return(questions)
            if tool_return_message is not None:
                await session.execute(
                    insert(Message)
                    .values(
                        id=tool_return_message.id,
                        chat_id=chat_id,
                        user_id=user_id,
                        role=tool_return_message.role,
                        content=tool_return_message.content,
                        kind=tool_return_message.kind,
                        seq=next_seq,
                        run_id=run_id,
                        created_at=stamp,
                    )
                    .on_conflict_do_nothing(index_elements=[Message.id])
                )
                next_seq += 1

            stmt = insert(Message).values(
                id=user_message.id,
                chat_id=chat_id,
                user_id=user_id,
                role=user_message.role,
                content=user_message.content,
                kind=user_message.kind,
                seq=next_seq,
                run_id=run_id,
                created_at=stamp,
            )
            written_id = await session.scalar(
                stmt.on_conflict_do_update(
                    index_elements=[Message.id],
                    set_={
                        "run_id": run_id,
                        "seq": next_seq,
                        "queue_status": QUEUE_STATUS_DELIVERED,
                        "created_at": stamp,
                        "content": user_message.content,
                    },
                    where=(
                        (Message.chat_id == chat_id)
                        & (Message.user_id == user_id)
                        & Message.queue_status.in_(
                            (QUEUE_STATUS_QUEUED, QUEUE_STATUS_STARTING)
                        )
                    ),
                ).returning(Message.id)
            )
            if written_id is None:
                raise DuplicateMessageIdError(
                    f"message id {user_message.id} is already owned elsewhere"
                )
            if user_message.file_keys:
                await session.execute(
                    update(File)
                    .where(
                        File.chat_id == chat_id,
                        File.s3_key.in_(user_message.file_keys),
                        File.message_id.is_(None),
                    )
                    .values(message_id=user_message.id)
                )

            has_remaining = bool(
                await session.scalar(
                    select(
                        exists().where(
                            RunRequest.run_id == run_id,
                            RunRequest.status == REQUEST_STATUS_PENDING,
                        )
                    )
                )
            )
            resumed = False
            if not has_remaining:
                updated_run = await session.scalar(
                    update(ChatRun)
                    .where(
                        ChatRun.id == run_id,
                        ChatRun.status == RUN_WAITING_INPUT,
                    )
                    .values(
                        status=RUN_RUNNING,
                        stop_reason=None,
                        error=None,
                        completed_at=None,
                    )
                    .returning(ChatRun.id)
                )
                resumed = updated_run is not None
            return questions, has_remaining, resumed

    @staticmethod
    async def deny_waiting_permissions(
        run_id: str,
        *,
        chat_id: str,
        user_id: str,
        note: str,
        build_tool_return,  # Callable[[Sequence[RunRequest], dict[str, str]], MessageRecord | None]
        user_message: MessageRecord,
        request_ids: Sequence[str] | None = None,
    ) -> tuple[list[RunRequest], bool, bool]:
        """Atomically auto-deny every pending `permission` request on `run_id`
        when *only* `permission` requests are waiting, append the synthetic
        denial tool-return row and the steering user message row, and transition
        `run_id` from `waiting_input` back to `running` — all in ONE transaction.

        Returns `(denied_requests, has_remaining_pending, resumed)`.
        """
        if request_ids is not None and not request_ids:
            return [], False, False
        now = datetime.now(UTC).replace(tzinfo=None)
        async with session_scope() as session:
            chat_run = await session.scalar(
                select(ChatRun)
                .where(
                    ChatRun.id == run_id,
                    ChatRun.chat_id == chat_id,
                    ChatRun.user_id == user_id,
                    ChatRun.status == RUN_WAITING_INPUT,
                )
                .with_for_update()
            )
            if chat_run is None:
                return [], False, False

            all_pending = list(
                await session.scalars(
                    select(RunRequest)
                    .where(
                        RunRequest.run_id == run_id,
                        RunRequest.status == REQUEST_STATUS_PENDING,
                    )
                    .order_by(RunRequest.created_at, RunRequest.id)
                    .with_for_update()
                )
            )
            if not all_pending or any(
                req.kind != REQUEST_KIND_PERMISSION for req in all_pending
            ):
                return [], False, False
            if request_ids is not None:
                eligible_set = set(request_ids)
                if any(req.id not in eligible_set for req in all_pending):
                    return [], False, False

            answer = {
                "decision": "deny",
                "approved": False,
                "note": note,
                "messageId": user_message.id,
                "via": "message",
            }
            for req in all_pending:
                req.status = REQUEST_STATUS_ANSWERED
                req.answer = answer
                req.answered_at = now
            denied_child_ids = ChatRunRepository.checkpoint_child_run_ids(
                [req.checkpoint for req in all_pending]
            )
            if denied_child_ids:
                await session.execute(
                    update(ChatRun)
                    .where(
                        ChatRun.id.in_(denied_child_ids),
                        ChatRun.chat_id == chat_id,
                        ChatRun.parent_run_id.is_not(None),
                        ChatRun.status == RUN_WAITING_INPUT,
                    )
                    .values(
                        status=RUN_ABORTED,
                        stop_reason=STOP_USER_ABORT,
                        completed_at=now,
                    )
                )
            await session.flush()

            run_contents = list(
                await session.scalars(
                    select(Message.content).where(
                        Message.run_id == run_id, DELIVERED_MESSAGE_FILTER
                    )
                )
            )
            call_tool_names: dict[str, str] = {}
            for content in run_contents:
                if not isinstance(content, dict):
                    continue
                parts = content.get("parts")
                if not isinstance(parts, list):
                    continue
                for part in parts:
                    if (
                        isinstance(part, dict)
                        and part.get("part_kind") == "tool-call"
                        and isinstance(part.get("tool_call_id"), str)
                        and isinstance(part.get("tool_name"), str)
                    ):
                        call_tool_names[part["tool_call_id"]] = part["tool_name"]

            bounds = (
                await session.execute(
                    select(
                        func.max(Message.seq).label("max_seq"),
                        func.max(Message.created_at).label("max_ts"),
                    ).where(Message.run_id == run_id, DELIVERED_MESSAGE_FILTER)
                )
            ).first()
            next_seq = ((bounds.max_seq if bounds else None) or 0) + 1
            max_ts = bounds.max_ts if bounds else None
            stamp = max(now, max_ts) if max_ts is not None else now

            tool_return_message = build_tool_return(all_pending, call_tool_names)
            if tool_return_message is not None:
                await session.execute(
                    insert(Message)
                    .values(
                        id=tool_return_message.id,
                        chat_id=chat_id,
                        user_id=user_id,
                        role=tool_return_message.role,
                        content=tool_return_message.content,
                        kind=tool_return_message.kind,
                        seq=next_seq,
                        run_id=run_id,
                        created_at=stamp,
                    )
                    .on_conflict_do_nothing(index_elements=[Message.id])
                )
                next_seq += 1

            stmt = insert(Message).values(
                id=user_message.id,
                chat_id=chat_id,
                user_id=user_id,
                role=user_message.role,
                content=user_message.content,
                kind=user_message.kind,
                seq=next_seq,
                run_id=run_id,
                created_at=stamp,
            )
            written_id = await session.scalar(
                stmt.on_conflict_do_update(
                    index_elements=[Message.id],
                    set_={
                        "run_id": run_id,
                        "seq": next_seq,
                        "queue_status": QUEUE_STATUS_DELIVERED,
                        "created_at": stamp,
                        "content": user_message.content,
                    },
                    where=(
                        (Message.chat_id == chat_id)
                        & (Message.user_id == user_id)
                        & Message.queue_status.in_(
                            (QUEUE_STATUS_QUEUED, QUEUE_STATUS_STARTING)
                        )
                    ),
                ).returning(Message.id)
            )
            if written_id is None:
                raise DuplicateMessageIdError(
                    f"message id {user_message.id} is already owned elsewhere"
                )
            if user_message.file_keys:
                await session.execute(
                    update(File)
                    .where(
                        File.chat_id == chat_id,
                        File.s3_key.in_(user_message.file_keys),
                        File.message_id.is_(None),
                    )
                    .values(message_id=user_message.id)
                )

            updated_run = await session.scalar(
                update(ChatRun)
                .where(
                    ChatRun.id == run_id,
                    ChatRun.status == RUN_WAITING_INPUT,
                )
                .values(
                    status=RUN_RUNNING,
                    stop_reason=None,
                    error=None,
                    completed_at=None,
                )
                .returning(ChatRun.id)
            )
            return all_pending, False, updated_run is not None

    @staticmethod
    async def answer_waiting_request(
        run_id: str,
        *,
        user_id: str,
        request_id: str,
        normalize_answer,  # Callable[[RunRequest], dict[str, Any]]
    ) -> tuple[str, ChatRun | None, list[RunRequest], str | None]:
        """Atomically record the user's answer for one pending `run_request` on
        a `waiting_input` run, and transition the run back to `running` once no
        pending requests remain.

        Returns `(outcome, run, answered_requests, status_detail)` where
        `outcome` is one of:
        - `"run_not_found"`
        - `"run_not_waiting"` (`status_detail` = current run status)
        - `"request_not_found"`
        - `"request_not_pending"` (`status_detail` = current request status)
        - `"answered"` (other pending requests keep the run in `waiting_input`)
        - `"resumed"` (all pending requests answered; run is now `running`,
          `answered_requests` holds all answered requests on `run_id`)
        """
        now = datetime.now(UTC).replace(tzinfo=None)
        async with session_scope() as session:
            chat_run = await session.scalar(
                select(ChatRun)
                .where(ChatRun.id == run_id, ChatRun.user_id == user_id)
                .with_for_update()
            )
            if chat_run is None or chat_run.chat_id is None:
                return "run_not_found", None, [], None
            if chat_run.status != RUN_WAITING_INPUT:
                return "run_not_waiting", chat_run, [], chat_run.status

            req = await session.scalar(
                select(RunRequest)
                .where(RunRequest.id == request_id, RunRequest.run_id == run_id)
                .with_for_update()
            )
            if req is None:
                return "request_not_found", chat_run, [], None
            if req.status != REQUEST_STATUS_PENDING:
                return "request_not_pending", chat_run, [], req.status

            normalized = normalize_answer(req)
            req.status = REQUEST_STATUS_ANSWERED
            req.answer = normalized
            req.answered_at = now

            if (
                req.kind == "permission"
                and normalized.get("approved") is True
                and isinstance(req.payload, dict)
                and req.payload.get("reason") == "mcp_tool_approval"
            ):
                raw_scope = normalized.get("scope", "once")
                raw_server_id = req.payload.get("serverId")
                server_id = (
                    raw_server_id.strip()
                    if isinstance(raw_server_id, str) and raw_server_id.strip()
                    else None
                )
                if server_id and raw_scope in ("chat", "bot", "server"):
                    chat_meta = (
                        await session.execute(
                            select(Chat.bot_id, Chat.is_incognito).where(
                                Chat.id == chat_run.chat_id,
                                Chat.user_id == user_id,
                            )
                        )
                    ).first()
                    chat_bot_id = chat_meta.bot_id if chat_meta is not None else None
                    is_chat_incognito = (
                        chat_meta.is_incognito if chat_meta is not None else None
                    )
                    effective_bot_scope_id: str | None = None
                    if raw_scope == "bot":
                        raw_bot_id = req.payload.get("botId")
                        payload_bot_id = (
                            raw_bot_id.strip()
                            if isinstance(raw_bot_id, str) and raw_bot_id.strip()
                            else None
                        )
                        target_bot_id = (
                            payload_bot_id or chat_run.bot_id or chat_bot_id
                        )
                        if target_bot_id is not None and is_chat_incognito is False:
                            effective_bot_scope_id = target_bot_id
                            bot_row = await session.scalar(
                                select(Bot)
                                .where(
                                    Bot.id == target_bot_id,
                                    Bot.user_id == user_id,
                                )
                                .with_for_update()
                            )
                            if bot_row is not None:
                                current = list(bot_row.approved_mcp_server_ids or ())
                                if server_id not in current:
                                    bot_row.approved_mcp_server_ids = [
                                        *current,
                                        server_id,
                                    ]
                                    bot_row.updated_at = now
                        else:
                            chat_row = await session.scalar(
                                select(Chat)
                                .where(
                                    Chat.id == chat_run.chat_id,
                                    Chat.user_id == user_id,
                                )
                                .with_for_update()
                            )
                            if chat_row is not None:
                                current = list(chat_row.approved_mcp_server_ids or ())
                                if server_id not in current:
                                    chat_row.approved_mcp_server_ids = [
                                        *current,
                                        server_id,
                                    ]
                    elif raw_scope == "chat":
                        chat_row = await session.scalar(
                            select(Chat)
                            .where(
                                Chat.id == chat_run.chat_id,
                                Chat.user_id == user_id,
                            )
                            .with_for_update()
                        )
                        if chat_row is not None:
                            current = list(chat_row.approved_mcp_server_ids or ())
                            if server_id not in current:
                                chat_row.approved_mcp_server_ids = [
                                    *current,
                                    server_id,
                                ]
                    elif raw_scope == "server":
                        run_msg_contents = list(
                            await session.scalars(
                                select(Message.content).where(
                                    Message.run_id == run_id
                                )
                            )
                        )
                        has_incognito_msg = any(
                            isinstance(content, dict)
                            and isinstance(content.get("metadata"), dict)
                            and bool(content["metadata"].get("incognito"))
                            for content in run_msg_contents
                        )
                        if is_chat_incognito is False and not has_incognito_msg:
                            await session.execute(
                                update(McpServer)
                                .where(
                                    McpServer.id == server_id,
                                    McpServer.user_id == user_id,
                                )
                                .values(
                                    approval_policy=MCP_APPROVAL_ALLOW,
                                    updated_at=now,
                                )
                            )
                    # Auto-approve any sibling pending MCP approval requests on
                    # this same run for the newly trusted server (matching the
                    # same target bot under `scope == "bot"`) so parallel tool
                    # calls in one step never require repeated taps without
                    # leaking bot-scoped trust across distinct consulted bots.
                    sibling_pending = list(
                        await session.scalars(
                            select(RunRequest)
                            .where(
                                RunRequest.run_id == run_id,
                                RunRequest.id != req.id,
                                RunRequest.kind == "permission",
                                RunRequest.status == REQUEST_STATUS_PENDING,
                            )
                            .with_for_update()
                        )
                    )
                    for sibling in sibling_pending:
                        sib_payload = (
                            sibling.payload if isinstance(sibling.payload, dict) else {}
                        )
                        if (
                            sib_payload.get("reason") != "mcp_tool_approval"
                            or sib_payload.get("serverId") != server_id
                        ):
                            continue
                        if effective_bot_scope_id is not None:
                            sib_raw_bot = sib_payload.get("botId")
                            sib_bot_id = (
                                (
                                    sib_raw_bot.strip()
                                    if isinstance(sib_raw_bot, str)
                                    and sib_raw_bot.strip()
                                    else None
                                )
                                or chat_run.bot_id
                                or chat_bot_id
                            )
                            if sib_bot_id != effective_bot_scope_id:
                                continue
                        sibling.status = REQUEST_STATUS_ANSWERED
                        sibling.answer = dict(normalized)
                        sibling.answered_at = now
            elif (
                req.kind == "permission"
                and normalized.get("approved") is True
                and isinstance(req.payload, dict)
                and req.payload.get("reason") == "mcp_tool_schema_drift"
            ):
                raw_server_id = req.payload.get("serverId")
                raw_tool_name = req.payload.get("rawToolName")
                observed_hash = req.payload.get("observedHash")
                if (
                    isinstance(raw_server_id, str)
                    and raw_server_id.strip()
                    and isinstance(raw_tool_name, str)
                    and raw_tool_name.strip()
                ):
                    owned_server = await session.scalar(
                        select(McpServer.id).where(
                            McpServer.id == raw_server_id.strip(),
                            McpServer.user_id == user_id,
                        )
                    )
                    if owned_server is not None:
                        tool_cfg = await session.scalar(
                            select(McpToolConfig)
                            .where(
                                McpToolConfig.server_id == owned_server,
                                McpToolConfig.tool_name == raw_tool_name.strip(),
                            )
                            .with_for_update()
                        )
                        if tool_cfg is not None and (
                            not isinstance(observed_hash, str)
                            or tool_cfg.pending_definition_hash in (None, observed_hash)
                        ):
                            if isinstance(observed_hash, str) and observed_hash:
                                tool_cfg.definition_hash = observed_hash
                            elif tool_cfg.pending_definition_hash is not None:
                                tool_cfg.definition_hash = (
                                    tool_cfg.pending_definition_hash
                                )
                            observed_ro = req.payload.get("observedReadOnlyHint")
                            if isinstance(observed_ro, bool):
                                tool_cfg.read_only_hint = observed_ro
                            elif tool_cfg.pending_read_only_hint is not None:
                                tool_cfg.read_only_hint = (
                                    tool_cfg.pending_read_only_hint
                                )
                            if "newDescription" in req.payload:
                                new_desc = req.payload.get("newDescription")
                                if new_desc is None or isinstance(new_desc, str):
                                    tool_cfg.description = new_desc
                            elif tool_cfg.pending_description is not None:
                                tool_cfg.description = tool_cfg.pending_description
                            tool_cfg.schema_drifted = False
                            tool_cfg.drift_reason = None
                            tool_cfg.pending_definition_hash = None
                            tool_cfg.pending_description = None
                            tool_cfg.pending_read_only_hint = None
                            tool_cfg.updated_at = now

            await session.flush()

            has_remaining = bool(
                await session.scalar(
                    select(
                        exists().where(
                            RunRequest.run_id == run_id,
                            RunRequest.status == REQUEST_STATUS_PENDING,
                        )
                    )
                )
            )
            if has_remaining:
                return "answered", chat_run, [req], RUN_WAITING_INPUT

            answered = list(
                await session.scalars(
                    select(RunRequest)
                    .where(
                        RunRequest.run_id == run_id,
                        RunRequest.status == REQUEST_STATUS_ANSWERED,
                    )
                    .order_by(RunRequest.created_at, RunRequest.id)
                )
            )
            chat_run.status = RUN_RUNNING
            chat_run.stop_reason = None
            chat_run.error = None
            chat_run.completed_at = None
            await session.flush()
            return "resumed", chat_run, answered, RUN_RUNNING

    @staticmethod
    async def abort_unstarted(run_id: str) -> bool:
        """Abort a `running` run that was stopped before acquiring a slot."""
        async with session_scope() as session:
            updated = await session.scalar(
                update(ChatRun)
                .where(ChatRun.id == run_id, ChatRun.status == RUN_RUNNING)
                .values(
                    status=RUN_ABORTED,
                    stop_reason=STOP_USER_ABORT,
                    completed_at=datetime.now(UTC).replace(tzinfo=None),
                )
                .returning(ChatRun.id)
            )
            return updated is not None

    @staticmethod
    async def mark_interrupted(run_id: str, error: str) -> bool:
        """Restore a `running` run back to `interrupted` without touching any
        stored steps or answered requests, so `/resume` can retry it."""
        async with session_scope() as session:
            updated = await session.scalar(
                update(ChatRun)
                .where(ChatRun.id == run_id, ChatRun.status == RUN_RUNNING)
                .values(
                    status=RUN_INTERRUPTED,
                    stop_reason=None,
                    error=error[:1000],
                    completed_at=datetime.now(UTC).replace(tzinfo=None),
                )
                .returning(ChatRun.id)
            )
            return updated is not None

    @staticmethod
    async def interrupt_running(error: str) -> list[str]:
        """Mark every run still `running` as `interrupted`: the process that
        was executing it is gone. Their stored steps stay. Returns the ids."""
        async with session_scope() as session:
            ids = await session.scalars(
                update(ChatRun)
                .where(ChatRun.status == RUN_RUNNING)
                .values(
                    status=RUN_INTERRUPTED,
                    error=error[:1000],
                    completed_at=datetime.now(UTC).replace(tzinfo=None),
                )
                .returning(ChatRun.id)
            )
            return list(ids)

    @staticmethod
    def _usage_columns(
        usage: Sequence[dict], provider_cost_usd: Decimal | None = None
    ) -> dict:
        tokens = [entry.get("tokens") or {} for entry in usage]
        input_tokens = sum(int(t.get("input") or 0) for t in tokens)
        output_tokens = sum(int(t.get("output") or 0) for t in tokens)
        values: dict = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "cache_read_tokens": sum(int(t.get("cacheRead") or 0) for t in tokens),
            "cache_write_tokens": sum(int(t.get("cacheWrite") or 0) for t in tokens),
            "requests": sum(int(e.get("requests") or 0) for e in usage),
            "tool_calls": sum(int(e.get("toolCalls") or 0) for e in usage),
            "usage": {"calls": list(usage)},
        }
        if provider_cost_usd is not None:
            values["provider_cost_usd"] = provider_cost_usd
        return values

    @staticmethod
    async def save(run: RunRecord) -> list[RunRequest]:
        """
        Finalise the `running` row with its usage, cost, messages and any
        pending `run_request` rows in ONE transaction. A replay of an
        already-stored message inserts nothing. Raises when the row is not
        `running` any more.
        """
        now = datetime.now(UTC).replace(tzinfo=None)
        completed_at = None if run.status == RUN_WAITING_INPUT else now

        async with session_scope() as session:
            updated = await session.scalar(
                update(ChatRun)
                .where(ChatRun.id == run.id, ChatRun.status == RUN_RUNNING)
                .values(
                    status=run.status,
                    stop_reason=run.stop_reason,
                    trigger=run.trigger,
                    error=run.error,
                    model=run.model,
                    **ChatRunRepository._usage_columns(
                        run.usage, run.provider_cost_usd
                    ),
                    completed_at=completed_at,
                )
                .returning(ChatRun.id)
            )
            if updated is None:
                raise RunNotRunningError(f"chat_run {run.id} is not running")

            if run.user_message is not None:
                await ChatRunRepository._insert_user_message(
                    session,
                    run.user_message,
                    run_id=run.id,
                    chat_id=run.chat_id,
                    user_id=run.user_id,
                    created_at=run.started_at or now,
                )

            assistant_message_id = run.assistant_message_id
            if assistant_message_id is not None:
                for message in run.assistant_messages:
                    await ChatRunRepository._insert_message(session, run, message, now)
                assistant_file_keys = tuple(
                    dict.fromkeys(
                        key
                        for message in run.assistant_messages
                        for key in message.file_keys
                    )
                )
                if assistant_file_keys:
                    await session.execute(
                        update(File)
                        .where(
                            File.chat_id == run.chat_id,
                            File.s3_key.in_(assistant_file_keys),
                            File.message_id.is_(None),
                        )
                        .values(message_id=assistant_message_id)
                    )
                if run.scheduled_job_ids:
                    await session.execute(
                        update(ScheduledJob)
                        .where(ScheduledJob.job_id.in_(run.scheduled_job_ids))
                        .values(source_message_id=assistant_message_id)
                    )

            stored_requests: list[RunRequest] = []
            if run.pending_requests:
                existing_rows = list(
                    await session.scalars(
                        select(RunRequest).where(
                            RunRequest.run_id == run.id,
                            RunRequest.status == REQUEST_STATUS_PENDING,
                        )
                    )
                )
                existing_by_call = {
                    row.tool_call_id: row
                    for row in existing_rows
                    if row.tool_call_id is not None
                }
                for req in run.pending_requests:
                    if req.tool_call_id is not None:
                        existing = existing_by_call.get(req.tool_call_id)
                        if existing is not None:
                            stored_requests.append(existing)
                            continue
                    row = RunRequest(
                        id=req.id,
                        run_id=req.run_id,
                        kind=req.kind,
                        status=REQUEST_STATUS_PENDING,
                        tool_call_id=req.tool_call_id,
                        tool_name=req.tool_name,
                        payload=req.payload,
                        checkpoint=req.checkpoint,
                    )
                    session.add(row)
                    if req.tool_call_id is not None:
                        existing_by_call[req.tool_call_id] = row
                    stored_requests.append(row)
            return stored_requests

    @staticmethod
    async def mark_failed(
        run_id: str, error: str, user_message: MessageRecord | None = None
    ) -> None:
        """
        Mark a run `failed` in its own transaction, e.g. after the final
        transaction rolled back, and store the user's request with it. A run
        that already reached a terminal status is left untouched.
        """
        async with session_scope() as session:
            failed = (
                await session.execute(
                    update(ChatRun)
                    .where(ChatRun.id == run_id, ChatRun.status == RUN_RUNNING)
                    .values(
                        status=RUN_FAILED,
                        stop_reason=STOP_ERROR,
                        error=error[:1000],
                        completed_at=datetime.now(UTC).replace(tzinfo=None),
                    )
                    .returning(ChatRun.chat_id, ChatRun.user_id, ChatRun.started_at)
                )
            ).first()
            if failed is None or user_message is None:
                return

            await ChatRunRepository._insert_user_message(
                session,
                user_message,
                run_id=run_id,
                chat_id=failed.chat_id,
                user_id=failed.user_id,
                created_at=failed.started_at,
            )

    @staticmethod
    async def _insert_user_message(
        session,
        message: MessageRecord,
        *,
        run_id: str,
        chat_id: str,
        user_id: str,
        created_at: datetime,
    ) -> None:
        """Insert the run's request row and link its uploaded files to it.

        When the row already exists as a queued/starting message, promote it
        into the new run at `seq = 0`."""
        stmt = insert(Message).values(
            id=message.id,
            chat_id=chat_id,
            user_id=user_id,
            role=message.role,
            content=message.content,
            kind=message.kind,
            seq=message.seq,
            run_id=run_id,
            created_at=created_at,
        )
        await session.execute(
            stmt.on_conflict_do_update(
                index_elements=[Message.id],
                set_={
                    "run_id": run_id,
                    "seq": message.seq,
                    "queue_status": QUEUE_STATUS_DELIVERED,
                    "created_at": created_at,
                    "content": message.content,
                },
                where=(
                    (Message.chat_id == chat_id)
                    & (Message.user_id == user_id)
                    & Message.queue_status.in_(
                        (QUEUE_STATUS_QUEUED, QUEUE_STATUS_STARTING)
                    )
                ),
            )
        )
        if message.file_keys:
            await session.execute(
                update(File)
                .where(
                    File.chat_id == chat_id,
                    File.s3_key.in_(message.file_keys),
                    File.message_id.is_(None),
                )
                .values(message_id=message.id)
            )

    @staticmethod
    async def save_steps(
        run_id: str,
        *,
        chat_id: str,
        user_id: str,
        messages: Sequence[MessageRecord],
        usage: Sequence[dict] | None = None,
        provider_cost_usd: Decimal | None = None,
    ) -> None:
        """Store the completed steps of a running run as they happen, so a
        crash keeps them. A step stored before is left as it is. When `usage`
        is given, updates the running row's incremental usage and cost in the
        same transaction."""
        if not messages and usage is None:
            return
        now = datetime.now(UTC).replace(tzinfo=None)
        async with session_scope() as session:
            for message in messages:
                await session.execute(
                    insert(Message)
                    .values(
                        id=message.id,
                        chat_id=chat_id,
                        user_id=user_id,
                        role=message.role,
                        content=message.content,
                        kind=message.kind,
                        seq=message.seq,
                        compacted=message.compacted,
                        run_id=run_id,
                        created_at=now,
                    )
                    .on_conflict_do_nothing(index_elements=[Message.id])
                )
            if usage is not None:
                await session.execute(
                    update(ChatRun)
                    .where(ChatRun.id == run_id, ChatRun.status == RUN_RUNNING)
                    .values(
                        **ChatRunRepository._usage_columns(usage, provider_cost_usd)
                    )
                )

    @staticmethod
    async def _insert_message(
        session, run: RunRecord, message: MessageRecord, created_at: datetime
    ) -> None:
        """Insert a row of the final record; one already stored at a step
        boundary gets the final content (e.g. the files of the turn)."""
        values = {
            "id": message.id,
            "chat_id": run.chat_id,
            "user_id": run.user_id,
            "role": message.role,
            "content": message.content,
            "kind": message.kind,
            "seq": message.seq,
            "compacted": message.compacted,
            "run_id": run.id,
            "created_at": created_at,
        }
        update_fields: dict[str, object] = {"content": message.content}
        if message.compacted:
            update_fields["compacted"] = True
        await session.execute(
            insert(Message)
            .values(**values)
            .on_conflict_do_update(index_elements=[Message.id], set_=update_fields)
        )

    @staticmethod
    def _sum_int(value: ColumnElement) -> ColumnElement:
        """Sum of a JSON number field, a missing one counting as 0."""
        return func.sum(func.coalesce(value.astext.cast(BigInteger), 0))

    @staticmethod
    async def usage_by_day_and_model(
        user_id: str, start: date, end: date
    ) -> tuple[list[UsageRow], int]:
        """What the user's model calls added up to per UTC day and model,
        newest day first, for runs that ended from `start` to `end`
        (inclusive), and the number of those runs. Calls are read from the
        usage stored with each run, so a run that used several models (the
        chat model plus the small model) counts towards each."""
        window_start = datetime.combine(start, datetime.min.time())
        window_end = datetime.combine(end + timedelta(days=1), datetime.min.time())
        in_window = (
            ChatRun.user_id == user_id,
            ChatRun.completed_at >= window_start,
            ChatRun.completed_at < window_end,
        )
        call = (
            func.jsonb_array_elements(ChatRun.usage["calls"])
            .table_valued(column("value", JSONB))
            .lateral("call")
        )

        day = cast(ChatRun.completed_at, Date).label("day")
        model = func.regexp_replace(
            func.coalesce(call.c.value["model"].astext, "unknown"), "^openrouter:", ""
        ).label("model")
        cost_usd = func.sum(
            func.coalesce(call.c.value["costUsd"].astext.cast(Numeric), 0)
        ).label("cost_usd")
        bot_id = ChatRun.bot_id.label("bot_id")
        bot_name = Bot.name.label("bot_name")
        by_day_and_model = (
            select(
                day,
                model,
                bot_id,
                bot_name,
                func.count(distinct(ChatRun.id)).label("runs"),
                ChatRunRepository._sum_int(call.c.value["requests"]).label("requests"),
                ChatRunRepository._sum_int(call.c.value["tokens"]["input"]).label(
                    "input_tokens"
                ),
                ChatRunRepository._sum_int(call.c.value["tokens"]["output"]).label(
                    "output_tokens"
                ),
                cost_usd,
            )
            .select_from(ChatRun)
            .outerjoin(Bot, Bot.id == ChatRun.bot_id)
            .join(call, true())
            .where(*in_window)
            .group_by(day, model, bot_id, bot_name)
            .order_by(day.desc(), cost_usd.desc(), model, bot_id.nulls_first())
        )
        run_count = (
            select(func.count())
            .select_from(ChatRun)
            .where(
                *in_window,
                func.jsonb_typeof(ChatRun.usage["calls"]) == "array",
            )
        )
        async with session_scope() as session:
            rows = await session.execute(by_day_and_model)
            runs = await session.scalar(run_count)
        return (
            [
                UsageRow(
                    day=row.day,
                    model=row.model,
                    runs=row.runs,
                    requests=row.requests,
                    input_tokens=row.input_tokens,
                    output_tokens=row.output_tokens,
                    cost_usd=row.cost_usd,
                    bot_id=row.bot_id,
                    bot_name=row.bot_name,
                )
                for row in rows
            ],
            runs or 0,
        )
