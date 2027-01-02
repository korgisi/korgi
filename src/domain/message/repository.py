from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import (
    cast,
    column,
    delete,
    exists,
    func,
    literal,
    literal_column,
    select,
    true,
    tuple_,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB, REGCONFIG, insert
from sqlalchemy.orm import joinedload

from src.core.quotes import extract_turn_text
from src.db.engine import session_scope
from src.db.models import Chat, ChatRun, File, Message
from src.domain.message.models import (
    QUEUE_MODE_STEER,
    QUEUE_STATUS_DELIVERED,
    QUEUE_STATUS_QUEUED,
    QUEUE_STATUS_STARTING,
    AssistantTurn,
    CancelQueuedOutcome,
    ChatSearchResult,
    ChatSearchSnippet,
    EnqueueHandoffResult,
    QueuedMessageRecord,
    QuotableTurn,
)
from src.domain.message.pagination import (
    BATCH_ROW_MULTIPLIER,
    DEFAULT_CHAT_MESSAGES_LIMIT,
    MIN_BATCH_ROWS,
    MessagePage,
    failed_user_run_ids,
    has_complete_groups,
    slice_newest_ui_groups,
    starts_ui_message,
)

CHAT_ORDER = (Message.created_at, Message.seq, Message.id)
PENDING_QUEUE_STATUSES = (QUEUE_STATUS_QUEUED, QUEUE_STATUS_STARTING)
DELIVERED_FILTER = Message.queue_status.is_(None) | (
    Message.queue_status == QUEUE_STATUS_DELIVERED
)
SEARCHABLE_ROLES = ("user", "assistant")
SEARCHABLE_PART_KINDS = ("user-prompt", "text")
SEARCH_HEADLINE_OPTIONS = (
    "MaxWords=35, MinWords=12, MaxFragments=1, StartSel=**, StopSel=**"
)


class MessageRepository:
    """Reads, queueing and compaction writes over the `message` table, in chat order (created_at, seq, id)."""

    @staticmethod
    async def message_exists(msg_id: str) -> bool:
        async with session_scope() as session:
            return bool(
                await session.scalar(select(exists().where(Message.id == msg_id)))
            )

    @staticmethod
    async def get_by_id(msg_id: str) -> Message | None:
        async with session_scope() as session:
            return await session.get(Message, msg_id)

    @staticmethod
    async def enqueue(record: QueuedMessageRecord) -> tuple[Message, bool]:
        """Store a message queued against an active run so it survives restarts.

        Idempotent on `record.id`: returns `(row, created)`. Links any uploaded
        files referenced by `record.file_keys` to the row in the same transaction.
        """
        now = datetime.now(UTC).replace(tzinfo=None)
        async with session_scope() as session:
            inserted_id = await session.scalar(
                insert(Message)
                .values(
                    id=record.id,
                    chat_id=record.chat_id,
                    user_id=record.user_id,
                    role="user",
                    content=record.content,
                    kind=record.kind,
                    seq=0,
                    queue_mode=record.mode,
                    queue_status=QUEUE_STATUS_QUEUED,
                    target_bot_id=record.target_bot_id,
                    run_id=record.run_id,
                    created_at=now,
                )
                .on_conflict_do_nothing(index_elements=[Message.id])
                .returning(Message.id)
            )
            if inserted_id is not None and record.file_keys:
                await session.execute(
                    update(File)
                    .where(
                        File.chat_id == record.chat_id,
                        File.s3_key.in_(record.file_keys),
                        File.message_id.is_(None),
                    )
                    .values(message_id=record.id)
                )
            row = await session.get(Message, record.id)
            if row is None:
                raise LookupError(
                    f"Queued message '{record.id}' vanished right after insert"
                )
            return row, inserted_id is not None

    @staticmethod
    async def enqueue_bot_handoff(
        record: QueuedMessageRecord, *, max_consecutive: int
    ) -> EnqueueHandoffResult:
        """Atomically enqueue a bot-to-bot handoff turn if fewer than
        `max_consecutive` consecutive handoffs have occurred since the last
        human user message in `record.chat_id`."""
        now = datetime.now(UTC).replace(tzinfo=None)
        async with session_scope() as session:
            chat_id = await session.scalar(
                select(Chat.id).where(Chat.id == record.chat_id).with_for_update()
            )
            if chat_id is None:
                raise LookupError(f"Chat '{record.chat_id}' not found")

            existing = await session.get(Message, record.id)
            if existing is not None:
                return EnqueueHandoffResult(row=existing, created=False)

            recent_target_bots = list(
                await session.scalars(
                    select(Message.target_bot_id)
                    .where(
                        Message.chat_id == record.chat_id,
                        Message.role == "user",
                    )
                    .order_by(
                        Message.created_at.desc(),
                        Message.seq.desc(),
                        Message.id.desc(),
                    )
                    .limit(max_consecutive + 1)
                )
            )
            consecutive = 0
            for target_bot_id in recent_target_bots:
                if target_bot_id is None:
                    break
                consecutive += 1
            if consecutive >= max_consecutive:
                return EnqueueHandoffResult(row=None, created=False, limit_reached=True)

            latest_ts = await session.scalar(
                select(func.max(Message.created_at)).where(
                    Message.chat_id == record.chat_id
                )
            )
            stamp = (
                max(now, latest_ts + timedelta(microseconds=1))
                if latest_ts is not None
                else now
            )
            row = Message(
                id=record.id,
                chat_id=record.chat_id,
                user_id=record.user_id,
                role="user",
                content=record.content,
                kind=record.kind,
                seq=0,
                queue_mode=record.mode,
                queue_status=QUEUE_STATUS_QUEUED,
                target_bot_id=record.target_bot_id,
                run_id=record.run_id,
                created_at=stamp,
            )
            session.add(row)
            await session.flush()
            return EnqueueHandoffResult(row=row, created=True)

    @staticmethod
    async def list_handoff_queued_chat_ids() -> list[str]:
        """Distinct chat ids that currently have pending queued bot handoffs."""
        async with session_scope() as session:
            ids = await session.scalars(
                select(Message.chat_id)
                .where(
                    Message.queue_status == QUEUE_STATUS_QUEUED,
                    Message.target_bot_id.is_not(None),
                )
                .distinct()
            )
            return list(ids)

    @staticmethod
    async def cancel_queued_bot_handoffs(chat_id: str) -> list[str]:
        """Delete all pending queued bot handoffs for `chat_id` (e.g. on Stop)."""
        async with session_scope() as session:
            ids = await session.scalars(
                delete(Message)
                .where(
                    Message.chat_id == chat_id,
                    Message.queue_status == QUEUE_STATUS_QUEUED,
                    Message.target_bot_id.is_not(None),
                )
                .returning(Message.id)
            )
            return list(ids)

    @staticmethod
    async def list_queued(chat_id: str, user_id: str | None = None) -> list[Message]:
        """Pending queued messages (including those currently `starting`) for
        `chat_id` in FIFO order."""
        filters: list[Any] = [
            Message.chat_id == chat_id,
            Message.queue_status.in_(PENDING_QUEUE_STATUSES),
        ]
        if user_id is not None:
            filters.append(Message.user_id == user_id)
        async with session_scope() as session:
            rows = await session.scalars(
                select(Message).where(*filters).order_by(Message.created_at, Message.id)
            )
            return list(rows)

    @staticmethod
    async def list_queued_chat_ids() -> list[str]:
        """Distinct chat ids that currently have pending queued messages."""
        async with session_scope() as session:
            ids = await session.scalars(
                select(Message.chat_id)
                .where(Message.queue_status == QUEUE_STATUS_QUEUED)
                .distinct()
            )
            return list(ids)

    @staticmethod
    async def reset_starting_to_queued() -> int:
        """Recover queued messages that were marked `starting` before a crash."""
        async with session_scope() as session:
            ids = await session.scalars(
                update(Message)
                .where(Message.queue_status == QUEUE_STATUS_STARTING)
                .values(queue_status=QUEUE_STATUS_QUEUED)
                .returning(Message.id)
            )
            return len(list(ids))

    @staticmethod
    async def reset_starting_row(message_id: str) -> None:
        """Return a single `starting` row back to `queued` if launch raced."""
        async with session_scope() as session:
            await session.execute(
                update(Message)
                .where(
                    Message.id == message_id,
                    Message.queue_status == QUEUE_STATUS_STARTING,
                )
                .values(queue_status=QUEUE_STATUS_QUEUED)
            )

    @staticmethod
    async def delete_starting(message_id: str) -> None:
        """Drop a `starting` row whose queued run was permanently rejected."""
        async with session_scope() as session:
            await session.execute(
                delete(Message).where(
                    Message.id == message_id,
                    Message.queue_status == QUEUE_STATUS_STARTING,
                )
            )

    @staticmethod
    async def claim_steering_messages(
        chat_id: str, run_id: str, start_seq: int
    ) -> list[Message]:
        """Atomically claim all pending `steer` messages for `chat_id` in FIFO
        order, attaching them to `run_id` starting at `start_seq`."""
        now = datetime.now(UTC).replace(tzinfo=None)
        async with session_scope() as session:
            rows = list(
                await session.scalars(
                    select(Message)
                    .where(
                        Message.chat_id == chat_id,
                        Message.queue_mode == QUEUE_MODE_STEER,
                        Message.queue_status == QUEUE_STATUS_QUEUED,
                    )
                    .order_by(Message.created_at, Message.id)
                    .with_for_update(skip_locked=True)
                )
            )
            if not rows:
                return []
            latest_ts = await session.scalar(
                select(func.max(Message.created_at)).where(
                    Message.run_id == run_id, DELIVERED_FILTER
                )
            )
            stamp = max(now, latest_ts) if latest_ts is not None else now
            for offset, row in enumerate(rows):
                row.run_id = run_id
                row.seq = start_seq + offset
                row.queue_status = QUEUE_STATUS_DELIVERED
                row.created_at = stamp
            await session.flush()
            return rows

    @staticmethod
    async def claim_next_queued(chat_id: str) -> Message | None:
        """Atomically claim the oldest pending queued message for `chat_id` so
        it runs once in FIFO order."""
        async with session_scope() as session:
            row = await session.scalar(
                select(Message)
                .where(
                    Message.chat_id == chat_id,
                    Message.queue_status == QUEUE_STATUS_QUEUED,
                )
                .order_by(Message.created_at, Message.id)
                .limit(1)
                .with_for_update(skip_locked=True)
            )
            if row is None:
                return None
            row.queue_status = QUEUE_STATUS_STARTING
            await session.flush()
            return row

    @staticmethod
    async def claim_next_queued_human(
        chat_id: str,
        *,
        created_after: datetime | None = None,
    ) -> Message | None:
        """Atomically claim the oldest pending human-authored queued message
        (`target_bot_id IS NULL`) for `chat_id`, skipping bot handoffs (and
        messages queued before `created_after`, when set)."""
        async with session_scope() as session:
            stmt = select(Message).where(
                Message.chat_id == chat_id,
                Message.queue_status == QUEUE_STATUS_QUEUED,
                Message.target_bot_id.is_(None),
            )
            if created_after is not None:
                stmt = stmt.where(Message.created_at >= created_after)
            row = await session.scalar(
                stmt.order_by(Message.created_at, Message.id)
                .limit(1)
                .with_for_update(skip_locked=True)
            )
            if row is None:
                return None
            row.queue_status = QUEUE_STATUS_STARTING
            await session.flush()
            return row

    @staticmethod
    async def cancel_queued(
        chat_id: str, message_id: str, user_id: str
    ) -> tuple[CancelQueuedOutcome, str | None]:
        """Cancel a pending queued message before it runs."""
        async with session_scope() as session:
            deleted = (
                await session.execute(
                    delete(Message)
                    .where(
                        Message.id == message_id,
                        Message.chat_id == chat_id,
                        Message.user_id == user_id,
                        Message.queue_status == QUEUE_STATUS_QUEUED,
                    )
                    .returning(Message.id, Message.queue_mode)
                )
            ).first()
            if deleted is not None:
                return "cancelled", deleted.queue_mode
            existing = await session.scalar(
                select(Message.id).where(
                    Message.id == message_id,
                    Message.chat_id == chat_id,
                    Message.user_id == user_id,
                )
            )
            return ("already_delivered" if existing is not None else "not_found"), None

    @staticmethod
    async def list_history_rows(
        chat_id: str,
        *,
        before_message_id: str | None = None,
        exclude_run_id: str | None = None,
    ) -> list[Message]:
        """Rows to replay as model history for `chat_id`, oldest first.

        When the chat has a compaction summary (`is_summary = True`), returns
        the newest summary followed by every uncompacted row in scope.
        Otherwise returns every row in scope. Optional `before_message_id` and
        `exclude_run_id` scope history to rows strictly before a resumed run.
        """
        async with session_scope() as session:
            filters: list[Any] = [Message.chat_id == chat_id, DELIVERED_FILTER]
            if exclude_run_id:
                filters.append(
                    (Message.run_id.is_(None)) | (Message.run_id != exclude_run_id)
                )
            if before_message_id:
                upper = await session.scalar(
                    select(Message).where(
                        Message.chat_id == chat_id, Message.id == before_message_id
                    )
                )
                if upper is not None:
                    filters.append(
                        tuple_(*CHAT_ORDER)
                        < tuple_(upper.created_at, upper.seq, upper.id)
                    )

            latest_summary = await session.scalar(
                select(Message)
                .options(joinedload(Message.run).joinedload(ChatRun.bot))
                .where(*filters, Message.is_summary.is_(True))
                .order_by(
                    Message.created_at.desc(), Message.seq.desc(), Message.id.desc()
                )
                .limit(1)
            )
            if latest_summary is None:
                rows = await session.scalars(
                    select(Message)
                    .options(joinedload(Message.run).joinedload(ChatRun.bot))
                    .where(*filters)
                    .order_by(*CHAT_ORDER)
                )
                return list(rows)

            tail = await session.scalars(
                select(Message)
                .options(joinedload(Message.run).joinedload(ChatRun.bot))
                .where(
                    *filters,
                    Message.compacted.is_(False),
                    Message.id != latest_summary.id,
                )
                .order_by(*CHAT_ORDER)
            )
            return [latest_summary, *tail]

    @staticmethod
    async def record_compaction(
        *,
        chat_id: str,
        user_id: str,
        summary_id: str,
        summary_content: dict[str, Any],
        before_message_id: str | None = None,
        created_at: datetime | None = None,
    ) -> Message:
        """Mark older rows as `compacted` and insert the new `is_summary` row
        in one transaction.

        When `before_message_id` is given (pre-flight compaction before a new
        turn), only rows strictly before that message are marked compacted and
        the summary row is stamped immediately before it. Otherwise (mid-run
        compaction), every delivered row currently in the chat is marked
        compacted and the summary row is stamped after them.
        """
        now = datetime.now(UTC).replace(tzinfo=None)
        async with session_scope() as session:
            mark_filters: list[Any] = [
                Message.chat_id == chat_id,
                Message.compacted.is_(False),
                DELIVERED_FILTER,
            ]
            summary_created_at = created_at
            if before_message_id is not None:
                upper = await session.scalar(
                    select(Message).where(
                        Message.chat_id == chat_id, Message.id == before_message_id
                    )
                )
                if upper is not None:
                    mark_filters.append(
                        tuple_(*CHAT_ORDER)
                        < tuple_(upper.created_at, upper.seq, upper.id)
                    )
                    if summary_created_at is None:
                        summary_created_at = upper.created_at - timedelta(
                            microseconds=1
                        )
            else:
                latest_ts = await session.scalar(
                    select(func.max(Message.created_at)).where(
                        Message.chat_id == chat_id, DELIVERED_FILTER
                    )
                )
                if summary_created_at is None:
                    summary_created_at = (
                        max(now, latest_ts + timedelta(microseconds=1))
                        if latest_ts is not None
                        else now
                    )

            await session.execute(
                update(Message).where(*mark_filters).values(compacted=True)
            )
            row = Message(
                id=summary_id,
                chat_id=chat_id,
                user_id=user_id,
                role="data",
                content=summary_content,
                kind=summary_content["kind"],
                seq=0,
                is_summary=True,
                compacted=False,
                run_id=None,
                created_at=summary_created_at or now,
            )
            session.add(row)
            await session.flush()
            return row

    @staticmethod
    async def list_run_rows(run_id: str) -> list[Message]:
        """Every delivered message row stored for `run_id`, in step order (`seq`)."""
        async with session_scope() as session:
            rows = await session.scalars(
                select(Message)
                .where(Message.run_id == run_id, DELIVERED_FILTER)
                .order_by(Message.seq, Message.created_at, Message.id)
            )
            return list(rows)

    @staticmethod
    async def get_run_reply(
        assistant_message_id: str,
    ) -> tuple[str | None, list[dict]]:
        """Status of the run that stored `assistant_message_id` and the
        `ModelMessage`s of its assistant rows, in order. `(None, [])` when no
        such message exists."""
        async with session_scope() as session:
            run_id = await session.scalar(
                select(Message.run_id).where(Message.id == assistant_message_id)
            )
            if run_id is None:
                return None, []
            status = await session.scalar(
                select(ChatRun.status).where(ChatRun.id == run_id)
            )
            rows = await session.scalars(
                select(Message.content)
                .where(
                    Message.run_id == run_id,
                    Message.role == "assistant",
                    DELIVERED_FILTER,
                )
                .order_by(Message.seq, Message.created_at, Message.id)
            )
            return status, list(rows)

    @staticmethod
    async def list_chat_rows(chat_id: str) -> list[Message]:
        """Every delivered row of the chat in chat order, each with its run and bot loaded."""
        async with session_scope() as session:
            rows = await session.scalars(
                select(Message)
                .options(joinedload(Message.run).joinedload(ChatRun.bot))
                .where(Message.chat_id == chat_id, DELIVERED_FILTER)
                .order_by(*CHAT_ORDER)
            )
            return list(rows)

    @staticmethod
    async def list_chat_and_queued_rows(
        chat_id: str, user_id: str | None = None
    ) -> tuple[list[Message], list[Message]]:
        """Read delivered chat messages and pending queued messages from a
        single database snapshot so a concurrent delivery never drops a row
        between the two lists."""
        async with session_scope() as session:
            all_rows = list(
                await session.scalars(
                    select(Message)
                    .options(joinedload(Message.run).joinedload(ChatRun.bot))
                    .where(Message.chat_id == chat_id)
                    .order_by(*CHAT_ORDER)
                )
            )
        delivered: list[Message] = []
        queued: list[Message] = []
        for row in all_rows:
            if row.queue_status in PENDING_QUEUE_STATUSES:
                if user_id is None or row.user_id == user_id:
                    queued.append(row)
            else:
                delivered.append(row)
        queued.sort(key=lambda row: (row.created_at, row.id))
        return delivered, queued

    @staticmethod
    async def list_chat_and_queued_rows_page(
        chat_id: str,
        user_id: str | None = None,
        *,
        limit: int = DEFAULT_CHAT_MESSAGES_LIMIT,
    ) -> tuple[MessagePage, list[Message]]:
        """Read the latest `limit` delivered UI-message groups and all pending
        queued messages from one repeatable-read snapshot, so a message delivered
        concurrently is in exactly one of the two."""
        queued_filters: list[Any] = [
            Message.chat_id == chat_id,
            Message.queue_status.in_(PENDING_QUEUE_STATUSES),
        ]
        if user_id is not None:
            queued_filters.append(Message.user_id == user_id)
        async with session_scope() as session:
            await session.connection(
                execution_options={"isolation_level": "REPEATABLE READ"}
            )
            queued_rows = list(
                await session.scalars(
                    select(Message)
                    .where(*queued_filters)
                    .order_by(Message.created_at, Message.id)
                )
            )
            page = await MessageRepository._fetch_delivered_page(
                session, chat_id, limit=limit
            )
        assert page is not None
        return page, queued_rows

    @staticmethod
    async def list_chat_messages_page(
        chat_id: str,
        *,
        before_message_id: str | None = None,
        limit: int = DEFAULT_CHAT_MESSAGES_LIMIT,
    ) -> MessagePage | None:
        """Read a chronological page of up to `limit` delivered UI-message
        groups for `chat_id`, optionally strictly older than `before_message_id`.
        Returns `None` when `before_message_id` does not match a delivered row
        in `chat_id`."""
        async with session_scope() as session:
            return await MessageRepository._fetch_delivered_page(
                session,
                chat_id,
                limit=limit,
                before_message_id=before_message_id,
            )

    @staticmethod
    async def _fetch_delivered_page(
        session: Any,
        chat_id: str,
        *,
        limit: int,
        before_message_id: str | None = None,
    ) -> MessagePage | None:
        """Newest `limit` delivered UI messages of `chat_id` (strictly older than
        `before_message_id` when given), read in reverse index-range batches.
        `None` when `before_message_id` is not a delivered row of the chat."""
        upper_bound: tuple[Any, Any, Any] | None = None
        if before_message_id is not None:
            cursor_row = await session.scalar(
                select(Message).where(
                    Message.chat_id == chat_id,
                    Message.id == before_message_id,
                    DELIVERED_FILTER,
                )
            )
            if cursor_row is None:
                return None
            upper_bound = (cursor_row.created_at, cursor_row.seq, cursor_row.id)

        batch_size = max(limit * BATCH_ROW_MULTIPLIER, MIN_BATCH_ROWS)
        collected_desc: list[Message] = []
        reached_start = False
        while True:
            filters: list[Any] = [Message.chat_id == chat_id, DELIVERED_FILTER]
            if upper_bound is not None:
                filters.append(tuple_(*CHAT_ORDER) < tuple_(*upper_bound))
            batch = list(
                await session.scalars(
                    select(Message)
                    .options(joinedload(Message.run).joinedload(ChatRun.bot))
                    .where(*filters)
                    .order_by(
                        Message.created_at.desc(), Message.seq.desc(), Message.id.desc()
                    )
                    .limit(batch_size)
                )
            )
            if not batch:
                reached_start = True
                break
            collected_desc.extend(batch)
            if len(batch) < batch_size:
                reached_start = True
                break
            if has_complete_groups(list(reversed(collected_desc)), limit):
                break
            oldest = batch[-1]
            upper_bound = (oldest.created_at, oldest.seq, oldest.id)

        rows, has_more, next_cursor = slice_newest_ui_groups(
            list(reversed(collected_desc)), limit=limit, reached_start=reached_start
        )
        failed_ids = failed_user_run_ids(rows)
        extra_assistant_run_ids: frozenset[str] = frozenset()
        if failed_ids:
            existing = await session.scalars(
                select(Message.run_id)
                .where(
                    Message.chat_id == chat_id,
                    Message.role == "assistant",
                    Message.run_id.in_(failed_ids),
                    DELIVERED_FILTER,
                )
                .distinct()
            )
            extra_assistant_run_ids = frozenset(r for r in existing if r is not None)
        return MessagePage(
            rows=rows,
            has_more=has_more,
            next_cursor=next_cursor,
            extra_assistant_run_ids=extra_assistant_run_ids,
        )

    @staticmethod
    async def get_in_chat(chat_id: str, message_id: str) -> Message | None:
        async with session_scope() as session:
            return await session.scalar(
                select(Message).where(
                    Message.chat_id == chat_id, Message.id == message_id
                )
            )

    @staticmethod
    async def find_tool_return_in_chat(
        *, chat_id: str, tool_call_id: str
    ) -> tuple[str | None, Any] | None:
        """Return `(tool_name, content)` for the latest delivered `tool-return`
        matching `tool_call_id` in `chat_id`, including compacted rows."""
        if not chat_id or not tool_call_id:
            return None
        part = (
            func.jsonb_array_elements(Message.content["parts"])
            .table_valued(column("value", JSONB))
            .lateral("part")
        )
        async with session_scope() as session:
            row = (
                await session.execute(
                    select(
                        part.c.value["tool_name"].astext,
                        part.c.value["content"],
                    )
                    .select_from(Message)
                    .join(part, true())
                    .where(
                        Message.chat_id == chat_id,
                        DELIVERED_FILTER,
                        Message.kind == "request",
                        part.c.value["part_kind"].astext == "tool-return",
                        part.c.value["tool_call_id"].astext == tool_call_id,
                    )
                    .order_by(
                        Message.created_at.desc(),
                        Message.seq.desc(),
                        Message.id.desc(),
                    )
                    .limit(1)
                )
            ).first()
            if row is None:
                return None
            return row[0], row[1]

    @staticmethod
    async def get_assistant_turn(message_id: str, user_id: str) -> AssistantTurn | None:
        """The agent turn of the user's assistant message `message_id`. None
        when there is no such message, it has no run (a scheduled trigger
        row) or its chat is incognito."""
        async with session_scope() as session:
            target = (
                await session.execute(
                    select(Message.chat_id, Message.run_id)
                    .join(Chat, Chat.id == Message.chat_id)
                    .where(
                        Message.id == message_id,
                        Message.user_id == user_id,
                        Message.role == "assistant",
                        Chat.is_incognito.is_(False),
                    )
                )
            ).first()
            if target is None or target.run_id is None:
                return None
            run = await session.scalar(
                select(ChatRun)
                .options(joinedload(ChatRun.bot))
                .where(ChatRun.id == target.run_id)
            )
            rows = await session.scalars(
                select(Message)
                .where(Message.run_id == target.run_id, Message.role == "assistant")
                .order_by(*CHAT_ORDER)
            )
            if run is None:
                return None
            return AssistantTurn(chat_id=target.chat_id, run=run, rows=list(rows))

    @staticmethod
    async def _run_fts_query(
        session: Any,
        *,
        config: str,
        user_id: str,
        bot_id: str | None,
        cleaned_query: str,
        exclude_chat_id: str | None,
        limit: int,
        snippets_per_chat: int,
    ) -> list[Any]:
        regconfig = cast(literal(config), REGCONFIG)
        ts_query = func.websearch_to_tsquery(regconfig, cleaned_query)
        part = (
            func.jsonb_array_elements(Message.content["parts"])
            .table_valued(column("value", JSONB))
            .lateral("part")
        )
        part_text = part.c.value["content"].astext
        title_vec = func.setweight(
            func.to_tsvector(regconfig, Chat.title), literal_column("'A'")
        )
        body_vec = func.setweight(
            func.to_tsvector(regconfig, part_text), literal_column("'B'")
        )
        doc_vec = title_vec.op("||")(body_vec)
        rank = func.ts_rank_cd(doc_vec, ts_query)

        filters: list[Any] = [
            Chat.user_id == user_id,
            Chat.bot_id.is_not_distinct_from(bot_id),
            Chat.is_incognito.is_(False),
            Message.role.in_(SEARCHABLE_ROLES),
            DELIVERED_FILTER,
            func.jsonb_typeof(Message.content["parts"]) == "array",
            part.c.value["part_kind"].astext.in_(SEARCHABLE_PART_KINDS),
            func.jsonb_typeof(part.c.value["content"]) == "string",
            doc_vec.op("@@")(ts_query),
        ]
        if exclude_chat_id:
            filters.append(Chat.id != exclude_chat_id)

        ranked_hits = (
            select(
                Chat.id.label("chat_id"),
                Chat.title.label("chat_title"),
                Chat.updated_at.label("chat_updated_at"),
                Message.id.label("message_id"),
                Message.role.label("role"),
                Message.created_at.label("message_created_at"),
                part_text.label("part_text"),
                rank.label("rank"),
                func.row_number()
                .over(
                    partition_by=Chat.id,
                    order_by=(
                        rank.desc(),
                        Message.created_at.desc(),
                        Message.seq.desc(),
                        Message.id.desc(),
                    ),
                )
                .label("chat_rn"),
            )
            .select_from(Message)
            .join(Chat, Chat.id == Message.chat_id)
            .join(part, true())
            .where(*filters)
            .cte("ranked_hits")
        )
        top_chats = (
            select(
                ranked_hits.c.chat_id,
                ranked_hits.c.rank.label("best_rank"),
                ranked_hits.c.chat_updated_at,
            )
            .where(ranked_hits.c.chat_rn == 1)
            .order_by(
                ranked_hits.c.rank.desc(),
                ranked_hits.c.chat_updated_at.desc(),
            )
            .limit(limit)
            .cte("top_chats")
        )
        snippet = func.ts_headline(
            regconfig,
            ranked_hits.c.part_text,
            ts_query,
            SEARCH_HEADLINE_OPTIONS,
        )
        stmt = (
            select(
                ranked_hits.c.chat_id,
                ranked_hits.c.chat_title,
                ranked_hits.c.chat_updated_at,
                ranked_hits.c.message_id,
                ranked_hits.c.role,
                ranked_hits.c.message_created_at,
                snippet.label("snippet"),
            )
            .join(top_chats, top_chats.c.chat_id == ranked_hits.c.chat_id)
            .where(ranked_hits.c.chat_rn <= snippets_per_chat)
            .order_by(
                top_chats.c.best_rank.desc(),
                top_chats.c.chat_updated_at.desc(),
                ranked_hits.c.chat_rn.asc(),
            )
        )
        return list((await session.execute(stmt)).all())

    @staticmethod
    async def search_chats(
        user_id: str,
        query: str,
        *,
        bot_id: str | None = None,
        exclude_chat_id: str | None = None,
        limit: int = 5,
        snippets_per_chat: int = 2,
    ) -> list[ChatSearchResult]:
        """Postgres full-text search across the user's non-incognito chats and
        delivered user/assistant messages, scoped to `bot_id` (`None` = regular
        chats only; non-null = that bot's chats only).

        Tries the `english` dictionary first (stemming + stop words) and falls
        back to `simple` when `english` yields no hits (for stop-word-only or
        unstemmed token queries).
        """
        cleaned = query.strip()
        if not cleaned or limit <= 0 or snippets_per_chat <= 0:
            return []

        async with session_scope() as session:
            rows = await MessageRepository._run_fts_query(
                session,
                config="english",
                user_id=user_id,
                bot_id=bot_id,
                cleaned_query=cleaned,
                exclude_chat_id=exclude_chat_id,
                limit=limit,
                snippets_per_chat=snippets_per_chat,
            )
            if not rows:
                rows = await MessageRepository._run_fts_query(
                    session,
                    config="simple",
                    user_id=user_id,
                    bot_id=bot_id,
                    cleaned_query=cleaned,
                    exclude_chat_id=exclude_chat_id,
                    limit=limit,
                    snippets_per_chat=snippets_per_chat,
                )

        grouped: dict[str, tuple[str, datetime, list[ChatSearchSnippet]]] = {}
        for row in rows:
            entry = grouped.get(row.chat_id)
            if entry is None:
                entry = (row.chat_title, row.chat_updated_at, [])
                grouped[row.chat_id] = entry
            entry[2].append(
                ChatSearchSnippet(
                    message_id=row.message_id,
                    role=row.role,
                    snippet=row.snippet or "",
                    created_at=row.message_created_at,
                )
            )
        return [
            ChatSearchResult(
                chat_id=chat_id,
                title=title,
                updated_at=updated_at,
                matches=tuple(snippets),
            )
            for chat_id, (title, updated_at, snippets) in grouped.items()
        ]

    @staticmethod
    async def _resolve_turn_rows(session: Any, target: Message) -> list[Message]:
        if target.role == "user":
            return [target]

        # Group the chat's delivered rows with `starts_ui_message` so runs split
        # by injected steering messages, question replies, or forked turns
        # resolve to the exact contiguous UI message containing `target`.
        chat_rows = list(
            await session.scalars(
                select(Message)
                .options(joinedload(Message.run).joinedload(ChatRun.bot))
                .where(
                    Message.chat_id == target.chat_id,
                    DELIVERED_FILTER,
                )
                .order_by(*CHAT_ORDER)
            )
        )
        groups: list[list[Message]] = []
        for idx, row in enumerate(chat_rows):
            if starts_ui_message(row, chat_rows[idx - 1] if idx else None):
                groups.append([row])
            else:
                groups[-1].append(row)
        for group in groups:
            if any(row.id == target.id for row in group):
                return group
        return [target]

    @staticmethod
    def _build_quotable_turn(
        target: Message, rows: list[Message], *, chat_is_incognito: bool = False
    ) -> QuotableTurn:
        first = rows[0]
        contents = [
            row.content for row in rows if isinstance(row.content, dict)
        ]
        full_text = extract_turn_text(first.role, contents)
        run = getattr(first, "run", None)
        bot_id = getattr(run, "bot_id", None) if run is not None else None
        bot = getattr(run, "bot", None) if run is not None else None
        bot_name = getattr(bot, "name", None) if bot is not None else None
        return QuotableTurn(
            chat_id=first.chat_id,
            message_id=first.id,
            role="user" if first.role == "user" else "assistant",
            full_text=full_text,
            compacted=any(bool(row.compacted) for row in rows),
            created_at=first.created_at,
            bot_id=bot_id,
            bot_name=bot_name,
            chat_is_incognito=chat_is_incognito,
        )

    @staticmethod
    async def get_quotable_turn(
        chat_id: str, user_id: str, message_id: str
    ) -> QuotableTurn | None:
        """Resolve a delivered user or assistant turn within `(chat_id, user_id)`
        for quote-reply. Returns `None` if the message does not exist in the
        chat, is still queued, or is a non-quotable system/data row."""
        async with session_scope() as session:
            found = (
                await session.execute(
                    select(Message, Chat.is_incognito)
                    .options(joinedload(Message.run).joinedload(ChatRun.bot))
                    .join(Chat, Chat.id == Message.chat_id)
                    .where(
                        Message.id == message_id,
                        Message.chat_id == chat_id,
                        Chat.user_id == user_id,
                        Message.role.in_(SEARCHABLE_ROLES),
                        DELIVERED_FILTER,
                    )
                )
            ).first()
            if found is None:
                return None
            target, chat_is_incognito = found
            rows = await MessageRepository._resolve_turn_rows(session, target)
            return MessageRepository._build_quotable_turn(
                target, rows, chat_is_incognito=bool(chat_is_incognito)
            )

    @staticmethod
    async def get_readable_message_for_tool(
        user_id: str,
        message_id: str,
        *,
        bot_id: str | None = None,
        thread_id: str | None = None,
    ) -> QuotableTurn | None:
        """Resolve a delivered user or assistant turn owned by `user_id` for the
        `get_chat_message` tool. Enforces non-incognito and allows messages from
        the active `thread_id` (including visible bot handoffs) while keeping
        bot-chat isolation for lookups outside it."""
        scope_filter = (
            (Message.chat_id == thread_id) | Chat.bot_id.is_not_distinct_from(bot_id)
            if thread_id
            else Chat.bot_id.is_not_distinct_from(bot_id)
        )
        async with session_scope() as session:
            target = await session.scalar(
                select(Message)
                .options(joinedload(Message.run).joinedload(ChatRun.bot))
                .join(Chat, Chat.id == Message.chat_id)
                .where(
                    Message.id == message_id,
                    Chat.user_id == user_id,
                    Chat.is_incognito.is_(False),
                    scope_filter,
                    Message.role.in_(SEARCHABLE_ROLES),
                    DELIVERED_FILTER,
                )
            )
            if target is None:
                return None
            rows = await MessageRepository._resolve_turn_rows(session, target)
            return MessageRepository._build_quotable_turn(target, rows)
