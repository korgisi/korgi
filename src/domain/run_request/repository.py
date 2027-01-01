from collections.abc import Sequence

from sqlalchemy import and_, or_, select

from src.db.engine import session_scope
from src.db.models import ChatRun, RunRequest
from src.domain.chat_run.models import RUN_WAITING_INPUT
from src.domain.run_request.models import (
    REQUEST_STATUS_ANSWERED,
    REQUEST_STATUS_PENDING,
    RunRequestRecord,
)


class RunRequestRepository:
    """Reads and writes pending human-in-the-loop requests (`run_request`)."""

    @staticmethod
    async def create_many(requests: Sequence[RunRequestRecord]) -> list[RunRequest]:
        """Insert pending requests for a run, skipping any `tool_call_id` that
        already has a pending request for the same run."""
        if not requests:
            return []
        async with session_scope() as session:
            run_ids = {req.run_id for req in requests}
            existing_rows = list(
                await session.scalars(
                    select(RunRequest).where(
                        RunRequest.run_id.in_(run_ids),
                        RunRequest.status == REQUEST_STATUS_PENDING,
                    )
                )
            )
            existing_by_key = {
                (row.run_id, row.tool_call_id): row
                for row in existing_rows
                if row.tool_call_id is not None
            }
            created: list[RunRequest] = []
            for req in requests:
                if req.tool_call_id is not None:
                    existing = existing_by_key.get((req.run_id, req.tool_call_id))
                    if existing is not None:
                        created.append(existing)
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
                    existing_by_key[(req.run_id, req.tool_call_id)] = row
                created.append(row)
            return created

    @staticmethod
    async def list_pending(run_id: str) -> list[RunRequest]:
        async with session_scope() as session:
            rows = await session.scalars(
                select(RunRequest)
                .where(
                    RunRequest.run_id == run_id,
                    RunRequest.status == REQUEST_STATUS_PENDING,
                )
                .order_by(RunRequest.created_at, RunRequest.id)
            )
            return list(rows)

    @staticmethod
    async def list_answered(run_id: str) -> list[RunRequest]:
        async with session_scope() as session:
            rows = await session.scalars(
                select(RunRequest)
                .where(
                    RunRequest.run_id == run_id,
                    RunRequest.status == REQUEST_STATUS_ANSWERED,
                )
                .order_by(RunRequest.created_at, RunRequest.id)
            )
            return list(rows)

    @staticmethod
    async def list_pending_for_chat(chat_id: str, user_id: str) -> list[RunRequest]:
        """Pending requests belonging to `chat_id`'s `waiting_input` run."""
        async with session_scope() as session:
            rows = await session.scalars(
                select(RunRequest)
                .join(ChatRun, ChatRun.id == RunRequest.run_id)
                .where(
                    ChatRun.chat_id == chat_id,
                    ChatRun.user_id == user_id,
                    ChatRun.status == RUN_WAITING_INPUT,
                    RunRequest.status == REQUEST_STATUS_PENDING,
                )
                .order_by(RunRequest.created_at, RunRequest.id)
            )
            return list(rows)

    @staticmethod
    async def list_answered_for_chat(chat_id: str, user_id: str) -> list[RunRequest]:
        """Answered requests across stored runs in `chat_id`, ordered chronologically."""
        async with session_scope() as session:
            rows = await session.scalars(
                select(RunRequest)
                .join(ChatRun, ChatRun.id == RunRequest.run_id)
                .where(
                    ChatRun.chat_id == chat_id,
                    ChatRun.user_id == user_id,
                    RunRequest.status == REQUEST_STATUS_ANSWERED,
                )
                .order_by(RunRequest.created_at, RunRequest.id)
            )
            return list(rows)

    @staticmethod
    async def list_chat_requests_snapshot(
        chat_id: str, user_id: str
    ) -> tuple[list[RunRequest], list[RunRequest]]:
        """Read pending (`waiting_input` run) and answered requests for `chat_id`
        in a single transaction snapshot so concurrent answers never place the
        same request in both lists."""
        async with session_scope() as session:
            rows = await session.execute(
                select(RunRequest, ChatRun.status)
                .join(ChatRun, ChatRun.id == RunRequest.run_id)
                .where(
                    ChatRun.chat_id == chat_id,
                    ChatRun.user_id == user_id,
                    or_(
                        and_(
                            ChatRun.status == RUN_WAITING_INPUT,
                            RunRequest.status == REQUEST_STATUS_PENDING,
                        ),
                        RunRequest.status == REQUEST_STATUS_ANSWERED,
                    ),
                )
                .order_by(RunRequest.created_at, RunRequest.id)
            )
            pending: list[RunRequest] = []
            answered: list[RunRequest] = []
            for req, run_status in rows.all():
                if (
                    req.status == REQUEST_STATUS_PENDING
                    and run_status == RUN_WAITING_INPUT
                ):
                    pending.append(req)
                elif req.status == REQUEST_STATUS_ANSWERED:
                    answered.append(req)
            return pending, answered
