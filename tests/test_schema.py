"""The schema Alembic creates on an empty database, checked against the models."""

import asyncio
import unittest
import uuid
from datetime import UTC, datetime
from decimal import Decimal

from alembic import command
from sqlalchemy import inspect, select, text
from sqlalchemy.exc import IntegrityError

from shared_db_case import MigratedDbTestCase
from src.db.migrate import alembic_config
from src.db.models import (
    AuthSession,
    Base,
    Bookmark,
    Chat,
    ChatRun,
    DeviceToken,
    File,
    Goal,
    Message,
    Notification,
    RunRequest,
    ScheduledJob,
    Todo,
    User,
    UserMemory,
)

EXPECTED_TABLES = {
    "user",
    "session",
    "bot",
    "chat",
    "goal",
    "message",
    "chat_run",
    "run_request",
    "bookmark",
    "file",
    "scheduled_job",
    "notification",
    "device_token",
    "user_memory",
    "todo",
    "routine",
    "mcp_server",
    "mcp_tool_config",
    "artifact",
    "artifact_version",
}


class TestSchema(MigratedDbTestCase):
    async def _user(self):
        async with self.Session() as session, session.begin():
            session.add(User(id="u1", username="me", password_hash="x"))

    async def test_upgrade_creates_every_table(self):
        async with self.engine.connect() as conn:
            tables = await conn.run_sync(lambda c: set(inspect(c).get_table_names()))
        queue_tables = {name for name in tables if name.startswith("procrastinate_")}
        self.assertEqual(
            queue_tables,
            {
                "procrastinate_jobs",
                "procrastinate_events",
                "procrastinate_periodic_defers",
                "procrastinate_workers",
            },
        )
        self.assertEqual(tables - queue_tables - {"alembic_version"}, EXPECTED_TABLES)
        self.assertEqual(set(Base.metadata.tables), EXPECTED_TABLES)

    async def test_models_and_migrations_have_not_drifted(self):
        # `alembic check` raises when autogenerate would emit operations.
        await asyncio.to_thread(command.check, alembic_config(self.url))

    async def test_round_trip(self):
        await self._user()
        file_id = uuid.uuid4()
        async with self.Session() as session, session.begin():
            chat = Chat(id="c1", user_id="u1", title="Hello")
            run = ChatRun(
                id="r1",
                chat=chat,
                user_id="u1",
                status="completed",
                stop_reason="end_turn",
                model="gpt-x",
                input_tokens=10,
                provider_cost_usd=Decimal("0.0123"),
            )
            child = ChatRun(
                id="r2",
                chat_id="c1",
                parent_run_id="r1",
                trigger="subagent",
                agent_type="research",
                description="Gather sources",
                status="completed",
            )
            session.add_all([chat, run])
            await session.flush()
            session.add_all(
                [
                    child,
                    Message(
                        id="m1",
                        chat=chat,
                        run=run,
                        user_id="u1",
                        role="assistant",
                        kind="response",
                        seq=1,
                        content={"kind": "response", "parts": []},
                    ),
                ]
            )
            await session.flush()
            session.add_all(
                [
                    File(
                        id=file_id,
                        s3_key=f"uploads/{file_id}",
                        user_id="u1",
                        chat_id="c1",
                        message_id="m1",
                        filename="a.pdf",
                    ),
                    ScheduledJob(
                        id="s1",
                        chat_id="c1",
                        job_id="job-1",
                        run_id="r1",
                        scheduled_for=datetime(2030, 1, 1, 9, tzinfo=UTC),
                    ),
                    Notification(
                        id="n1",
                        user_id="u1",
                        chat_id="c1",
                        job_id="job-1",
                        kind="scheduled_follow_up_completed",
                        title="Done",
                    ),
                    DeviceToken(
                        id="d1", user_id="u1", token="ab" * 32, environment="sandbox"
                    ),
                    Bookmark(
                        id="b1",
                        user_id="u1",
                        message_id="m1",
                        run_id="r1",
                        chat_id="c1",
                        content=[],
                        meta={"cost": 1},
                    ),
                    RunRequest(
                        id="q1",
                        run_id="r1",
                        kind="question",
                        payload={"questions": []},
                    ),
                    UserMemory(id="um1", user_id="u1", content="Likes tea"),
                    Todo(id="t1", chat_id="c1", content="Step 1"),
                    AuthSession(
                        id="se1",
                        user_id="u1",
                        token_hash="h",
                        expires_at=datetime(2030, 1, 1),
                    ),
                ]
            )

        async with self.Session() as session:
            chat = await session.get(Chat, "c1")
            self.assertFalse(chat.is_incognito)
            run = await session.get(ChatRun, "r1")
            self.assertEqual(run.provider_cost_usd, Decimal("0.0123"))
            self.assertEqual((await session.get(ChatRun, "r2")).parent_run_id, "r1")
            self.assertEqual((await session.get(ChatRun, "r2")).trigger, "subagent")
            self.assertEqual((await session.get(ChatRun, "r2")).agent_type, "research")
            self.assertEqual(
                (await session.get(ChatRun, "r2")).description, "Gather sources"
            )
            message = await session.get(Message, "m1")
            self.assertEqual((message.is_summary, message.compacted), (False, False))
            self.assertEqual((await session.get(RunRequest, "q1")).status, "pending")
            self.assertEqual((await session.get(Todo, "t1")).priority, "medium")
            self.assertEqual((await session.get(Bookmark, "b1")).meta, {"cost": 1})
            device = await session.get(DeviceToken, "d1")
            self.assertEqual(device.platform, "ios")

        # The single user owns everything: deleting it cascades.
        async with self.Session() as session, session.begin():
            await session.execute(text("DELETE FROM \"user\" WHERE id = 'u1'"))
        async with self.Session() as session:
            self.assertIsNone(await session.get(DeviceToken, "d1"))
            self.assertIsNone(await session.get(Chat, "c1"))
            self.assertEqual(
                (await session.execute(select(UserMemory))).scalars().all(), []
            )

    async def test_one_active_run_per_chat(self):
        await self._user()
        async with self.Session() as session, session.begin():
            session.add_all(
                [
                    Chat(id="c1", user_id="u1", title="A"),
                    Chat(id="c2", user_id="u1", title="B"),
                ]
            )
            await session.flush()
            session.add_all(
                [
                    ChatRun(id="done1", chat_id="c1", status="completed"),
                    ChatRun(id="done2", chat_id="c1", status="failed"),
                    ChatRun(id="running", chat_id="c1", status="running"),
                    ChatRun(id="other", chat_id="c2", status="running"),
                ]
            )

        for status in ("running", "waiting_input"):
            with self.subTest(status=status):
                with self.assertRaises(IntegrityError):
                    async with self.Session() as session, session.begin():
                        session.add(
                            ChatRun(id=f"dup-{status}", chat_id="c1", status=status)
                        )

        async with self.Session() as session, session.begin():
            await session.execute(
                text(
                    "UPDATE chat_run SET status = 'waiting_input' WHERE id = 'running'"
                )
            )
        with self.assertRaises(IntegrityError):
            async with self.Session() as session, session.begin():
                session.add(ChatRun(id="dup", chat_id="c1", status="running"))

        # Child runs (parent_run_id IS NOT NULL) may run concurrently in the same
        # chat alongside their parent without violating the top-level unique index.
        async with self.Session() as session, session.begin():
            session.add_all(
                [
                    ChatRun(
                        id="child-1",
                        chat_id="c1",
                        parent_run_id="running",
                        trigger="subagent",
                        status="running",
                    ),
                    ChatRun(
                        id="child-2",
                        chat_id="c1",
                        parent_run_id="running",
                        trigger="subagent",
                        status="running",
                    ),
                ]
            )

    async def test_one_active_goal_per_chat(self):
        await self._user()
        async with self.Session() as session, session.begin():
            session.add_all(
                [
                    Chat(id="c1", user_id="u1", title="A"),
                    Chat(id="c2", user_id="u1", title="B"),
                ]
            )
            await session.flush()
            session.add_all(
                [
                    Goal(
                        id="g-done",
                        user_id="u1",
                        chat_id="c1",
                        objective="Done",
                        status="completed",
                        max_cost_usd=Decimal("5.00"),
                        max_steps=200,
                        max_duration_seconds=3600,
                    ),
                    Goal(
                        id="g-paused",
                        user_id="u1",
                        chat_id="c1",
                        objective="Paused",
                        status="paused",
                        pause_reason="user_paused",
                        max_cost_usd=Decimal("5.00"),
                        max_steps=200,
                        max_duration_seconds=3600,
                    ),
                    Goal(
                        id="g-active",
                        user_id="u1",
                        chat_id="c1",
                        objective="Active",
                        status="active",
                        max_cost_usd=Decimal("5.00"),
                        max_steps=200,
                        max_duration_seconds=3600,
                    ),
                    Goal(
                        id="g-other",
                        user_id="u1",
                        chat_id="c2",
                        objective="Other",
                        status="active",
                        max_cost_usd=Decimal("5.00"),
                        max_steps=200,
                        max_duration_seconds=3600,
                    ),
                ]
            )

        for status in ("active", "waiting_input"):
            with self.subTest(status=status):
                with self.assertRaises(IntegrityError):
                    async with self.Session() as session, session.begin():
                        session.add(
                            Goal(
                                id=f"g-dup-{status}",
                                user_id="u1",
                                chat_id="c1",
                                objective="Dup",
                                status=status,
                                max_cost_usd=Decimal("5.00"),
                                max_steps=200,
                                max_duration_seconds=3600,
                            )
                        )

    async def test_status_values_are_constrained(self):
        with self.assertRaises(IntegrityError):
            async with self.Session() as session, session.begin():
                session.add(ChatRun(id="bad", status="paused"))
        with self.assertRaises(IntegrityError):
            async with self.Session() as session, session.begin():
                session.add(ChatRun(id="bad", status="failed", stop_reason="boredom"))

    async def test_forks_may_share_an_s3_key(self):
        async with self.Session() as session, session.begin():
            session.add_all(
                [
                    File(s3_key="uploads/shared", filename="a.pdf"),
                    File(s3_key="uploads/shared", filename="a.pdf"),
                ]
            )
        async with self.Session() as session:
            rows = (
                await session.execute(
                    select(File).where(File.s3_key == "uploads/shared")
                )
            ).scalars()
            self.assertEqual(len(list(rows)), 2)

    async def test_downgrade_base_and_upgrade_head(self):
        await self._user()
        async with self.Session() as session, session.begin():
            session.add(Chat(id="c-goal-down", user_id="u1", title="Goal"))
            await session.flush()
            session.add(
                ChatRun(
                    id="r-goal-down",
                    chat_id="c-goal-down",
                    user_id="u1",
                    trigger="goal",
                    status="completed",
                )
            )
        cfg = alembic_config(self.url)
        try:
            await asyncio.to_thread(command.downgrade, cfg, "b8e3a927da0e")
            await asyncio.to_thread(command.downgrade, cfg, "base")
            async with self.engine.connect() as conn:
                tables = await conn.run_sync(
                    lambda c: set(inspect(c).get_table_names())
                )
            self.assertEqual(tables - {"alembic_version"}, set())
        finally:
            await asyncio.to_thread(command.upgrade, cfg, "head")


if __name__ == "__main__":
    unittest.main()
