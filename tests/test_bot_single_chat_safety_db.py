"""Postgres-backed safety tests for single-chat bots:
- Migration removes ephemeral legacy incognito bot chats, preserves ranked-out
  duplicate chats holding goals, and clears `goal.bot_id` on detached chats so
  those goals remain resumable.
- Admission rejects `is_incognito=True` on bot conversations instead of silently
  persisting them as non-incognito.
- Exclusive chat reservation and shared chat-mutation guards serialize bot resets
  against concurrent messages, resumes, goal creation, and settling runs.
- Missing-run FK failures in `_enqueue_for_run` degrade cleanly to `busy`."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import AsyncMock, patch

import httpx
from alembic import command
from auth_fakes import ADMIN_SETTINGS
from openrouter_fakes import OPENROUTER_SETTINGS
from secret_fakes import SECRET_SETTINGS
from shared_db_case import MigratedDbTestCase, SharedDbTestCase
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import create_async_engine
from storage_fakes import S3_SETTINGS

from src.api.app import create_app
from src.api.dependencies import CurrentUser, require_user
from src.core.settings import Settings
from src.db.migrate import alembic_config
from src.db.models import Bot, Chat, ChatRun, Goal, User
from src.domain.bot.repository import BotRepository
from src.domain.chat_run.models import RUN_INTERRUPTED
from src.domain.goal.repository import GoalRepository
from src.runs.admission import Rejected, admit_run
from src.runs.engine import RunEngine
from src.runs.models import RunJob, UserMessage

V1 = "/api/v1"


def _make_settings() -> Settings:
    return Settings(
        _env_file=None,
        database_url="postgres://db/app",
        **S3_SETTINGS,
        **OPENROUTER_SETTINGS,
        **SECRET_SETTINGS,
        **ADMIN_SETTINGS,
    )  # type: ignore[call-arg]


class TestSingleChatBotMigrationSafety(MigratedDbTestCase):
    async def test_upgrade_cleans_legacy_incognito_and_preserves_resumable_goals(
        self,
    ) -> None:
        cfg = alembic_config(self.url)
        await asyncio.to_thread(command.downgrade, cfg, "35c32994d5a7")

        base = datetime(2026, 12, 5, 12, 0, tzinfo=UTC).replace(tzinfo=None)
        async with self.Session() as session, session.begin():
            # Raw SQL required because the database is downgraded to revision
            # 35c32994d5a7 before newer columns (e.g. run_max_steps) existed on `user`.
            await session.execute(
                text(
                    'INSERT INTO "user" (id, username, password_hash) '
                    "VALUES (:id, :username, :password_hash)"
                ),
                {"id": "u1", "username": "admin", "password_hash": "x"},
            )
            await session.flush()
            await session.execute(
                text(
                    "INSERT INTO bot (id, user_id, name, created_at, updated_at) "
                    "VALUES (:id, :user_id, :name, :created_at, :updated_at)"
                ),
                [
                    {
                        "id": "bot-1",
                        "user_id": "u1",
                        "name": "Coder",
                        "created_at": base,
                        "updated_at": base,
                    },
                    {
                        "id": "bot-2",
                        "user_id": "u1",
                        "name": "EmptyBot",
                        "created_at": base,
                        "updated_at": base,
                    },
                ],
            )
            await session.execute(
                text(
                    "INSERT INTO chat (id, user_id, bot_id, title, is_incognito, created_at, updated_at) "
                    "VALUES (:id, :user_id, :bot_id, :title, :is_incognito, :created_at, :updated_at)"
                ),
                [
                    {
                        "id": "c-incog",
                        "user_id": "u1",
                        "bot_id": "bot-1",
                        "title": "Secret",
                        "is_incognito": True,
                        "created_at": base,
                        "updated_at": base + timedelta(minutes=10),
                    },
                    {
                        "id": "c-canon",
                        "user_id": "u1",
                        "bot_id": "bot-1",
                        "title": "Old Title",
                        "is_incognito": False,
                        "created_at": base,
                        "updated_at": base + timedelta(minutes=5),
                    },
                    {
                        "id": "c-dup-goal",
                        "user_id": "u1",
                        "bot_id": "bot-1",
                        "title": "Goal Chat",
                        "is_incognito": False,
                        "created_at": base,
                        "updated_at": base + timedelta(minutes=2),
                    },
                    {
                        "id": "c-dup-empty",
                        "user_id": "u1",
                        "bot_id": "bot-1",
                        "title": "Empty",
                        "is_incognito": False,
                        "created_at": base,
                        "updated_at": base + timedelta(minutes=1),
                    },
                ],
            )
            await session.flush()
            session.add(
                Goal(
                    id="g-keep",
                    user_id="u1",
                    bot_id="bot-1",
                    chat_id="c-dup-goal",
                    objective="Preserve me",
                    status="paused",
                    pause_reason="user_paused",
                    max_cost_usd=Decimal("5.00"),
                    max_steps=100,
                    max_duration_seconds=3600,
                )
            )

        await asyncio.to_thread(command.upgrade, cfg, "head")

        async with self.Session() as session:
            # Ephemeral legacy incognito bot chat is deleted (never un-incognito'd or orphaned).
            self.assertIsNone(await session.get(Chat, "c-incog"))

            canon = await session.get(Chat, "c-canon")
            assert canon is not None
            self.assertEqual(canon.bot_id, "bot-1")
            self.assertEqual(canon.title, "Coder")
            self.assertFalse(canon.is_incognito)

            dup_goal = await session.get(Chat, "c-dup-goal")
            assert dup_goal is not None
            self.assertIsNone(dup_goal.bot_id)
            preserved_goal = await session.get(Goal, "g-keep")
            assert preserved_goal is not None
            self.assertIsNone(preserved_goal.bot_id)

            self.assertIsNone(await session.get(Chat, "c-dup-empty"))

            bot2_chats = list(
                (await session.scalars(select(Chat).where(Chat.bot_id == "bot-2"))).all()
            )
            self.assertEqual(len(bot2_chats), 1)
            self.assertEqual(bot2_chats[0].title, "EmptyBot")
            self.assertFalse(bot2_chats[0].is_incognito)


class TestBotResetReservationAndGoalValidationDb(SharedDbTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.run_engine = RunEngine(source=lambda **_: iter(()))
        self.app = create_app(
            _make_settings(),
            engine=create_async_engine("sqlite+aiosqlite://"),
            run_engine=self.run_engine,
        )
        self.app.dependency_overrides[require_user] = lambda: CurrentUser("u1")
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://test"
        )
        self.addAsyncCleanup(self.client.aclose)

    async def asyncTearDown(self) -> None:
        await self.run_engine.shutdown()
        await super().asyncTearDown()

    async def test_bot_conversation_rejects_incognito_turns(self) -> None:
        bot = (await self.client.post(f"{V1}/bots", json={"name": "PrivateBot"})).json()
        rejected = await admit_run(
            RunJob(
                id="r-incog-bot",
                chat_id=bot["chatId"],
                user_id="u1",
                bot_id=bot["id"],
                is_incognito=True,
                messages=[{"role": "user", "parts": [{"type": "text", "text": "secret"}]}],
                user_message=UserMessage(parts=[{"type": "text", "text": "secret"}]),
            )
        )
        self.assertIsInstance(rejected, Rejected)
        assert isinstance(rejected, Rejected)
        self.assertEqual(rejected.reason, "incognito_not_supported")

    async def test_reset_holds_exclusive_chat_reservation_against_start_resume_and_goals(
        self,
    ) -> None:
        bot = (await self.client.post(f"{V1}/bots", json={"name": "Coder"})).json()
        chat_id = bot["chatId"]

        async with self.Session() as session, session.begin():
            session.add(
                ChatRun(
                    id="run-int-1",
                    chat_id=chat_id,
                    user_id="u1",
                    bot_id=bot["id"],
                    status=RUN_INTERRUPTED,
                )
            )

        entered = asyncio.Event()
        release = asyncio.Event()
        real_reset = BotRepository.reset_conversation

        async def gated_reset(bot_id: str, user_id: str) -> str | None:
            entered.set()
            await release.wait()
            return await real_reset(bot_id, user_id)

        with patch.object(BotRepository, "reset_conversation", side_effect=gated_reset):
            reset_task = asyncio.create_task(
                self.client.post(f"{V1}/bots/{bot['id']}/reset")
            )
            await asyncio.wait_for(entered.wait(), timeout=5)

            msg_res = await self.client.post(
                f"{V1}/chats/{chat_id}/messages",
                json={
                    "message": {
                        "id": "m-race",
                        "parts": [{"type": "text", "text": "race"}],
                    }
                },
            )
            self.assertEqual(msg_res.status_code, 409)

            resume_res = await self.client.post(f"{V1}/runs/run-int-1/resume")
            self.assertEqual(resume_res.status_code, 409)

            goal_res = await self.client.post(
                f"{V1}/chats/{chat_id}/goals",
                json={"objective": "Race goal"},
            )
            self.assertEqual(goal_res.status_code, 409)

            second_reset = await self.client.post(f"{V1}/bots/{bot['id']}/reset")
            self.assertEqual(second_reset.status_code, 409)

            release.set()
            finished_reset = await asyncio.wait_for(reset_task, timeout=5)
            self.assertEqual(finished_reset.status_code, 200)

        # Reset must also reject while GoalRepository.create is in flight for the chat.
        goal_entered = asyncio.Event()
        goal_release = asyncio.Event()
        real_create_goal = GoalRepository.create

        async def gated_create_goal(**kwargs):
            goal_entered.set()
            await goal_release.wait()
            return await real_create_goal(**kwargs)

        with (
            patch.object(GoalRepository, "create", side_effect=gated_create_goal),
            patch("src.api.services.goals.try_defer_goal_segment", AsyncMock()),
        ):
            goal_task = asyncio.create_task(
                self.client.post(
                    f"{V1}/chats/{chat_id}/goals",
                    json={"objective": "In-flight goal", "botId": bot["id"]},
                )
            )
            await asyncio.wait_for(goal_entered.wait(), timeout=5)
            conflict_during_goal = await self.client.post(f"{V1}/bots/{bot['id']}/reset")
            self.assertEqual(conflict_during_goal.status_code, 409)
            goal_release.set()
            created_goal = await asyncio.wait_for(goal_task, timeout=5)
            self.assertEqual(created_goal.status_code, 201)

        await self.run_engine.shutdown()

        # Enqueueing onto a missing target run (e.g. cleared by reset) returns busy cleanly.
        busy = await self.run_engine._enqueue_for_run(
            RunJob(
                id="m-missing-run",
                chat_id=chat_id,
                user_id="u1",
                messages=[{"role": "user", "parts": [{"type": "text", "text": "hi"}]}],
                user_message=UserMessage(parts=[{"type": "text", "text": "hi"}]),
            ),
            target_run_id="deleted-run-id",
            active=None,
        )
        self.assertEqual(busy.kind, "busy")

    async def test_goals_service_validates_bot_canonical_chat_before_creating_goal(
        self,
    ) -> None:
        bot = (await self.client.post(f"{V1}/bots", json={"name": "Planner"})).json()

        extra = await self.client.post(
            f"{V1}/chats/brand-new-bot-chat/goals",
            json={"objective": "Ship feature", "botId": bot["id"]},
        )
        self.assertEqual(extra.status_code, 400, extra.text)
        self.assertEqual(extra.json()["error"]["code"], "bad_request")

        mismatch = await self.client.post(
            f"{V1}/chats/c1/goals",
            json={"objective": "Wrong chat", "botId": bot["id"]},
        )
        self.assertEqual(mismatch.status_code, 400, mismatch.text)
        self.assertEqual(mismatch.json()["error"]["code"], "bad_request")

        async with self.Session() as session:
            count = await session.scalar(text("SELECT count(*) FROM goal"))
        self.assertEqual(count, 0)

        with patch("src.api.services.goals.try_defer_goal_segment", AsyncMock()):
            ok = await self.client.post(
                f"{V1}/chats/{bot['chatId']}/goals",
                json={"objective": "Audit roadmap", "botId": bot["id"]},
            )
        self.assertEqual(ok.status_code, 201, ok.text)
        self.assertEqual(ok.json()["botId"], bot["id"])
        self.assertEqual(ok.json()["chatId"], bot["chatId"])
