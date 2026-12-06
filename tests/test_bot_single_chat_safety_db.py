"""Postgres-backed safety tests for single-chat bots:
- Migration preserves incognito bot chats as incognito (detached, never exposed)
  and preserves ranked-out duplicate chats that hold goals/todos/scheduled jobs.
- Exclusive chat reservation blocks concurrent start/resume/goal while a bot
  conversation reset is in flight, and blocks reset while a run is active or settling.
- GoalsService validates bot-to-chat ownership before creating or publishing a goal."""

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
from src.runs.engine import RunEngine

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
    async def test_upgrade_preserves_incognito_and_goal_holding_duplicates(self) -> None:
        cfg = alembic_config(self.url)
        await asyncio.to_thread(command.downgrade, cfg, "35c32994d5a7")

        base = datetime(2026, 12, 5, 12, 0, tzinfo=UTC).replace(tzinfo=None)
        async with self.Session() as session, session.begin():
            session.add(User(id="u1", username="admin", password_hash="x"))
            await session.flush()
            session.add_all(
                [
                    Bot(id="bot-1", user_id="u1", name="Coder", created_at=base, updated_at=base),
                    Bot(id="bot-2", user_id="u1", name="EmptyBot", created_at=base, updated_at=base),
                ]
            )
            await session.flush()
            # 1) Incognito bot chat (newest timestamp, must stay incognito and be detached)
            # 2) Non-incognito canonical chat (newest non-incognito)
            # 3) Ranked-out duplicate with a Goal row and no messages (must survive detached)
            # 4) Ranked-out truly empty duplicate (must be deleted)
            session.add_all(
                [
                    Chat(
                        id="c-incog",
                        user_id="u1",
                        bot_id="bot-1",
                        title="Secret",
                        is_incognito=True,
                        created_at=base,
                        updated_at=base + timedelta(minutes=10),
                    ),
                    Chat(
                        id="c-canon",
                        user_id="u1",
                        bot_id="bot-1",
                        title="Old Title",
                        is_incognito=False,
                        created_at=base,
                        updated_at=base + timedelta(minutes=5),
                    ),
                    Chat(
                        id="c-dup-goal",
                        user_id="u1",
                        bot_id="bot-1",
                        title="Goal Chat",
                        is_incognito=False,
                        created_at=base,
                        updated_at=base + timedelta(minutes=2),
                    ),
                    Chat(
                        id="c-dup-empty",
                        user_id="u1",
                        bot_id="bot-1",
                        title="Empty",
                        is_incognito=False,
                        created_at=base,
                        updated_at=base + timedelta(minutes=1),
                    ),
                ]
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
            incog = await session.get(Chat, "c-incog")
            assert incog is not None
            self.assertIsNone(incog.bot_id)
            self.assertTrue(incog.is_incognito)

            canon = await session.get(Chat, "c-canon")
            assert canon is not None
            self.assertEqual(canon.bot_id, "bot-1")
            self.assertEqual(canon.title, "Coder")
            self.assertFalse(canon.is_incognito)

            dup_goal = await session.get(Chat, "c-dup-goal")
            assert dup_goal is not None
            self.assertIsNone(dup_goal.bot_id)
            self.assertIsNotNone(await session.get(Goal, "g-keep"))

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

        # Reset must also reject while a task is still settling for the chat.
        settling_gate = asyncio.Event()
        settling_task = asyncio.create_task(settling_gate.wait())
        self.run_engine._settling_by_chat[chat_id] = {settling_task}
        try:
            conflict_res = await self.client.post(f"{V1}/bots/{bot['id']}/reset")
            self.assertEqual(conflict_res.status_code, 409)
        finally:
            self.run_engine._settling_by_chat.pop(chat_id, None)
            settling_gate.set()
            await settling_task

    async def test_goals_service_validates_bot_canonical_chat_before_creating_goal(
        self,
    ) -> None:
        bot = (await self.client.post(f"{V1}/bots", json={"name": "Planner"})).json()

        # New chat id + botId -> 400 bad_request, not 500 IntegrityError.
        extra = await self.client.post(
            f"{V1}/chats/brand-new-bot-chat/goals",
            json={"objective": "Ship feature", "botId": bot["id"]},
        )
        self.assertEqual(extra.status_code, 400, extra.text)
        self.assertEqual(extra.json()["error"]["code"], "bad_request")

        # Existing regular chat + botId -> 400 bad_request without persisting a Goal row.
        mismatch = await self.client.post(
            f"{V1}/chats/c1/goals",
            json={"objective": "Wrong chat", "botId": bot["id"]},
        )
        self.assertEqual(mismatch.status_code, 400, mismatch.text)
        self.assertEqual(mismatch.json()["error"]["code"], "bad_request")

        async with self.Session() as session:
            count = await session.scalar(text("SELECT count(*) FROM goal"))
        self.assertEqual(count, 0)

        # Canonical bot chat + matching botId -> 201 Created.
        with patch("src.api.services.goals.try_defer_goal_segment", AsyncMock()):
            ok = await self.client.post(
                f"{V1}/chats/{bot['chatId']}/goals",
                json={"objective": "Audit roadmap", "botId": bot["id"]},
            )
        self.assertEqual(ok.status_code, 201, ok.text)
        self.assertEqual(ok.json()["botId"], bot["id"])
        self.assertEqual(ok.json()["chatId"], bot["chatId"])
