"""HTTP API tests for `/api/v1/settings`, `/api/v1/chats/{id}/goals`,
`/api/v1/goals`, `ChatDetail.activeGoal`, `ChatListItem.activeGoalStatus`, and
`goal: true` on `POST /api/v1/chats/{id}/messages` against migrated Postgres."""

from __future__ import annotations

import json
import unittest
from decimal import Decimal
from unittest.mock import AsyncMock, patch

import httpx
from auth_fakes import ADMIN_SETTINGS
from openrouter_fakes import OPENROUTER_SETTINGS
from secret_fakes import SECRET_SETTINGS
from shared_db_case import SharedDbTestCase
from sqlalchemy.ext.asyncio import create_async_engine
from storage_fakes import S3_SETTINGS

from src.api.app import create_app
from src.api.dependencies import CurrentUser, require_user
from src.core.realtime import UserEventHub
from src.core.run_limits import RunLimits
from src.core.settings import Settings
from src.db.models import Bot, Chat, Goal, Message
from src.runs.engine import RunEngine
from src.workflow.runner import workflow_sse_source

V1 = "/api/v1"


def _make_settings() -> Settings:
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        database_url="postgres://db/app",
        **S3_SETTINGS,
        **OPENROUTER_SETTINGS,
        **SECRET_SETTINGS,
        **ADMIN_SETTINGS,
    )


async def _instant_source(**kwargs):
    yield json.dumps({"type": "start", "messageId": "a1"})
    yield json.dumps({"type": "finish", "finishReason": "stop"})
    yield "[DONE]"


class TestGoalSettingsAndApiDb(SharedDbTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.events = UserEventHub()
        self.run_engine = RunEngine(source=_instant_source)
        self.app = create_app(
            _make_settings(),
            engine=create_async_engine("sqlite+aiosqlite://"),
            run_engine=self.run_engine,
            events=self.events,
        )
        self.app.dependency_overrides[require_user] = lambda: CurrentUser("u1")
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://test"
        )
        self.addAsyncCleanup(self.client.aclose)
        self.addAsyncCleanup(self.run_engine.shutdown)

    async def test_settings_defaults_patch_and_reset(self) -> None:
        resp = await self.client.get(f"{V1}/settings")
        self.assertEqual(resp.status_code, 200, resp.text)
        data = resp.json()
        self.assertEqual(data["goalMaxCostUsd"], 5.0)
        self.assertEqual(data["goalMaxSteps"], 200)
        self.assertEqual(data["goalMaxDurationSeconds"], 3600)
        self.assertEqual(data["runMaxSteps"], 25)
        self.assertEqual(data["runMaxTokens"], 200_000)
        self.assertEqual(data["runMaxCostUsd"], 2.0)
        self.assertEqual(data["runTimeoutSeconds"], 300.0)
        self.assertEqual(data["runMaxToolFailures"], 3)

        patched = await self.client.patch(
            f"{V1}/settings",
            json={
                "goalMaxCostUsd": 12.5,
                "goalMaxSteps": 400,
                "runMaxSteps": 40,
                "runMaxTokens": 500_000,
                "runMaxCostUsd": 4.5,
                "runTimeoutSeconds": 600,
                "runMaxToolFailures": 5,
            },
        )
        self.assertEqual(patched.status_code, 200, patched.text)
        body = patched.json()
        self.assertEqual(body["goalMaxCostUsd"], 12.5)
        self.assertEqual(body["goalMaxSteps"], 400)
        self.assertEqual(body["goalMaxDurationSeconds"], 3600)
        self.assertEqual(body["runMaxSteps"], 40)
        self.assertEqual(body["runMaxTokens"], 500_000)
        self.assertEqual(body["runMaxCostUsd"], 4.5)
        self.assertEqual(body["runTimeoutSeconds"], 600.0)
        self.assertEqual(body["runMaxToolFailures"], 5)

        # Reset individual fields back to server defaults via null
        reset = await self.client.patch(
            f"{V1}/settings",
            json={"goalMaxSteps": None, "runMaxTokens": None, "runMaxCostUsd": None},
        )
        self.assertEqual(reset.status_code, 200, reset.text)
        self.assertEqual(reset.json()["goalMaxSteps"], 200)
        self.assertEqual(reset.json()["goalMaxCostUsd"], 12.5)
        self.assertEqual(reset.json()["runMaxTokens"], 200_000)
        self.assertEqual(reset.json()["runMaxCostUsd"], 2.0)
        self.assertEqual(reset.json()["runMaxSteps"], 40)
        self.assertEqual(reset.json()["runTimeoutSeconds"], 600.0)
        self.assertEqual(reset.json()["runMaxToolFailures"], 5)

        # Invalid caps rejected with 400 validation_error
        for bad_payload in (
            {"goalMaxSteps": 0},
            {"runMaxSteps": 0},
            {"runMaxTokens": 0},
            {"runMaxCostUsd": 0},
            {"runTimeoutSeconds": 0},
            {"runMaxToolFailures": 0},
        ):
            bad = await self.client.patch(f"{V1}/settings", json=bad_payload)
            self.assertEqual(bad.status_code, 400, bad_payload)
            self.assertEqual(bad.json()["error"]["code"], "validation_error")

    async def test_run_resolves_user_run_limits_at_start_for_that_run_only(
        self,
    ) -> None:
        await self.client.patch(
            f"{V1}/settings",
            json={
                "runMaxSteps": 12,
                "runMaxTokens": 123_456,
                "runMaxCostUsd": 1.5,
                "runTimeoutSeconds": 90,
                "runMaxToolFailures": 4,
            },
        )

        captured_limits: list[RunLimits | None] = []

        async def fake_turn(deps):
            captured_limits.append(deps.limits)
            return {"finish_reason": "stop", "stop_reason": "end_turn"}

        with (
            patch("src.workflow.runner.run_chat_turn", side_effect=fake_turn),
            patch("src.workflow.runner.get_mcp_pool", return_value=None),
        ):
            events1 = [
                item
                async for item in workflow_sse_source(
                    stream_id="m-limits-1",
                    prompt="Hello",
                    thread_id="c1",
                    user_id="u1",
                    user_message_parts=[{"type": "text", "text": "Hello"}],
                )
            ]
            self.assertTrue(events1)

            # Updating settings after run 1 does not alter run 1's resolved limits,
            # and resetting restores server defaults for run 2.
            await self.client.patch(
                f"{V1}/settings",
                json={
                    "runMaxSteps": None,
                    "runMaxTokens": None,
                    "runMaxCostUsd": None,
                    "runTimeoutSeconds": None,
                    "runMaxToolFailures": None,
                },
            )
            events2 = [
                item
                async for item in workflow_sse_source(
                    stream_id="m-limits-2",
                    prompt="Hello again",
                    thread_id="c1",
                    user_id="u1",
                    user_message_parts=[{"type": "text", "text": "Hello again"}],
                )
            ]
            self.assertTrue(events2)

        self.assertEqual(len(captured_limits), 2)
        first = captured_limits[0]
        second = captured_limits[1]
        self.assertEqual(
            first,
            RunLimits(
                max_steps=12,
                max_tokens=123_456,
                max_cost_usd=Decimal("1.50000000"),
                timeout_seconds=90.0,
                max_tool_failures=4,
            ),
        )
        self.assertEqual(
            second,
            RunLimits(
                max_steps=25,
                max_tokens=200_000,
                max_cost_usd=Decimal("2.00"),
                timeout_seconds=300.0,
                max_tool_failures=3,
            ),
        )

    async def test_create_goal_uses_settings_caps_and_surfaces_on_chat(self) -> None:
        await self.client.patch(
            f"{V1}/settings",
            json={
                "goalMaxCostUsd": 8.25,
                "goalMaxSteps": 75,
                "goalMaxDurationSeconds": 1800,
            },
        )
        with (
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
            patch("src.api.services.goals.try_defer_goal_segment", AsyncMock()),
            patch("src.runs.engine.try_defer_goal_segment", AsyncMock()),
        ):
            created = await self.client.post(
                f"{V1}/chats/chat-goal-1/goals",
                json={"objective": "Draft the quarterly report"},
            )
            self.assertEqual(created.status_code, 201, created.text)
            goal = created.json()
            self.assertEqual(goal["chatId"], "chat-goal-1")
            self.assertEqual(goal["objective"], "Draft the quarterly report")
            self.assertEqual(goal["status"], "active")
            self.assertEqual(goal["maxCostUsd"], 8.25)
            self.assertEqual(goal["maxSteps"], 75)
            self.assertEqual(goal["maxDurationSeconds"], 1800)

            # Second active goal on same chat rejected with 409 conflict
            dup = await self.client.post(
                f"{V1}/chats/chat-goal-1/goals",
                json={"objective": "Another goal"},
            )
            self.assertEqual(dup.status_code, 409)
            self.assertEqual(dup.json()["error"]["code"], "conflict")

        # Chat detail and list reflect activeGoal / activeGoalStatus
        chat_detail = (await self.client.get(f"{V1}/chats/chat-goal-1")).json()
        self.assertEqual(chat_detail["activeGoal"]["id"], goal["id"])
        self.assertEqual(chat_detail["activeGoal"]["status"], "active")

        chat_list = (await self.client.get(f"{V1}/chats")).json()
        all_chats = [
            item for group in chat_list.values() for item in group
        ]
        matching = [item for item in all_chats if item["id"] == "chat-goal-1"]
        self.assertEqual(len(matching), 1)
        self.assertEqual(matching[0]["activeGoalStatus"], "active")

        # List & get goals endpoints
        listed = (await self.client.get(f"{V1}/goals", params={"status": "active"})).json()
        self.assertEqual([g["id"] for g in listed], [goal["id"]])

        fetched = (await self.client.get(f"{V1}/goals/{goal['id']}")).json()
        self.assertEqual(fetched["id"], goal["id"])

    async def test_pause_resume_with_budget_extension_and_cancel(self) -> None:
        async with self.Session.begin() as session:
            session.add(
                Goal(
                    id="g-budget",
                    user_id="u1",
                    chat_id="c1",
                    objective="Finish audit",
                    status="paused",
                    pause_reason="budget_reached",
                    max_cost_usd=Decimal("1.00"),
                    max_steps=10,
                    max_duration_seconds=600,
                    cost_usd=Decimal("1.00"),
                    total_steps=10,
                    stagnant_runs=2,
                )
            )

        defer_mock = AsyncMock()
        with patch("src.api.services.goals.defer_goal_segment", defer_mock):
            # Resume with empty body auto-extends by user's Settings window
            resumed = await self.client.post(f"{V1}/goals/g-budget/resume")
            self.assertEqual(resumed.status_code, 200, resumed.text)
            body = resumed.json()
            self.assertEqual(body["status"], "active")
            self.assertIsNone(body["pauseReason"])
            self.assertEqual(body["stagnantRuns"], 0)
            self.assertEqual(body["maxCostUsd"], 6.0)
            self.assertEqual(body["maxSteps"], 210)
            self.assertEqual(body["maxDurationSeconds"], 4200)
            defer_mock.assert_awaited_once_with("g-budget")

            # Pause transitions active -> paused (user_paused)
            paused = await self.client.post(f"{V1}/goals/g-budget/pause")
            self.assertEqual(paused.status_code, 200)
            self.assertEqual(paused.json()["status"], "paused")
            self.assertEqual(paused.json()["pauseReason"], "user_paused")

            # Resume with explicit increments
            resumed2 = await self.client.post(
                f"{V1}/goals/g-budget/resume",
                json={"addCostUsd": 2.5, "addSteps": 50, "addDurationSeconds": 300},
            )
            self.assertEqual(resumed2.status_code, 200)
            self.assertEqual(resumed2.json()["maxCostUsd"], 8.5)
            self.assertEqual(resumed2.json()["maxSteps"], 260)
            self.assertEqual(resumed2.json()["maxDurationSeconds"], 4500)

            # Cancel transitions active -> cancelled and clears activeGoal
            cancelled = await self.client.post(f"{V1}/goals/g-budget/cancel")
            self.assertEqual(cancelled.status_code, 200)
            self.assertEqual(cancelled.json()["status"], "cancelled")

        chat_detail = (await self.client.get(f"{V1}/chats/c1")).json()
        self.assertIsNone(chat_detail["activeGoal"])

    async def test_resume_rolls_back_to_paused_when_enqueue_fails(self) -> None:
        async with self.Session.begin() as session:
            session.add(
                Goal(
                    id="g-resume-fail",
                    user_id="u1",
                    chat_id="c1",
                    objective="Finish audit",
                    status="paused",
                    pause_reason="budget_reached",
                    max_cost_usd=Decimal("1.00"),
                    max_steps=10,
                    max_duration_seconds=600,
                    cost_usd=Decimal("1.00"),
                    total_steps=10,
                    stagnant_runs=2,
                )
            )
        with patch(
            "src.api.services.goals.defer_goal_segment",
            AsyncMock(side_effect=RuntimeError("queue unavailable")),
        ):
            resp = await self.client.post(f"{V1}/goals/g-resume-fail/resume")
            self.assertEqual(resp.status_code, 500)

        fetched = (await self.client.get(f"{V1}/goals/g-resume-fail")).json()
        self.assertEqual(fetched["status"], "paused")
        self.assertEqual(fetched["pauseReason"], "budget_reached")
        self.assertEqual(fetched["maxSteps"], 10)
        self.assertEqual(fetched["stagnantRuns"], 2)

    async def test_duplicate_message_id_does_not_create_orphan_goal(self) -> None:
        async with self.Session.begin() as session:
            session.add(
                Message(
                    id="m-existing-1",
                    chat_id="c1",
                    user_id="u1",
                    role="user",
                    kind="request",
                    seq=0,
                    content={"kind": "request", "parts": []},
                )
            )
        # Retrying POST /chats/{id}/messages with goal: true returns empty duplicate stream
        resp = await self.client.post(
            f"{V1}/chats/c1/messages",
            json={
                "message": {
                    "id": "m-existing-1",
                    "parts": [{"type": "text", "text": "Retry goal"}],
                },
                "goal": True,
            },
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIsNone(resp.headers.get("x-goal-id"))
        self.assertEqual((await self.client.get(f"{V1}/goals")).json(), [])

        # POST /chats/{id}/goals rejects an already-used messageId with 409
        dup_goal = await self.client.post(
            f"{V1}/chats/c1/goals",
            json={"objective": "Retry goal", "messageId": "m-existing-1"},
        )
        self.assertEqual(dup_goal.status_code, 409)
        self.assertEqual((await self.client.get(f"{V1}/goals")).json(), [])

    async def test_restore_paused_ignores_stale_rollback_after_newer_resume(
        self,
    ) -> None:
        from src.domain.goal.repository import GoalRepository

        async with self.Session.begin() as session:
            session.add(
                Goal(
                    id="g-stale-rb",
                    user_id="u1",
                    chat_id="c1",
                    objective="Race check",
                    status="paused",
                    pause_reason="budget_reached",
                    max_cost_usd=Decimal("1.00"),
                    max_steps=10,
                    max_duration_seconds=600,
                )
            )
        first = await GoalRepository.resume_paused(
            "g-stale-rb", "u1", add_steps=5
        )
        assert first is not None
        _, first_snapshot = first

        # Simulate pause + second resume with newer extension
        await GoalRepository.mark_paused(
            "g-stale-rb", reason="user_paused", user_id="u1"
        )
        second = await GoalRepository.resume_paused(
            "g-stale-rb", "u1", add_steps=50
        )
        assert second is not None

        # Stale rollback from first resume must NOT overwrite the second resume
        rolled = await GoalRepository.restore_paused(
            "g-stale-rb", "u1", **first_snapshot  # type: ignore[arg-type]
        )
        self.assertIsNone(rolled)
        current = await GoalRepository.get("g-stale-rb")
        assert current is not None
        self.assertEqual(current.status, "active")
        self.assertEqual(current.max_steps, 65)

    async def test_rejected_goal_message_removes_unstarted_goal(self) -> None:
        resp = await self.client.post(
            f"{V1}/chats/c1/messages",
            json={
                "message": {
                    "id": "m-bad-attach",
                    "parts": [
                        {"type": "text", "text": "Analyze missing upload"},
                        {
                            "type": "file",
                            "url": "uploads/nonexistent-key",
                            "mediaType": "text/plain",
                        },
                    ],
                },
                "goal": True,
            },
        )
        self.assertEqual(resp.status_code, 200)
        # Unstarted goal must be deleted once admission rejects the attachment
        self.assertEqual((await self.client.get(f"{V1}/goals")).json(), [])

    async def test_send_message_with_goal_true_streams_and_sets_header(self) -> None:
        with (
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
            patch("src.runs.engine.try_defer_goal_segment", AsyncMock()),
        ):
            resp = await self.client.post(
                f"{V1}/chats/chat-msg-goal/messages",
                json={
                    "message": {
                        "id": "m-goal-1",
                        "parts": [{"type": "text", "text": "Build summary"}],
                    },
                    "goal": True,
                },
            )
        self.assertEqual(resp.status_code, 200, resp.text)
        goal_id = resp.headers.get("x-goal-id")
        self.assertTrue(goal_id)
        fetched = await self.client.get(f"{V1}/goals/{goal_id}")
        self.assertEqual(fetched.status_code, 200)
        self.assertEqual(fetched.json()["objective"], "Build summary")

    async def test_incognito_chat_rejects_goal(self) -> None:
        resp = await self.client.post(
            f"{V1}/chats/chat-incog/messages",
            json={
                "message": {
                    "id": "m-incog",
                    "parts": [{"type": "text", "text": "Secret goal"}],
                },
                "isIncognito": True,
                "goal": True,
            },
        )
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.json()["error"]["code"], "bad_request")

    async def test_list_goals_filters_by_bot_and_chat(self) -> None:
        async with self.Session.begin() as session:
            session.add(Bot(id="bot-1", user_id="u1", name="Researcher"))
            await session.flush()
            session.add(
                Chat(id="c-bot", user_id="u1", bot_id="bot-1", title="Bot chat")
            )
            await session.flush()
            session.add_all(
                [
                    Goal(
                        id="g-reg",
                        user_id="u1",
                        chat_id="c1",
                        bot_id=None,
                        objective="Regular goal",
                        status="completed",
                        max_cost_usd=Decimal("5.00"),
                        max_steps=200,
                        max_duration_seconds=3600,
                    ),
                    Goal(
                        id="g-bot",
                        user_id="u1",
                        chat_id="c-bot",
                        bot_id="bot-1",
                        objective="Bot goal",
                        status="active",
                        max_cost_usd=Decimal("5.00"),
                        max_steps=200,
                        max_duration_seconds=3600,
                    ),
                ]
            )

        only_bot = (await self.client.get(f"{V1}/goals", params={"botId": "bot-1"})).json()
        self.assertEqual([g["id"] for g in only_bot], ["g-bot"])

        only_regular = (await self.client.get(f"{V1}/goals", params={"botId": "none"})).json()
        self.assertEqual([g["id"] for g in only_regular], ["g-reg"])

        by_chat = (await self.client.get(f"{V1}/goals", params={"chatId": "c-bot"})).json()
        self.assertEqual([g["id"] for g in by_chat], ["g-bot"])


if __name__ == "__main__":
    unittest.main()
