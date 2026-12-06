"""Postgres-backed integration tests for user-created Korgi bots:
- 1:1 canonical bot conversation creation, uniqueness, rename sync, and reset.
- Strict isolation of per-bot memory and `search_chats` (including single-chat recall).
- Dynamic model resolution, regular-only chat listing, branching a bot turn into
  a regular chat, usage breakdown, and shared MCP servers."""

from __future__ import annotations

import contextlib
import unittest
from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from auth_fakes import ADMIN_SETTINGS
from openrouter_fakes import OPENROUTER_SETTINGS
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from secret_fakes import SECRET_SETTINGS
from shared_db_case import SharedDbTestCase
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import create_async_engine
from storage_fakes import S3_SETTINGS

from src.api.app import create_app
from src.api.dependencies import CurrentUser, require_user
from src.core.chat_model import DEFAULT_CHAT_MODEL_ID
from src.core.realtime import BOT_UPDATED, UserEventHub
from src.core.settings import Settings
from src.db.models import ChatRun, McpServer, Message, Notification, Todo
from src.deps import RunDeps
from src.domain.bot.repository import BotRepository
from src.domain.chat.repository import ChatRepository
from src.domain.mcp_server.repository import McpServerRepository
from src.domain.user.repository import UserRepository
from src.runs.admission import Admitted, Rejected, admit_run
from src.runs.engine import RunEngine
from src.runs.models import RunJob, UserMessage
from src.tools.memory import MemorySuccess, memory
from src.tools.search_chats import SearchChatsSuccess, search_chats
from src.workflow.history import dump_model_message
from src.workflow.runner import workflow_sse_source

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


def _tool_ctx(
    *, thread_id: str, bot_id: str | None = None, run_id: str = "run-1", call_id: str = "tc-1"
) -> SimpleNamespace:
    return SimpleNamespace(
        deps=RunDeps(
            thread_id=thread_id,
            resource_id="u1",
            bot_id=bot_id,
            incognito=False,
            run_id=run_id,
        ),
        tool_call_id=call_id,
    )


def _msg_parts(text: str) -> list[dict[str, str]]:
    return [{"type": "text", "text": text}]


class TestBotsApiAndIsolationDb(SharedDbTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.events = UserEventHub()
        self.current_user_id = "u1"
        self.run_engine = RunEngine(source=lambda **_: iter(()))
        self.app = create_app(
            _make_settings(),
            engine=create_async_engine("sqlite+aiosqlite://"),
            run_engine=self.run_engine,
            events=self.events,
        )
        self.app.dependency_overrides[require_user] = lambda: CurrentUser(
            self.current_user_id
        )
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://test"
        )
        self.addAsyncCleanup(self.client.aclose)

    async def test_bot_crud_creates_single_canonical_chat_resets_and_cascades(
        self,
    ) -> None:
        published: list[tuple[str, str]] = []
        with patch(
            "src.api.services.bots.publish_bot_updated",
            side_effect=lambda uid, bid: published.append((uid, bid)),
        ):
            self.assertEqual((await self.client.get(f"{V1}/bots")).json(), [])

            created = await self.client.post(
                f"{V1}/bots",
                json={
                    "name": "Coder",
                    "description": "Senior Python engineer",
                    "avatar": "💻",
                    "persona": "Write terse, well-tested code.",
                    "defaultModelId": "anthropic/claude-sonnet-4",
                },
            )
            self.assertEqual(created.status_code, 201, created.text)
            bot_a = created.json()
            self.assertEqual(bot_a["name"], "Coder")
            self.assertEqual(bot_a["defaultModelId"], "anthropic/claude-sonnet-4")
            self.assertEqual(bot_a["unreadNotificationCount"], 0)
            self.assertIsNone(bot_a["waitingRunId"])
            self.assertIsNone(bot_a["activeGoalStatus"])
            self.assertTrue(bot_a["chatId"])
            self.assertEqual(published[-1], ("u1", bot_a["id"]))

            bot_a_chat = await ChatRepository.get_chat(bot_a["chatId"])
            assert bot_a_chat is not None
            self.assertEqual((bot_a_chat.bot_id, bot_a_chat.title), (bot_a["id"], "Coder"))

            with self.assertRaises(IntegrityError):
                await ChatRepository.create_if_missing(
                    chat_id="extra-bot-chat",
                    user_id="u1",
                    title="Extra",
                    model_id=None,
                    is_incognito=False,
                    bot_id=bot_a["id"],
                )

            dup = await self.client.post(f"{V1}/bots", json={"name": "  coder  "})
            self.assertEqual((dup.status_code, dup.json()["error"]["code"]), (409, "conflict"))

            bot_b = (await self.client.post(f"{V1}/bots", json={"name": "Writer"})).json()
            rename_dup = await self.client.patch(
                f"{V1}/bots/{bot_b['id']}", json={"name": "CODER"}
            )
            self.assertEqual(rename_dup.status_code, 409)

            await ChatRepository.set_model(bot_a["chatId"], "openai/gpt-4o-mini")
            patched = await self.client.patch(
                f"{V1}/bots/{bot_a['id']}",
                json={
                    "name": "Systems Coder",
                    "description": "Systems specialist",
                    "defaultModelId": None,
                },
            )
            self.assertEqual(patched.status_code, 200)
            self.assertEqual(patched.json()["name"], "Systems Coder")
            self.assertIsNone(patched.json()["defaultModelId"])
            refreshed_chat = await ChatRepository.get_chat(bot_a["chatId"])
            assert refreshed_chat is not None
            self.assertEqual(refreshed_chat.title, "Systems Coder")
            self.assertIsNone(refreshed_chat.model_id)

            # Direct delete/rename/pin of a bot's canonical chat via /chats is rejected.
            self.assertEqual(
                (await self.client.delete(f"{V1}/chats/{bot_a['chatId']}")).status_code, 400
            )
            self.assertEqual(
                (
                    await self.client.patch(
                        f"{V1}/chats/{bot_a['chatId']}", json={"title": "Other"}
                    )
                ).status_code,
                400,
            )
            self.assertEqual(
                (await self.client.post(f"{V1}/chats/{bot_a['chatId']}/pin")).status_code, 400
            )

            mem_res = await self.client.post(
                f"{V1}/bots/{bot_a['id']}/memory",
                json={"content": "Prefers pytest-free unittest"},
            )
            self.assertEqual(mem_res.status_code, 201)

            async with self.Session() as session:
                req = dump_model_message(ModelRequest(parts=[UserPromptPart(content="Hi")]))
                resp = dump_model_message(ModelResponse(parts=[TextPart(content="Hello")]))
                session.add_all(
                    [
                        ChatRun(
                            id="run-wait-a",
                            chat_id=bot_a["chatId"],
                            user_id="u1",
                            bot_id=bot_a["id"],
                            status="waiting_input",
                        ),
                        Message(
                            id="msg-u-a",
                            chat_id=bot_a["chatId"],
                            run_id="run-wait-a",
                            user_id="u1",
                            role="user",
                            content=req,
                            kind=req["kind"],
                            seq=0,
                        ),
                        Message(
                            id="msg-a-a",
                            chat_id=bot_a["chatId"],
                            run_id="run-wait-a",
                            user_id="u1",
                            role="assistant",
                            content=resp,
                            kind=resp["kind"],
                            seq=1,
                        ),
                        Todo(id="todo-a", chat_id=bot_a["chatId"], content="Audit code"),
                        Notification(
                            id="notif-a",
                            user_id="u1",
                            chat_id=bot_a["chatId"],
                            job_id="job-a",
                            kind="scheduled_follow_up_completed",
                            title="Check-in",
                        ),
                    ]
                )
                await session.commit()

            listed = (await self.client.get(f"{V1}/bots")).json()
            listed_a = next(b for b in listed if b["id"] == bot_a["id"])
            self.assertEqual(listed_a["unreadNotificationCount"], 1)
            self.assertEqual(listed_a["waitingRunId"], "run-wait-a")

            branched = await self.client.post(
                f"{V1}/chats/{bot_a['chatId']}/branch", json={"messageId": "msg-a-a"}
            )
            self.assertEqual(branched.status_code, 201, branched.text)
            self.assertIsNone(branched.json()["botId"])

            reset_res = await self.client.post(f"{V1}/bots/{bot_a['id']}/reset")
            self.assertEqual(reset_res.status_code, 200, reset_res.text)
            reset_bot = reset_res.json()
            self.assertEqual(reset_bot["chatId"], bot_a["chatId"])
            self.assertEqual(reset_bot["unreadNotificationCount"], 0)
            self.assertIsNone(reset_bot["waitingRunId"])

            reset_chat_detail = (await self.client.get(f"{V1}/chats/{bot_a['chatId']}")).json()
            self.assertEqual(reset_chat_detail["messages"], [])
            self.assertEqual(reset_chat_detail["todos"], [])
            self.assertEqual(
                [m["content"] for m in (await self.client.get(f"{V1}/bots/{bot_a['id']}/memory")).json()],
                ["Prefers pytest-free unittest"],
            )

            self.assertEqual((await self.client.delete(f"{V1}/bots/{bot_a['id']}")).status_code, 200)
            self.assertEqual((await self.client.get(f"{V1}/bots/{bot_a['id']}")).status_code, 404)
            self.assertIsNone(await ChatRepository.get_chat(bot_a["chatId"]))
            self.assertIsNotNone(await ChatRepository.get_chat("c1"))
            self.assertEqual(
                [b["id"] for b in (await self.client.get(f"{V1}/bots")).json()], [bot_b["id"]]
            )

    async def test_memory_and_search_chats_strict_isolation_across_regular_and_bots(
        self,
    ) -> None:
        bot_a = (await self.client.post(f"{V1}/bots", json={"name": "Alpha", "persona": "You are Alpha."})).json()
        bot_b = (await self.client.post(f"{V1}/bots", json={"name": "Beta", "persona": "You are Beta."})).json()
        await UserRepository.set_persona("u1", "You are Regular Korgi.")

        reg_mem = (await self.client.post(f"{V1}/memory", json={"content": "Regular fact: lives in Ljubljana"})).json()
        a_mem = (await self.client.post(f"{V1}/bots/{bot_a['id']}/memory", json={"content": "Alpha fact: uses Rust"})).json()
        b_mem = (await self.client.post(f"{V1}/bots/{bot_b['id']}/memory", json={"content": "Beta fact: writes sci-fi"})).json()

        self.assertEqual((await self.client.delete(f"{V1}/bots/{bot_a['id']}/memory/{b_mem['id']}")).status_code, 404)
        self.assertEqual((await self.client.delete(f"{V1}/memory/{a_mem['id']}")).status_code, 404)
        self.assertIsNotNone(reg_mem["id"])

        await ChatRepository.create_if_missing(
            chat_id="chat-reg-2", user_id="u1", title="Regular Zephyr", model_id=None, is_incognito=False, bot_id=None
        )
        async with self.Session() as session:
            for msg_id, cid, text in (
                ("m-reg", "chat-reg-2", "Regular notes about zephyr deployment"),
                ("m-a", bot_a["chatId"], "Alpha notes about zephyr rust crate"),
                ("m-b", bot_b["chatId"], "Beta notes about zephyr spacecraft"),
            ):
                content = dump_model_message(ModelRequest(parts=[UserPromptPart(content=text)]))
                session.add(
                    Message(id=msg_id, chat_id=cid, user_id="u1", role="user", content=content, kind=content["kind"], seq=0)
                )
            await session.commit()

        reg_hits = await search_chats(_tool_ctx(thread_id="c1", bot_id=None), query="zephyr")
        a_hits = await search_chats(_tool_ctx(thread_id=bot_a["chatId"], bot_id=bot_a["id"]), query="zephyr")
        b_hits = await search_chats(_tool_ctx(thread_id=bot_b["chatId"], bot_id=bot_b["id"]), query="zephyr")
        assert isinstance(reg_hits, SearchChatsSuccess)
        assert isinstance(a_hits, SearchChatsSuccess)
        assert isinstance(b_hits, SearchChatsSuccess)
        self.assertEqual([h.chat_id for h in reg_hits.results], ["chat-reg-2"])
        self.assertEqual([h.chat_id for h in a_hits.results], [bot_a["chatId"]])
        self.assertEqual([h.chat_id for h in b_hits.results], [bot_b["chatId"]])

        added_via_tool = await memory(
            _tool_ctx(thread_id=bot_a["chatId"], bot_id=bot_a["id"], run_id="r-a", call_id="tc-a"),
            action="add",
            content="Alpha tool fact: prefers cargo clippy",
        )
        self.assertIsInstance(added_via_tool, MemorySuccess)

        seen_instructions: dict[str, str] = {}

        async def run_and_capture(
            key: str, *, chat_id: str, stream_id: str, bot_id: str | None, bot_name: str | None = None
        ) -> None:
            async def fake_turn(deps):
                seen_instructions[key] = deps.context_instructions
                deps.final_text_collector.append("ok")
                deps.new_messages[:] = [
                    ModelRequest(parts=[UserPromptPart(content=deps.prompt)]),
                    ModelResponse(parts=[TextPart(content="ok")]),
                ]

            with contextlib.ExitStack() as stack:
                stack.enter_context(patch("src.workflow.runner.run_chat_turn", side_effect=fake_turn))
                async for _ in workflow_sse_source(
                    stream_id=stream_id,
                    prompt="hi",
                    thread_id=chat_id,
                    user_id="u1",
                    user_message_parts=_msg_parts("hi"),
                    bot_id=bot_id,
                    bot_name=bot_name,
                ):
                    pass

        await run_and_capture("reg", chat_id="c1", stream_id="s-reg", bot_id=None)
        await run_and_capture("a", chat_id=bot_a["chatId"], stream_id="s-a", bot_id=bot_a["id"], bot_name="Alpha")
        await run_and_capture("b", chat_id=bot_b["chatId"], stream_id="s-b", bot_id=bot_b["id"], bot_name="Beta")

        self.assertIn("You are Regular Korgi.", seen_instructions["reg"])
        self.assertIn("Regular fact: lives in Ljubljana", seen_instructions["reg"])
        self.assertNotIn("Alpha fact", seen_instructions["reg"])
        self.assertNotIn("Beta fact", seen_instructions["reg"])

        self.assertIn("You are Alpha.", seen_instructions["a"])
        self.assertIn("Alpha fact: uses Rust", seen_instructions["a"])
        self.assertIn("Alpha tool fact: prefers cargo clippy", seen_instructions["a"])
        self.assertNotIn("Regular fact", seen_instructions["a"])
        self.assertNotIn("Beta fact", seen_instructions["a"])

        self.assertIn("You are Beta.", seen_instructions["b"])
        self.assertIn("Beta fact: writes sci-fi", seen_instructions["b"])
        self.assertNotIn("Alpha fact", seen_instructions["b"])

    async def test_dynamic_model_resolution_regular_chat_listing_usage_and_shared_mcp(
        self,
    ) -> None:
        bot = await BotRepository.create(
            user_id="u1",
            name="Researcher",
            persona="Cite every source.",
            default_model_id="anthropic/claude-sonnet-4",
            chat_id="c-bot-canonical",
        )
        defer_title_mock = AsyncMock()

        with patch("src.runs.admission.defer_chat_title", defer_title_mock):
            reg_admitted = await admit_run(
                RunJob(
                    id="r-reg",
                    chat_id="c-reg-new",
                    user_id="u1",
                    messages=[{"role": "user", "parts": _msg_parts("hello")}],
                    user_message=UserMessage(parts=_msg_parts("hello")),
                )
            )
            assert isinstance(reg_admitted, Admitted)
            self.assertEqual(reg_admitted.chat_model, f"openrouter:{DEFAULT_CHAT_MODEL_ID}")
            self.assertEqual(defer_title_mock.await_count, 1)

            bot_admitted = await admit_run(
                RunJob(
                    id="r-bot-1",
                    chat_id="c-bot-canonical",
                    user_id="u1",
                    bot_id=bot.id,
                    messages=[{"role": "user", "parts": _msg_parts("research")}],
                    user_message=UserMessage(parts=_msg_parts("research")),
                )
            )
            assert isinstance(bot_admitted, Admitted)
            self.assertEqual(bot_admitted.chat_model, "openrouter:anthropic/claude-sonnet-4")
            self.assertEqual(bot_admitted.bot_id, bot.id)
            self.assertEqual(defer_title_mock.await_count, 1)

            second_chat_rejected = await admit_run(
                RunJob(
                    id="r-bot-extra",
                    chat_id="c-bot-second",
                    user_id="u1",
                    bot_id=bot.id,
                    messages=[{"role": "user", "parts": _msg_parts("extra")}],
                )
            )
            assert isinstance(second_chat_rejected, Rejected)
            self.assertEqual(second_chat_rejected.reason, "bot_single_chat")

            rejected = await admit_run(
                RunJob(
                    id="r-bad-bot",
                    chat_id="c-bad",
                    user_id="u1",
                    bot_id="does-not-exist",
                    messages=[{"role": "user", "parts": _msg_parts("hi")}],
                )
            )
            assert isinstance(rejected, Rejected)
            self.assertEqual(rejected.reason, "bot_not_found")

            await BotRepository.update_owned(
                bot_id=bot.id, user_id="u1", fields={"default_model_id": "openai/gpt-5"}
            )
            bot_admitted_next = await admit_run(
                RunJob(
                    id="r-bot-2",
                    chat_id="c-bot-canonical",
                    user_id="u1",
                    messages=[{"role": "user", "parts": _msg_parts("next turn")}],
                )
            )
            assert isinstance(bot_admitted_next, Admitted)
            self.assertEqual(bot_admitted_next.chat_model, "openrouter:openai/gpt-5")

            await ChatRepository.set_model("c-bot-canonical", "google/gemini-2.5-pro")
            bot_admitted_override = await admit_run(
                RunJob(
                    id="r-bot-3",
                    chat_id="c-bot-canonical",
                    user_id="u1",
                    messages=[{"role": "user", "parts": _msg_parts("override")}],
                )
            )
            assert isinstance(bot_admitted_override, Admitted)
            self.assertEqual(bot_admitted_override.chat_model, "openrouter:google/gemini-2.5-pro")

        regular_chats = (await self.client.get(f"{V1}/chats")).json()
        listed_ids = {c["id"] for bucket in regular_chats.values() for c in bucket}
        self.assertTrue({"c1", "c-reg-new"}.issubset(listed_ids))
        self.assertNotIn("c-bot-canonical", listed_ids)

        ts = datetime(2026, 12, 3, 12, 0, tzinfo=UTC).replace(tzinfo=None)
        async with self.Session() as session:
            session.add(
                ChatRun(
                    id="run-usage-bot",
                    chat_id="c-bot-canonical",
                    user_id="u1",
                    bot_id=bot.id,
                    status="completed",
                    model="openrouter:openai/gpt-5",
                    usage={
                        "calls": [
                            {
                                "model": "openrouter:openai/gpt-5",
                                "requests": 1,
                                "tokens": {"input": 100, "output": 40},
                                "costUsd": 0.01,
                            }
                        ]
                    },
                    provider_cost_usd=Decimal("0.01"),
                    started_at=ts,
                    completed_at=ts,
                )
            )
            await session.commit()

        usage = (await self.client.get(f"{V1}/usage", params={"from": "2026-12-03", "to": "2026-12-03"})).json()
        self.assertEqual(len(usage["entries"]), 1)
        self.assertEqual((usage["entries"][0]["botId"], usage["entries"][0]["botName"]), (bot.id, "Researcher"))

        async with self.Session() as session:
            session.add(
                McpServer(
                    id="mcp-shared-1",
                    user_id="u1",
                    name="Docs",
                    slug="docs",
                    transport="streamable_http",
                    url="https://mcp.example.com",
                    enabled=True,
                )
            )
            await session.commit()
        enabled_servers = await McpServerRepository.list_enabled_for_user("u1")
        self.assertEqual([s.id for s in enabled_servers], ["mcp-shared-1"])
        self.assertEqual(BOT_UPDATED, "bot.updated")


if __name__ == "__main__":
    unittest.main()
