"""Postgres-backed integration tests for user-created Korgi bots, per-bot memory
and search isolation, dynamic model resolution, chat filtering, usage breakdown,
and shared MCP servers."""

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
from sqlalchemy.ext.asyncio import create_async_engine
from storage_fakes import S3_SETTINGS

from src.api.app import create_app
from src.api.dependencies import CurrentUser, require_user
from src.core.chat_model import DEFAULT_CHAT_MODEL_ID
from src.core.realtime import BOT_UPDATED, UserEventHub
from src.core.settings import Settings
from src.db.models import ChatRun, McpServer, Message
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


class TestBotsApiAndIsolationDb(SharedDbTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.events = UserEventHub()
        self.current_user_id = "u1"
        self.app = create_app(
            _make_settings(),
            engine=create_async_engine("sqlite+aiosqlite://"),
            run_engine=RunEngine(source=lambda **_: iter(())),
            events=self.events,
        )
        self.app.dependency_overrides[require_user] = lambda: CurrentUser(
            self.current_user_id
        )
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://test"
        )
        self.addAsyncCleanup(self.client.aclose)

    async def test_fresh_server_has_zero_bots_and_bot_crud_enforces_unique_names(
        self,
    ) -> None:
        published: list[tuple[str, str]] = []
        with patch(
            "src.api.services.bots.publish_bot_updated",
            side_effect=lambda uid, bid: published.append((uid, bid)),
        ):
            initial = await self.client.get(f"{V1}/bots")
            self.assertEqual(initial.status_code, 200)
            self.assertEqual(initial.json(), [])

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
            self.assertEqual(published[-1], ("u1", bot_a["id"]))

            # Case-insensitive duplicate name is rejected with 409 conflict.
            dup = await self.client.post(
                f"{V1}/bots", json={"name": "  coder  "}
            )
            self.assertEqual(dup.status_code, 409)
            self.assertEqual(dup.json()["error"]["code"], "conflict")

            created_b = await self.client.post(
                f"{V1}/bots", json={"name": "Writer"}
            )
            self.assertEqual(created_b.status_code, 201)
            bot_b = created_b.json()

            # Renaming Bot B to collide case-insensitively with Bot A fails.
            rename_dup = await self.client.patch(
                f"{V1}/bots/{bot_b['id']}", json={"name": "CODER"}
            )
            self.assertEqual(rename_dup.status_code, 409)
            self.assertEqual(rename_dup.json()["error"]["code"], "conflict")

            # Updating and explicitly clearing nullable defaultModelId works.
            patched = await self.client.patch(
                f"{V1}/bots/{bot_a['id']}",
                json={"description": "Systems specialist", "defaultModelId": None},
            )
            self.assertEqual(patched.status_code, 200)
            self.assertEqual(patched.json()["description"], "Systems specialist")
            self.assertIsNone(patched.json()["defaultModelId"])

            # Seed a chat and memory for Bot A, then delete Bot A and verify cascade.
            await ChatRepository.create_if_missing(
                chat_id="bot-a-chat",
                user_id="u1",
                title="Bot A Chat",
                model_id=None,
                is_incognito=False,
                bot_id=bot_a["id"],
            )
            mem_res = await self.client.post(
                f"{V1}/bots/{bot_a['id']}/memory",
                json={"content": "Prefers pytest-free unittest"},
            )
            self.assertEqual(mem_res.status_code, 201)

            deleted = await self.client.delete(f"{V1}/bots/{bot_a['id']}")
            self.assertEqual(deleted.status_code, 200)
            self.assertEqual(
                (await self.client.get(f"{V1}/bots/{bot_a['id']}")).status_code, 404
            )
            self.assertIsNone(await ChatRepository.get_chat("bot-a-chat"))
            # Regular chat c1 (seeded by SharedDbTestCase) survives bot deletion.
            self.assertIsNotNone(await ChatRepository.get_chat("c1"))
            self.assertEqual(
                [b["id"] for b in (await self.client.get(f"{V1}/bots")).json()],
                [bot_b["id"]],
            )

    async def test_memory_and_search_chats_strict_isolation_across_regular_and_bots(
        self,
    ) -> None:
        bot_a = (
            await self.client.post(
                f"{V1}/bots",
                json={"name": "Alpha", "persona": "You are Alpha."},
            )
        ).json()
        bot_b = (
            await self.client.post(
                f"{V1}/bots",
                json={"name": "Beta", "persona": "You are Beta."},
            )
        ).json()
        await UserRepository.set_persona("u1", "You are Regular Korgi.")

        # Create isolated memories in regular scope, Bot A, and Bot B.
        reg_mem = (
            await self.client.post(
                f"{V1}/memory", json={"content": "Regular fact: lives in Ljubljana"}
            )
        ).json()
        a_mem = (
            await self.client.post(
                f"{V1}/bots/{bot_a['id']}/memory",
                json={"content": "Alpha fact: uses Rust"},
            )
        ).json()
        b_mem = (
            await self.client.post(
                f"{V1}/bots/{bot_b['id']}/memory",
                json={"content": "Beta fact: writes sci-fi"},
            )
        ).json()

        self.assertEqual(
            [m["content"] for m in (await self.client.get(f"{V1}/memory")).json()],
            ["Regular fact: lives in Ljubljana"],
        )
        self.assertEqual(
            [
                m["content"]
                for m in (await self.client.get(f"{V1}/bots/{bot_a['id']}/memory")).json()
            ],
            ["Alpha fact: uses Rust"],
        )
        self.assertEqual(
            [
                m["content"]
                for m in (await self.client.get(f"{V1}/bots/{bot_b['id']}/memory")).json()
            ],
            ["Beta fact: writes sci-fi"],
        )

        # Cross-scope edit/delete returns 404.
        self.assertEqual(
            (
                await self.client.delete(
                    f"{V1}/bots/{bot_a['id']}/memory/{b_mem['id']}"
                )
            ).status_code,
            404,
        )
        self.assertEqual(
            (await self.client.delete(f"{V1}/memory/{a_mem['id']}")).status_code, 404
        )
        self.assertIsNotNone(reg_mem["id"])

        # Seed chats + messages with shared keyword "zephyr" in regular, Bot A, and Bot B.
        await ChatRepository.create_if_missing(
            chat_id="chat-reg-2",
            user_id="u1",
            title="Regular Zephyr",
            model_id=None,
            is_incognito=False,
            bot_id=None,
        )
        await ChatRepository.create_if_missing(
            chat_id="chat-a-1",
            user_id="u1",
            title="Alpha Zephyr",
            model_id=None,
            is_incognito=False,
            bot_id=bot_a["id"],
        )
        await ChatRepository.create_if_missing(
            chat_id="chat-b-1",
            user_id="u1",
            title="Beta Zephyr",
            model_id=None,
            is_incognito=False,
            bot_id=bot_b["id"],
        )

        async with self.Session() as session:
            for msg_id, cid, text in (
                ("m-reg", "chat-reg-2", "Regular notes about zephyr deployment"),
                ("m-a", "chat-a-1", "Alpha notes about zephyr rust crate"),
                ("m-b", "chat-b-1", "Beta notes about zephyr spacecraft"),
            ):
                content = dump_model_message(
                    ModelRequest(parts=[UserPromptPart(content=text)])
                )
                session.add(
                    Message(
                        id=msg_id,
                        chat_id=cid,
                        user_id="u1",
                        role="user",
                        content=content,
                        kind=content["kind"],
                        seq=0,
                    )
                )
            await session.commit()

        # Verify `search_chats` tool scopes strictly to regular, Bot A, or Bot B.
        reg_hits = await search_chats(
            _tool_ctx(thread_id="c1", bot_id=None), query="zephyr"
        )
        a_hits = await search_chats(
            _tool_ctx(thread_id="chat-a-other", bot_id=bot_a["id"]), query="zephyr"
        )
        b_hits = await search_chats(
            _tool_ctx(thread_id="chat-b-other", bot_id=bot_b["id"]), query="zephyr"
        )
        self.assertIsInstance(reg_hits, SearchChatsSuccess)
        self.assertIsInstance(a_hits, SearchChatsSuccess)
        self.assertIsInstance(b_hits, SearchChatsSuccess)
        self.assertEqual([h.chat_id for h in reg_hits.results], ["chat-reg-2"])
        self.assertEqual([h.chat_id for h in a_hits.results], ["chat-a-1"])
        self.assertEqual([h.chat_id for h in b_hits.results], ["chat-b-1"])

        # Verify `memory` tool writes only to the active bot scope and workflow prompts isolate persona + memories.
        added_via_tool = await memory(
            _tool_ctx(thread_id="chat-a-1", bot_id=bot_a["id"], run_id="r-a", call_id="tc-a"),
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
                stack.enter_context(
                    patch("src.workflow.runner.run_chat_turn", side_effect=fake_turn)
                )
                async for _ in workflow_sse_source(
                    stream_id=stream_id,
                    prompt="hi",
                    thread_id=chat_id,
                    user_id="u1",
                    user_message_parts=[{"type": "text", "text": "hi"}],
                    bot_id=bot_id,
                    bot_name=bot_name,
                ):
                    pass

        await run_and_capture("reg", chat_id="c1", stream_id="s-reg", bot_id=None)
        await run_and_capture(
            "a", chat_id="chat-a-1", stream_id="s-a", bot_id=bot_a["id"], bot_name="Alpha"
        )
        await run_and_capture(
            "b", chat_id="chat-b-1", stream_id="s-b", bot_id=bot_b["id"], bot_name="Beta"
        )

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

    async def test_dynamic_model_resolution_chat_filtering_usage_and_shared_mcp(
        self,
    ) -> None:
        bot = await BotRepository.create(
            user_id="u1",
            name="Researcher",
            persona="Cite every source.",
            default_model_id="anthropic/claude-sonnet-4",
        )

        with patch("src.runs.admission.defer_chat_title", AsyncMock()):
            # Regular chat without explicit model leaves chat.model_id NULL and uses DEFAULT_MODEL.
            reg_admitted = await admit_run(
                RunJob(
                    id="r-reg",
                    chat_id="c-reg-new",
                    user_id="u1",
                    messages=[{"role": "user", "parts": [{"type": "text", "text": "hello"}]}],
                    user_message=UserMessage(parts=[{"type": "text", "text": "hello"}]),
                )
            )
            self.assertIsInstance(reg_admitted, Admitted)
            assert isinstance(reg_admitted, Admitted)
            self.assertEqual(
                reg_admitted.chat_model, f"openrouter:{DEFAULT_CHAT_MODEL_ID}"
            )
            reg_chat = await ChatRepository.get_chat("c-reg-new")
            self.assertIsNotNone(reg_chat)
            self.assertIsNone(reg_chat.model_id)
            self.assertIsNone(reg_chat.bot_id)

            # Bot chat without explicit model leaves chat.model_id NULL and resolves bot.default_model_id.
            bot_admitted = await admit_run(
                RunJob(
                    id="r-bot-1",
                    chat_id="c-bot-new",
                    user_id="u1",
                    bot_id=bot.id,
                    messages=[{"role": "user", "parts": [{"type": "text", "text": "research"}]}],
                    user_message=UserMessage(parts=[{"type": "text", "text": "research"}]),
                )
            )
            self.assertIsInstance(bot_admitted, Admitted)
            assert isinstance(bot_admitted, Admitted)
            self.assertEqual(
                bot_admitted.chat_model, "openrouter:anthropic/claude-sonnet-4"
            )
            self.assertEqual(bot_admitted.bot_id, bot.id)
            bot_chat = await ChatRepository.get_chat("c-bot-new")
            self.assertIsNotNone(bot_chat)
            self.assertIsNone(bot_chat.model_id)
            self.assertEqual(bot_chat.bot_id, bot.id)

            # Unknown bot_id is rejected cleanly.
            rejected = await admit_run(
                RunJob(
                    id="r-bad-bot",
                    chat_id="c-bad",
                    user_id="u1",
                    bot_id="does-not-exist",
                    messages=[{"role": "user", "parts": [{"type": "text", "text": "hi"}]}],
                )
            )
            self.assertIsInstance(rejected, Rejected)
            assert isinstance(rejected, Rejected)
            self.assertEqual(rejected.reason, "bot_not_found")

            # Updating bot.default_model_id changes the model used on the next turn of non-overridden chats.
            await BotRepository.update_owned(
                bot_id=bot.id,
                user_id="u1",
                fields={"default_model_id": "openai/gpt-5"},
            )
            bot_admitted_next = await admit_run(
                RunJob(
                    id="r-bot-2",
                    chat_id="c-bot-new",
                    user_id="u1",
                    messages=[{"role": "user", "parts": [{"type": "text", "text": "next turn"}]}],
                    user_message=UserMessage(parts=[{"type": "text", "text": "next turn"}]),
                )
            )
            self.assertIsInstance(bot_admitted_next, Admitted)
            assert isinstance(bot_admitted_next, Admitted)
            self.assertEqual(bot_admitted_next.chat_model, "openrouter:openai/gpt-5")

            # Explicit chat model override wins over bot.default_model_id.
            await ChatRepository.set_model("c-bot-new", "google/gemini-2.5-pro")
            bot_admitted_override = await admit_run(
                RunJob(
                    id="r-bot-3",
                    chat_id="c-bot-new",
                    user_id="u1",
                    messages=[{"role": "user", "parts": [{"type": "text", "text": "override"}]}],
                    user_message=UserMessage(parts=[{"type": "text", "text": "override"}]),
                )
            )
            assert isinstance(bot_admitted_override, Admitted)
            self.assertEqual(
                bot_admitted_override.chat_model, "openrouter:google/gemini-2.5-pro"
            )

        # GET /api/v1/chats filtering: all, botId=none, botId=<bot.id>
        all_chats = (await self.client.get(f"{V1}/chats")).json()
        all_ids = {
            c["id"]
            for bucket in all_chats.values()
            for c in bucket
        }
        self.assertTrue({"c1", "c-reg-new", "c-bot-new"}.issubset(all_ids))

        reg_only = (await self.client.get(f"{V1}/chats", params={"botId": "none"})).json()
        reg_ids = {c["id"] for bucket in reg_only.values() for c in bucket}
        self.assertIn("c-reg-new", reg_ids)
        self.assertNotIn("c-bot-new", reg_ids)

        bot_only = (await self.client.get(f"{V1}/chats", params={"botId": bot.id})).json()
        bot_items = [c for bucket in bot_only.values() for c in bucket]
        self.assertEqual([c["id"] for c in bot_items], ["c-bot-new"])
        self.assertEqual(bot_items[0]["botId"], bot.id)

        # GET /api/v1/usage includes botId and botName breakdown.
        ts = datetime(2026, 12, 3, 12, 0, tzinfo=UTC).replace(tzinfo=None)
        async with self.Session() as session:
            session.add(
                ChatRun(
                    id="run-usage-bot",
                    chat_id="c-bot-new",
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

        usage = (
            await self.client.get(
                f"{V1}/usage", params={"from": "2026-12-03", "to": "2026-12-03"}
            )
        ).json()
        self.assertEqual(len(usage["entries"]), 1)
        self.assertEqual(usage["entries"][0]["botId"], bot.id)
        self.assertEqual(usage["entries"][0]["botName"], "Researcher")

        # Regular chats and bots share the same user-scoped MCP servers.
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
