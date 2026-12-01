"""Postgres-backed integration tests for persona, user memory, cross-chat memory
continuity, and Postgres full-text `search_chats`."""

from __future__ import annotations

import asyncio
import contextlib
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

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
from shared_db_case import MigratedDbTestCase, SharedDbTestCase
from sqlalchemy.ext.asyncio import create_async_engine
from storage_fakes import S3_SETTINGS

from src.api.app import create_app
from src.api.dependencies import CurrentUser, require_user
from src.core.persona import MAX_PERSONA_CHARS, PersonaStore, configure_persona_store
from src.core.settings import Settings
from src.db.models import Chat, Message, User
from src.deps import RunDeps
from src.domain.chat.repository import ChatRepository
from src.domain.message.repository import MessageRepository
from src.domain.user_memory.repository import UserMemoryRepository
from src.runs.engine import RunEngine
from src.tools.memory import MemoryError, MemorySuccess, memory
from src.tools.search_chats import SearchChatsSuccess, search_chats
from src.workflow.history import dump_model_message
from src.workflow.runner import workflow_sse_source

V1 = "/api/v1"


def _make_settings(**overrides: object) -> Settings:
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        database_url="postgres://db/app",
        **S3_SETTINGS,
        **OPENROUTER_SETTINGS,
        **SECRET_SETTINGS,
        **ADMIN_SETTINGS,
        **overrides,
    )


def _tool_ctx(
    *,
    thread_id: str,
    user_id: str = "u1",
    incognito: bool = False,
    run_id: str | None = "run-1",
    tool_call_id: str | None = "tc-1",
) -> SimpleNamespace:
    return SimpleNamespace(
        deps=RunDeps(
            thread_id=thread_id,
            resource_id=user_id,
            incognito=incognito,
            run_id=run_id,
        ),
        tool_call_id=tool_call_id,
    )


class TestPersonaAndMemoryApiDb(MigratedDbTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        patcher = patch("src.db.engine.get_sessionmaker", return_value=self.Session)
        patcher.start()
        self.addCleanup(patcher.stop)
        async with self.Session() as session, session.begin():
            session.add_all(
                [
                    User(id="u1", username="owner", password_hash="x"),
                    User(id="u2", username="other", password_hash="y"),
                ]
            )
        self.current_user_id = "u1"
        self.app = create_app(
            _make_settings(),
            engine=create_async_engine("sqlite+aiosqlite://"),
            run_engine=RunEngine(source=lambda **_: iter(())),
        )
        self.app.dependency_overrides[require_user] = lambda: CurrentUser(
            self.current_user_id
        )
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://test"
        )
        self.addAsyncCleanup(self.client.aclose)

    async def test_persona_get_and_put_round_trip_in_postgres(self) -> None:
        initial = await self.client.get(f"{V1}/persona")
        self.assertEqual(initial.status_code, 200, initial.text)
        self.assertEqual(initial.json(), {"content": "", "updatedAt": None})

        updated = await self.client.put(
            f"{V1}/persona",
            json={"content": "# Soul\nBe concise and skeptical of hype."},
        )
        self.assertEqual(updated.status_code, 200, updated.text)
        body = updated.json()
        self.assertEqual(body["content"], "# Soul\nBe concise and skeptical of hype.")
        self.assertIsNotNone(body["updatedAt"])

        fetched = await self.client.get(f"{V1}/persona")
        self.assertEqual(fetched.status_code, 200)
        self.assertEqual(fetched.json()["content"], body["content"])
        self.assertEqual(fetched.json()["updatedAt"], body["updatedAt"])

        cleared = await self.client.put(f"{V1}/persona", json={"content": ""})
        self.assertEqual(cleared.status_code, 200)
        self.assertEqual(cleared.json()["content"], "")

    async def test_persona_rejects_oversized_content(self) -> None:
        response = await self.client.put(
            f"{V1}/persona", json={"content": "a" * (MAX_PERSONA_CHARS + 1)}
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "validation_error")

    async def test_persona_file_backed_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            soul_path = Path(tmp) / "SOUL.md"
            file_app = create_app(
                _make_settings(persona_path=str(soul_path)),
                engine=create_async_engine("sqlite+aiosqlite://"),
                run_engine=RunEngine(source=lambda **_: iter(())),
            )
            file_app.dependency_overrides[require_user] = lambda: CurrentUser("u1")
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=file_app), base_url="http://test"
            ) as client:
                empty = await client.get(f"{V1}/persona")
                self.assertEqual(empty.json(), {"content": "", "updatedAt": None})

                saved = await client.put(
                    f"{V1}/persona", json={"content": "Use metric units."}
                )
                self.assertEqual(saved.status_code, 200)
                self.assertEqual(soul_path.read_text(encoding="utf-8"), "Use metric units.")

                soul_path.write_text("Edited directly on disk.", encoding="utf-8")
                reread = await client.get(f"{V1}/persona")
                self.assertEqual(reread.json()["content"], "Edited directly on disk.")

    async def test_memory_crud_user_isolation_and_clear(self) -> None:
        self.assertEqual((await self.client.get(f"{V1}/memory")).json(), [])

        first = await self.client.post(
            f"{V1}/memory", json={"content": "  Lives in Berlin  "}
        )
        self.assertEqual(first.status_code, 201, first.text)
        m1 = first.json()
        self.assertEqual(m1["content"], "Lives in Berlin")

        # Duplicate normalized content returns the existing entry.
        dup = await self.client.post(
            f"{V1}/memory", json={"content": "lives in berlin"}
        )
        self.assertEqual(dup.status_code, 201)
        self.assertEqual(dup.json()["id"], m1["id"])

        second = await self.client.post(
            f"{V1}/memory", json={"content": "Prefers espresso over drip coffee"}
        )
        self.assertEqual(second.status_code, 201)
        m2 = second.json()

        # Blank content is rejected.
        blank = await self.client.post(f"{V1}/memory", json={"content": "   "})
        self.assertEqual(blank.status_code, 400)
        self.assertEqual(blank.json()["error"]["code"], "validation_error")

        # Other user cannot see, edit, or delete u1's memories.
        self.current_user_id = "u2"
        self.assertEqual((await self.client.get(f"{V1}/memory")).json(), [])
        other_patch = await self.client.patch(
            f"{V1}/memory/{m1['id']}", json={"content": "Hacked"}
        )
        self.assertEqual(other_patch.status_code, 404)
        other_del = await self.client.delete(f"{V1}/memory/{m1['id']}")
        self.assertEqual(other_del.status_code, 404)
        self.assertEqual(other_del.json()["error"]["code"], "not_found")

        other_own = await self.client.post(
            f"{V1}/memory", json={"content": "Other user memory"}
        )
        self.assertEqual(other_own.status_code, 201)

        # Back to u1: both memories still exist, can edit and delete individually, then clear.
        self.current_user_id = "u1"
        listed = (await self.client.get(f"{V1}/memory")).json()
        self.assertEqual(
            {item["content"] for item in listed},
            {"Lives in Berlin", "Prefers espresso over drip coffee"},
        )

        edited = await self.client.patch(
            f"{V1}/memory/{m1['id']}", json={"content": "Lives in Hamburg"}
        )
        self.assertEqual(edited.status_code, 200)
        self.assertEqual(edited.json()["content"], "Lives in Hamburg")

        removed = await self.client.delete(f"{V1}/memory/{m2['id']}")
        self.assertEqual(removed.status_code, 200)
        self.assertEqual(removed.json(), {"ok": True})
        # Deleting an already-deleted memory returns 404 not_found.
        missing_del = await self.client.delete(f"{V1}/memory/{m2['id']}")
        self.assertEqual(missing_del.status_code, 404)
        self.assertEqual(missing_del.json()["error"]["code"], "not_found")

        remaining = (await self.client.get(f"{V1}/memory")).json()
        self.assertEqual([item["content"] for item in remaining], ["Lives in Hamburg"])

        cleared = await self.client.delete(f"{V1}/memory")
        self.assertEqual(cleared.status_code, 200)
        self.assertEqual((await self.client.get(f"{V1}/memory")).json(), [])

        # u2's memory was not affected by u1 clearing theirs.
        self.current_user_id = "u2"
        self.assertEqual(
            [item["content"] for item in (await self.client.get(f"{V1}/memory")).json()],
            ["Other user memory"],
        )


class TestCrossChatMemoryAndSearchDb(SharedDbTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        configure_persona_store(None)
        self.addCleanup(configure_persona_store, None)

    async def _run_turn(self, *, chat_id: str, stream_id: str, prompt: str, chat_turn, incognito: bool = False) -> None:
        with contextlib.ExitStack() as stack:
            stack.enter_context(
                patch("src.workflow.runner.run_chat_turn", side_effect=chat_turn)
            )
            async for _ in workflow_sse_source(
                stream_id=stream_id,
                prompt=prompt,
                thread_id=chat_id,
                user_id="u1",
                user_message_parts=[{"type": "text", "text": prompt}],
                incognito=incognito,
            ):
                pass

    async def test_fact_saved_in_one_chat_is_loaded_into_a_new_chat_and_omitted_in_incognito(
        self,
    ) -> None:
        # Set persona on the user.
        await PersonaStore().put("u1", "Always greet the user as Captain.")

        # Chat 1: agent saves a fact with the memory tool.
        async def chat_one_turn(deps):
            res = await memory(
                _tool_ctx(thread_id=deps.thread_id, run_id=deps.run_id, tool_call_id="tc-add"),
                action="add",
                content="Drinks oat flat whites in the morning",
            )
            self.assertIsInstance(res, MemorySuccess)
            deps.final_text_collector.append("Noted.")
            deps.new_messages[:] = [
                ModelRequest(parts=[UserPromptPart(content=deps.prompt)]),
                ModelResponse(parts=[TextPart(content="Noted.")]),
            ]

        await self._run_turn(
            chat_id="c1",
            stream_id="run-c1",
            prompt="Remember that I drink oat flat whites in the morning.",
            chat_turn=chat_one_turn,
        )

        # Create a brand new chat c2 and verify persona + memory are loaded into instructions.
        await ChatRepository.create_if_missing(
            chat_id="c2", user_id="u1", title="New Chat", model_id=None, is_incognito=False
        )
        seen_c2: dict[str, str] = {}

        async def chat_two_turn(deps):
            seen_c2["instructions"] = deps.context_instructions
            deps.final_text_collector.append("Oat flat white!")
            deps.new_messages[:] = [
                ModelRequest(parts=[UserPromptPart(content=deps.prompt)]),
                ModelResponse(parts=[TextPart(content="Oat flat white!")]),
            ]

        await self._run_turn(
            chat_id="c2",
            stream_id="run-c2",
            prompt="What do I drink in the morning?",
            chat_turn=chat_two_turn,
        )
        self.assertIn("Always greet the user as Captain.", seen_c2["instructions"])
        self.assertIn("Drinks oat flat whites in the morning", seen_c2["instructions"])

        # Incognito chat c3 gets persona, but NOT user memory.
        await ChatRepository.create_if_missing(
            chat_id="c3", user_id="u1", title="Incognito", model_id=None, is_incognito=True
        )
        seen_c3: dict[str, str] = {}

        async def incognito_turn(deps):
            seen_c3["instructions"] = deps.context_instructions
            deps.final_text_collector.append("No memory here.")
            deps.new_messages[:] = [
                ModelRequest(parts=[UserPromptPart(content=deps.prompt)]),
                ModelResponse(parts=[TextPart(content="No memory here.")]),
            ]

        await self._run_turn(
            chat_id="c3",
            stream_id="run-c3",
            prompt="What do I drink?",
            chat_turn=incognito_turn,
            incognito=True,
        )
        self.assertIn("Always greet the user as Captain.", seen_c3["instructions"])
        self.assertNotIn("Drinks oat flat whites in the morning", seen_c3["instructions"])

        # Deleting the source chat keeps the memory (source_chat_id becomes NULL).
        await ChatRepository.delete_owned("c1", "u1")
        memories = await UserMemoryRepository.list_for_user("u1")
        self.assertEqual(len(memories), 1)
        self.assertIsNone(memories[0].source_chat_id)
        self.assertEqual(memories[0].content, "Drinks oat flat whites in the morning")

        # Agent can update and remove the memory by id.
        upd = await memory(
            _tool_ctx(thread_id="c2"),
            action="update",
            memory_id=memories[0].id,
            content="Drinks cortados in the morning",
        )
        self.assertIsInstance(upd, MemorySuccess)
        self.assertEqual(upd.content, "Drinks cortados in the morning")

        rem = await memory(
            _tool_ctx(thread_id="c2"), action="remove", memory_id=memories[0].id
        )
        self.assertIsInstance(rem, MemorySuccess)
        self.assertEqual(await UserMemoryRepository.list_for_user("u1"), [])

        missing = await memory(
            _tool_ctx(thread_id="c2"), action="remove", memory_id=memories[0].id
        )
        self.assertIsInstance(missing, MemoryError)
        self.assertEqual(missing.error, "memory_not_found")

    async def test_postgres_full_text_search_chats(self) -> None:
        base = datetime(2026, 11, 20, 12, 0, tzinfo=UTC).replace(tzinfo=None)
        async with self.Session() as session, session.begin():
            session.add(User(id="u2", username="other", password_hash="x"))
            await session.flush()
            session.add_all(
                [
                    Chat(
                        id="chat-deploy",
                        user_id="u1",
                        title="Fly.io deployment notes",
                        updated_at=base + timedelta(hours=3),
                    ),
                    Chat(
                        id="chat-coffee",
                        user_id="u1",
                        title="Berlin cafes",
                        updated_at=base + timedelta(hours=2),
                    ),
                    Chat(
                        id="chat-uk",
                        user_id="u1",
                        title="Нотатки про подорож",
                        updated_at=base + timedelta(hours=1),
                    ),
                    Chat(
                        id="chat-incog",
                        user_id="u1",
                        title="Secret deployment plan",
                        is_incognito=True,
                        updated_at=base + timedelta(hours=4),
                    ),
                    Chat(
                        id="chat-other-user",
                        user_id="u2",
                        title="Other user deployment",
                        updated_at=base + timedelta(hours=5),
                    ),
                ]
            )
            await session.flush()
            session.add_all(
                [
                    Message(
                        id="m-deploy-1",
                        chat_id="chat-deploy",
                        user_id="u1",
                        role="user",
                        kind="request",
                        seq=0,
                        content=dump_model_message(
                            ModelRequest(
                                parts=[
                                    UserPromptPart(
                                        content="We deployed the Postgres database to Amsterdam."
                                    )
                                ]
                            )
                        ),
                        created_at=base,
                    ),
                    Message(
                        id="m-deploy-2",
                        chat_id="chat-deploy",
                        user_id="u1",
                        role="assistant",
                        kind="response",
                        seq=1,
                        content=dump_model_message(
                            ModelResponse(
                                parts=[
                                    TextPart(
                                        content="Confirmed: deployment is live in ams with automated backups."
                                    )
                                ]
                            )
                        ),
                        created_at=base + timedelta(seconds=5),
                    ),
                    # Queued (undelivered) message should never appear in search.
                    Message(
                        id="m-deploy-queued",
                        chat_id="chat-deploy",
                        user_id="u1",
                        role="user",
                        kind="request",
                        seq=0,
                        queue_mode="queue",
                        queue_status="queued",
                        content=dump_model_message(
                            ModelRequest(
                                parts=[
                                    UserPromptPart(content="Queued xylophone token")
                                ]
                            )
                        ),
                        created_at=base + timedelta(seconds=10),
                    ),
                    # Data row should never appear in search.
                    Message(
                        id="m-deploy-data",
                        chat_id="chat-deploy",
                        user_id="u1",
                        role="data",
                        kind="request",
                        seq=0,
                        is_summary=True,
                        content=dump_model_message(
                            ModelRequest(
                                parts=[
                                    UserPromptPart(content="Summary quasar token")
                                ]
                            )
                        ),
                        created_at=base + timedelta(seconds=12),
                    ),
                    Message(
                        id="m-coffee-1",
                        chat_id="chat-coffee",
                        user_id="u1",
                        role="assistant",
                        kind="response",
                        seq=1,
                        content=dump_model_message(
                            ModelResponse(
                                parts=[
                                    TextPart(
                                        content="Try Bonanza for cold brew and espresso in Kreuzberg."
                                    )
                                ]
                            )
                        ),
                        created_at=base,
                    ),
                    Message(
                        id="m-uk-1",
                        chat_id="chat-uk",
                        user_id="u1",
                        role="user",
                        kind="request",
                        seq=0,
                        content=dump_model_message(
                            ModelRequest(
                                parts=[
                                    UserPromptPart(
                                        content="Забронювати квитки на поїзд до Львова."
                                    )
                                ]
                            )
                        ),
                        created_at=base,
                    ),
                    Message(
                        id="m-incog-1",
                        chat_id="chat-incog",
                        user_id="u1",
                        role="user",
                        kind="request",
                        seq=0,
                        content=dump_model_message(
                            ModelRequest(
                                parts=[
                                    UserPromptPart(
                                        content="Secret deployment token incognito"
                                    )
                                ]
                            )
                        ),
                        created_at=base,
                    ),
                    Message(
                        id="m-other-1",
                        chat_id="chat-other-user",
                        user_id="u2",
                        role="user",
                        kind="request",
                        seq=0,
                        content=dump_model_message(
                            ModelRequest(
                                parts=[
                                    UserPromptPart(
                                        content="Other user deployed Postgres too."
                                    )
                                ]
                            )
                        ),
                        created_at=base,
                    ),
                ]
            )

        # Stemming + title/body match + excludes incognito and other user.
        hits = await search_chats(
            _tool_ctx(thread_id="c1"), query="deploying postgres"
        )
        self.assertIsInstance(hits, SearchChatsSuccess)
        self.assertEqual([h.chat_id for h in hits.results], ["chat-deploy"])
        self.assertEqual(hits.results[0].title, "Fly.io deployment notes")
        self.assertTrue(
            any("Postgres" in m.snippet for m in hits.results[0].matches)
        )

        # Excludes current chat by default, includes it when requested.
        excluded = await search_chats(
            _tool_ctx(thread_id="chat-deploy"), query="Amsterdam"
        )
        self.assertIsInstance(excluded, SearchChatsSuccess)
        self.assertEqual(excluded.results, [])

        included = await search_chats(
            _tool_ctx(thread_id="chat-deploy"),
            query="Amsterdam",
            include_current_chat=True,
        )
        self.assertIsInstance(included, SearchChatsSuccess)
        self.assertEqual([h.chat_id for h in included.results], ["chat-deploy"])

        # Quoted phrase search.
        phrase = await search_chats(_tool_ctx(thread_id="c1"), query='"cold brew"')
        self.assertIsInstance(phrase, SearchChatsSuccess)
        self.assertEqual([h.chat_id for h in phrase.results], ["chat-coffee"])

        # Non-English text search.
        uk = await search_chats(_tool_ctx(thread_id="c1"), query="квитки Львова")
        self.assertIsInstance(uk, SearchChatsSuccess)
        self.assertEqual([h.chat_id for h in uk.results], ["chat-uk"])

        # Queued and data rows are excluded.
        self.assertEqual(
            await MessageRepository.search_chats("u1", "xylophone"), []
        )
        self.assertEqual(
            await MessageRepository.search_chats("u1", "quasar"), []
        )

        # Special tsquery syntax characters never fail.
        punct = await search_chats(
            _tool_ctx(thread_id="c1"), query="postgres & (amsterdam | !broken)"
        )
        self.assertIsInstance(punct, SearchChatsSuccess)

    async def test_concurrent_duplicate_memory_adds_create_single_row(self) -> None:
        results = await asyncio.gather(
            *[
                UserMemoryRepository.add_if_absent(
                    user_id="u1",
                    content=variant,
                    max_memories=10,
                    source_chat_id="c1",
                )
                for variant in (
                    "Prefers dark mode",
                    "  prefers dark mode  ",
                    "PREFERS DARK MODE",
                    "Prefers dark mode",
                )
            ]
        )
        ids = {res.memory.id for res in results if res.memory is not None}
        self.assertEqual(len(ids), 1)
        self.assertEqual(sum(1 for res in results if res.created), 1)
        stored = await UserMemoryRepository.list_for_user("u1")
        self.assertEqual(len(stored), 1)

        # Concurrent distinct adds respect max_memories atomically.
        capped = await asyncio.gather(
            *[
                UserMemoryRepository.add_if_absent(
                    user_id="u1",
                    content=f"Fact number {i}",
                    max_memories=3,
                    source_chat_id="c1",
                )
                for i in range(6)
            ]
        )
        stored_after = await UserMemoryRepository.list_for_user("u1")
        self.assertEqual(len(stored_after), 3)
        self.assertEqual(sum(1 for res in capped if res.limit_reached), 4)


if __name__ == "__main__":
    unittest.main()
