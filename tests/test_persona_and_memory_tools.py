from __future__ import annotations

import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from auth_fakes import ADMIN_SETTINGS
from openrouter_fakes import OPENROUTER_SETTINGS
from secret_fakes import SECRET_SETTINGS
from storage_fakes import S3_SETTINGS

from src.core.persona import PersonaDocument, PersonaStore
from src.core.settings import Settings
from src.deps import RunDeps
from src.domain.message.models import ChatSearchResult, ChatSearchSnippet
from src.domain.user_memory.models import MAX_MEMORY_CONTENT_CHARS, AddMemoryResult
from src.tools.memory import MemoryError, MemorySuccess, memory
from src.tools.search_chats import (
    SearchChatsError,
    SearchChatsSuccess,
    search_chats,
)
from src.workflow.runner import workflow_sse_source


def _ctx(
    *,
    thread_id: str = "chat-1",
    resource_id: str | None = "user-1",
    incognito: bool = False,
    run_id: str | None = "run-1",
    tool_call_id: str | None = "tc-1",
) -> SimpleNamespace:
    return SimpleNamespace(
        deps=RunDeps(
            thread_id=thread_id,
            resource_id=resource_id,
            incognito=incognito,
            run_id=run_id,
        ),
        tool_call_id=tool_call_id,
    )


class TestPersonaStoreFileMode(unittest.IsolatedAsyncioTestCase):
    async def test_missing_file_returns_empty_document(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = PersonaStore(Path(tmp) / "nested" / "SOUL.md")
            doc = await store.get("user-1")
            self.assertEqual(doc.content, "")
            self.assertIsNone(doc.updated_at)

    async def test_put_creates_parents_writes_atomically_and_reads_back(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "nested" / "SOUL.md"
            store = PersonaStore(target)
            written = await store.put("user-1", "# Persona\nBe concise.\n")
            self.assertEqual(written.content, "# Persona\nBe concise.\n")
            self.assertIsNotNone(written.updated_at)
            self.assertEqual(target.read_text(encoding="utf-8"), "# Persona\nBe concise.\n")

            loaded = await store.get("user-1")
            self.assertEqual(loaded.content, "# Persona\nBe concise.\n")
            self.assertIsNotNone(loaded.updated_at)

    async def test_put_fsyncs_parent_directories_and_propagates_sync_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "nested" / "deep" / "SOUL.md"
            store = PersonaStore(target)
            synced: list[Path] = []
            with patch(
                "src.core.persona._fsync_dir",
                side_effect=lambda directory: synced.append(directory),
            ):
                await store.put("user-1", "Be brief.")
            self.assertIn(root, synced)
            self.assertIn(root / "nested", synced)
            self.assertIn(target.parent, synced)
            # Final fsync is on target.parent after os.replace.
            self.assertEqual(synced[-1], target.parent)

            with (
                patch("src.core.persona._fsync_dir", side_effect=OSError("fsync failed")),
                self.assertRaises(OSError),
            ):
                await store.put("user-1", "Should fail")

    def test_settings_normalizes_persona_path(self) -> None:
        base = dict(
            _env_file=None,
            database_url="postgres://db/app",
            **S3_SETTINGS,
            **OPENROUTER_SETTINGS,
            **SECRET_SETTINGS,
            **ADMIN_SETTINGS,
        )
        blank = Settings(**base, persona_path="   ")  # type: ignore[call-arg]
        self.assertIsNone(blank.persona_path)
        configured = Settings(**base, persona_path="  /data/SOUL.md  ")  # type: ignore[call-arg]
        self.assertEqual(configured.persona_path, "/data/SOUL.md")


class TestMemoryToolUnit(unittest.IsolatedAsyncioTestCase):
    async def test_incognito_rejects_memory_edits(self) -> None:
        result = await memory(_ctx(incognito=True), action="add", content="Likes tea")
        self.assertIsInstance(result, MemoryError)
        self.assertEqual(result.error, "memory_disabled_in_incognito")

    async def test_missing_user_id_returns_error(self) -> None:
        result = await memory(_ctx(resource_id=None), action="add", content="Likes tea")
        self.assertIsInstance(result, MemoryError)
        self.assertEqual(result.error, "missing_user_id")

    async def test_add_requires_non_empty_content(self) -> None:
        result = await memory(_ctx(), action="add", content="   ")
        self.assertIsInstance(result, MemoryError)
        self.assertEqual(result.error, "content_required")

    async def test_add_rejects_content_over_limit(self) -> None:
        result = await memory(
            _ctx(), action="add", content="x" * (MAX_MEMORY_CONTENT_CHARS + 1)
        )
        self.assertIsInstance(result, MemoryError)
        self.assertEqual(result.error, "content_too_long")

    async def test_add_returns_existing_duplicate_without_inserting(self) -> None:
        existing = SimpleNamespace(id="mem-existing", content="Prefers concise answers")
        add_mock = AsyncMock(
            return_value=AddMemoryResult(memory=existing, created=False)  # type: ignore[arg-type]
        )
        with patch(
            "src.tools.memory.UserMemoryRepository.add_if_absent",
            add_mock,
        ):
            result = await memory(
                _ctx(), action="add", content="  prefers concise answers  "
            )
        self.assertIsInstance(result, MemorySuccess)
        self.assertEqual(result.memory_id, "mem-existing")
        add_mock.assert_awaited_once()

    async def test_add_derives_deterministic_id_from_run_and_tool_call(self) -> None:
        captured: list[str | None] = []

        async def fake_add_if_absent(**kwargs):
            captured.append(kwargs["memory_id"])
            row = SimpleNamespace(id=kwargs["memory_id"], content=kwargs["content"])
            return AddMemoryResult(memory=row, created=True)  # type: ignore[arg-type]

        with patch(
            "src.tools.memory.UserMemoryRepository.add_if_absent",
            side_effect=fake_add_if_absent,
        ):
            first = await memory(
                _ctx(run_id="run-9", tool_call_id="tc-7"),
                action="add",
                content="Uses Linux",
            )
            second = await memory(
                _ctx(run_id="run-9", tool_call_id="tc-7"),
                action="add",
                content="Uses Linux",
            )
        self.assertIsInstance(first, MemorySuccess)
        self.assertIsInstance(second, MemorySuccess)
        self.assertEqual(first.memory_id, second.memory_id)
        self.assertEqual(captured[0], captured[1])
        self.assertIsNotNone(captured[0])

    async def test_update_and_remove_require_memory_id(self) -> None:
        upd = await memory(_ctx(), action="update", content="New fact", memory_id="  ")
        self.assertIsInstance(upd, MemoryError)
        self.assertEqual(upd.error, "memory_id_required")

        rem = await memory(_ctx(), action="remove", memory_id=None)
        self.assertIsInstance(rem, MemoryError)
        self.assertEqual(rem.error, "memory_id_required")


class TestSearchChatsToolUnit(unittest.IsolatedAsyncioTestCase):
    async def test_incognito_rejects_search(self) -> None:
        result = await search_chats(_ctx(incognito=True), query="postgres")
        self.assertIsInstance(result, SearchChatsError)
        self.assertEqual(result.error, "search_chats_disabled_in_incognito")

    async def test_blank_query_returns_error(self) -> None:
        result = await search_chats(_ctx(), query="   ")
        self.assertIsInstance(result, SearchChatsError)
        self.assertEqual(result.error, "empty_query")

    async def test_strips_attachment_markers_and_forwards_exclude_chat(self) -> None:
        ts = datetime(2026, 11, 20, 15, 30, tzinfo=UTC).replace(tzinfo=None)
        search_mock = AsyncMock(
            return_value=[
                ChatSearchResult(
                    chat_id="chat-old",
                    title="Quarterly review",
                    updated_at=ts,
                    matches=(
                        ChatSearchSnippet(
                            message_id="m-1",
                            role="user",
                            snippet="[ATTACHMENT: uploads/abc.pdf]\nReview the **budget** numbers",
                            created_at=ts,
                        ),
                    ),
                )
            ]
        )
        with patch(
            "src.tools.search_chats.MessageRepository.search_chats", search_mock
        ):
            result = await search_chats(
                _ctx(thread_id="chat-current"), query="budget", limit=3
            )
        self.assertIsInstance(result, SearchChatsSuccess)
        search_mock.assert_awaited_once_with(
            "user-1", "budget", exclude_chat_id="chat-current", limit=3
        )
        self.assertEqual(len(result.results), 1)
        self.assertEqual(
            result.results[0].matches[0].snippet, "Review the **budget** numbers"
        )
        self.assertTrue(result.results[0].updated_at.endswith("Z"))

    async def test_include_current_chat_omits_exclusion(self) -> None:
        search_mock = AsyncMock(return_value=[])
        with patch(
            "src.tools.search_chats.MessageRepository.search_chats", search_mock
        ):
            result = await search_chats(
                _ctx(thread_id="chat-current"),
                query="budget",
                include_current_chat=True,
            )
        self.assertIsInstance(result, SearchChatsSuccess)
        search_mock.assert_awaited_once_with(
            "user-1", "budget", exclude_chat_id=None, limit=5
        )


class TestRunnerPersonaAndMemoryLoading(unittest.IsolatedAsyncioTestCase):
    async def _run_and_capture_instructions(
        self,
        *,
        incognito: bool,
        persona_store: MagicMock,
        memories_mock: AsyncMock,
    ) -> str:
        seen: dict[str, str] = {}

        async def fake_turn(deps):
            seen["instructions"] = deps.context_instructions
            deps.final_text_collector.append("ok")

        with (
            patch(
                "src.workflow.runner.MessageRepository.list_history_rows",
                AsyncMock(return_value=[]),
            ),
            patch("src.workflow.runner.get_persona_store", return_value=persona_store),
            patch(
                "src.workflow.runner.UserMemoryRepository.list_for_user",
                memories_mock,
            ),
            patch("src.workflow.runner.run_chat_turn", side_effect=fake_turn),
            patch("src.workflow.runner.ChatRunRepository.start", AsyncMock()),
            patch("src.workflow.runner.ChatRunRepository.save", AsyncMock(return_value=[])),
        ):
            async for _ in workflow_sse_source(
                stream_id="s-1",
                prompt="hello",
                thread_id="c-1",
                user_id="u-1",
                user_message_parts=[{"type": "text", "text": "hello"}],
                incognito=incognito,
            ):
                pass
        return seen["instructions"]

    async def test_normal_run_loads_persona_and_user_memory(self) -> None:
        persona_store = MagicMock()
        persona_store.get = AsyncMock(
            return_value=PersonaDocument(content="Always be direct.", updated_at=None)
        )
        memories = AsyncMock(
            return_value=[SimpleNamespace(id="m1", content="Works in Berlin")]
        )
        instructions = await self._run_and_capture_instructions(
            incognito=False, persona_store=persona_store, memories_mock=memories
        )
        self.assertIn("Persona:\nAlways be direct.", instructions)
        self.assertIn("[m1] Works in Berlin", instructions)
        memories.assert_awaited_once_with("u-1")

    async def test_incognito_run_loads_persona_but_skips_user_memory(self) -> None:
        persona_store = MagicMock()
        persona_store.get = AsyncMock(
            return_value=PersonaDocument(content="Always be direct.", updated_at=None)
        )
        memories = AsyncMock(
            return_value=[SimpleNamespace(id="m1", content="Works in Berlin")]
        )
        instructions = await self._run_and_capture_instructions(
            incognito=True, persona_store=persona_store, memories_mock=memories
        )
        self.assertIn("Persona:\nAlways be direct.", instructions)
        self.assertNotIn("Works in Berlin", instructions)
        memories.assert_not_awaited()

    async def test_persona_and_memory_failures_do_not_break_run(self) -> None:
        persona_store = MagicMock()
        persona_store.get = AsyncMock(side_effect=OSError("disk error"))
        memories = AsyncMock(side_effect=RuntimeError("db hiccup"))
        instructions = await self._run_and_capture_instructions(
            incognito=False, persona_store=persona_store, memories_mock=memories
        )
        self.assertIn("Today's date:", instructions)
        self.assertNotIn("Persona:", instructions)
        self.assertNotIn("User memory:", instructions)


if __name__ == "__main__":
    unittest.main()
