"""Unit and DB tests for lossless tool-output spilling, the pure-Python reader
engine, `read_tool_output`, pruned-output recall, and incognito isolation."""

from __future__ import annotations

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from shared_db_case import SharedDbTestCase
from src.core.storage.keys import tool_output_filename, tool_output_key
from src.core.tool_output_bounding import (
    spill_and_bound_tool_outputs,
    spill_and_finalize_mcp_tool_result,
)
from src.core.tool_output_reader import query_tool_output
from src.core.tool_output_spill import (
    TOOL_OUTPUT_SPILL_MAX_BYTES,
    ToolOutputSpillBuffer,
    cap_utf8_bytes,
    resolve_tool_output,
    spill_tool_output,
)
from src.deps import RunDeps
from src.domain.chat.repository import ChatRepository
from src.domain.file.repository import FileRepository
from src.domain.message.repository import MessageRepository
from src.domain.user.repository import UserRepository
from src.tools.read_tool_output import (
    ReadToolOutputError,
    ReadToolOutputSuccess,
    read_tool_output,
)
from src.workflow.compaction import (
    format_pruned_tool_output_marker,
    is_pruned_tool_output_marker,
    prune_tool_outputs,
)


class _FakeStorage:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.puts = 0
        self.gets = 0

    async def put(
        self,
        key: str,
        body: bytes,
        *,
        content_type: str,
        content_disposition: str | None = None,
    ) -> None:
        self.puts += 1
        self.objects[key] = body

    async def get(self, key: str, *, max_bytes: int) -> bytes:
        self.gets += 1
        data = self.objects[key]
        if len(data) > max_bytes:
            raise ValueError("object exceeds max_bytes")
        return data

    async def sign(
        self,
        key: str,
        *,
        content_disposition: str | None = None,
        expires_in: int = 3600,
    ) -> str:
        return f"https://example.invalid/{key}"

    async def delete(self, keys: list[str]) -> None:
        for key in keys:
            self.objects.pop(key, None)


def _fake_ctx(deps: RunDeps) -> SimpleNamespace:
    return SimpleNamespace(deps=deps)


class TestToolOutputReader(unittest.TestCase):
    def test_line_window_pagination_and_max_chars_cap(self) -> None:
        text = "\n".join(f"line-{i:03d} value" for i in range(50))
        page1 = query_tool_output(text, offset=0, limit=10, unit="lines", max_chars=500)
        self.assertTrue(page1.ok)
        self.assertEqual(page1.returned_start, 0)
        self.assertEqual(page1.returned_end, 10)
        self.assertTrue(page1.has_more)
        self.assertEqual(page1.next_offset, 10)
        self.assertIn("line-000", page1.content)
        self.assertIn("line-009", page1.content)

        page_tail = query_tool_output(
            text, offset=45, limit=10, unit="lines", max_chars=500
        )
        self.assertTrue(page_tail.ok)
        self.assertFalse(page_tail.has_more)
        self.assertIsNone(page_tail.next_offset)
        self.assertIn("line-049", page_tail.content)

        capped = query_tool_output(
            text, offset=0, limit=50, unit="lines", max_chars=40
        )
        self.assertTrue(capped.ok)
        self.assertTrue(capped.truncated)
        self.assertTrue(capped.has_more)
        self.assertLessEqual(len(capped.content), 40)

    def test_char_window_pagination(self) -> None:
        text = "0123456789abcdefghij"
        res = query_tool_output(text, offset=5, limit=8, unit="chars", max_chars=100)
        self.assertTrue(res.ok)
        self.assertEqual(res.content, "56789abc")
        self.assertEqual(res.returned_start, 5)
        self.assertEqual(res.returned_end, 13)
        self.assertTrue(res.has_more)
        self.assertEqual(res.next_offset, 13)

    def test_grep_case_insensitive_with_context_and_hunks(self) -> None:
        lines = [f"row {i}" for i in range(20)]
        lines[2] = "Needle Alpha found"
        lines[15] = "NEEDLE BETA found"
        text = "\n".join(lines)

        res = query_tool_output(
            text, grep="needle", context_lines=1, max_chars=2_000
        )
        self.assertTrue(res.ok)
        self.assertEqual(res.match_count, 2)
        self.assertIn("L3: Needle Alpha found", res.content)
        self.assertIn("L16: NEEDLE BETA found", res.content)
        self.assertIn("\n--\n", res.content)

        bad = query_tool_output(text, grep="[unclosed", max_chars=1_000)
        self.assertFalse(bad.ok)
        self.assertEqual(bad.error, "invalid_regex")

    def test_json_path_summary_slice_errors_and_combined_grep(self) -> None:
        payload = {
            "items": [
                {"id": i, "tag": "alpha" if i % 5 == 0 else "beta"}
                for i in range(60)
            ],
            "meta": {"nextCursor": "cur-99", "hasMore": True},
        }
        raw = json.dumps(payload)

        root = query_tool_output(raw, json_path="$", max_chars=2_000)
        self.assertTrue(root.ok)
        self.assertIn("array[60]", root.content)
        self.assertIn("meta", root.content)

        sliced = query_tool_output(raw, json_path="items[20:25]", max_chars=2_000)
        self.assertTrue(sliced.ok)
        self.assertEqual(sliced.json_type, "array")
        self.assertEqual(sliced.json_length, 5)
        parsed_slice = json.loads(sliced.content)
        self.assertEqual([item["id"] for item in parsed_slice], [20, 21, 22, 23, 24])

        neg = query_tool_output(raw, json_path="items[-2:]", max_chars=2_000)
        self.assertTrue(neg.ok)
        self.assertEqual([item["id"] for item in json.loads(neg.content)], [58, 59])

        cursor = query_tool_output(raw, json_path="meta.nextCursor", max_chars=500)
        self.assertTrue(cursor.ok)
        self.assertEqual(json.loads(cursor.content), "cur-99")

        missing = query_tool_output(raw, json_path="nope", max_chars=500)
        self.assertFalse(missing.ok)
        self.assertEqual(missing.error, "json_path_not_found")
        self.assertIn("items", missing.message or "")

        combined = query_tool_output(
            raw, json_path="items", grep='"id": 55', context_lines=1, max_chars=2_000
        )
        self.assertTrue(combined.ok)
        self.assertIn('"id": 55', combined.content)

        non_json = query_tool_output("plain text", json_path="$", max_chars=500)
        self.assertFalse(non_json.ok)
        self.assertEqual(non_json.error, "not_json")


class TestToolOutputSpillAndReadTool(unittest.IsolatedAsyncioTestCase):
    async def test_spill_scrubs_secrets_before_s3_and_file_row_persistence(
        self,
    ) -> None:
        storage = _FakeStorage()
        created_rows: list[dict] = []

        async def fake_create(**kwargs):
            created_rows.append(kwargs)

        secret_token = "sk-or-v1-1234567890abcdef1234567890"
        mcp_secret = "super-secret-header-token-xyz"
        payload = (
            f"header Authorization: Bearer {mcp_secret}\n"
            f"api_key={secret_token}\n"
            + ("payload-line\n" * 100)
            + "TAIL-SENTINEL-42"
        )
        buffer = ToolOutputSpillBuffer()

        with (
            patch("src.core.tool_output_spill.get_storage", return_value=storage),
            patch(
                "src.core.tool_output_spill.FileRepository.create",
                side_effect=fake_create,
            ),
        ):
            entry = await spill_tool_output(
                raw_text=payload,
                tool_name="mcp__docs__fetch",
                tool_call_id="tc-secret-1",
                chat_id="chat-1",
                user_id="user-1",
                incognito=False,
                buffer=buffer,
                is_untrusted=True,
                extra_secrets=(mcp_secret,),
            )

        self.assertEqual(storage.puts, 1)
        self.assertEqual(len(created_rows), 1)
        self.assertIsNotNone(entry.s3_key)
        assert entry.s3_key is not None
        self.assertTrue(entry.s3_key.startswith("generated/tool-outputs/"))
        self.assertEqual(
            created_rows[0]["filename"], tool_output_filename("tc-secret-1")
        )
        stored_text = storage.objects[entry.s3_key].decode("utf-8")
        self.assertNotIn(secret_token, stored_text)
        self.assertNotIn(mcp_secret, stored_text)
        self.assertIn("[REDACTED]", stored_text)
        self.assertIn("TAIL-SENTINEL-42", stored_text)

    def test_cap_utf8_bytes_respects_ceiling_and_multibyte_boundaries(self) -> None:
        huge = "é" * (TOOL_OUTPUT_SPILL_MAX_BYTES // 2 + 1000)
        capped_text, was_capped = cap_utf8_bytes(huge, TOOL_OUTPUT_SPILL_MAX_BYTES)
        self.assertTrue(was_capped)
        self.assertLessEqual(
            len(capped_text.encode("utf-8")), TOOL_OUTPUT_SPILL_MAX_BYTES
        )
        self.assertIn("spill ceiling reached", capped_text)

    async def test_mcp_spill_and_finalize_puts_pointer_outside_untrusted_frame(
        self,
    ) -> None:
        storage = _FakeStorage()
        buffer = ToolOutputSpillBuffer()
        deps = RunDeps(
            thread_id="chat-mcp",
            resource_id="user-1",
            incognito=False,
            tool_output_buffer=buffer,
            tool_output_max_chars=900,
        )
        result = {
            "items": [{"idx": i, "text": "x" * 60} for i in range(40)],
            "nextCursor": "page-2",
        }
        with (
            patch("src.core.tool_output_spill.get_storage", return_value=storage),
            patch(
                "src.core.tool_output_spill.FileRepository.create",
                new=AsyncMock(),
            ),
        ):
            framed = await spill_and_finalize_mcp_tool_result(
                result,
                tool_name="mcp__tracker__list",
                tool_call_id="tc-mcp-1",
                secrets=(),
                max_output_chars=1_200,
                deps=deps,
            )

        self.assertIsInstance(framed, str)
        self.assertLessEqual(len(framed), 1_200)
        self.assertIn("</untrusted_data id=", framed)
        self.assertIn("read_tool_output", framed)
        closing_idx = framed.rfind("</untrusted_data id=")
        pointer_idx = framed.rfind("read_tool_output")
        self.assertGreater(pointer_idx, closing_idx)
        entry = buffer.get(tool_call_id="tc-mcp-1")
        self.assertIsNotNone(entry)
        assert entry is not None
        self.assertIn('"idx": 39', entry.text)

    async def test_incognito_never_touches_storage_or_db_on_spill_or_read(self) -> None:
        buffer = ToolOutputSpillBuffer()
        deps = RunDeps(
            thread_id="incog-chat",
            resource_id="user-1",
            incognito=True,
            tool_output_buffer=buffer,
            tool_output_max_chars=1_200,
        )
        long_text = "\n".join(f"row-{i}: {'z' * 40}" for i in range(60))
        req = ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name="mcp__notes__get",
                    tool_call_id="tc-incog-1",
                    content=long_text,
                )
            ]
        )

        with (
            patch(
                "src.core.tool_output_spill.get_storage",
                side_effect=AssertionError("storage must not be called in incognito"),
            ),
            patch(
                "src.core.tool_output_spill.FileRepository.create",
                side_effect=AssertionError("FileRepository must not be called"),
            ),
            patch(
                "src.core.tool_output_spill.FileRepository.has_key",
                side_effect=AssertionError("FileRepository.has_key must not be called"),
            ),
            patch(
                "src.core.tool_output_spill.FileRepository.find_tool_output_key",
                side_effect=AssertionError("find_tool_output_key must not be called"),
            ),
            patch(
                "src.core.tool_output_spill.MessageRepository.find_tool_return_in_chat",
                side_effect=AssertionError("MessageRepository must not be called"),
            ),
        ):
            bounded, count = await spill_and_bound_tool_outputs(
                req,
                max_chars=1_200,
                chat_id="incog-chat",
                user_id="user-1",
                incognito=True,
                buffer=buffer,
            )
            self.assertEqual(count, 1)
            self.assertLessEqual(len(bounded.parts[0].model_response_str()), 1_200)

            res = await read_tool_output(
                _fake_ctx(deps),
                tool_call_id="tc-incog-1",
                offset=55,
                limit=10,
                unit="lines",
            )
            self.assertIsInstance(res, ReadToolOutputSuccess)
            assert isinstance(res, ReadToolOutputSuccess)
            self.assertIn("row-59", res.content)
            self.assertIn("<untrusted_data", res.content)

            missing = await read_tool_output(
                _fake_ctx(deps), tool_call_id="tc-other-chat"
            )
            self.assertIsInstance(missing, ReadToolOutputError)
            assert isinstance(missing, ReadToolOutputError)
            self.assertEqual(missing.error, "not_found")

    async def test_cross_chat_isolation_rejects_foreign_tool_output_id(self) -> None:
        with (
            patch(
                "src.core.tool_output_spill.FileRepository.has_key",
                new=AsyncMock(return_value=False),
            ) as has_key_mock,
            patch(
                "src.core.tool_output_spill.get_storage",
                side_effect=AssertionError("storage must not be read when denied"),
            ),
        ):
            resolved = await resolve_tool_output(
                chat_id="chat-b",
                incognito=False,
                buffer=ToolOutputSpillBuffer(),
                tool_output_id="foreign-id-123",
            )
        self.assertIsNone(resolved)
        has_key_mock.assert_awaited_once_with(
            tool_output_key("foreign-id-123"), chat_id="chat-b"
        )

    async def test_pruned_marker_and_on_prune_callback_preserve_verbatim_content(
        self,
    ) -> None:
        buffer = ToolOutputSpillBuffer()
        old_payload = "VERBATIM-OLD-" + ("a" * 800)
        new_payload = "NEW-" + ("b" * 400)
        messages = [
            ModelRequest(parts=[UserPromptPart(content="hi")]),
            ModelResponse(
                parts=[ToolCallPart(tool_name="fetch", args={}, tool_call_id="c-old")]
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name="fetch", tool_call_id="c-old", content=old_payload
                    )
                ]
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name="fetch", args={}, tool_call_id="c-new")]
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name="fetch", tool_call_id="c-new", content=new_payload
                    )
                ]
            ),
        ]

        pruned = prune_tool_outputs(
            messages,
            protect_tokens=150,
            on_prune=lambda part, rendered: buffer.record_pruned(
                tool_call_id=part.tool_call_id,
                tool_name=part.tool_name,
                text=rendered,
            ),
        )
        self.assertEqual(pruned.pruned_count, 1)
        marker = pruned.messages[2].parts[0].content
        self.assertTrue(is_pruned_tool_output_marker(marker))
        self.assertEqual(
            marker,
            format_pruned_tool_output_marker(
                tool_name="fetch",
                tool_call_id="c-old",
                char_count=len(old_payload),
            ),
        )
        cached = buffer.get(tool_call_id="c-old")
        self.assertIsNotNone(cached)
        assert cached is not None
        self.assertEqual(cached.text, old_payload)


@unittest.skipUnless(os.getenv("PGHOST"), "PGHOST not set")
class TestToolOutputSpillDb(SharedDbTestCase):
    async def test_find_tool_output_and_compacted_tool_return_scoped_to_chat(
        self,
    ) -> None:
        user = await UserRepository.create_user(username="spill-tester")
        chat_a, _ = await ChatRepository.create_if_missing(
            chat_id="chat-spill-a",
            user_id=user.id,
            title="A",
            model_id=None,
            is_incognito=False,
        )
        chat_b, _ = await ChatRepository.create_if_missing(
            chat_id="chat-spill-b",
            user_id=user.id,
            title="B",
            model_id=None,
            is_incognito=False,
        )
        key = tool_output_key("oid-db-1")
        await FileRepository.create(
            s3_key=key,
            user_id=user.id,
            chat_id=chat_a.id,
            filename=tool_output_filename("tc-db-1"),
            media_type="text/plain",
            size_bytes=42,
        )
        self.assertEqual(
            await FileRepository.find_tool_output_key(
                chat_id=chat_a.id, tool_call_id="tc-db-1"
            ),
            key,
        )
        self.assertIsNone(
            await FileRepository.find_tool_output_key(
                chat_id=chat_b.id, tool_call_id="tc-db-1"
            )
        )

        # Verify compacted tool-return rows remain discoverable in the same chat only.
        from src.db.engine import session_scope
        from src.db.models import Message

        async with session_scope() as session:
            session.add(
                Message(
                    id="msg-compacted-1",
                    chat_id=chat_a.id,
                    user_id=user.id,
                    role="assistant",
                    kind="request",
                    seq=1,
                    compacted=True,
                    content={
                        "kind": "request",
                        "parts": [
                            {
                                "part_kind": "tool-return",
                                "tool_name": "mcp__docs__get",
                                "tool_call_id": "tc-hist-1",
                                "content": "historical-verbatim-content",
                            }
                        ],
                    },
                )
            )

        found_a = await MessageRepository.find_tool_return_in_chat(
            chat_id=chat_a.id, tool_call_id="tc-hist-1"
        )
        self.assertEqual(found_a, ("mcp__docs__get", "historical-verbatim-content"))
        found_b = await MessageRepository.find_tool_return_in_chat(
            chat_id=chat_b.id, tool_call_id="tc-hist-1"
        )
        self.assertIsNone(found_b)
