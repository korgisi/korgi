"""Unit and DB tests for lossless tool-output spilling, the pure-Python reader
engine, `read_tool_output`, pruned-output recall, and incognito isolation."""

from __future__ import annotations

import json
import os
import unittest
import uuid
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
from src.core.tool_output_spill import (
    TOOL_OUTPUT_SPILL_MAX_BYTES,
    ToolOutputSpillBuffer,
    cap_utf8_bytes,
    is_untrusted_tool,
    resolve_tool_output,
    spill_tool_output,
)
from src.core.untrusted import unwrap_untrusted_for_ui
from src.deps import RunDeps
from src.domain.chat.repository import ChatRepository
from src.domain.file.repository import FileRepository
from src.domain.message.repository import MessageRepository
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


class TestToolOutputSpillAndReadTool(unittest.IsolatedAsyncioTestCase):
    async def test_spill_scrubs_secrets_before_s3_and_file_row_persistence(
        self,
    ) -> None:
        storage = _FakeStorage()
        events: list[tuple[str, dict]] = []
        created_id = uuid.uuid4()

        async def fake_create(**kwargs):
            events.append(("create", kwargs))
            return created_id

        async def fake_attach(file_id, **kwargs):
            events.append(("attach", {"file_id": file_id, **kwargs}))

        orig_put = storage.put

        async def tracked_put(key, body, **kwargs):
            events.append(("put", {"key": key}))
            await orig_put(key, body, **kwargs)

        storage.put = tracked_put  # type: ignore[method-assign]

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
            patch(
                "src.core.tool_output_spill.FileRepository.attach",
                side_effect=fake_attach,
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
        self.assertEqual([e[0] for e in events], ["create", "put", "attach"])
        self.assertIsNone(events[0][1]["chat_id"])
        self.assertEqual(events[2][1]["chat_id"], "chat-1")
        self.assertIsNotNone(entry.s3_key)
        assert entry.s3_key is not None
        self.assertTrue(entry.s3_key.startswith("generated/tool-outputs/"))
        self.assertEqual(
            events[0][1]["filename"], tool_output_filename("tc-secret-1")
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
                new=AsyncMock(return_value=uuid.uuid4()),
            ),
            patch(
                "src.core.tool_output_spill.FileRepository.attach",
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
        # Attacker-controlled JSON key names must not appear outside the untrusted frame.
        pointer_tail = framed[closing_idx:]
        self.assertNotIn("nextCursor", pointer_tail)
        # Both ordinary and capped-at-ceiling pointers unwrap cleanly for UI rendering.
        self.assertIsInstance(unwrap_untrusted_for_ui(framed), dict)
        capped_framed = (
            '<untrusted_data id="1234abcd" source="mcp_tool" label="mcp__t__x">\n'
            '{"ok": true}\n'
            '</untrusted_data id="1234abcd">\n'
            "[full output saved (capped at spill ceiling): tool_output_id=abc, 10 chars, 1 lines]"
        )
        self.assertEqual(unwrap_untrusted_for_ui(capped_framed), {"ok": True})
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
            patch("src.core.tool_output_spill.get_storage") as mock_storage,
            patch(
                "src.core.tool_output_spill.FileRepository.create", new=AsyncMock()
            ) as mock_create,
            patch(
                "src.core.tool_output_spill.FileRepository.attach", new=AsyncMock()
            ) as mock_attach,
            patch(
                "src.core.tool_output_spill.FileRepository.has_key", new=AsyncMock()
            ) as mock_has_key,
            patch(
                "src.core.tool_output_spill.FileRepository.find_tool_output_key",
                new=AsyncMock(),
            ) as mock_find_key,
            patch(
                "src.core.tool_output_spill.MessageRepository.find_tool_return_in_chat",
                new=AsyncMock(),
            ) as mock_find_msg,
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

        mock_storage.assert_not_called()
        mock_create.assert_not_called()
        mock_attach.assert_not_called()
        mock_has_key.assert_not_called()
        mock_find_key.assert_not_called()
        mock_find_msg.assert_not_called()

    async def test_storage_reloaded_spill_stays_untrusted_and_beats_pruned_preview(
        self,
    ) -> None:
        storage = _FakeStorage()
        key = tool_output_key("oid-reload-1")
        storage.objects[key] = json.dumps({"secretKeyName": "val", "tail": "FULL"}).encode(
            "utf-8"
        )
        buffer = ToolOutputSpillBuffer()
        buffer.record_pruned(
            tool_call_id="tc-reload-1",
            tool_name="mcp__srv__get",
            text="TRUNCATED-PREVIEW",
        )
        deps = RunDeps(
            thread_id="chat-reload",
            resource_id="user-1",
            incognito=False,
            tool_output_buffer=buffer,
            tool_output_max_chars=2_000,
        )
        with (
            patch("src.core.tool_output_spill.get_storage", return_value=storage),
            patch(
                "src.core.tool_output_spill.FileRepository.find_tool_output_key",
                new=AsyncMock(return_value=key),
            ),
        ):
            res = await read_tool_output(
                _fake_ctx(deps), tool_call_id="tc-reload-1", json_path="tail"
            )
            self.assertIsInstance(res, ReadToolOutputSuccess)
            assert isinstance(res, ReadToolOutputSuccess)
            self.assertIn("FULL", res.content)
            self.assertIn("<untrusted_data", res.content)
            self.assertIsNone(res.json_keys)

            missing = await read_tool_output(
                _fake_ctx(deps), tool_call_id="tc-reload-1", json_path="nope"
            )
            self.assertIsInstance(missing, ReadToolOutputError)
            assert isinstance(missing, ReadToolOutputError)
            self.assertNotIn("secretKeyName", missing.message)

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

    async def test_structured_builtin_untrusted_tools_and_embedded_frames_stay_framed(
        self,
    ) -> None:
        for name in (
            "mcp_call_tool",
            "mcp_search_tools",
            "generic_http_fetch",
            "retrieve_attachment",
            "artifact_read",
            "search_chats",
            "get_chat_message",
        ):
            self.assertTrue(is_untrusted_tool(name), name)

        buffer = ToolOutputSpillBuffer()
        artifact_lines = "\n".join(f"line-{i}: payload" for i in range(40))
        embedded_payload = json.dumps(
            {
                "artifact_id": "art-1",
                "secretField": "x",
                "content": (
                    '<untrusted_data id="a1b2c3d4" source="artifact">\n'
                    f"{artifact_lines}\n"
                    '</untrusted_data id="a1b2c3d4">'
                ),
            }
        )
        buffer.record_pruned(
            tool_call_id="tc-art-1",
            tool_name="artifact_read",
            text=embedded_payload,
        )
        buffer.record_pruned(
            tool_call_id="tc-embed-1",
            tool_name="custom_structured_wrapper",
            text=embedded_payload,
        )
        deps = RunDeps(
            thread_id="chat-untrusted-builtins",
            resource_id="user-1",
            incognito=True,
            tool_output_buffer=buffer,
            tool_output_max_chars=2_000,
        )
        for call_id in ("tc-art-1", "tc-embed-1"):
            res = await read_tool_output(
                _fake_ctx(deps),
                tool_call_id=call_id,
                grep="line-25",
                context_lines=0,
            )
            self.assertIsInstance(res, ReadToolOutputSuccess)
            assert isinstance(res, ReadToolOutputSuccess)
            self.assertIn("line-25: payload", res.content)
            self.assertTrue(res.content.startswith("<untrusted_data "))
            self.assertIsNone(res.json_keys)


@unittest.skipUnless(os.getenv("PGHOST"), "PGHOST not set")
class TestToolOutputSpillDb(SharedDbTestCase):
    async def test_find_tool_output_and_compacted_tool_return_scoped_to_chat(
        self,
    ) -> None:
        user_id = "user-1"
        chat_a, _ = await ChatRepository.create_if_missing(
            chat_id="chat-spill-a",
            user_id=user_id,
            title="A",
            model_id=None,
            is_incognito=False,
        )
        chat_b, _ = await ChatRepository.create_if_missing(
            chat_id="chat-spill-b",
            user_id=user_id,
            title="B",
            model_id=None,
            is_incognito=False,
        )
        key = tool_output_key("oid-db-1")
        file_id = await FileRepository.create(
            s3_key=key,
            user_id=user_id,
            chat_id=None,
            filename=tool_output_filename("tc-db-1"),
            media_type="text/plain",
            size_bytes=42,
        )
        await FileRepository.attach(file_id, chat_id=chat_a.id)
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
                    user_id=user_id,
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
