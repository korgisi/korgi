"""Tests for intercepting binary and embedded-resource MCP tool outputs."""

from __future__ import annotations

import asyncio
import base64
import json
import unittest
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from mcp import types as mcp_types
from pydantic_ai.messages import (
    BinaryContent,
    BinaryImage,
    ModelRequest,
    ToolReturn,
    ToolReturnPart,
)
from pydantic_ai.tools import RunContext, ToolDefinition
from pydantic_ai.toolsets.abstract import AbstractToolset, ToolsetTool
from pydantic_core import SchemaValidator

from src.core.generated_files import GeneratedFileRef, GeneratedFileTooLargeError
from src.core.mime import DOCX_MIME
from src.deps import RunDeps
from src.mcp.discovery import (
    LazyMcpRegistry,
    LazyMcpServerSummary,
    LazyMcpToolEntry,
)
from src.mcp.toolset import ResilientMcpToolset
from src.workflow.history import dump_model_message
from src.workflow.run_record import build_run_record


class _FakeStorage:
    def __init__(self) -> None:
        self.objects: dict[str, tuple[bytes, str, str | None]] = {}

    async def put(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str,
        content_disposition: str | None = None,
    ) -> None:
        self.objects[key] = (data, content_type, content_disposition)


class _PayloadToolset(AbstractToolset[Any]):
    def __init__(self, payload: Any, *, tool_name: str = "mcp__docs__render") -> None:
        self._payload = payload
        self._tool_name = tool_name

    @property
    def id(self) -> str | None:
        return "payload-test"

    async def __aenter__(self) -> _PayloadToolset:
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None

    async def get_tools(self, ctx: Any) -> dict[str, ToolsetTool[Any]]:
        tool_def = ToolDefinition(
            name=self._tool_name,
            description="Return payload",
            parameters_json_schema={"type": "object", "properties": {}},
            metadata={"readOnlyHint": True},
        )
        return {
            self._tool_name: ToolsetTool(
                toolset=self,
                tool_def=tool_def,
                max_retries=1,
                args_validator=SchemaValidator({"type": "any"}),
            )
        }

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: Any, tool: Any
    ) -> Any:
        return self._payload


def _make_ctx() -> tuple[RunContext[RunDeps], asyncio.Queue[str | None], list[GeneratedFileRef]]:
    queue: asyncio.Queue[str | None] = asyncio.Queue()
    collector: list[GeneratedFileRef] = []
    deps = RunDeps(
        thread_id="chat-1",
        resource_id="user-1",
        run_id="run-1",
        event_queue=queue,
        generated_files_collector=collector,
    )
    ctx = RunContext(
        deps=deps,
        model=MagicMock(),
        usage=MagicMock(),
        prompt="render",
        tool_call_id="tc-1",
    )
    return ctx, queue, collector


def _drain_file_events(queue: asyncio.Queue[str | None]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    while not queue.empty():
        raw = queue.get_nowait()
        if raw is None:
            continue
        parsed = json.loads(raw)
        if parsed.get("type") == "data-file":
            events.append(parsed["data"])
    return events


class TestMcpBinaryOutputInterception(unittest.IsolatedAsyncioTestCase):
    async def test_binary_image_and_document_are_persisted_and_referenced(self) -> None:
        png_bytes = b"\x89PNG\r\n\x1a\nfake-image-bytes"
        docx_bytes = b"PK\x03\x04fake-docx-bytes"
        cases = [
            (
                "mcp__img__make_chart",
                BinaryImage(data=png_bytes, media_type="image/png"),
                png_bytes,
                "image/png",
                "make_chart.png",
            ),
            (
                "mcp__docs__export_pdf",
                BinaryContent(data=b"%PDF-1.7", media_type="application/pdf"),
                b"%PDF-1.7",
                "application/pdf",
                "export_pdf.pdf",
            ),
            (
                "mcp__docs__export_docx",
                BinaryContent(data=docx_bytes, media_type=DOCX_MIME),
                docx_bytes,
                DOCX_MIME,
                "export_docx.docx",
            ),
        ]

        for tool_name, payload, expected_bytes, expected_mime, expected_filename in cases:
            with self.subTest(tool_name=tool_name):
                storage = _FakeStorage()
                ctx, queue, collector = _make_ctx()
                ts = ResilientMcpToolset(
                    wrapped=_PayloadToolset(payload, tool_name=tool_name),
                    server_id="srv-1",
                    slug=tool_name.split("__")[1],
                )
                with (
                    patch(
                        "src.core.generated_files.FileRepository.create",
                        new=AsyncMock(return_value="file-row-1"),
                    ),
                    patch(
                        "src.core.generated_files.FileRepository.attach",
                        new=AsyncMock(),
                    ),
                    patch(
                        "src.core.generated_files.get_storage", return_value=storage
                    ),
                ):
                    async with ts:
                        tools = await ts.get_tools(ctx)
                        out = await ts.call_tool(tool_name, {}, ctx, tools[tool_name])

                self.assertEqual(len(collector), 1)
                ref = collector[0]
                self.assertTrue(ref.s3_key.startswith("generated/"))
                self.assertEqual(ref.media_type, expected_mime)
                self.assertEqual(ref.filename, expected_filename)
                self.assertEqual(ref.size_bytes, len(expected_bytes))
                self.assertEqual(storage.objects[ref.s3_key][0], expected_bytes)

                self.assertIsInstance(out, str)
                self.assertIn(ref.s3_key, out)
                self.assertIn('"success": true', out)
                self.assertIn(f'"size_bytes": {len(expected_bytes)}', out)
                self.assertNotIn(base64.b64encode(expected_bytes).decode(), out)

                events = _drain_file_events(queue)
                self.assertEqual([e["status"] for e in events], ["transferring", "done"])
                self.assertEqual(events[1]["key"], ref.s3_key)
                self.assertEqual(events[1]["mediaType"], expected_mime)
                self.assertEqual(events[1]["sizeBytes"], len(expected_bytes))

                dumped = dump_model_message(
                    ModelRequest(
                        parts=[
                            ToolReturnPart(
                                tool_name=tool_name,
                                tool_call_id="tc-1",
                                content=out,
                            )
                        ]
                    )
                )
                serialized = json.dumps(dumped)
                self.assertNotIn(base64.b64encode(expected_bytes).decode(), serialized)

    async def test_raw_mcp_content_blocks_and_embedded_resources(self) -> None:
        raw_png = b"\x89PNG\r\n\x1a\nraw-mcp"
        raw_audio = b"ID3fake-mp3"
        raw_pdf = b"%PDF-embedded"
        raw_csv = "name,value\nalpha,1\n"
        payload = [
            "Generated files:",
            mcp_types.ImageContent(
                type="image",
                data=base64.b64encode(raw_png).decode("ascii"),
                mimeType="image/png",
            ),
            mcp_types.AudioContent(
                type="audio",
                data=base64.b64encode(raw_audio).decode("ascii"),
                mimeType="audio/mpeg",
            ),
            mcp_types.EmbeddedResource(
                type="resource",
                resource=mcp_types.BlobResourceContents(
                    uri="file:///tmp/quarterly%20report.pdf",
                    mimeType="application/pdf",
                    blob=base64.b64encode(raw_pdf).decode("ascii"),
                ),
            ),
            mcp_types.EmbeddedResource(
                type="resource",
                resource=mcp_types.TextResourceContents(
                    uri="file:///tmp/export.csv",
                    mimeType="text/csv",
                    text=raw_csv,
                ),
            ),
        ]
        storage = _FakeStorage()
        ctx, queue, collector = _make_ctx()
        ts = ResilientMcpToolset(
            wrapped=_PayloadToolset(payload, tool_name="mcp__srv__bundle"),
            server_id="srv-1",
            slug="srv",
        )
        with (
            patch(
                "src.core.generated_files.FileRepository.create",
                new=AsyncMock(side_effect=["r1", "r2", "r3", "r4"]),
            ),
            patch(
                "src.core.generated_files.FileRepository.attach",
                new=AsyncMock(),
            ),
            patch("src.core.generated_files.get_storage", return_value=storage),
        ):
            async with ts:
                tools = await ts.get_tools(ctx)
                out = await ts.call_tool("mcp__srv__bundle", {}, ctx, tools["mcp__srv__bundle"])

        self.assertEqual(len(collector), 3)
        self.assertEqual(
            [(r.filename, r.media_type) for r in collector],
            [
                ("bundle.png", "image/png"),
                ("bundle.mp3", "audio/mpeg"),
                ("quarterly report.pdf", "application/pdf"),
            ],
        )
        self.assertIsInstance(out, str)
        self.assertIn("name,value", out)
        self.assertNotIn(base64.b64encode(raw_png).decode("ascii"), out)
        self.assertNotIn(base64.b64encode(raw_audio).decode("ascii"), out)
        self.assertNotIn(base64.b64encode(raw_pdf).decode("ascii"), out)
        self.assertEqual(len(_drain_file_events(queue)), 6)

    async def test_tool_return_with_binary_content_and_run_record_attachment(
        self,
    ) -> None:
        raw_bytes = b"xlsx-bytes"
        payload = ToolReturn(
            return_value={"status": "ready"},
            content=BinaryContent(
                data=raw_bytes,
                media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            ),
        )
        storage = _FakeStorage()
        ctx, queue, collector = _make_ctx()
        ts = ResilientMcpToolset(
            wrapped=_PayloadToolset(payload, tool_name="mcp__sheet__build"),
            server_id="srv-1",
            slug="sheet",
        )
        with (
            patch(
                "src.core.generated_files.FileRepository.create",
                new=AsyncMock(return_value="row-xlsx"),
            ),
            patch(
                "src.core.generated_files.FileRepository.attach",
                new=AsyncMock(),
            ),
            patch("src.core.generated_files.get_storage", return_value=storage),
        ):
            async with ts:
                tools = await ts.get_tools(ctx)
                out = await ts.call_tool("mcp__sheet__build", {}, ctx, tools["mcp__sheet__build"])

        self.assertIsInstance(out, ToolReturn)
        self.assertEqual(len(collector), 1)
        ref = collector[0]
        self.assertEqual(ref.filename, "build.xlsx")
        self.assertIn(ref.s3_key, str(out.content))
        self.assertEqual([e["status"] for e in _drain_file_events(queue)], ["transferring", "done"])

        from pydantic_ai.messages import ModelResponse, TextPart

        record = build_run_record(
            run_id="run-1",
            chat_id="chat-1",
            user_id="user-1",
            model="openrouter:test/model",
            prompt="build sheet",
            user_message=None,
            assistant_message_id="msg-1",
            final_text="Done",
            tool_calls=[{"toolName": "mcp__sheet__build", "output": {"status": "ready"}}],
            usage=[],
            new_messages=[
                ModelRequest.user_text_prompt("build sheet"),
                ModelResponse(parts=[TextPart(content="Done")]),
            ],
            finish_reason="stop",
            error=None,
            generated_files=collector,
        )
        assistant_msg = record.assistant_messages[-1]
        self.assertEqual(assistant_msg.file_keys, (ref.s3_key,))
        self.assertEqual(
            assistant_msg.content["metadata"]["files"][0]["url"], ref.s3_key
        )

    async def test_lazy_mcp_call_tool_also_intercepts_binary_outputs(self) -> None:
        raw_png = b"\x89PNG\r\n\x1a\nlazy"
        storage = _FakeStorage()
        ctx, queue, collector = _make_ctx()
        ts = ResilientMcpToolset(
            wrapped=_PayloadToolset(
                BinaryImage(data=raw_png, media_type="image/png"),
                tool_name="mcp__img__snap",
            ),
            server_id="srv-1",
            slug="img",
        )
        registry = LazyMcpRegistry(
            servers=[
                LazyMcpServerSummary(
                    server_id="srv-1",
                    slug="img",
                    name="Images",
                    tool_names=("snap",),
                )
            ],
            tools=[
                LazyMcpToolEntry(
                    server_id="srv-1",
                    server_slug="img",
                    server_name="Images",
                    name="snap",
                    namespaced_name="mcp__img__snap",
                    description="Take snapshot",
                    input_schema={"type": "object", "properties": {}},
                    read_only=True,
                    toolset=ts,
                )
            ],
        )
        with (
            patch(
                "src.core.generated_files.FileRepository.create",
                new=AsyncMock(return_value="row-lazy"),
            ),
            patch(
                "src.core.generated_files.FileRepository.attach",
                new=AsyncMock(),
            ),
            patch("src.core.generated_files.get_storage", return_value=storage),
        ):
            out = await registry.call_tool(
                ctx, server="img", tool="snap", arguments={}
            )

        self.assertEqual(len(collector), 1)
        self.assertIn(collector[0].s3_key, str(out))
        self.assertEqual([e["status"] for e in _drain_file_events(queue)], ["transferring", "done"])

    async def test_oversized_binary_output_returns_structured_error_without_raw_bytes(
        self,
    ) -> None:
        huge = b"A" * 2048
        storage = _FakeStorage()
        ctx, queue, collector = _make_ctx()
        ts = ResilientMcpToolset(
            wrapped=_PayloadToolset(
                BinaryContent(data=huge, media_type="application/pdf"),
                tool_name="mcp__docs__huge",
            ),
            server_id="srv-1",
            slug="docs",
        )
        with (
            patch(
                "src.core.generated_files.get_max_generated_file_bytes",
                return_value=128,
            ),
            patch(
                "src.core.generated_files.FileRepository.create",
                new=AsyncMock(side_effect=AssertionError("must not create row")),
            ),
            patch("src.core.generated_files.get_storage", return_value=storage),
        ):
            async with ts:
                tools = await ts.get_tools(ctx)
                out = await ts.call_tool("mcp__docs__huge", {}, ctx, tools["mcp__docs__huge"])

        self.assertEqual(collector, [])
        self.assertEqual(storage.objects, {})
        self.assertIsInstance(out, ToolReturn)
        self.assertEqual(out.metadata, {"tool_succeeded": False})
        self.assertIn('"success": false', str(out.return_value))
        self.assertIn("exceeds maximum size", str(out.return_value))
        self.assertNotIn("AAAA", str(out.return_value))
        self.assertEqual([e["status"] for e in _drain_file_events(queue)], ["transferring", "error"])
        self.assertIsNotNone(GeneratedFileTooLargeError)

    async def test_dict_nested_binary_and_secret_scrubbed_warning_logs(self) -> None:
        raw_png = b"\x89PNG\r\ndict"
        storage = _FakeStorage()
        ctx, queue, collector = _make_ctx()
        ts = ResilientMcpToolset(
            wrapped=_PayloadToolset(
                {"chart": BinaryImage(data=raw_png, media_type="image/png"), "note": "ok"},
                tool_name="mcp__img__wrapped",
            ),
            server_id="srv-1",
            slug="img",
        )
        with (
            patch(
                "src.core.generated_files.FileRepository.create",
                new=AsyncMock(return_value="row-dict"),
            ),
            patch(
                "src.core.generated_files.FileRepository.attach",
                new=AsyncMock(),
            ),
            patch("src.core.generated_files.get_storage", return_value=storage),
        ):
            async with ts:
                tools = await ts.get_tools(ctx)
                out = await ts.call_tool("mcp__img__wrapped", {}, ctx, tools["mcp__img__wrapped"])

        self.assertEqual(len(collector), 1)
        self.assertIn(collector[0].s3_key, str(out))
        self.assertEqual(len(_drain_file_events(queue)), 2)

        secret = "super-secret-api-token"
        err_ts = ResilientMcpToolset(
            wrapped=_PayloadToolset(
                BinaryContent(data=b"abc", media_type="application/pdf"),
                tool_name="mcp__docs__fail_secret",
            ),
            server_id="srv-1",
            slug="docs",
            secrets=(secret,),
        )
        with (
            patch(
                "src.core.generated_files.FileRepository.create",
                new=AsyncMock(side_effect=RuntimeError(f"boom with {secret}")),
            ),
            self.assertLogs("src.mcp.media", level="WARNING") as captured,
        ):
            async with err_ts:
                tools = await err_ts.get_tools(ctx)
                out_err = await err_ts.call_tool(
                    "mcp__docs__fail_secret", {}, ctx, tools["mcp__docs__fail_secret"]
                )
        self.assertNotIn(secret, "\n".join(captured.output))
        self.assertNotIn(secret, str(out_err))

    async def test_child_runs_forward_generated_files_collector(self) -> None:
        from pathlib import Path

        bot_src = Path("src/workflow/bot_consult.py").read_text(encoding="utf-8")
        sub_src = Path("src/workflow/subagents.py").read_text(encoding="utf-8")
        self.assertIn(
            "generated_files_collector=parent_deps.generated_files_collector", bot_src
        )
        self.assertIn(
            "generated_files_collector=parent_deps.generated_files_collector", sub_src
        )
        self.assertIn(
            "stream_event_queue=parent_deps.stream_event_queue or parent_deps.event_queue",
            sub_src,
        )
