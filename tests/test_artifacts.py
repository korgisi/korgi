"""Unit tests for artifact validation, surgical patching, streaming payloads,
and `metadata.dataParts` folding on chats and bookmarks."""

from __future__ import annotations

import asyncio
import time
import unittest
from datetime import datetime
from unittest.mock import AsyncMock, patch

import httpx
from auth_fakes import ADMIN_SETTINGS
from openrouter_fakes import OPENROUTER_SETTINGS
from pydantic_ai.messages import ModelResponse, TextPart
from secret_fakes import SECRET_SETTINGS
from sqlalchemy.ext.asyncio import create_async_engine
from storage_fakes import S3_SETTINGS

from evals.harness.artifact_fakes import ScenarioArtifactStore
from src.api.app import create_app
from src.api.dependencies import CurrentUser, require_user
from src.core.settings import Settings
from src.core.ui_messages import bookmark_to_chat_message, to_chat_messages
from src.db.models import Bookmark, Message
from src.domain.artifact import (
    ARTIFACT_MAX_CONTENT_CHARS,
    ArtifactDetailRecord,
    ArtifactEdit,
    ArtifactPatchError,
    ArtifactSummaryRecord,
    ArtifactValidationError,
    ArtifactVersionDetailRecord,
    ArtifactVersionSummaryRecord,
    apply_artifact_edits,
    validate_artifact_content,
)
from src.workflow.events import artifact_data_part, record_data_part
from src.workflow.run_record import build_run_record

CREATED_AT = datetime(2026, 12, 16, 12, 0)


class TestArtifactValidation(unittest.TestCase):
    def test_validates_all_supported_kinds(self) -> None:
        html, lang = validate_artifact_content("html", "<div>Hello</div>", "python")
        self.assertEqual(html, "<div>Hello</div>")
        self.assertIsNone(lang)

        svg, _ = validate_artifact_content("svg", "<svg><circle r='5'/></svg>")
        self.assertIn("<svg>", svg)

        md, _ = validate_artifact_content("markdown", "# Title\n\nBody")
        self.assertTrue(md.startswith("# Title"))

        mermaid, _ = validate_artifact_content("mermaid", "flowchart TD\n  A --> B")
        self.assertIn("A --> B", mermaid)

        code, code_lang = validate_artifact_content("code", "print(1)", "  Python ")
        self.assertEqual(code, "print(1)")
        self.assertEqual(code_lang, "python")

    def test_rejects_empty_and_oversized_content(self) -> None:
        with self.assertRaises(ArtifactValidationError) as ctx:
            validate_artifact_content("markdown", "   \n\t ")
        self.assertEqual(ctx.exception.error, "empty_content")

        with self.assertRaises(ArtifactValidationError) as ctx:
            validate_artifact_content("markdown", "x" * (ARTIFACT_MAX_CONTENT_CHARS + 1))
        self.assertEqual(ctx.exception.error, "content_too_large")

    def test_rejects_invalid_html_and_svg(self) -> None:
        with self.assertRaises(ArtifactValidationError) as ctx:
            validate_artifact_content("html", "just plain text without markup")
        self.assertEqual(ctx.exception.error, "invalid_html")

        with self.assertRaises(ArtifactValidationError) as ctx:
            validate_artifact_content("svg", "<div>not svg</div>")
        self.assertEqual(ctx.exception.error, "invalid_svg")


class TestArtifactPatching(unittest.TestCase):
    def test_applies_ordered_edits(self) -> None:
        source = "<h1>Hello</h1>\n<p>Count: 0</p>\n"
        updated = apply_artifact_edits(
            source,
            [
                ArtifactEdit("<h1>Hello</h1>", "<h1>Counter</h1>"),
                ArtifactEdit("Count: 0", "Count: 1"),
            ],
        )
        self.assertEqual(updated, "<h1>Counter</h1>\n<p>Count: 1</p>\n")

    def test_missing_anchor_raises_repairable_error(self) -> None:
        with self.assertRaises(ArtifactPatchError) as ctx:
            apply_artifact_edits(
                "<h1>Hello</h1>",
                [ArtifactEdit("<h1>Missing</h1>", "<h1>New</h1>")],
            )
        self.assertEqual(ctx.exception.error, "patch_anchor_not_found")

    def test_ambiguous_anchor_raises_repairable_error(self) -> None:
        with self.assertRaises(ArtifactPatchError) as ctx:
            apply_artifact_edits(
                "<li>item</li>\n<li>item</li>",
                [ArtifactEdit("<li>item</li>", "<li>changed</li>")],
            )
        self.assertEqual(ctx.exception.error, "patch_anchor_ambiguous")

    def test_overlapping_anchor_is_rejected_as_ambiguous(self) -> None:
        with self.assertRaises(ArtifactPatchError) as ctx:
            apply_artifact_edits("aaa", [ArtifactEdit("aa", "b")])
        self.assertEqual(ctx.exception.error, "patch_anchor_ambiguous")

    def test_html_validation_rejects_large_unclosed_tags_linearly(self) -> None:
        payload = "<a" * 50_000
        started = time.monotonic()
        with self.assertRaises(ArtifactValidationError) as ctx:
            validate_artifact_content("html", payload)
        elapsed = time.monotonic() - started
        self.assertEqual(ctx.exception.error, "invalid_html")
        self.assertLess(elapsed, 0.5)

    def test_empty_anchor_and_empty_result_rejected(self) -> None:
        with self.assertRaises(ArtifactPatchError) as ctx:
            apply_artifact_edits("abc", [ArtifactEdit("", "x")])
        self.assertEqual(ctx.exception.error, "empty_anchor")

        with self.assertRaises(ArtifactPatchError) as ctx:
            apply_artifact_edits("abc", [ArtifactEdit("abc", "   ")])
        self.assertEqual(ctx.exception.error, "empty_content")


class TestArtifactDataPartsAndFolding(unittest.TestCase):
    def test_record_data_part_reconciles_same_artifact_in_place(self) -> None:
        collector: list[dict[str, object]] = []
        v1 = artifact_data_part(
            artifact_id="art-1",
            title="App",
            kind="html",
            version=1,
            summary="v1",
        )
        other = artifact_data_part(
            artifact_id="art-2",
            title="Diagram",
            kind="mermaid",
            version=1,
        )
        v2 = artifact_data_part(
            artifact_id="art-1",
            title="App",
            kind="html",
            version=2,
            summary="v2",
            bot_id="b2",
            bot_name="Reviewer",
        )
        record_data_part(collector, v1)
        record_data_part(collector, other)
        record_data_part(collector, v2)

        self.assertEqual(len(collector), 2)
        self.assertEqual(collector[0]["data"]["version"], 2)  # type: ignore[index]
        self.assertEqual(collector[0]["data"]["botName"], "Reviewer")  # type: ignore[index]
        self.assertEqual(collector[1]["id"], "artifact:art-2")

    def test_build_run_record_and_ui_folding_keep_data_artifact_on_chat_and_bookmark(
        self,
    ) -> None:
        part = artifact_data_part(
            artifact_id="art-9",
            title="Counter",
            kind="html",
            version=2,
            summary="Added reset",
            bot_id="bot-1",
            bot_name="Builder",
        )
        record = build_run_record(
            run_id="run-1",
            chat_id="chat-1",
            user_id="user-1",
            model="openrouter:test",
            prompt="Add reset",
            user_message=None,
            assistant_message_id="msg-1",
            final_text="Updated to v2.",
            tool_calls=[],
            usage=[],
            new_messages=[
                None,
                ModelResponse(parts=[TextPart(content="Updated to v2.")]),
            ],
            finish_reason="stop",
            error=None,
            data_parts=[part],
        )
        self.assertEqual(len(record.assistant_messages), 1)
        stored_content = record.assistant_messages[0].content
        self.assertEqual(stored_content["metadata"]["dataParts"], [part])

        msg_row = Message(
            id="msg-1",
            chat_id="chat-1",
            user_id="user-1",
            role="assistant",
            content=stored_content,
            kind="response",
            seq=1,
            is_forked=False,
            run_id="run-1",
            run=None,
            created_at=CREATED_AT,
        )
        folded = to_chat_messages([msg_row])
        self.assertEqual(len(folded), 1)
        self.assertEqual(
            folded[0].parts,
            [{"type": "text", "text": "Updated to v2."}, part],
        )

        bookmark = Bookmark(
            id="bm-1",
            user_id="user-1",
            message_id="msg-1",
            run_id="run-1",
            chat_id="chat-1",
            content=[stored_content],
            meta=None,
            created_at=CREATED_AT,
        )
        bookmarked_ui = bookmark_to_chat_message(bookmark)
        self.assertEqual(
            bookmarked_ui.parts,
            [{"type": "text", "text": "Updated to v2."}, part],
        )

    def test_scenario_store_skips_explicit_ids_and_enforces_incognito(self) -> None:
        store = ScenarioArtifactStore(
            initial=[
                {"id": "art-2", "title": "Seeded", "kind": "markdown", "content": "# S"},
                {"title": "Auto1", "kind": "markdown", "content": "# 1"},
                {"title": "Auto3", "kind": "markdown", "content": "# 3"},
                {
                    "id": "art-incog",
                    "title": "Secret",
                    "kind": "markdown",
                    "content": "# Hush",
                    "is_incognito": True,
                },
            ]
        )
        self.assertEqual(set(store.rows), {"art-1", "art-2", "art-3", "art-incog"})
        self.assertEqual(store.rows["art-2"].title, "Seeded")

        created = asyncio.run(
            store.create(
                user_id="scenario-user",
                chat_id="scenario-thread",
                title="Auto4",
                kind="markdown",
                content="# 4",
            )
        )
        self.assertEqual(created.artifact_id, "art-4")
        self.assertEqual(store.rows["art-2"].title, "Seeded")

        self.assertIsNone(
            asyncio.run(
                store.get_with_version("art-2", "scenario-user", incognito=True)
            )
        )
        self.assertIsNone(
            asyncio.run(
                store.get_with_version("art-incog", "scenario-user", incognito=False)
            )
        )
        with self.assertRaises(LookupError):
            asyncio.run(
                store.update(
                    artifact_id="art-2",
                    user_id="scenario-user",
                    content="# Nope",
                    incognito=True,
                )
            )


class TestArtifactsHttpContract(unittest.IsolatedAsyncioTestCase):
    def _build_app(self):
        settings = Settings(
            database_url="postgresql+asyncpg://postgres:postgres@localhost:5434/korgi",
            **ADMIN_SETTINGS,
            **OPENROUTER_SETTINGS,
            **S3_SETTINGS,
            **SECRET_SETTINGS,
        )
        engine = create_async_engine(settings.database_url)
        app = create_app(settings, engine=engine)
        app.dependency_overrides[require_user] = lambda: CurrentUser(id="u1")
        return app, engine

    async def test_artifact_routes_and_openapi_contract(self) -> None:
        app, engine = self._build_app()
        summary = ArtifactSummaryRecord(
            id="art-1",
            chat_id="c1",
            bot_id="bot-1",
            bot_name="Builder",
            title="Counter App",
            kind="html",
            language=None,
            latest_version=2,
            created_at=CREATED_AT,
            updated_at=CREATED_AT,
        )
        detail = ArtifactDetailRecord(
            id="art-1",
            chat_id="c1",
            bot_id="bot-1",
            bot_name="Builder",
            title="Counter App",
            kind="html",
            language=None,
            latest_version=2,
            content="<h1>v2</h1>",
            versions=(
                ArtifactVersionSummaryRecord(
                    version=1,
                    summary="Initial",
                    bot_id="bot-1",
                    bot_name="Builder",
                    created_at=CREATED_AT,
                ),
                ArtifactVersionSummaryRecord(
                    version=2,
                    summary="Polished",
                    bot_id="bot-2",
                    bot_name="Reviewer",
                    created_at=CREATED_AT,
                ),
            ),
            created_at=CREATED_AT,
            updated_at=CREATED_AT,
        )
        v1_detail = ArtifactVersionDetailRecord(
            artifact_id="art-1",
            version=1,
            summary="Initial",
            bot_id="bot-1",
            bot_name="Builder",
            content="<h1>v1</h1>",
            created_at=CREATED_AT,
        )
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as client:
                openapi_res = await client.get("/api/v1/openapi.json")
                self.assertEqual(openapi_res.status_code, 200)
                paths = openapi_res.json()["paths"]
                self.assertIn("/api/v1/artifacts", paths)
                self.assertIn("/api/v1/artifacts/{artifact_id}", paths)
                self.assertIn(
                    "/api/v1/artifacts/{artifact_id}/versions/{version}", paths
                )

                list_mock = AsyncMock(return_value=[summary])
                with patch(
                    "src.api.services.artifacts.ArtifactRepository.list_for_user",
                    list_mock,
                ):
                    res = await client.get(
                        "/api/v1/artifacts",
                        params={"botId": "bot-1", "chatId": "c1", "kind": "html"},
                    )
                self.assertEqual(res.status_code, 200)
                list_mock.assert_awaited_once_with(
                    "u1", bot_id="bot-1", chat_id="c1", kind="html"
                )
                self.assertEqual(res.json()[0]["latestVersion"], 2)

                with patch(
                    "src.api.services.artifacts.ArtifactRepository.get_detail",
                    AsyncMock(return_value=detail),
                ):
                    detail_res = await client.get("/api/v1/artifacts/art-1")
                self.assertEqual(detail_res.status_code, 200)
                body = detail_res.json()
                self.assertEqual(body["content"], "<h1>v2</h1>")
                self.assertEqual(len(body["versions"]), 2)
                self.assertEqual(body["versions"][1]["botName"], "Reviewer")

                with patch(
                    "src.api.services.artifacts.ArtifactRepository.get_version_detail",
                    AsyncMock(return_value=v1_detail),
                ):
                    ver_res = await client.get("/api/v1/artifacts/art-1/versions/1")
                self.assertEqual(ver_res.status_code, 200)
                self.assertEqual(ver_res.json()["content"], "<h1>v1</h1>")

                with patch(
                    "src.api.services.artifacts.ArtifactRepository.get_detail",
                    AsyncMock(return_value=None),
                ):
                    missing_res = await client.get("/api/v1/artifacts/missing")
                self.assertEqual(missing_res.status_code, 404)
                self.assertEqual(missing_res.json()["error"]["code"], "not_found")

                del_mock = AsyncMock(return_value=True)
                with patch(
                    "src.api.services.artifacts.ArtifactRepository.delete_owned",
                    del_mock,
                ):
                    del_res = await client.delete("/api/v1/artifacts/art-1")
                self.assertEqual(del_res.status_code, 200)
                self.assertEqual(del_res.json(), {"ok": True})
                del_mock.assert_awaited_once_with("art-1", "u1")
        finally:
            await engine.dispose()


if __name__ == "__main__":
    unittest.main()
