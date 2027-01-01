"""Database and HTTP API tests for paginated chat messages."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

import httpx
from auth_fakes import ADMIN_SETTINGS
from openrouter_fakes import OPENROUTER_SETTINGS
from secret_fakes import SECRET_SETTINGS
from shared_db_case import SharedDbTestCase
from sqlalchemy.ext.asyncio import create_async_engine
from storage_fakes import S3_SETTINGS

from src.api.app import create_app
from src.api.dependencies import CurrentUser, require_user
from src.core.settings import Settings
from src.db.models import Chat, ChatRun, Message
from src.runs.engine import RunEngine

USER = "u1"
OTHER = "user-2"


def _naive_now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


class TestChatMessagesPaginationApi(SharedDbTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.run_engine = RunEngine(source=lambda **_: iter(()))
        self.openrouter = MagicMock(
            list_models=AsyncMock(return_value=[]), aclose=AsyncMock()
        )
        self.app = create_app(
            Settings(
                _env_file=None,
                database_url="postgres://db/app",
                **S3_SETTINGS,
                **ADMIN_SETTINGS,
                **OPENROUTER_SETTINGS,
                **SECRET_SETTINGS,
            ),  # type: ignore[call-arg]
            engine=create_async_engine("sqlite+aiosqlite://"),
            run_engine=self.run_engine,
            openrouter=self.openrouter,
        )
        self.app.dependency_overrides[require_user] = lambda: CurrentUser(USER)
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://test"
        )
        self.addAsyncCleanup(self.client.aclose)

    async def _seed_turn(
        self,
        *,
        chat_id: str,
        index: int,
        base_time: datetime,
        assistant_steps: int = 1,
        status: str = "completed",
    ) -> tuple[str, str]:
        run_id = f"run-{index}"
        user_id = f"u-{index}"
        asst_first_id = f"a-{index}-1"
        t0 = base_time + timedelta(seconds=index * 10)
        async with self.Session.begin() as session:
            session.add(
                ChatRun(
                    id=run_id,
                    chat_id=chat_id,
                    user_id=USER,
                    status=status,
                    model="openrouter:m",
                    total_tokens=10,
                    provider_cost_usd=Decimal("0.01"),
                    started_at=t0,
                    completed_at=t0 + timedelta(seconds=assistant_steps),
                )
            )
            session.add(
                Message(
                    id=user_id,
                    chat_id=chat_id,
                    user_id=USER,
                    role="user",
                    kind="request",
                    seq=0,
                    run_id=run_id,
                    content={
                        "kind": "request",
                        "parts": [
                            {"part_kind": "user-prompt", "content": f"Question {index}"}
                        ],
                    },
                    created_at=t0,
                )
            )
            for step in range(1, assistant_steps + 1):
                is_response = step % 2 == 1
                kind = "response" if is_response else "request"
                part = (
                    {"part_kind": "text", "content": f"Answer {index} step {step}"}
                    if is_response
                    else {
                        "part_kind": "tool-return",
                        "tool_name": "calc",
                        "tool_call_id": f"tc-{index}-{step}",
                        "content": {"ok": True},
                    }
                )
                session.add(
                    Message(
                        id=f"a-{index}-{step}",
                        chat_id=chat_id,
                        user_id=USER,
                        role="assistant",
                        kind=kind,
                        seq=step,
                        run_id=run_id,
                        content={"kind": kind, "parts": [part]},
                        created_at=t0 + timedelta(seconds=step),
                    )
                )
        return user_id, asst_first_id

    async def test_paginates_get_chat_and_messages_endpoint_without_splitting_turns(
        self,
    ) -> None:
        base = _naive_now() - timedelta(hours=1)
        expected_ids: list[str] = []
        for i in range(1, 5):
            uid, aid = await self._seed_turn(
                chat_id="c1",
                index=i,
                base_time=base,
                assistant_steps=3 if i % 2 == 0 else 1,
            )
            expected_ids.extend([uid, aid])

        # Bookmark an older assistant message so we verify bookmarks hydrate on older pages.
        await self.client.put("/api/v1/messages/a-1-1/bookmark")

        # Initial GET /chats/c1 with limit=3 returns the newest 3 UI messages.
        initial = await self.client.get("/api/v1/chats/c1", params={"limit": 3})
        self.assertEqual(initial.status_code, 200)
        detail = initial.json()
        self.assertEqual([m["id"] for m in detail["messages"]], expected_ids[-3:])
        self.assertTrue(detail["hasMoreMessages"])
        self.assertEqual(detail["nextCursor"], expected_ids[-3])

        # Walk backward via GET /chats/c1/messages until hasMore is False.
        collected = list(detail["messages"])
        cursor = detail["nextCursor"]
        pages = 0
        while cursor is not None:
            pages += 1
            resp = await self.client.get(
                "/api/v1/chats/c1/messages",
                params={"before": cursor, "limit": 3},
            )
            self.assertEqual(resp.status_code, 200)
            page = resp.json()
            collected = page["messages"] + collected
            if page["hasMore"]:
                self.assertIsNotNone(page["nextCursor"])
                cursor = page["nextCursor"]
            else:
                self.assertIsNone(page["nextCursor"])
                cursor = None

        self.assertEqual(pages, 2)
        self.assertEqual([m["id"] for m in collected], expected_ids)
        # Multi-row assistant turn `a-2-1` stayed folded into one UI message.
        a2 = next(m for m in collected if m["id"] == "a-2-1")
        self.assertIn("Answer 2 step 1", a2["parts"][0]["text"])
        self.assertIn("Answer 2 step 3", a2["parts"][0]["text"])
        # Bookmark on older page was preserved.
        a1 = next(m for m in collected if m["id"] == "a-1-1")
        self.assertIsNotNone(a1["bookmarkedAt"])

    async def test_failed_turn_split_across_page_boundary_does_not_duplicate(
        self,
    ) -> None:
        base = _naive_now() - timedelta(minutes=30)
        await self._seed_turn(
            chat_id="c1",
            index=1,
            base_time=base,
            assistant_steps=1,
            status="failed",
        )

        # Page 1 (limit=1) returns only the assistant message `a-1-1`.
        first = (await self.client.get("/api/v1/chats/c1", params={"limit": 1})).json()
        self.assertEqual([m["id"] for m in first["messages"]], ["a-1-1"])
        self.assertTrue(first["hasMoreMessages"])
        self.assertEqual(first["nextCursor"], "a-1-1")

        # Page 2 returns only `u-1` and must NOT synthesize `failed:run-1`.
        second = (
            await self.client.get(
                "/api/v1/chats/c1/messages",
                params={"before": "a-1-1", "limit": 5},
            )
        ).json()
        self.assertEqual([m["id"] for m in second["messages"]], ["u-1"])
        self.assertFalse(second["hasMore"])
        self.assertIsNone(second["nextCursor"])

    async def test_excludes_queued_messages_and_validates_cursor_and_ownership(
        self,
    ) -> None:
        base = _naive_now() - timedelta(minutes=20)
        await self._seed_turn(chat_id="c1", index=1, base_time=base)
        async with self.Session.begin() as session:
            session.add(
                Message(
                    id="q-1",
                    chat_id="c1",
                    user_id=USER,
                    role="user",
                    kind="request",
                    seq=0,
                    queue_mode="steer",
                    queue_status="queued",
                    content={
                        "kind": "request",
                        "parts": [{"part_kind": "user-prompt", "content": "Pending"}],
                    },
                    created_at=base + timedelta(minutes=5),
                )
            )

        page = (await self.client.get("/api/v1/chats/c1/messages")).json()
        self.assertEqual([m["id"] for m in page["messages"]], ["u-1", "a-1-1"])
        self.assertFalse(page["hasMore"])

        # Queued message id or nonexistent id is rejected as invalid cursor.
        for bad_cursor in ("q-1", "missing-id"):
            resp = await self.client.get(
                "/api/v1/chats/c1/messages", params={"before": bad_cursor}
            )
            self.assertEqual(resp.status_code, 400)
            self.assertEqual(resp.json()["error"]["code"], "bad_request")

        # Invalid limit fails validation.
        for bad_limit in (0, 201):
            resp = await self.client.get(
                "/api/v1/chats/c1/messages", params={"limit": bad_limit}
            )
            self.assertEqual(resp.status_code, 400)
            self.assertEqual(resp.json()["error"]["code"], "validation_error")

        # Other user's chat or missing chat returns 404.
        async with self.Session.begin() as session:
            session.add(Chat(id="theirs", user_id=OTHER, title="Theirs"))
        for chat_id in ("theirs", "missing"):
            resp = await self.client.get(f"/api/v1/chats/{chat_id}/messages")
            self.assertEqual(resp.status_code, 404)
            self.assertEqual(resp.json()["error"]["code"], "not_found")
