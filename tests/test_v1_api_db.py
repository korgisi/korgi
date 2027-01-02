"""`/api/v1` chats, bookmarks, files, notifications, devices and runs against
a migrated Postgres, through the real HTTP app. Auth is overridden; the
repositories and the DB are real, S3 is faked."""

from __future__ import annotations

import base64
import io
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from sqlalchemy import select, text

from shared_db_case import SharedDbTestCase
from auth_fakes import ADMIN_SETTINGS
from openrouter_fakes import OPENROUTER_SETTINGS
from secret_fakes import SECRET_SETTINGS
from storage_fakes import S3_SETTINGS
from src.api.app import create_app
from src.api.dependencies import CurrentUser, require_user
from src.core.openrouter import ModelInfo, OpenRouterError
from src.core.settings import Settings
from src.db.models import (
    Bookmark,
    ChatRun,
    DeviceToken,
    File,
    Message,
    Notification,
)
from src.runs.engine import RunEngine
from sqlalchemy.ext.asyncio import create_async_engine

USER = "u1"
OTHER = "user-2"
DEVICE_TOKEN = "krg_pt1_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789_-"
ENCRYPTION_KEY = base64.b64encode(b"\x01" * 32).decode("ascii")


def naive_now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


def text_row(msg_id: str, role: str, seq: int, kind: str, part: dict, **extra) -> dict:
    return {
        "id": msg_id,
        "chat_id": extra.pop("chat_id", "c1"),
        "user_id": extra.pop("user_id", USER),
        "role": role,
        "kind": kind,
        "seq": seq,
        "content": {"kind": kind, "parts": [part]},
        **extra,
    }


class V1ApiCase(SharedDbTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.run_engine = RunEngine(source=lambda **_: iter(()))
        self.openrouter = MagicMock(
            list_models=AsyncMock(return_value=[]), aclose=AsyncMock()
        )
        self.app = create_app(
            Settings(_env_file=None, database_url="postgres://db/app", **S3_SETTINGS, **ADMIN_SETTINGS, **OPENROUTER_SETTINGS, **SECRET_SETTINGS),  # type: ignore[call-arg]
            engine=create_async_engine("sqlite+aiosqlite://"),
            run_engine=self.run_engine,
            openrouter=self.openrouter,
        )
        self.app.dependency_overrides[require_user] = lambda: CurrentUser(USER)
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://test"
        )
        self.addAsyncCleanup(self.client.aclose)

    async def insert(self, model, **values) -> None:
        async with self.Session.begin() as session:
            session.add(model(**values))

    async def seed_run_turn(
        self, chat_id: str = "c1", user_id: str = USER, suffix: str = "a", text_: str = "Hello"
    ) -> tuple[str, str]:
        """A completed run whose agent turn is a tool call, its result and a
        reply. Returns (run id, assistant message id)."""
        run_id = f"run-{suffix}-{uuid.uuid4().hex[:6]}"
        msg_id = f"msg-{suffix}-{uuid.uuid4().hex[:6]}"
        base = naive_now() - timedelta(minutes=5)
        async with self.Session.begin() as session:
            session.add(
                ChatRun(
                    id=run_id,
                    chat_id=chat_id,
                    user_id=user_id,
                    status="completed",
                    model="openrouter:m",
                    total_tokens=15,
                    provider_cost_usd=Decimal("0.5"),
                    completed_at=base,
                )
            )
            await session.flush()
            call = {"tool_name": "lookup", "tool_call_id": "t1"}
            for row in (
                text_row(msg_id, "assistant", 1, "response", {"part_kind": "tool-call", "args": {"q": "x"}, **call}, chat_id=chat_id, user_id=user_id, run_id=run_id, created_at=base),
                text_row(f"{msg_id}:1", "assistant", 2, "request", {"part_kind": "tool-return", "content": "ok", **call}, chat_id=chat_id, user_id=user_id, run_id=run_id, created_at=base),
                text_row(f"{msg_id}:2", "assistant", 3, "response", {"part_kind": "text", "content": text_}, chat_id=chat_id, user_id=user_id, run_id=run_id, created_at=base),
            ):
                session.add(Message(**row))
        return run_id, msg_id

    async def seed_chat(self, chat_id: str, user_id: str = USER, **values) -> None:
        async with self.Session.begin() as session:
            await session.execute(
                text(
                    "INSERT INTO chat (id, user_id, title, is_incognito, updated_at)"
                    " VALUES (:id, :user_id, :title, :incognito, :updated_at)"
                ),
                {
                    "id": chat_id,
                    "user_id": user_id,
                    "title": values.get("title", "Chat"),
                    "incognito": values.get("is_incognito", False),
                    "updated_at": values.get("updated_at", naive_now()),
                },
            )


class TestAuthAndErrors(V1ApiCase):
    async def test_every_new_route_needs_a_session(self) -> None:
        del self.app.dependency_overrides[require_user]
        for method, path in (
            ("GET", "/api/v1/chats"),
            ("GET", "/api/v1/chats/c1"),
            ("PATCH", "/api/v1/chats/c1"),
            ("DELETE", "/api/v1/chats/c1"),
            ("POST", "/api/v1/chats/c1/pin"),
            ("DELETE", "/api/v1/chats/c1/pin"),
            ("PUT", "/api/v1/chats/c1/model"),
            ("POST", "/api/v1/chats/c1/branch"),
            ("GET", "/api/v1/runs/r1"),
            ("GET", "/api/v1/bookmarks"),
            ("PUT", "/api/v1/messages/m1/bookmark"),
            ("DELETE", "/api/v1/messages/m1/bookmark"),
            ("POST", "/api/v1/files"),
            ("GET", "/api/v1/files/url"),
            ("GET", "/api/v1/notifications"),
            ("POST", "/api/v1/notifications/read"),
            ("POST", "/api/v1/devices"),
            ("DELETE", "/api/v1/devices"),
            ("GET", "/api/v1/models"),
            ("GET", "/api/v1/usage"),
        ):
            response = await self.client.request(method, path)
            self.assertEqual(response.status_code, 401, f"{method} {path}")
            self.assertEqual(response.json()["error"]["code"], "unauthorized")

    async def test_openapi_documents_every_operation(self) -> None:
        document = (await self.client.get("/api/v1/openapi.json")).json()
        operations = {
            operation["operationId"]
            for path in document["paths"].values()
            for operation in path.values()
        }
        self.assertTrue(
            {
                "listChats", "getChat", "renameChat", "deleteChat", "pinChat",
                "unpinChat", "setChatModel", "branchChat", "getRun", "listBookmarks",
                "addBookmark", "removeBookmark", "uploadFiles", "getFileUrl",
                "listNotifications", "markNotificationsRead", "registerDevice",
                "unregisterDevice", "listModels", "getUsage",
            }
            <= operations
        )


class TestChats(V1ApiCase):
    async def test_lists_chats_in_groups_without_incognito_or_other_users(self) -> None:
        now = naive_now()
        await self.seed_chat("old", updated_at=now - timedelta(days=60), title="Old")
        await self.seed_chat("week", updated_at=now - timedelta(days=3))
        await self.seed_chat("hidden", is_incognito=True)
        await self.seed_chat("theirs", user_id=OTHER)
        await self.client.post("/api/v1/chats/week/pin")

        response = await self.client.get("/api/v1/chats")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        ids = {name: [c["id"] for c in chats] for name, chats in body.items()}
        self.assertEqual(ids["pinned"], ["week"])
        self.assertEqual(ids["older"], ["old"])
        self.assertEqual(ids["today"], ["c1"])
        self.assertEqual(ids["thisWeek"], [])
        self.assertEqual(body["older"][0]["title"], "Old")
        self.assertEqual(body["older"][0]["unreadNotificationCount"], 0)
        self.assertTrue(body["older"][0]["createdAt"].endswith("Z"))

    async def test_counts_unread_notifications_per_chat(self) -> None:
        for i, read in enumerate((None, None, naive_now())):
            await self.insert(
                Notification, id=f"n{i}", user_id=USER, chat_id="c1", job_id=f"j{i}",
                kind="scheduled_follow_up_completed", title="t", read_at=read,
            )
        body = (await self.client.get("/api/v1/chats")).json()
        self.assertEqual(body["today"][0]["unreadNotificationCount"], 2)

    async def test_returns_a_chat_with_its_ui_messages_and_bookmarks(self) -> None:
        await self.insert(
            Message,
            **text_row("u1m", "user", 0, "request", {"part_kind": "user-prompt", "content": "Hi"},
                       created_at=naive_now() - timedelta(minutes=6)),
        )
        _, msg_id = await self.seed_run_turn(text_="Hello there")
        await self.client.put(f"/api/v1/messages/{msg_id}/bookmark")

        response = await self.client.get("/api/v1/chats/c1")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["id"], "c1")
        user, assistant = body["messages"]
        self.assertEqual(user["parts"], [{"type": "text", "text": "Hi"}])
        self.assertEqual(assistant["id"], msg_id)
        self.assertEqual(assistant["parts"], [{"type": "text", "text": "Hello there"}])
        self.assertEqual(assistant["metadata"]["cost"], 0.5)
        self.assertEqual(assistant["metadata"]["toolCalls"][0]["output"], "ok")
        self.assertIsNotNone(assistant["bookmarkedAt"])
        self.assertIsNone(user["bookmarkedAt"])

    async def test_404s_a_chat_that_is_not_the_users(self) -> None:
        await self.seed_chat("theirs", user_id=OTHER)
        for method, path, kwargs in (
            ("GET", "/api/v1/chats/theirs", {}),
            ("GET", "/api/v1/chats/missing", {}),
            ("PATCH", "/api/v1/chats/theirs", {"json": {"title": "x"}}),
            ("POST", "/api/v1/chats/theirs/pin", {}),
            ("PUT", "/api/v1/chats/theirs/model", {"json": {"modelId": "m"}}),
            ("POST", "/api/v1/chats/theirs/branch", {"json": {"messageId": "m"}}),
        ):
            response = await self.client.request(method, path, **kwargs)
            self.assertEqual(response.status_code, 404, path)
            self.assertEqual(response.json()["error"]["code"], "not_found")

    async def test_rename_trims_keeps_the_list_group_and_validates(self) -> None:
        await self.seed_chat("old", updated_at=naive_now() - timedelta(days=60))
        response = await self.client.patch("/api/v1/chats/old", json={"title": "  New  "})
        self.assertEqual(response.json(), {"id": "old", "title": "New"})
        body = (await self.client.get("/api/v1/chats")).json()
        self.assertEqual([c["title"] for c in body["older"]], ["New"])

        for bad in ({"title": "   "}, {"title": "x" * 201}, {}):
            response = await self.client.patch("/api/v1/chats/old", json=bad)
            self.assertEqual(response.status_code, 400)
            self.assertEqual(response.json()["error"]["code"], "validation_error")

    async def test_pin_keeps_the_first_pin_time_and_unpin_clears_it(self) -> None:
        first = (await self.client.post("/api/v1/chats/c1/pin")).json()["pinnedAt"]
        self.assertIsNotNone(first)
        again = (await self.client.post("/api/v1/chats/c1/pin")).json()["pinnedAt"]
        self.assertEqual(first, again)
        response = await self.client.delete("/api/v1/chats/c1/pin")
        self.assertEqual(response.json(), {"pinnedAt": None})

    async def test_sets_the_chat_model(self) -> None:
        response = await self.client.put("/api/v1/chats/c1/model", json={"modelId": " vendor/model "})
        self.assertEqual(response.json(), {"modelId": "vendor/model"})
        async with self.Session() as session:
            model_id = await session.scalar(text("SELECT model_id FROM chat WHERE id = 'c1'"))
        self.assertEqual(model_id, "vendor/model")

    async def test_delete_removes_the_chat_and_its_runs_but_keeps_bookmarks(self) -> None:
        run_id, msg_id = await self.seed_run_turn()
        await self.client.put(f"/api/v1/messages/{msg_id}/bookmark")

        response = await self.client.delete("/api/v1/chats/c1")
        self.assertEqual(response.json(), {"ok": True})
        self.assertEqual((await self.client.get("/api/v1/chats/c1")).status_code, 404)
        async with self.Session() as session:
            self.assertEqual(len((await session.scalars(select(Message))).all()), 0)
            self.assertIsNone(await session.get(ChatRun, run_id))
            bookmark = await session.scalar(select(Bookmark))
        self.assertIsNone(bookmark.chat_id)
        self.assertIsNone(bookmark.run_id)

        listed = (await self.client.get("/api/v1/bookmarks")).json()
        self.assertEqual([b["id"] for b in listed], [msg_id])
        await self.client.delete(f"/api/v1/messages/{msg_id}/bookmark")
        self.assertEqual((await self.client.get("/api/v1/bookmarks")).json(), [])

    async def test_delete_of_a_missing_chat_is_a_no_op(self) -> None:
        response = await self.client.delete("/api/v1/chats/missing")
        self.assertEqual(response.status_code, 200)

    async def test_delete_refuses_while_a_run_is_active(self) -> None:
        from src.runs.models import ActiveRun

        self.run_engine._register(ActiveRun(id="r", chat_id="c1", user_id=USER))
        response = await self.client.delete("/api/v1/chats/c1")
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()["error"]["code"], "conflict")
        self.assertEqual((await self.client.get("/api/v1/chats/c1")).status_code, 200)


class TestBranch(V1ApiCase):
    async def seed_history(self) -> None:
        """u0 (compacted) | s0 (summary) | a1 a1:1 a1:2 (one agent turn) | u2 | a3"""
        base = datetime(2026, 1, 1, 10, 0)

        def row(name, role, seq, kind, part_kind, seconds, *, is_summary=False, compacted=False):
            return {
                **text_row(
                    f"c1-{name}", role, seq, kind,
                    {"part_kind": part_kind, "content": "x", "tool_name": "t", "tool_call_id": "c"},
                    created_at=base + timedelta(seconds=seconds),
                ),
                "is_summary": is_summary,
                "compacted": compacted,
            }

        async with self.Session.begin() as session:
            for values in (
                row("u0", "user", 0, "request", "user-prompt", 0, compacted=True),
                row("s0", "data", 0, "request", "user-prompt", 30, is_summary=True),
                row("a1", "assistant", 1, "response", "tool-call", 60),
                row("a1:1", "assistant", 2, "request", "tool-return", 60),
                row("a1:2", "assistant", 3, "response", "text", 60),
                row("u2", "user", 0, "request", "user-prompt", 120),
                row("a3", "assistant", 1, "response", "text", 180),
            ):
                session.add(Message(**values))
            await session.flush()
            session.add(File(s3_key="uploads/shared", user_id=USER, chat_id="c1", filename="a.png"))
            session.add(File(s3_key="generated/doc", user_id=USER, chat_id="c1", filename="d.docx"))

    async def copied(self, chat_id: str) -> list[Message]:
        async with self.Session() as session:
            return list(
                await session.scalars(
                    select(Message)
                    .where(Message.chat_id == chat_id)
                    .order_by(Message.created_at, Message.seq, Message.id)
                )
            )

    async def test_copies_whole_agent_turns_compaction_summary_and_file_rows(self) -> None:
        await self.seed_history()
        response = await self.client.post("/api/v1/chats/c1/branch", json={"messageId": "c1-a1:1"})
        self.assertEqual(response.status_code, 201)
        branch = response.json()
        self.assertNotEqual(branch["id"], "c1")
        self.assertEqual(branch["title"], "Chat")

        copied = await self.copied(branch["id"])
        self.assertEqual(
            [(m.role, m.seq, m.kind, m.is_forked, m.is_summary, m.compacted) for m in copied],
            [
                ("user", 0, "request", True, False, True),
                ("data", 0, "request", True, True, False),
                ("assistant", 1, "response", True, False, False),
                ("assistant", 2, "request", True, False, False),
                ("assistant", 3, "response", True, False, False),
            ],
        )
        self.assertEqual(len(await self.copied("c1")), 7)
        async with self.Session() as session:
            files = (
                await session.execute(
                    select(File.s3_key, File.user_id).where(File.chat_id == branch["id"]).order_by(File.s3_key)
                )
            ).all()
        self.assertEqual([tuple(f) for f in files], [("generated/doc", USER), ("uploads/shared", USER)])

        detail = (await self.client.get(f"/api/v1/chats/{branch['id']}")).json()
        self.assertEqual([m["role"] for m in detail["messages"]], ["user", "data", "assistant"])
        self.assertTrue(all(m["isForked"] for m in detail["messages"]))

    async def test_a_branch_ending_before_a_later_summary_uncompacts_copied_rows(self) -> None:
        base = datetime(2026, 1, 1, 10, 0)
        async with self.Session.begin() as session:
            session.add_all(
                [
                    Message(
                        **text_row("c1-u0", "user", 0, "request", {"part_kind": "user-prompt", "content": "hi"}, created_at=base),
                        compacted=True,
                    ),
                    Message(
                        **text_row("c1-a1", "assistant", 1, "response", {"part_kind": "text", "content": "yo"}, created_at=base + timedelta(minutes=1)),
                        compacted=True,
                    ),
                    Message(
                        **text_row("c1-s2", "data", 0, "request", {"part_kind": "user-prompt", "content": "sum"}, created_at=base + timedelta(minutes=2)),
                        is_summary=True,
                    ),
                ]
            )
        branch = (
            await self.client.post("/api/v1/chats/c1/branch", json={"messageId": "c1-a1"})
        ).json()
        copied = await self.copied(branch["id"])
        self.assertEqual([(m.role, m.is_summary, m.compacted) for m in copied], [
            ("user", False, False),
            ("assistant", False, False),
        ])

    async def test_rejects_user_messages_unknown_messages_and_incognito_chats(self) -> None:
        await self.seed_history()
        response = await self.client.post("/api/v1/chats/c1/branch", json={"messageId": "c1-u0"})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "bad_request")
        response = await self.client.post("/api/v1/chats/c1/branch", json={"messageId": "nope"})
        self.assertEqual(response.status_code, 404)

        await self.seed_chat("inc", is_incognito=True)
        await self.insert(Message, **text_row("inc-a", "assistant", 1, "response",
                                              {"part_kind": "text", "content": "x"}, chat_id="inc"))
        response = await self.client.post("/api/v1/chats/inc/branch", json={"messageId": "inc-a"})
        self.assertEqual(response.status_code, 400)


class TestBookmarks(V1ApiCase):
    async def test_copies_the_turn_idempotently(self) -> None:
        run_id, msg_id = await self.seed_run_turn()
        first = await self.client.put(f"/api/v1/messages/{msg_id}/bookmark")
        second = await self.client.put(f"/api/v1/messages/{msg_id}:2/bookmark")
        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.json(), second.json())

        async with self.Session() as session:
            (saved,) = (await session.scalars(select(Bookmark))).all()
        self.assertEqual((saved.message_id, saved.run_id, saved.chat_id), (msg_id, run_id, "c1"))
        self.assertEqual([c["kind"] for c in saved.content], ["response", "request", "response"])
        self.assertEqual(saved.meta["cost"], 0.5)

    async def test_rejects_other_users_turns_data_rows_and_incognito_chats(self) -> None:
        await self.seed_chat("theirs", user_id=OTHER)
        _, theirs = await self.seed_run_turn("theirs", OTHER, "t")
        await self.seed_chat("inc", is_incognito=True)
        _, incognito = await self.seed_run_turn("inc", USER, "i")
        await self.insert(Message, **text_row("data-1", "data", 0, "request",
                                              {"part_kind": "user-prompt", "content": "x"}))
        for message_id in (theirs, incognito, "data-1", "missing"):
            response = await self.client.put(f"/api/v1/messages/{message_id}/bookmark")
            self.assertEqual(response.status_code, 404, message_id)
        async with self.Session() as session:
            self.assertEqual((await session.scalars(select(Bookmark))).all(), [])

    async def test_lists_only_the_users_bookmarks_oldest_first(self) -> None:
        _, first = await self.seed_run_turn(suffix="1", text_="First")
        _, second = await self.seed_run_turn(suffix="2", text_="Second")
        await self.seed_run_turn(suffix="3", text_="Not bookmarked")
        await self.seed_chat("theirs", user_id=OTHER)
        _, theirs = await self.seed_run_turn("theirs", OTHER, "t")
        await self.client.put(f"/api/v1/messages/{first}/bookmark")
        await self.client.put(f"/api/v1/messages/{second}/bookmark")
        self.app.dependency_overrides[require_user] = lambda: CurrentUser(OTHER)
        await self.client.put(f"/api/v1/messages/{theirs}/bookmark")
        self.app.dependency_overrides[require_user] = lambda: CurrentUser(USER)

        listed = (await self.client.get("/api/v1/bookmarks")).json()
        self.assertEqual([m["id"] for m in listed], [first, second])
        self.assertEqual(listed[0]["role"], "assistant")
        self.assertEqual(listed[0]["parts"], [{"type": "text", "text": "First"}])
        self.assertEqual(listed[0]["metadata"]["runStatus"], "completed")
        self.assertEqual(listed[0]["metadata"]["toolCalls"][0]["toolName"], "lookup")
        self.assertIsNotNone(listed[0]["bookmarkedAt"])

    async def test_removing_a_missing_bookmark_is_a_no_op(self) -> None:
        response = await self.client.delete("/api/v1/messages/none/bookmark")
        self.assertEqual(response.json(), {"ok": True})


class TestNotifications(V1ApiCase):
    async def seed(self) -> None:
        now = naive_now()
        await self.seed_chat("inc", is_incognito=True)
        for id_, chat, user, read_at, age in (
            ("old-unread", "c1", USER, None, 10),
            ("new-unread", "c1", USER, None, 1),
            ("read", "c1", USER, now - timedelta(days=1), 0),
            ("incognito", "inc", USER, None, 0),
            ("other", "thread-1", "user-1", None, 0),
        ):
            await self.insert(
                Notification, id=id_, user_id=user, chat_id=chat, job_id=f"job-{id_}",
                kind="scheduled_follow_up_completed", title=id_, read_at=read_at,
                created_at=now - timedelta(hours=age),
            )

    async def test_lists_unread_first_without_incognito_or_other_users(self) -> None:
        await self.seed()
        response = await self.client.get("/api/v1/notifications")
        body = response.json()
        self.assertEqual([n["id"] for n in body], ["new-unread", "old-unread", "read"])
        self.assertEqual(
            set(body[0]),
            {"id", "chatId", "kind", "title", "body", "readAt", "createdAt"},
        )

    async def test_marks_only_the_users_notifications_and_keeps_read_times(self) -> None:
        await self.seed()
        async with self.Session() as session:
            before = await session.scalar(select(Notification.read_at).where(Notification.id == "read"))
        response = await self.client.post(
            "/api/v1/notifications/read", json={"ids": ["old-unread", "read", "other"]}
        )
        self.assertEqual(response.json(), {"ok": True})
        async with self.Session() as session:
            rows = {n.id: n.read_at for n in await session.scalars(select(Notification))}
        self.assertIsNotNone(rows["old-unread"])
        self.assertEqual(rows["read"], before)
        self.assertIsNone(rows["new-unread"])
        self.assertIsNone(rows["other"])

    async def test_validates_the_ids(self) -> None:
        for body in ({"ids": []}, {"ids": [""]}, {"ids": ["x"] * 201}):
            response = await self.client.post("/api/v1/notifications/read", json=body)
            self.assertEqual(response.status_code, 400)


class TestDevices(V1ApiCase):
    async def test_registers_preserving_case_and_refreshes_with_encryption_key(
        self,
    ) -> None:
        body = {
            "token": DEVICE_TOKEN,
            "environment": "sandbox",
            "locale": "en-US",
            "encryptionKey": ENCRYPTION_KEY,
        }
        first = await self.client.post("/api/v1/devices", json=body)
        self.assertEqual(first.status_code, 200)
        device = first.json()
        self.assertEqual(device["environment"], "sandbox")
        self.assertEqual(device["platform"], "ios")
        self.assertEqual(device["locale"], "en-US")
        self.assertTrue(device["hasEncryptionKey"])
        self.assertNotIn("encryptionKey", device)

        again = await self.client.post(
            "/api/v1/devices",
            json={
                "token": DEVICE_TOKEN,
                "environment": "production",
                "locale": None,
                "encryptionKey": None,
            },
        )
        self.assertEqual(again.json()["id"], device["id"])
        self.assertEqual(again.json()["environment"], "production")
        self.assertFalse(again.json()["hasEncryptionKey"])
        async with self.Session() as session:
            (row,) = (await session.scalars(select(DeviceToken))).all()
        self.assertEqual(row.token, DEVICE_TOKEN)
        self.assertIsNone(row.locale)
        self.assertIsNone(row.encryption_key)

    async def test_a_token_moves_to_the_user_who_registered_it_last(self) -> None:
        body = {"token": DEVICE_TOKEN, "environment": "sandbox"}
        await self.client.post("/api/v1/devices", json=body)
        self.app.dependency_overrides[require_user] = lambda: CurrentUser(OTHER)
        await self.client.post("/api/v1/devices", json=body)
        async with self.Session() as session:
            (row,) = (await session.scalars(select(DeviceToken))).all()
        self.assertEqual(row.user_id, OTHER)

    async def test_rejects_bad_tokens_keys_and_environments(self) -> None:
        for body in (
            {"token": "bad token with spaces" * 3, "environment": "sandbox"},
            {"token": DEVICE_TOKEN, "environment": "staging"},
            {"token": "too-short", "environment": "sandbox"},
            {
                "token": DEVICE_TOKEN,
                "environment": "sandbox",
                "encryptionKey": "not-base64!!!",
            },
            {
                "token": DEVICE_TOKEN,
                "environment": "sandbox",
                "encryptionKey": base64.b64encode(b"short").decode("ascii"),
            },
        ):
            response = await self.client.post("/api/v1/devices", json=body)
            self.assertEqual(response.status_code, 400)

    async def test_unregisters_only_the_callers_token(self) -> None:
        await self.client.post(
            "/api/v1/devices", json={"token": DEVICE_TOKEN, "environment": "sandbox"}
        )
        self.app.dependency_overrides[require_user] = lambda: CurrentUser(OTHER)
        response = await self.client.request(
            "DELETE", "/api/v1/devices", json={"token": DEVICE_TOKEN}
        )
        self.assertEqual(response.json(), {"ok": True})
        async with self.Session() as session:
            self.assertEqual(len((await session.scalars(select(DeviceToken))).all()), 1)

        self.app.dependency_overrides[require_user] = lambda: CurrentUser(USER)
        await self.client.request(
            "DELETE", "/api/v1/devices", json={"token": DEVICE_TOKEN}
        )
        async with self.Session() as session:
            self.assertEqual((await session.scalars(select(DeviceToken))).all(), [])


class TestFiles(V1ApiCase):
    def patches(self):
        self.put = AsyncMock()
        self.sign = AsyncMock(
            side_effect=lambda key, content_disposition=None, **_: f"https://s3/{key}?d={content_disposition}"
        )
        storage = MagicMock(put=self.put, sign=self.sign)
        return (patch("src.api.services.files.get_storage", return_value=storage),)

    async def test_uploads_store_a_row_per_file_owned_by_the_user(self) -> None:
        (storage,) = self.patches()
        with storage:
            response = await self.client.post(
                "/api/v1/files",
                files=[
                    ("files", ("a.png", io.BytesIO(b"png"), "image/png")),
                    ("files", ("n.txt", io.BytesIO(b"hello"), "text/plain; charset=utf-8")),
                ],
            )
        self.assertEqual(response.status_code, 201)
        body = response.json()
        self.assertEqual([f["name"] for f in body], ["a.png", "n.txt"])
        self.assertEqual(body[1]["contentType"], "text/plain")
        self.assertTrue(all(f["key"].startswith("uploads/") for f in body))
        self.assertEqual(self.put.await_count, 2)
        async with self.Session() as session:
            rows = (await session.scalars(select(File).order_by(File.filename))).all()
        self.assertEqual([(r.user_id, r.chat_id, r.size_bytes) for r in rows], [(USER, None, 3), (USER, None, 5)])
        self.assertEqual({r.s3_key for r in rows}, {f["key"] for f in body})

    async def test_nothing_is_stored_when_one_file_is_refused(self) -> None:
        (storage,) = self.patches()
        with storage:
            response = await self.client.post(
                "/api/v1/files",
                files=[
                    ("files", ("a.png", io.BytesIO(b"png"), "image/png")),
                    ("files", ("x.exe", io.BytesIO(b"MZ"), "application/x-msdownload")),
                ],
            )
            self.assertEqual(response.status_code, 400)
            self.assertIn("Unsupported file type", response.json()["error"]["message"])
            with patch("src.api.services.files.MAX_ATTACHMENT_BYTES", 2):
                response = await self.client.post(
                    "/api/v1/files", files=[("files", ("a.png", io.BytesIO(b"png"), "image/png"))]
                )
            self.assertEqual(response.status_code, 413)
            self.assertEqual(response.json()["error"]["code"], "payload_too_large")
        self.put.assert_not_awaited()
        async with self.Session() as session:
            self.assertEqual((await session.scalars(select(File))).all(), [])

    async def test_needs_between_one_and_ten_files(self) -> None:
        response = await self.client.post("/api/v1/files")
        self.assertEqual(response.status_code, 400)
        (storage,) = self.patches()
        with storage:
            response = await self.client.post(
                "/api/v1/files",
                files=[("files", (f"{i}.txt", io.BytesIO(b"x"), "text/plain")) for i in range(11)],
            )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "validation_error")

    async def test_oversized_requests_are_refused_before_they_are_read(self) -> None:
        response = await self.client.post(
            "/api/v1/files", content=b"x", headers={"content-length": str(10**9), "content-type": "multipart/form-data; boundary=x"}
        )
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.json()["error"]["code"], "payload_too_large")

    async def test_signs_any_key_a_file_row_names(self) -> None:
        await self.insert(File, s3_key="uploads/mine", user_id=USER, chat_id=None, filename="a")
        await self.insert(File, s3_key="generated/doc", user_id=None, chat_id="c1", filename="d")
        (storage,) = self.patches()
        with storage:
            mine = await self.client.get("/api/v1/files/url", params={"key": "uploads/mine"})
            generated = await self.client.get("/api/v1/files/url", params={"key": "generated/doc"})
            download = await self.client.get(
                "/api/v1/files/url", params={"key": "uploads/mine", "downloadName": "Отчёт.png"}
            )
            unknown = await self.client.get("/api/v1/files/url", params={"key": "uploads/unknown"})
            traversal = await self.client.get("/api/v1/files/url", params={"key": "uploads/../secret"})
        self.assertEqual(mine.json(), {"url": "https://s3/uploads/mine?d=None"})
        self.assertEqual(generated.status_code, 200)
        self.assertIn("attachment;", download.json()["url"])
        for refused in (unknown, traversal):
            self.assertEqual(refused.status_code, 404)
            self.assertEqual(refused.json()["error"]["code"], "not_found")


class TestRuns(V1ApiCase):
    async def test_returns_a_run_with_its_usage(self) -> None:
        run_id, _ = await self.seed_run_turn()
        response = await self.client.get(f"/api/v1/runs/{run_id}")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["id"], run_id)
        self.assertEqual(body["chatId"], "c1")
        self.assertEqual(body["status"], "completed")
        self.assertEqual(body["totalTokens"], 15)
        self.assertEqual(body["costUsd"], 0.5)
        self.assertFalse(body["active"])
        self.assertTrue(body["startedAt"].endswith("Z"))

    async def test_active_flag_follows_the_engine(self) -> None:
        from src.runs.models import ActiveRun

        run_id, _ = await self.seed_run_turn()
        self.run_engine._register(ActiveRun(id=run_id, chat_id="c1", user_id=USER))
        self.assertTrue((await self.client.get(f"/api/v1/runs/{run_id}")).json()["active"])

    async def test_404s_unknown_runs_and_other_users_runs(self) -> None:
        await self.seed_chat("theirs", user_id=OTHER)
        run_id, _ = await self.seed_run_turn("theirs", OTHER, "t")
        for id_ in (run_id, "missing"):
            response = await self.client.get(f"/api/v1/runs/{id_}")
            self.assertEqual(response.status_code, 404)
            self.assertEqual(response.json()["error"]["code"], "not_found")


class TestModels(V1ApiCase):
    async def test_lists_the_live_models_with_the_default(self) -> None:
        self.openrouter.list_models.return_value = [
            ModelInfo(
                id="~x-ai/grok-latest",
                name="xAI: Grok",
                context_length=500000,
                prompt_price=2.0,
                completion_price=6.0,
                tools=True,
                images=True,
                reasoning=False,
                output_modalities=("text", "image"),
            ),
            ModelInfo(
                id="openrouter/auto",
                name="Auto Router",
                context_length=None,
                prompt_price=None,
                completion_price=None,
                tools=False,
                images=False,
                reasoning=False,
            ),
        ]
        response = await self.client.get("/api/v1/models")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "defaultModel": "~deepseek/deepseek-flash-latest",
                "models": [
                    {
                        "id": "~x-ai/grok-latest",
                        "name": "xAI: Grok",
                        "contextLength": 500000,
                        "pricing": {"prompt": 2.0, "completion": 6.0},
                        "capabilities": {
                            "tools": True,
                            "images": True,
                            "reasoning": False,
                        },
                        "outputModalities": ["text", "image"],
                    },
                    {
                        "id": "openrouter/auto",
                        "name": "Auto Router",
                        "contextLength": None,
                        "pricing": {"prompt": None, "completion": None},
                        "capabilities": {
                            "tools": False,
                            "images": False,
                            "reasoning": False,
                        },
                        "outputModalities": ["text"],
                    },
                ],
            },
        )

    async def test_the_configured_default_is_reported(self) -> None:
        self.app.state.settings.default_model = "~openai/gpt-latest"
        body = (await self.client.get("/api/v1/models")).json()
        self.assertEqual(body["defaultModel"], "~openai/gpt-latest")

    async def test_openrouter_failing_is_an_upstream_error(self) -> None:
        self.openrouter.list_models.side_effect = OpenRouterError("OpenRouter answered 500")
        response = await self.client.get("/api/v1/models")
        self.assertEqual(response.status_code, 502)
        error = response.json()["error"]
        self.assertEqual(error["code"], "upstream_error")
        self.assertIn("OpenRouter answered 500", error["message"])


class TestUsage(V1ApiCase):
    async def seed_usage_run(
        self,
        completed_at: datetime,
        calls: list[dict] | None,
        user_id: str = USER,
        chat_id: str = "c1",
    ) -> None:
        async with self.Session.begin() as session:
            session.add(
                ChatRun(
                    id=f"run-{uuid.uuid4().hex[:8]}",
                    chat_id=chat_id,
                    user_id=user_id,
                    status="completed",
                    model="openrouter:m",
                    completed_at=completed_at,
                    usage=None if calls is None else {"calls": calls},
                )
            )

    @staticmethod
    def call(model: str, input_: int, output: int, cost: float, requests: int = 1) -> dict:
        return {
            "agent": "chat",
            "model": model,
            "tokens": {"input": input_, "output": output, "total": input_ + output},
            "requests": requests,
            "toolCalls": 0,
            "costUsd": cost,
        }

    async def test_sums_calls_per_day_and_model(self) -> None:
        today = datetime(2026, 11, 21, 10, 0)
        yesterday = datetime(2026, 11, 20, 23, 30)
        await self.seed_usage_run(
            today,
            [
                self.call("openrouter:~x-ai/grok-latest", 100, 20, 0.5, requests=2),
                self.call("openrouter:~deepseek/deepseek-flash-latest", 10, 2, 0.001),
            ],
        )
        await self.seed_usage_run(
            today, [self.call("openrouter:~x-ai/grok-latest", 50, 10, 0.25)]
        )
        await self.seed_usage_run(
            yesterday, [self.call("openrouter:~x-ai/grok-latest", 7, 3, 0.125)]
        )

        response = await self.client.get(
            "/api/v1/usage", params={"from": "2026-11-20", "to": "2026-11-21"}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "from": "2026-11-20",
                "to": "2026-11-21",
                "totals": {
                    "runs": 3,
                    "requests": 5,
                    "inputTokens": 167,
                    "outputTokens": 35,
                    "totalTokens": 202,
                    "costUsd": 0.876,
                },
                "entries": [
                    {
                        "date": "2026-11-21",
                        "model": "~x-ai/grok-latest",
                        "botId": None,
                        "botName": None,
                        "runs": 2,
                        "requests": 3,
                        "inputTokens": 150,
                        "outputTokens": 30,
                        "totalTokens": 180,
                        "costUsd": 0.75,
                    },
                    {
                        "date": "2026-11-21",
                        "model": "~deepseek/deepseek-flash-latest",
                        "botId": None,
                        "botName": None,
                        "runs": 1,
                        "requests": 1,
                        "inputTokens": 10,
                        "outputTokens": 2,
                        "totalTokens": 12,
                        "costUsd": 0.001,
                    },
                    {
                        "date": "2026-11-20",
                        "model": "~x-ai/grok-latest",
                        "botId": None,
                        "botName": None,
                        "runs": 1,
                        "requests": 1,
                        "inputTokens": 7,
                        "outputTokens": 3,
                        "totalTokens": 10,
                        "costUsd": 0.125,
                    },
                ],
            },
        )

    async def test_only_the_range_and_the_users_runs_count(self) -> None:
        await self.seed_chat("theirs", user_id=OTHER)
        day = datetime(2026, 11, 10, 12, 0)
        await self.seed_usage_run(day, [self.call("m", 1, 1, 1.0)])
        await self.seed_usage_run(
            datetime(2026, 11, 9, 23, 59), [self.call("m", 1, 1, 1.0)]
        )
        await self.seed_usage_run(
            datetime(2026, 11, 11, 0, 0), [self.call("m", 1, 1, 1.0)]
        )
        await self.seed_usage_run(
            day, [self.call("m", 1, 1, 1.0)], user_id=OTHER, chat_id="theirs"
        )

        body = (
            await self.client.get(
                "/api/v1/usage", params={"from": "2026-11-10", "to": "2026-11-10"}
            )
        ).json()

        self.assertEqual(body["totals"]["runs"], 1)
        self.assertEqual(body["totals"]["costUsd"], 1.0)
        self.assertEqual([entry["date"] for entry in body["entries"]], ["2026-11-10"])

    async def test_runs_without_usage_add_nothing(self) -> None:
        now = naive_now()
        await self.seed_usage_run(now, None)
        await self.seed_usage_run(now, [])

        body = (await self.client.get("/api/v1/usage")).json()

        self.assertEqual(body["entries"], [])
        self.assertEqual(body["totals"]["runs"], 1)
        self.assertEqual(body["totals"]["costUsd"], 0)

    async def test_defaults_to_the_last_30_days(self) -> None:
        body = (await self.client.get("/api/v1/usage")).json()
        today = datetime.now(UTC).date()
        self.assertEqual(body["to"], today.isoformat())
        self.assertEqual(body["from"], (today - timedelta(days=29)).isoformat())

    async def test_rejects_a_bad_range(self) -> None:
        for params in (
            {"from": "2026-11-21", "to": "2026-11-20"},
            {"from": "2025-01-01", "to": "2026-11-21"},
        ):
            response = await self.client.get("/api/v1/usage", params=params)
            self.assertEqual(response.status_code, 400, params)
            self.assertEqual(response.json()["error"]["code"], "bad_request")
        response = await self.client.get("/api/v1/usage", params={"from": "soon"})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "validation_error")


class TestChatFollowUpsApi(V1ApiCase):
    async def test_chat_detail_and_follow_up_endpoints(self) -> None:
        from src.domain.scheduled_job.repository import ScheduledJobRepository

        await self.seed_chat("fu-chat")
        await self.seed_chat("fu-other-chat", user_id=OTHER)
        soon = datetime.now(UTC) + timedelta(hours=1)
        later = datetime.now(UTC) + timedelta(hours=3)
        await ScheduledJobRepository.create(
            chat_id="fu-chat",
            job_id="fu-later",
            title="Later check",
            instruction="Check later.",
            scheduled_for=later,
            timezone="UTC",
        )
        await ScheduledJobRepository.create(
            chat_id="fu-chat",
            job_id="fu-soon",
            title="Soon check",
            instruction="Check soon.",
            scheduled_for=soon,
            timezone="Europe/Ljubljana",
        )
        await ScheduledJobRepository.create(
            chat_id="fu-other-chat",
            job_id="fu-other",
            title="Other user",
            instruction="Not mine.",
            scheduled_for=soon,
            timezone="UTC",
        )

        detail = await self.client.get("/api/v1/chats/fu-chat")
        self.assertEqual(detail.status_code, 200)
        pending = detail.json()["pendingFollowUps"]
        self.assertEqual([item["jobId"] for item in pending], ["fu-soon", "fu-later"])
        self.assertEqual(pending[0]["title"], "Soon check")
        self.assertEqual(pending[0]["timezone"], "Europe/Ljubljana")
        self.assertIn("createdAt", pending[0])

        listed = await self.client.get("/api/v1/chats/fu-chat/follow-ups")
        self.assertEqual(listed.status_code, 200)
        self.assertEqual(
            [item["jobId"] for item in listed.json()], ["fu-soon", "fu-later"]
        )

        # Cannot list or cancel another user's chat
        self.assertEqual(
            (await self.client.get("/api/v1/chats/fu-other-chat/follow-ups")).status_code, 404
        )
        self.assertEqual(
            (
                await self.client.delete("/api/v1/chats/fu-other-chat/follow-ups/fu-other")
            ).status_code,
            404,
        )

        with patch("src.api.services.chats.publish_chat_updated") as published:
            cancelled = await self.client.delete(
                "/api/v1/chats/fu-chat/follow-ups/fu-soon"
            )
            self.assertEqual(cancelled.status_code, 200)
            self.assertEqual(cancelled.json(), {"ok": True})
            published.assert_called_once_with(USER, "fu-chat")

            # Idempotent second cancel returns 200 without publishing again
            again = await self.client.delete("/api/v1/chats/fu-chat/follow-ups/fu-soon")
            self.assertEqual(again.status_code, 200)
            published.assert_called_once()

        after = await self.client.get("/api/v1/chats/fu-chat/follow-ups")
        self.assertEqual([item["jobId"] for item in after.json()], ["fu-later"])
        # Cancelled row is gone so background worker treats it as a no-op
        self.assertIsNone(await ScheduledJobRepository.get_pending("fu-soon"))
        self.assertIsNotNone(await ScheduledJobRepository.get_pending("fu-other"))
