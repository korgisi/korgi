"""Push relay client (`src/core/push.py`) and notification workflows
(`src/workflow/push_notifications.py`)."""

from __future__ import annotations

import base64
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from src.core import push
from src.workflow import push_notifications as pn

RELAY_URL = "https://push.korgi.si"
RELAY_SECRET = "self-hosted-server-relay-secret-123"
RAW_KEY = os.urandom(32)
KEY_B64 = base64.b64encode(RAW_KEY).decode("ascii")
RELAY_TOKEN = "krg_pt1_sample_relay_token_value_1234567890"


def configure(
    test: unittest.TestCase,
    *,
    url: str | None = RELAY_URL,
    secret: str | None = RELAY_SECRET,
) -> None:
    push.configure_push_relay(url, secret)
    test.addCleanup(push.configure_push_relay, None, None)


def device(
    token: str = RELAY_TOKEN,
    environment: str = "production",
    locale: str | None = None,
    encryption_key: str | None = None,
):
    return SimpleNamespace(
        token=token,
        environment=environment,
        locale=locale,
        encryption_key=encryption_key,
    )


def decrypt(blob_b64: str, raw_key: bytes = RAW_KEY) -> dict:
    raw = base64.b64decode(blob_b64)
    nonce, ciphertext = raw[:12], raw[12:]
    plaintext = AESGCM(raw_key).decrypt(nonce, ciphertext, None)
    return json.loads(plaintext.decode("utf-8"))


class TestPushRelayClient(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        configure(self)
        self.requests: list[httpx.Request] = []
        self.responses: dict[str, httpx.Response] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            body = json.loads(request.content)
            return self.responses.get(
                body["token"],
                httpx.Response(
                    200,
                    json={"ok": True, "dead": False, "status": 200, "reason": None},
                ),
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        p = patch.object(push, "_client", client)
        p.start()
        self.addCleanup(p.stop)
        self.addAsyncCleanup(client.aclose)

    def test_disabled_when_relay_url_is_unset(self) -> None:
        self.assertTrue(push.push_enabled())
        push.configure_push_relay(None, RELAY_SECRET)
        self.assertFalse(push.push_enabled())
        push.configure_push_relay(RELAY_URL, None)
        self.assertFalse(push.push_enabled())

    def test_validate_encryption_key(self) -> None:
        self.assertEqual(push.validate_encryption_key(f" {KEY_B64} "), KEY_B64)
        for bad in ("not-base64!!!", base64.b64encode(b"short").decode("ascii")):
            with self.assertRaises(ValueError):
                push.validate_encryption_key(bad)

    def test_payload_never_leaks_private_content_in_plaintext(self) -> None:
        message = push.PushMessage(
            fallback_title="Your reply is ready",
            content=push.PushContent(
                title="Your reply is ready",
                subtitle="Private Chat Title",
                body="Secret message text",
            ),
            thread_id="c1",
            data={"kind": "reply_ready", "chatId": "c1", "aps": "ignored"},
        )
        # Without encryption key: IDs + generic fallback alert only.
        plain_payload = push.build_relay_payload(message)
        self.assertNotIn("encrypted", plain_payload)
        self.assertEqual(
            plain_payload["aps"],
            {
                "alert": {"title": "Your reply is ready"},
                "sound": "default",
                "mutable-content": 1,
                "thread-id": "c1",
            },
        )
        serialized = json.dumps(plain_payload)
        self.assertNotIn("Private Chat Title", serialized)
        self.assertNotIn("Secret message text", serialized)

        # With encryption key: encrypted preview round-trips with AES-256-GCM.
        encrypted_payload = push.build_relay_payload(message, encryption_key=KEY_B64)
        self.assertIn("encrypted", encrypted_payload)
        self.assertNotIn("Private Chat Title", json.dumps(encrypted_payload))
        self.assertNotIn("Secret message text", json.dumps(encrypted_payload))
        self.assertEqual(
            decrypt(encrypted_payload["encrypted"]),
            {
                "title": "Your reply is ready",
                "subtitle": "Private Chat Title",
                "body": "Secret message text",
            },
        )

    async def test_sends_bearer_secret_and_payload_to_relay(self) -> None:
        message = push.PushMessage(
            fallback_title="Your reply is ready",
            collapse_id="r1",
            data={"kind": "reply_ready", "chatId": "c1", "runId": "r1"},
        )
        result = await push.send_push(RELAY_TOKEN, message)
        self.assertTrue(result.ok)
        self.assertFalse(result.dead)

        request = self.requests[0]
        self.assertEqual(str(request.url), f"{RELAY_URL}/push")
        self.assertEqual(request.headers["authorization"], f"Bearer {RELAY_SECRET}")
        body = json.loads(request.content)
        self.assertEqual(body["token"], RELAY_TOKEN)
        self.assertEqual(body["collapseId"], "r1")
        self.assertEqual(body["payload"]["kind"], "reply_ready")
        self.assertEqual(body["payload"]["aps"]["mutable-content"], 1)

    async def test_dead_token_classification(self) -> None:
        self.responses = {
            "gone": httpx.Response(
                200,
                json={
                    "ok": False,
                    "dead": True,
                    "status": 410,
                    "reason": "Unregistered",
                },
            ),
            "expired": httpx.Response(
                200,
                json={
                    "ok": False,
                    "dead": True,
                    "status": 410,
                    "reason": "ExpiredRelayToken",
                },
            ),
            "invalid": httpx.Response(
                400,
                json={"error": {"code": "invalid_token", "message": "Invalid"}},
            ),
            "forbidden": httpx.Response(
                403,
                json={"error": {"code": "forbidden", "message": "Wrong server"}},
            ),
            "limited": httpx.Response(
                429,
                json={"error": {"code": "rate_limited", "message": "Slow down"}},
            ),
            "upstream": httpx.Response(
                502,
                json={
                    "ok": False,
                    "dead": False,
                    "status": 0,
                    "reason": "ConnectError",
                },
            ),
        }
        message = push.PushMessage(fallback_title="Update")
        dead = {
            token: (await push.send_push(token, message)).dead
            for token in self.responses
        }
        self.assertEqual(
            dead,
            {
                "gone": True,
                "expired": True,
                "invalid": True,
                "forbidden": False,
                "limited": False,
                "upstream": False,
            },
        )

    async def test_network_errors_and_disabled_relay_never_raise(self) -> None:
        def fail(_request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("down")

        async with httpx.AsyncClient(transport=httpx.MockTransport(fail)) as client:
            with patch.object(push, "_client", client):
                result = await push.send_push(
                    RELAY_TOKEN, push.PushMessage(fallback_title="Update")
                )
        self.assertEqual((result.ok, result.dead, result.status), (False, False, 0))

        push.configure_push_relay(None, None)
        disabled = await push.send_push(
            RELAY_TOKEN, push.PushMessage(fallback_title="Update")
        )
        self.assertEqual(
            (disabled.ok, disabled.dead, disabled.reason),
            (False, False, "PushRelayNotConfigured"),
        )


class TestPushNotifications(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        configure(self)
        self.devices = [
            device("tok-1", locale="en-GB", encryption_key=KEY_B64),
            device("tok-2", environment="sandbox"),
        ]
        self.sent: list[tuple[str, push.PushMessage, str | None]] = []
        self.results: dict[str, push.PushResult] = {}
        self.deleted: list[str] = []
        self.reply = (
            "completed",
            [
                {
                    "kind": "response",
                    "parts": [{"part_kind": "text", "content": "# Done"}],
                }
            ],
        )
        self.chat = SimpleNamespace(id="c1", title="Trip plan", is_incognito=False)

        async def send(token, message, *, encryption_key=None):
            self.sent.append((token, message, encryption_key))
            return self.results.get(token, push.PushResult(token=token, status=200))

        async def delete_tokens(tokens):
            self.deleted.extend(tokens)

        patches = [
            patch.object(pn, "send_push", send),
            patch.object(
                pn.DeviceTokenRepository,
                "list_for_user",
                AsyncMock(side_effect=lambda _u: self.devices),
            ),
            patch.object(pn.DeviceTokenRepository, "delete_tokens", delete_tokens),
            patch.object(
                pn.MessageRepository,
                "get_run_reply",
                AsyncMock(side_effect=lambda _id: self.reply),
            ),
            patch.object(
                pn.ChatRepository,
                "get_chat",
                AsyncMock(side_effect=lambda _id: self.chat),
            ),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def notification(self, kind: str = "scheduled_follow_up_completed"):
        return SimpleNamespace(
            id="n1",
            user_id="u1",
            chat_id="c1",
            kind=kind,
            title="Check in",
            body="Hi there",
        )

    async def test_notification_sends_generic_fallback_and_encrypted_content(
        self,
    ) -> None:
        self.assertEqual(await pn.push_notification(self.notification()), 2)
        self.assertEqual([t for t, _, _ in self.sent], ["tok-1", "tok-2"])
        first_msg, first_key = self.sent[0][1], self.sent[0][2]
        second_msg, second_key = self.sent[1][1], self.sent[1][2]
        self.assertEqual(first_msg.fallback_title, "Follow-up ready")
        self.assertEqual(second_msg.fallback_title, "Follow-up ready")
        self.assertEqual(first_key, KEY_B64)
        self.assertIsNone(second_key)
        self.assertEqual(
            first_msg.content, push.PushContent(title="Check in", body="Hi there")
        )
        self.assertEqual((first_msg.thread_id, first_msg.collapse_id), ("c1", "n1"))
        self.assertEqual(
            first_msg.data,
            {
                "kind": "scheduled_follow_up_completed",
                "chatId": "c1",
                "notificationId": "n1",
            },
        )

        self.sent.clear()
        await pn.push_notification(self.notification(kind="scheduled_follow_up_failed"))
        self.assertEqual(self.sent[0][1].fallback_title, "Follow-up failed")

    async def test_dead_tokens_are_deleted(self) -> None:
        self.results = {
            "tok-1": push.PushResult(token="tok-1", status=410, dead=True),
            "tok-2": push.PushResult(token="tok-2", status=502, dead=False),
        }
        self.assertEqual(await pn.push_notification(self.notification()), 0)
        self.assertEqual(self.deleted, ["tok-1"])

    async def test_nothing_is_sent_when_relay_is_unset(self) -> None:
        push.configure_push_relay(None, None)
        self.assertEqual(await pn.push_notification(self.notification()), 0)
        self.assertEqual(
            await pn.push_reply_ready(user_id="u1", chat_id="c1", run_id="m1"), 0
        )
        self.assertEqual(
            await pn.push_input_needed(
                user_id="u1", chat_id="c1", run_id="m1", request_id="req-1"
            ),
            0,
        )
        self.assertEqual(self.sent, [])

    async def test_failures_are_swallowed(self) -> None:
        with patch.object(
            pn.DeviceTokenRepository,
            "list_for_user",
            AsyncMock(side_effect=RuntimeError("db down")),
        ):
            self.assertEqual(await pn.push_notification(self.notification()), 0)

    async def test_reply_ready_sends_fallback_and_encrypted_preview(self) -> None:
        sent = await pn.push_reply_ready(user_id="u1", chat_id="c1", run_id="m1")
        self.assertEqual(sent, 2)
        first, second = self.sent[0][1], self.sent[1][1]
        self.assertEqual(
            (first.fallback_title, second.fallback_title),
            ("Your reply is ready", "Your reply is ready"),
        )
        self.assertEqual(
            second.content,
            push.PushContent(
                title="Your reply is ready", subtitle="Trip plan", body="Done"
            ),
        )
        self.assertEqual(
            second.data, {"kind": "reply_ready", "chatId": "c1", "runId": "m1"}
        )

    async def test_reply_ready_skips_unfinished_and_incognito_runs(self) -> None:
        self.reply = ("aborted", [])
        self.assertEqual(
            await pn.push_reply_ready(user_id="u1", chat_id="c1", run_id="m1"), 0
        )
        self.reply = ("completed", [])
        self.chat = SimpleNamespace(id="c1", title="Secret", is_incognito=True)
        self.assertEqual(
            await pn.push_reply_ready(user_id="u1", chat_id="c1", run_id="m1"), 0
        )
        self.assertEqual(self.sent, [])

    async def test_placeholder_title_is_left_out(self) -> None:
        self.chat = SimpleNamespace(
            id="c1", title=pn.NEW_CHAT_TITLE, is_incognito=False
        )
        await pn.push_reply_ready(user_id="u1", chat_id="c1", run_id="m1")
        assert self.sent[0][1].content is not None
        self.assertIsNone(self.sent[0][1].content.subtitle)

    async def test_input_needed_carries_ids_and_preview(self) -> None:
        sent = await pn.push_input_needed(
            user_id="u1",
            chat_id="c1",
            run_id="r1",
            request_id="req-1",
            body="Which **database** should we use?",
        )
        self.assertEqual(sent, 2)
        first, second = self.sent[0][1], self.sent[1][1]
        self.assertEqual(
            (first.fallback_title, second.fallback_title),
            ("Input needed", "Input needed"),
        )
        self.assertEqual(
            second.content,
            push.PushContent(
                title="Input needed",
                subtitle="Trip plan",
                body="Which database should we use?",
            ),
        )
        self.assertEqual((second.thread_id, second.collapse_id), ("c1", "req-1"))
        self.assertEqual(
            second.data,
            {
                "kind": "input_needed",
                "chatId": "c1",
                "runId": "r1",
                "requestId": "req-1",
            },
        )

    async def test_input_needed_skips_incognito_and_unconfigured(self) -> None:
        self.chat = SimpleNamespace(id="c1", title="Secret", is_incognito=True)
        self.assertEqual(
            await pn.push_input_needed(
                user_id="u1", chat_id="c1", run_id="r1", request_id="req-1"
            ),
            0,
        )
        self.chat = SimpleNamespace(id="c1", title="Normal", is_incognito=False)
        push.configure_push_relay(None, None)
        self.assertEqual(
            await pn.push_input_needed(
                user_id="u1", chat_id="c1", run_id="r1", request_id="req-1"
            ),
            0,
        )
        self.assertEqual(self.sent, [])


if __name__ == "__main__":
    unittest.main()
