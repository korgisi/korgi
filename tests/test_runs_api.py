"""`/api/v1` runs over a real HTTP server: send, stream, reconnect mid-run,
stop and the realtime events. The agent turn is faked; the engine, the
broadcaster and the SSE framing are real."""

from __future__ import annotations

import asyncio
import json
import unittest
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import uvicorn
from auth_fakes import ADMIN_SETTINGS
from openrouter_fakes import OPENROUTER_SETTINGS
from secret_fakes import SECRET_SETTINGS
from storage_fakes import S3_SETTINGS
from sqlalchemy.ext.asyncio import create_async_engine

from src.api.app import create_app
from src.api.dependencies import CurrentUser, require_user
from src.core.realtime import UserEventHub
from src.core.settings import Settings
from src.runs import engine as engine_mod
from src.runs.admission import Admitted
from src.runs.engine import RunEngine

USER = CurrentUser("u1")


def body(message_id: str = "m1", text: str = "hi", **extra) -> dict:
    return {
        "message": {"id": message_id, "parts": [{"type": "text", "text": text}]},
        **extra,
    }


class Frames:
    """SSE frames of a response, readable in several steps."""

    def __init__(self, response: httpx.Response) -> None:
        self._lines = response.aiter_lines()

    async def read(self, count: int | None = None) -> list[str]:
        frames: list[str] = []
        while count is None or len(frames) < count:
            try:
                line = await anext(self._lines)
            except StopAsyncIteration:
                break
            if line.startswith("data: "):
                frames.append(line[len("data: ") :])
            elif line.startswith("event: "):
                frames.append(line)
        return frames


async def read_frames(response: httpx.Response, count: int | None = None) -> list[str]:
    return await Frames(response).read(count)


class RunsApiCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.gate = asyncio.Event()
        self.hold = False
        self.seen_abort: list[bool] = []

        def source(**kwargs):
            async def gen():
                yield json.dumps({"type": "start", "messageId": "a1"})
                yield json.dumps({"type": "text-delta", "id": "t", "delta": "Hel"})
                if self.hold:
                    abort = kwargs["abort_event"]
                    waiter = asyncio.create_task(self.gate.wait())
                    stopper = asyncio.create_task(abort.wait())
                    await asyncio.wait(
                        {waiter, stopper}, return_when=asyncio.FIRST_COMPLETED
                    )
                    self.seen_abort.append(abort.is_set())
                    waiter.cancel()
                    stopper.cancel()
                yield json.dumps({"type": "text-delta", "id": "t", "delta": "lo"})
                yield json.dumps({"type": "finish", "finishReason": "stop"})
                yield "[DONE]"

            return gen()

        self.queued: dict[str, SimpleNamespace] = {}

        async def get_by_id(msg_id):
            return self.queued.get(msg_id)

        async def enqueue(record):
            if record.id in self.queued:
                return self.queued[record.id], False
            row = SimpleNamespace(
                id=record.id,
                chat_id=record.chat_id,
                user_id=record.user_id,
                run_id=record.run_id,
                queue_mode=record.mode,
                queue_status="queued",
                content=record.content,
            )
            self.queued[record.id] = row
            return row, True

        async def claim_next_queued(chat_id):
            for row in self.queued.values():
                if row.chat_id == chat_id and row.queue_status == "queued":
                    row.queue_status = "starting"
                    return row
            return None

        patches = [
            patch.object(
                engine_mod,
                "admit_run",
                AsyncMock(return_value=Admitted("hi", "openrouter:x", False)),
            ),
            patch.object(RunEngine, "_already_ran", AsyncMock(return_value=False)),
            patch.object(
                engine_mod.ChatRunRepository,
                "get_status",
                AsyncMock(return_value="completed"),
            ),
            patch.object(
                engine_mod.ChatRunRepository,
                "get_waiting_for_chat",
                AsyncMock(return_value=None),
            ),
            patch.object(
                engine_mod.ChatRunRepository,
                "daily_spend_usd",
                AsyncMock(return_value=Decimal("0")),
            ),
            patch.object(
                engine_mod.MessageRepository,
                "get_by_id",
                AsyncMock(side_effect=get_by_id),
            ),
            patch.object(
                engine_mod.MessageRepository,
                "enqueue",
                AsyncMock(side_effect=enqueue),
            ),
            patch.object(
                engine_mod.MessageRepository,
                "claim_next_queued",
                AsyncMock(side_effect=claim_next_queued),
            ),
            patch.object(
                engine_mod,
                "prepare_user_prompt",
                AsyncMock(return_value="hi"),
            ),
            patch.object(engine_mod, "push_reply_ready", AsyncMock()),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

        self.events = UserEventHub()
        self.run_engine = RunEngine(source=source)
        app = create_app(
            Settings(_env_file=None, database_url="postgres://db/app", **S3_SETTINGS, **ADMIN_SETTINGS, **OPENROUTER_SETTINGS, **SECRET_SETTINGS),  # type: ignore[call-arg]
            engine=create_async_engine("sqlite+aiosqlite://"),
            run_engine=self.run_engine,
            events=self.events,
        )
        app.dependency_overrides[require_user] = lambda: USER
        self.app = app
        config = uvicorn.Config(
            app, host="127.0.0.1", port=0, log_level="warning", lifespan="off"
        )
        self.server = uvicorn.Server(config)
        self.server_task = asyncio.create_task(self.server.serve())
        while not self.server.started:
            await asyncio.sleep(0.01)
        port = self.server.servers[0].sockets[0].getsockname()[1]
        self.client = httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}", timeout=5
        )

    async def asyncTearDown(self) -> None:
        self.gate.set()
        await self.client.aclose()
        self.server.should_exit = True
        await self.server_task


class TestSendAndStream(RunsApiCase):
    async def test_streams_the_run_with_the_ui_message_stream_headers(self) -> None:
        async with self.client.stream(
            "POST", "/api/v1/chats/c1/messages", json=body("m1")
        ) as response:
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["x-vercel-ai-ui-message-stream"], "v1")
            self.assertEqual(response.headers["x-stream-id"], "m1")
            self.assertTrue(
                response.headers["content-type"].startswith("text/event-stream")
            )
            self.assertNotIn("x-active-run-id", response.headers)
            frames = await read_frames(response)
        self.assertEqual(
            [json.loads(f)["type"] for f in frames[:-1]],
            ["start", "text-delta", "text-delta", "finish"],
        )
        self.assertEqual(frames[-1], "[DONE]")

    async def test_resubmitted_message_gets_an_empty_stream(self) -> None:
        async with self.client.stream(
            "POST", "/api/v1/chats/c1/messages", json=body("m1")
        ) as response:
            await read_frames(response)
        RunEngine._already_ran.return_value = True  # type: ignore[attr-defined]
        async with self.client.stream(
            "POST", "/api/v1/chats/c1/messages", json=body("m1")
        ) as response:
            frames = await read_frames(response)
            self.assertNotIn("x-stream-id", response.headers)
        self.assertEqual(frames, ["[DONE]"])

    async def test_validation_and_auth_errors_use_the_envelope(self) -> None:
        response = await self.client.post("/api/v1/chats/c1/messages", json={})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "validation_error")

        del self.app.dependency_overrides[require_user]
        for method, path in (
            ("POST", "/api/v1/chats/c1/messages"),
            ("GET", "/api/v1/chats/c1/stream"),
            ("POST", "/api/v1/runs/m1/stop"),
            ("GET", "/api/v1/events"),
        ):
            response = await self.client.request(method, path, json=body())
            self.assertEqual(response.status_code, 401, path)
            self.assertEqual(response.json()["error"]["code"], "unauthorized")

    async def test_no_active_run_gives_an_empty_stream(self) -> None:
        async with self.client.stream("GET", "/api/v1/chats/c1/stream") as response:
            self.assertEqual(response.status_code, 200)
            self.assertEqual(await read_frames(response), ["[DONE]"])


class TestReconnect(RunsApiCase):
    async def test_dropping_the_connection_keeps_the_run_and_reattaches(self) -> None:
        self.hold = True
        async with self.client.stream(
            "POST", "/api/v1/chats/c1/messages", json=body("m1")
        ) as response:
            first = await read_frames(response, 2)
        self.assertEqual(json.loads(first[0])["type"], "start")
        # The client is gone, the run is not.
        self.assertIsNotNone(self.run_engine.active_for_chat("c1", "m1"))

        reader = asyncio.create_task(self._attach("m1"))
        await asyncio.sleep(0.05)
        self.gate.set()
        status, headers, frames = await reader
        self.assertEqual(status, 200)
        self.assertEqual(headers["x-stream-id"], "m1")
        self.assertEqual(
            [json.loads(f)["type"] for f in frames[:-1]],
            ["start", "text-delta", "text-delta", "finish"],
        )
        self.assertEqual(frames[-1], "[DONE]")

    async def _attach(self, run_id: str):
        async with self.client.stream(
            "GET", f"/api/v1/chats/c1/stream?runId={run_id}"
        ) as response:
            return response.status_code, response.headers, await read_frames(response)

    async def test_run_id_must_match_the_active_run(self) -> None:
        self.hold = True
        async with self.client.stream(
            "POST", "/api/v1/chats/c1/messages", json=body("m1")
        ) as response:
            await read_frames(response, 1)
        status, _, frames = await self._attach("other")
        self.assertEqual((status, frames), (200, ["[DONE]"]))

    async def test_message_during_a_run_attaches_to_it(self) -> None:
        self.hold = True
        async with self.client.stream(
            "POST", "/api/v1/chats/c1/messages", json=body("m1")
        ) as first:
            await read_frames(first, 1)
            second = asyncio.create_task(self._send("m2"))
            await asyncio.sleep(0.05)
            self.gate.set()
            status, headers, frames = await second
        self.assertEqual(status, 200)
        self.assertEqual(headers["x-active-run-id"], "m1")
        self.assertEqual(headers["x-stream-id"], "m1")
        self.assertEqual(headers["x-queued-message-id"], "m2")
        self.assertEqual(headers["x-queue-mode"], "steer")
        self.assertEqual(frames[-1], "[DONE]")
        queued_events = [
            json.loads(f)
            for f in frames[:-1]
            if json.loads(f).get("type") == "data-queued-message"
        ]
        self.assertEqual(len(queued_events), 1)
        self.assertEqual(queued_events[0]["data"]["messageId"], "m2")
        self.assertEqual(queued_events[0]["data"]["status"], "queued")

    async def _send(self, message_id: str):
        async with self.client.stream(
            "POST", "/api/v1/chats/c1/messages", json=body(message_id)
        ) as response:
            return response.status_code, response.headers, await read_frames(response)


class TestStop(RunsApiCase):
    async def test_stop_ends_the_run(self) -> None:
        self.hold = True
        async with self.client.stream(
            "POST", "/api/v1/chats/c1/messages", json=body("m1")
        ) as response:
            frames_reader = Frames(response)
            await frames_reader.read(2)
            stop = await self.client.post("/api/v1/runs/m1/stop")
            self.assertEqual(stop.status_code, 200)
            self.assertEqual(stop.json(), {"runId": "m1", "stopped": True})
            frames = await frames_reader.read()
        self.assertEqual(frames[-1], "[DONE]")
        self.assertEqual(self.seen_abort, [True])
        self.assertIsNone(self.run_engine.active_for_chat("c1"))

    async def test_stopping_a_finished_run_is_a_no_op(self) -> None:
        response = await self.client.post("/api/v1/runs/nope/stop")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"runId": "nope", "stopped": False})


class TestEvents(RunsApiCase):
    async def test_streams_the_users_events(self) -> None:
        async with self.client.stream("GET", "/api/v1/events") as response:
            self.assertEqual(response.status_code, 200)
            self.assertTrue(
                response.headers["content-type"].startswith("text/event-stream")
            )
            for _ in range(100):
                if self.events.subscriber_count("u1"):
                    break
                await asyncio.sleep(0.01)
            self.events.publish("someone-else", "chat.updated", {"chatId": "x"})
            self.events.publish("u1", "chat.updated", {"chatId": "c1"})
            frames = await read_frames(response, 2)
        self.assertEqual(frames[0], "event: chat.updated")
        self.assertEqual(json.loads(frames[1]), {"chatId": "c1"})

    async def test_openapi_documents_the_run_endpoints(self) -> None:
        document = (await self.client.get("/api/v1/openapi.json")).json()
        paths = document["paths"]
        self.assertEqual(
            paths["/api/v1/chats/{chat_id}/messages"]["post"]["operationId"],
            "sendMessage",
        )
        self.assertIn("get", paths["/api/v1/chats/{chat_id}/stream"])
        self.assertIn("post", paths["/api/v1/runs/{run_id}/stop"])
        self.assertIn("get", paths["/api/v1/events"])


if __name__ == "__main__":
    unittest.main()
