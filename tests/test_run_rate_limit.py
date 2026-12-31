from __future__ import annotations

import asyncio
import json
import unittest
from decimal import Decimal
from unittest.mock import AsyncMock, patch

import httpx
from auth_fakes import ADMIN_SETTINGS
from openrouter_fakes import OPENROUTER_SETTINGS
from secret_fakes import SECRET_SETTINGS
from sqlalchemy.ext.asyncio import create_async_engine
from storage_fakes import S3_SETTINGS

from src.api.app import create_app
from src.api.dependencies import CurrentUser, require_user
from src.api.services import runs as runs_service_mod
from src.core.realtime import UserEventHub
from src.core.run_rate_limit import (
    RunRateLimiter,
    clear_deleted_daily_spend,
    deleted_daily_spend,
    record_deleted_daily_spend,
)
from src.core.settings import Settings
from src.runs import engine as engine_mod
from src.runs.admission import Admitted
from src.runs.engine import RunEngine

USER = CurrentUser("u1")


def _send_body(message_id: str, text: str = "hi") -> dict:
    return {
        "message": {"id": message_id, "parts": [{"type": "text", "text": text}]},
    }


class TestRunRateLimiter(unittest.TestCase):
    def test_sliding_window_allows_up_to_limit_then_recovers(self) -> None:
        now = 100.0
        limiter = RunRateLimiter(max_per_minute=2, window_seconds=60.0, clock=lambda: now)

        self.assertEqual(limiter.check_and_record("u1"), 0)
        now = 110.0
        self.assertEqual(limiter.check_and_record("u1"), 0)
        now = 120.0
        retry = limiter.check_and_record("u1")
        self.assertEqual(retry, 40)

        # After the first hit expires, one new hit is allowed.
        now = 160.0
        self.assertEqual(limiter.check_and_record("u1"), 0)
        # Second hit (at t=110) is still in window, so another is blocked for 10s.
        self.assertEqual(limiter.check_and_record("u1"), 10)

    def test_zero_disables_rate_limiter(self) -> None:
        limiter = RunRateLimiter(max_per_minute=0)
        for _ in range(5):
            self.assertEqual(limiter.check_and_record("u1"), 0)


class TestRunsSendLimits(unittest.IsolatedAsyncioTestCase):
    def _build_app(
        self,
        *,
        rate_limit: int = 30,
        max_concurrent: int = 5,
        daily_spend_limit: Decimal = Decimal("25.00"),
        hold_event: asyncio.Event | None = None,
    ):
        def source(**kwargs):
            async def gen():
                yield json.dumps({"type": "start", "messageId": "a1"})
                if hold_event is not None:
                    abort = kwargs["abort_event"]
                    waiter = asyncio.create_task(hold_event.wait())
                    stopper = asyncio.create_task(abort.wait())
                    await asyncio.wait(
                        {waiter, stopper}, return_when=asyncio.FIRST_COMPLETED
                    )
                    waiter.cancel()
                    stopper.cancel()
                yield json.dumps({"type": "finish", "finishReason": "stop"})
                yield "[DONE]"

            return gen()

        engine = RunEngine(source=source, max_concurrent_runs=max_concurrent)
        settings = Settings(
            _env_file=None,
            database_url="postgres://db/app",
            run_rate_limit_per_minute=rate_limit,
            max_concurrent_runs=max_concurrent,
            daily_spend_limit_usd=daily_spend_limit,
            **S3_SETTINGS,
            **ADMIN_SETTINGS,
            **OPENROUTER_SETTINGS,
            **SECRET_SETTINGS,
        )  # type: ignore[call-arg]
        app = create_app(
            settings,
            engine=create_async_engine("sqlite+aiosqlite://"),
            run_engine=engine,
            events=UserEventHub(),
        )
        app.dependency_overrides[require_user] = lambda: USER
        return app, engine

    async def test_per_minute_rate_limit_returns_429_with_retry_after(self) -> None:
        app, engine = self._build_app(rate_limit=2)
        with (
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
                runs_service_mod.ChatRunRepository,
                "daily_spend_usd",
                AsyncMock(return_value=Decimal("0")),
            ),
            patch.object(
                runs_service_mod.MessageRepository,
                "get_by_id",
                AsyncMock(return_value=None),
            ),
            patch.object(engine_mod, "push_reply_ready", AsyncMock()),
        ):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                r1 = await client.post("/api/v1/chats/c1/messages", json=_send_body("m1"))
                r2 = await client.post("/api/v1/chats/c2/messages", json=_send_body("m2"))
                r3 = await client.post("/api/v1/chats/c3/messages", json=_send_body("m3"))
            await engine.shutdown()

        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r3.status_code, 429)
        self.assertEqual(r3.json()["error"]["code"], "rate_limited")
        self.assertGreaterEqual(int(r3.headers["retry-after"]), 1)

    async def test_daily_spend_limit_returns_429(self) -> None:
        app, engine = self._build_app(daily_spend_limit=Decimal("10.00"))
        with (
            patch.object(
                runs_service_mod.MessageRepository,
                "get_by_id",
                AsyncMock(return_value=None),
            ),
            patch.object(
                runs_service_mod.ChatRunRepository,
                "daily_spend_usd",
                AsyncMock(return_value=Decimal("10.00")),
            ),
        ):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                response = await client.post(
                    "/api/v1/chats/c1/messages", json=_send_body("m1")
                )
            await engine.shutdown()

        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.json()["error"]["code"], "rate_limited")
        self.assertIn("Daily spend limit", response.json()["error"]["message"])

    async def test_completed_duplicate_returns_empty_stream_even_when_limits_exhausted(
        self,
    ) -> None:
        from types import SimpleNamespace

        app, engine = self._build_app(
            rate_limit=1, daily_spend_limit=Decimal("0.01")
        )
        # Exhaust rate limiter up front.
        app.state.run_rate_limiter.check_and_record(USER.id)
        completed_row = SimpleNamespace(id="m-done", queue_status=None)
        with (
            patch.object(
                runs_service_mod.MessageRepository,
                "get_by_id",
                AsyncMock(return_value=completed_row),
            ),
            patch.object(
                runs_service_mod.ChatRunRepository,
                "daily_spend_usd",
                AsyncMock(return_value=Decimal("99.00")),
            ),
        ):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                response = await client.post(
                    "/api/v1/chats/c1/messages", json=_send_body("m-done")
                )
            await engine.shutdown()

        self.assertEqual(response.status_code, 200)
        self.assertIn("data: [DONE]", response.text)

    def test_deleted_daily_spend_ledger_tracks_and_prunes_by_day(self) -> None:
        from datetime import date

        clear_deleted_daily_spend()
        self.addCleanup(clear_deleted_daily_spend)
        d1 = date(2026, 12, 30)
        d2 = date(2026, 12, 31)
        record_deleted_daily_spend("u1", d1, Decimal("4.50"))
        self.assertEqual(deleted_daily_spend("u1", d1), Decimal("4.50"))
        record_deleted_daily_spend("u1", d2, Decimal("2.25"))
        self.assertEqual(deleted_daily_spend("u1", d1), Decimal("0"))
        self.assertEqual(deleted_daily_spend("u1", d2), Decimal("2.25"))

    async def test_concurrency_cap_blocks_extra_chat_but_allows_reconnect(self) -> None:
        from src.api.schemas.runs import SendMessageRequest
        from src.api.services.runs import RunsService
        from src.runs.models import RunJob

        gate = asyncio.Event()
        app, engine = self._build_app(max_concurrent=1, hold_event=gate)
        with (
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
                runs_service_mod.ChatRunRepository,
                "daily_spend_usd",
                AsyncMock(return_value=Decimal("0")),
            ),
            patch.object(
                runs_service_mod.MessageRepository,
                "get_by_id",
                AsyncMock(return_value=None),
            ),
            patch.object(engine_mod, "push_reply_ready", AsyncMock()),
        ):
            started = await engine.start(
                RunJob(
                    id="m1",
                    chat_id="c1",
                    user_id=USER.id,
                    messages=[_send_body("m1")["message"]],
                )
            )
            self.assertEqual(started.kind, "started")
            await asyncio.sleep(0)

            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                # A second chat hits the concurrency cap (429).
                blocked = await client.post(
                    "/api/v1/chats/c2/messages", json=_send_body("m2")
                )
            self.assertEqual(blocked.status_code, 429)
            self.assertEqual(blocked.json()["error"]["code"], "rate_limited")

            # Reconnecting to the same active run id still succeeds even at the cap.
            service = RunsService(
                engine, app.state.settings, app.state.run_rate_limiter
            )
            reconnect = await service.send(
                "c1",
                USER.id,
                SendMessageRequest.model_validate(_send_body("m1")),
                None,
            )
            self.assertEqual(reconnect.run_id, "m1")

            gate.set()
            await engine.shutdown()
