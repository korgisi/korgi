"""HTTP app: error envelope, version check, `/api/v1/server`, OpenAPI, `/healthz`."""

import unittest
from unittest.mock import patch

from auth_fakes import ADMIN_SETTINGS
from fastapi.testclient import TestClient
import httpx
from openrouter_fakes import OPENROUTER_SETTINGS
from secret_fakes import SECRET_SETTINGS
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from storage_fakes import S3_SETTINGS

from src.api.app import create_app
from src.core.openrouter import OpenRouterClient
from src.core.scheduler import Scheduler
from src.core.settings import Settings
from src.runs.engine import RunEngine


def make_settings(**values: object) -> Settings:
    return Settings(
        _env_file=None,
        database_url="postgres://db/app",
        **S3_SETTINGS,
        **ADMIN_SETTINGS,
        **OPENROUTER_SETTINGS,
        **SECRET_SETTINGS,
        **values,
    )  # type: ignore[arg-type]


def make_client(
    settings: Settings | None = None,
    engine: AsyncEngine | None = None,
    **kwargs: object,
) -> TestClient:
    if "openrouter" not in kwargs:
        kwargs["openrouter"] = OpenRouterClient(
            "sk-or-test",
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(200, json={"data": []})
            ),
        )
    app = create_app(
        settings or make_settings(),
        engine=engine or create_async_engine("sqlite+aiosqlite://"),
        **kwargs,  # type: ignore[arg-type]
    )
    return TestClient(app, raise_server_exceptions=False)


class TestErrorEnvelope(unittest.TestCase):
    def test_unknown_route_is_not_found(self) -> None:
        response = make_client().get("/api/v1/nope")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            response.json(), {"error": {"code": "not_found", "message": "Not found"}}
        )

    def test_wrong_method_is_method_not_allowed(self) -> None:
        response = make_client().post("/api/v1/server")
        self.assertEqual(response.status_code, 405)
        self.assertEqual(response.json()["error"]["code"], "method_not_allowed")
        self.assertIn("GET", response.headers["allow"])

    def test_validation_error_lists_the_fields(self) -> None:
        client = make_client()

        @client.app.get("/api/v1/_probe")
        async def probe(limit: int) -> dict:
            return {"limit": limit}

        response = client.get("/api/v1/_probe", params={"limit": "many"})
        self.assertEqual(response.status_code, 400)
        error = response.json()["error"]
        self.assertEqual(error["code"], "validation_error")
        self.assertEqual(error["message"], "Invalid request")
        self.assertEqual(error["details"][0]["path"], "query.limit")
        self.assertIn("integer", error["details"][0]["message"])

    def test_unexpected_exception_is_internal_error(self) -> None:
        client = make_client()

        @client.app.get("/api/v1/_boom")
        async def boom() -> dict:
            raise RuntimeError("secret detail")

        with self.assertLogs("src.api.handlers", level="ERROR"):
            response = client.get("/api/v1/_boom")
        self.assertEqual(response.status_code, 500)
        self.assertEqual(
            response.json(),
            {"error": {"code": "internal_error", "message": "Internal server error"}},
        )


class TestAppVersionCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.client = make_client(make_settings(min_app_version="1.4.0"))

    def test_older_app_gets_426(self) -> None:
        response = self.client.get("/api/v1/server", headers={"X-App-Version": "1.3.9"})
        self.assertEqual(response.status_code, 426)
        self.assertEqual(
            response.json(),
            {
                "error": {
                    "code": "app_outdated",
                    "message": "This version of the app is no longer supported",
                    "details": {"minVersion": "1.4.0"},
                }
            },
        )

    def test_current_missing_or_garbled_header_passes(self) -> None:
        for headers in ({"X-App-Version": "1.4.0"}, {"X-App-Version": "x"}, {}):
            response = self.client.get("/api/v1/server", headers=headers)
            self.assertEqual(response.status_code, 200, headers)

    def test_no_minimum_lets_everything_through(self) -> None:
        client = make_client()
        response = client.get("/api/v1/server", headers={"X-App-Version": "0.0.1"})
        self.assertEqual(response.status_code, 200)

    def test_openapi_is_exempt(self) -> None:
        response = self.client.get(
            "/api/v1/openapi.json", headers={"X-App-Version": "1.0.0"}
        )
        self.assertEqual(response.status_code, 200)


class TestServerInfo(unittest.TestCase):
    def test_returns_public_server_info(self) -> None:
        settings = make_settings(
            server_name="Home",
            min_app_version="1.2",
            push_relay_url="https://push.korgi.si/",
            push_relay_secret="my-server-relay-secret-123",
        )
        with patch("src.api.services.server_info.server_version", return_value="9.9.9"):
            response = make_client(settings).get("/api/v1/server")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(
            {k: v for k, v in body.items() if k != "push"},
            {
                "name": "Home",
                "version": "9.9.9",
                "minAppVersion": "1.2",
                "features": {"push": True, "mcp": True, "mcpApproval": True},
            },
        )
        self.assertEqual(body["push"]["relayUrl"], "https://push.korgi.si")
        self.assertEqual(len(body["push"]["serverId"]), 64)
        self.assertNotIn("my-server-relay-secret-123", response.text)

    def test_push_is_disabled_when_relay_url_is_unset(self) -> None:
        response = make_client().get("/api/v1/server")
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["features"]["push"])
        self.assertIsNone(response.json()["push"])

    def test_min_app_version_is_null_when_unset(self) -> None:
        response = make_client().get("/api/v1/server")
        self.assertIsNone(response.json()["minAppVersion"])


class TestOpenApi(unittest.TestCase):
    def test_document_describes_the_contract(self) -> None:
        response = make_client().get("/api/v1/openapi.json")
        self.assertEqual(response.status_code, 200)
        document = response.json()
        operation = document["paths"]["/api/v1/server"]["get"]
        self.assertEqual(operation["operationId"], "getServer")
        self.assertNotIn("422", operation["responses"])
        self.assertIn("426", operation["responses"])
        schemas = document["components"]["schemas"]
        self.assertIn("ErrorResponse", schemas)
        self.assertNotIn("HTTPValidationError", schemas)
        self.assertNotIn("/healthz", document["paths"])


class TestHealthz(unittest.IsolatedAsyncioTestCase):
    async def test_ok_when_database_and_scheduler_are_up(self) -> None:
        scheduler = Scheduler()
        await scheduler.start()
        try:
            response = make_client(scheduler=scheduler).get("/healthz")
        finally:
            await scheduler.stop()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"status": "ok", "checks": {"database": True, "scheduler": True}},
        )

    async def test_unavailable_when_scheduler_is_not_running(self) -> None:
        response = make_client().get("/healthz")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.json(),
            {"status": "unavailable", "checks": {"database": True, "scheduler": False}},
        )

    async def test_unavailable_when_database_is_down(self) -> None:
        scheduler = Scheduler()
        await scheduler.start()
        unreachable = create_async_engine("sqlite+aiosqlite:////no/such/dir/app.db")
        client = make_client(scheduler=scheduler, engine=unreachable)
        try:
            with self.assertLogs("src.api.services.health", level="ERROR"):
                response = client.get("/healthz")
        finally:
            await scheduler.stop()
        self.assertEqual(response.status_code, 503)
        self.assertFalse(response.json()["checks"]["database"])


class TestLifespan(unittest.TestCase):
    def test_recovers_runs_then_starts_and_stops_in_order(self) -> None:
        events: list[str] = []

        class Recording(Scheduler):
            async def start(self) -> None:
                events.append("scheduler start")
                await super().start()

            async def stop(self) -> None:
                events.append("scheduler stop")
                await super().stop()

        class RecordingEngine(RunEngine):
            async def recover(self) -> list[str]:
                events.append("recover")
                return []

            async def shutdown(self) -> None:
                events.append("shutdown")

        async def on_startup() -> None:
            events.append("startup hook")

        with (
            patch("src.api.app.setup_telemetry"),
            patch("src.api.app.shutdown_telemetry"),
        ):
            with make_client(
                scheduler=Recording(),
                run_engine=RecordingEngine(),
                on_startup=on_startup,
            ) as client:
                self.assertEqual(client.get("/healthz").status_code, 200)
                self.assertEqual(events, ["startup hook", "recover", "scheduler start"])
        self.assertEqual(
            events,
            [
                "startup hook",
                "recover",
                "scheduler start",
                "scheduler stop",
                "shutdown",
            ],
        )


if __name__ == "__main__":
    unittest.main()
