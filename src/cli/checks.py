"""Dependency and local health probes used by `korgi doctor`."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from alembic.script import ScriptDirectory
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from src.cli.redact import redact_configured_urls, telemetry_config_dict
from src.core.observability import TelemetryStatus
from src.core.openrouter import (
    OpenRouterClient,
    OpenRouterError,
    OpenRouterKeyRejectedError,
)
from src.core.settings import Settings
from src.core.storage.s3 import S3Storage
from src.db.engine import create_engine
from src.db.migrate import alembic_config

CheckStatus = Literal["ok", "fail", "warn", "skipped"]


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: CheckStatus
    summary: str
    details: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "status": self.status,
            "summary": self.summary,
        }
        if self.details is not None:
            payload["details"] = self.details
        return payload


async def check_database(database_url: str, *, timeout: float = 5.0) -> CheckResult:
    try:
        engine = create_engine(database_url, pool_size=1, max_overflow=0)
    except (SQLAlchemyError, ValueError) as exc:
        return CheckResult(
            name="database",
            status="fail",
            summary=f"Invalid database URL: {type(exc).__name__}: {exc}",
        )
    started = time.monotonic()
    try:

        async def _probe() -> tuple[str | None, str | None]:
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
                try:
                    row = (
                        await conn.execute(
                            text("SELECT version_num FROM alembic_version")
                        )
                    ).first()
                    current = str(row[0]) if row else None
                except SQLAlchemyError:
                    current = None
            head = ScriptDirectory.from_config(alembic_config()).get_current_head()
            return current, head

        current, head = await asyncio.wait_for(_probe(), timeout=timeout)
        elapsed_ms = int((time.monotonic() - started) * 1000)
        if current is None:
            return CheckResult(
                name="database",
                status="warn",
                summary=f"Connected ({elapsed_ms} ms), migrations not applied yet (head={head})",
                details={"latencyMs": elapsed_ms, "revision": None, "head": head},
            )
        if head and current != head:
            return CheckResult(
                name="database",
                status="warn",
                summary=f"Connected ({elapsed_ms} ms), schema behind head (current={current}, head={head})",
                details={"latencyMs": elapsed_ms, "revision": current, "head": head},
            )
        return CheckResult(
            name="database",
            status="ok",
            summary=f"Connected ({elapsed_ms} ms, schema {current})",
            details={"latencyMs": elapsed_ms, "revision": current, "head": head},
        )
    except (SQLAlchemyError, OSError, TimeoutError, ValueError, RuntimeError) as exc:
        return CheckResult(
            name="database",
            status="fail",
            summary=f"Unreachable: {type(exc).__name__}: {exc}",
        )
    finally:
        await engine.dispose()


async def check_storage(settings: Settings, *, timeout: float = 4.0) -> CheckResult:
    started = time.monotonic()
    try:
        storage = S3Storage.from_settings(
            settings,
            connect_timeout=timeout,
            read_timeout=timeout,
            max_attempts=1,
        )
        await asyncio.wait_for(storage.check_bucket(), timeout=timeout + 1.0)
        elapsed_ms = int((time.monotonic() - started) * 1000)
        return CheckResult(
            name="storage",
            status="ok",
            summary=f"Bucket '{settings.s3_bucket}' reachable ({elapsed_ms} ms)",
            details={"bucket": settings.s3_bucket, "latencyMs": elapsed_ms},
        )
    except (OSError, TimeoutError, ValueError, RuntimeError) as exc:
        detail = redact_configured_urls(str(exc), settings)
        return CheckResult(
            name="storage",
            status="fail",
            summary=f"Bucket '{settings.s3_bucket}' check failed: {detail}",
        )


async def check_openrouter(
    api_key: str,
    *,
    timeout: float = 5.0,
    attribution_enabled: bool | None = None,
) -> CheckResult:
    started = time.monotonic()
    client = OpenRouterClient(api_key, attribution_enabled=attribution_enabled)
    try:
        await asyncio.wait_for(client.check_key(), timeout=timeout)
        elapsed_ms = int((time.monotonic() - started) * 1000)
        return CheckResult(
            name="openrouter",
            status="ok",
            summary=f"API key valid ({elapsed_ms} ms)",
            details={"latencyMs": elapsed_ms},
        )
    except OpenRouterKeyRejectedError as exc:
        return CheckResult(
            name="openrouter",
            status="fail",
            summary=f"API key rejected: {exc}",
        )
    except (OpenRouterError, TimeoutError) as exc:
        return CheckResult(
            name="openrouter",
            status="fail",
            summary=f"Unreachable: {exc}",
        )
    finally:
        await client.aclose()


async def check_local_server(port: int, *, timeout: float = 2.0) -> CheckResult:
    url = f"http://127.0.0.1:{port}/healthz"
    started = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(url)
        elapsed_ms = int((time.monotonic() - started) * 1000)
        try:
            body = response.json()
        except ValueError:
            body = None
        if response.status_code == 200:
            return CheckResult(
                name="server",
                status="ok",
                summary=f"/healthz healthy on 127.0.0.1:{port} ({elapsed_ms} ms)",
                details=body if isinstance(body, dict) else None,
            )
        return CheckResult(
            name="server",
            status="fail",
            summary=f"/healthz returned HTTP {response.status_code} on 127.0.0.1:{port}",
            details=body if isinstance(body, dict) else None,
        )
    except httpx.ConnectError:
        return CheckResult(
            name="server",
            status="skipped",
            summary=f"Server not listening on 127.0.0.1:{port}",
        )
    except httpx.HTTPError as exc:
        return CheckResult(
            name="server",
            status="warn",
            summary=f"Could not probe {url}: {exc}",
        )


def check_telemetry(status: TelemetryStatus) -> CheckResult:
    if status.sdk_disabled:
        return CheckResult(
            name="telemetry",
            status="ok",
            summary="Disabled (OTEL_SDK_DISABLED=true)",
        )
    if not status.enabled:
        return CheckResult(
            name="telemetry",
            status="ok",
            summary="Disabled (off by default; set OTEL_EXPORTER_OTLP_ENDPOINT to enable)",
        )
    signals = [
        name
        for name, enabled in (
            ("traces", status.traces_enabled),
            ("logs", status.logs_enabled),
        )
        if enabled
    ]
    endpoint = status.traces_endpoint or status.logs_endpoint
    return CheckResult(
        name="telemetry",
        status="ok",
        summary=f"Enabled ({', '.join(signals)} -> {endpoint}, service={status.service_name})",
        details=telemetry_config_dict(status),
    )
