"""`korgi doctor`: version, redacted config, health checks, and recent logs
for self-hoster troubleshooting and bug reports."""

from __future__ import annotations

import asyncio
import json
import os
import platform
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.cli.checks import (
    CheckResult,
    check_database,
    check_local_server,
    check_openrouter,
    check_storage,
    check_telemetry,
)
from src.cli.redact import (
    collect_known_secrets,
    redacted_config,
    scrub_secrets,
    telemetry_config_dict,
)
from src.core.logging import read_recent_logs, resolve_log_file
from src.core.observability import resolve_telemetry_status
from src.core.settings import Settings
from src.core.version import server_version

DEFAULT_RECENT_LOG_LINES = 50


@dataclass(frozen=True)
class DoctorReport:
    version: str
    python: str
    platform: str
    timestamp: str
    config: dict[str, Any]
    checks: list[CheckResult]
    log_file: str | None
    recent_logs: list[str]

    @property
    def ok(self) -> bool:
        return all(check.status != "fail" for check in self.checks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "version": self.version,
            "python": self.python,
            "platform": self.platform,
            "timestamp": self.timestamp,
            "config": self.config,
            "checks": [check.to_dict() for check in self.checks],
            "logFile": self.log_file,
            "recentLogs": self.recent_logs,
        }

    def to_text(self) -> str:
        status_markers = {
            "ok": "OK  ",
            "fail": "FAIL",
            "warn": "WARN",
            "skipped": "SKIP",
        }
        lines = [
            f"Korgi doctor ({'OK' if self.ok else 'ISSUES FOUND'})",
            f"  version:   {self.version}",
            f"  python:    {self.python}",
            f"  platform:  {self.platform}",
            f"  timestamp: {self.timestamp}",
            "",
            "Health checks:",
        ]
        for check in self.checks:
            marker = status_markers[check.status]
            lines.append(f"  [{marker}] {check.name}: {check.summary}")

        lines.extend(["", "Configuration (secrets removed):"])
        if self.config.get("valid") is False:
            lines.append("  status: invalid")
            for error in self.config.get("errors", []):
                lines.append(f"  - {error}")
        else:
            for key, value in self.config.items():
                if isinstance(value, dict):
                    lines.append(f"  {key}: {json.dumps(value, default=str)}")
                else:
                    lines.append(f"  {key}: {value}")

        lines.extend(["", f"Recent logs ({self.log_file or 'file logging disabled'}):"])
        if not self.recent_logs:
            lines.append("  (no recent logs found)")
        else:
            for entry in self.recent_logs:
                lines.append(f"  {entry}")

        return "\n".join(lines)


def _load_settings_for_doctor() -> tuple[Settings | None, list[str]]:
    try:
        return Settings(), []  # type: ignore[call-arg]
    except ValidationError as error:
        issues = [
            f"{'.'.join(str(part) for part in issue['loc']).upper() or 'SETTINGS'}: {issue['msg']}"
            for issue in error.errors()
        ]
        return None, issues


async def run_doctor(
    *,
    log_lines: int = DEFAULT_RECENT_LOG_LINES,
    settings: Settings | None = None,
    log_file_override: Path | None = None,
) -> DoctorReport:
    """Run configuration, dependency, and local health checks and build a report."""
    telemetry = resolve_telemetry_status()
    config_errors: list[str] = []
    if settings is None:
        settings, config_errors = _load_settings_for_doctor()

    secrets = collect_known_secrets(settings)
    checks: list[CheckResult] = []

    if settings is None:
        checks.append(
            CheckResult(
                name="config",
                status="fail",
                summary=f"{len(config_errors)} invalid or missing setting(s)",
                details={"errors": config_errors},
            )
        )
        config_view: dict[str, Any] = {
            "valid": False,
            "errors": config_errors,
            "telemetry": telemetry_config_dict(telemetry),
        }
        resolved_log_file = (
            log_file_override
            if log_file_override is not None
            else resolve_log_file(os.getenv("LOG_FILE"))
        )
        # Still probe database if DATABASE_URL is present in the environment.
        db_url = os.getenv("DATABASE_URL", "").strip()
        if db_url:
            db_check = await check_database(db_url)
            checks.append(
                CheckResult(
                    name=db_check.name,
                    status=db_check.status,
                    summary=scrub_secrets(db_check.summary, secrets),
                    details=db_check.details,
                )
            )
    else:
        checks.append(
            CheckResult(
                name="config",
                status="ok",
                summary="All required settings valid",
            )
        )
        config_view = redacted_config(settings, telemetry)
        resolved_log_file = (
            log_file_override
            if log_file_override is not None
            else resolve_log_file(settings.log_file)
        )
        db_check, storage_check, openrouter_check, server_check = await asyncio.gather(
            check_database(settings.database_url),
            check_storage(settings),
            check_openrouter(
                settings.openrouter_api_key.get_secret_value(),
                attribution_enabled=settings.openrouter_attribution_enabled,
            ),
            check_local_server(settings.port),
        )
        for item in (db_check, storage_check, openrouter_check, server_check):
            checks.append(
                CheckResult(
                    name=item.name,
                    status=item.status,
                    summary=scrub_secrets(item.summary, secrets, settings),
                    details=item.details,
                )
            )

    checks.append(check_telemetry(telemetry))

    raw_logs = read_recent_logs(resolved_log_file, limit=log_lines)
    scrubbed_logs = [scrub_secrets(line, secrets, settings) for line in raw_logs]

    timestamp = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    return DoctorReport(
        version=server_version(),
        python=platform.python_version(),
        platform=platform.platform(),
        timestamp=timestamp,
        config=config_view,
        checks=checks,
        log_file=str(resolved_log_file) if resolved_log_file is not None else None,
        recent_logs=scrubbed_logs,
    )
