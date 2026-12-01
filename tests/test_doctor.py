"""Tests for `korgi doctor` CLI: secret redaction, health checks, logs, and output."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.cli.checks import CheckResult, check_storage
from src.cli.doctor import run_doctor
from src.cli.main import main as cli_main
from src.cli.redact import (
    REDACTED,
    collect_known_secrets,
    redact_url,
    redacted_config,
    scrub_secrets,
)
from src.core.settings import Settings

SAMPLE_SECRETS = {
    "db_pass": "super-secret-db-pass-999",
    "s3_key": "AKIA-SECRET-ACCESS-KEY-ID",
    "s3_secret": "s3-super-secret-value-xyz",
    "openrouter": "sk-or-v1-very-secret-openrouter-key",
    "secret_key": "0123456789abcdef0123456789abcdef",
    "admin_pw": "correct-horse-battery-staple",
    "push_secret": "push-relay-secret-abcdef123456",
    "otel_headers": "Authorization=Basic%20dXNlcjpzdXBlcnNlY3JldA==",
}


def _make_settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "database_url": f"postgresql://wkuser:{SAMPLE_SECRETS['db_pass']}@db.internal:5432/korgi?sslmode=require",
        "s3_bucket": "korgi-files",
        "s3_access_key_id": SAMPLE_SECRETS["s3_key"],
        "s3_secret_access_key": SAMPLE_SECRETS["s3_secret"],
        "s3_endpoint": "https://s3.example.com",
        "admin_username": "admin",
        "admin_password": SAMPLE_SECRETS["admin_pw"],
        "openrouter_api_key": SAMPLE_SECRETS["openrouter"],
        "secret_key": SAMPLE_SECRETS["secret_key"],
        "push_relay_url": "https://push.korgi.si",
        "push_relay_secret": SAMPLE_SECRETS["push_secret"],
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)  # type: ignore[arg-type]


class RedactionTests(unittest.TestCase):
    def test_redact_url_strips_userinfo_sensitive_query_params_and_paths(self) -> None:
        self.assertEqual(
            redact_url(
                "postgresql://user:s3cr3t@localhost:5434/app?sslmode=require&password=abc",
                preserve_path=True,
            ),
            "postgresql://***@localhost:5434/app?sslmode=require&password=%2A%2A%2A",
        )
        self.assertEqual(
            redact_url("https://relay.example.com/hook/secret-token-123"),
            f"https://relay.example.com/{REDACTED}",
        )
        self.assertEqual(
            redact_url("https://s3.example.com:9000"),
            "https://s3.example.com:9000",
        )

    def test_redacted_config_never_exposes_any_secret(self) -> None:
        settings = _make_settings(
            push_relay_url="https://relay.example.com/hook/relay-path-token-xyz"
        )
        with patch.dict(
            os.environ,
            {
                "OTEL_EXPORTER_OTLP_ENDPOINT": "https://otlp.example.com/otlp",
                "OTEL_EXPORTER_OTLP_HEADERS": SAMPLE_SECRETS["otel_headers"],
            },
            clear=False,
        ):
            config = redacted_config(settings)

        serialized = json.dumps(config)
        for label, secret in SAMPLE_SECRETS.items():
            self.assertNotIn(secret, serialized, f"Leaked {label} in redacted config")
        self.assertNotIn("relay-path-token-xyz", serialized)

        self.assertEqual(config["openrouter_api_key"], REDACTED)
        self.assertEqual(config["secret_key"], REDACTED)
        self.assertEqual(config["admin_password"], REDACTED)
        self.assertEqual(config["s3_access_key_id"], REDACTED)
        self.assertEqual(config["s3_secret_access_key"], REDACTED)
        self.assertEqual(config["push_relay_secret"], REDACTED)
        self.assertEqual(
            config["push_relay_url"], f"https://relay.example.com/{REDACTED}"
        )
        self.assertEqual(config["telemetry"]["headers"], REDACTED)
        self.assertEqual(
            config["database_url"],
            "postgresql://***@db.internal:5432/korgi?sslmode=require",
        )

    def test_scrub_secrets_strips_known_secrets_auth_headers_url_creds_and_oauth_query(
        self,
    ) -> None:
        settings = _make_settings()
        secrets = collect_known_secrets(settings)
        raw = (
            f"key={SAMPLE_SECRETS['openrouter']} "
            "header='Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload' "
            "db=postgresql://alice:hunter2@host:5432/db "
            'req="GET /api/v1/mcp-oauth/callback?code=oauth_code_999&state=csrf_state_888&page=2 HTTP/1.1"'
        )
        cleaned = scrub_secrets(raw, secrets)
        self.assertNotIn(SAMPLE_SECRETS["openrouter"], cleaned)
        self.assertNotIn("eyJhbGciOiJIUzI1NiJ9", cleaned)
        self.assertNotIn("hunter2", cleaned)
        self.assertNotIn("oauth_code_999", cleaned)
        self.assertNotIn("csrf_state_888", cleaned)
        self.assertIn("postgresql://***@host:5432/db", cleaned)
        self.assertIn(f"code={REDACTED}&state={REDACTED}&page=2", cleaned)


class CheckStorageTests(unittest.IsolatedAsyncioTestCase):
    async def test_check_storage_delegates_to_s3_storage(self) -> None:
        settings = _make_settings()
        fake_storage = AsyncMock()
        fake_storage.check_bucket = AsyncMock(return_value=None)
        with patch(
            "src.cli.checks.S3Storage.from_settings", return_value=fake_storage
        ) as from_settings:
            result = await check_storage(settings, timeout=2.5)
        self.assertEqual(result.status, "ok")
        from_settings.assert_called_once_with(
            settings, connect_timeout=2.5, read_timeout=2.5, max_attempts=1
        )
        fake_storage.check_bucket.assert_awaited_once()

    async def test_check_storage_catches_invalid_endpoint_and_redacts_endpoint_path(
        self,
    ) -> None:
        bad_settings = _make_settings(s3_endpoint="s3.example.com")
        result = await check_storage(bad_settings, timeout=1.0)
        self.assertEqual(result.status, "fail")

        path_settings = _make_settings(
            s3_endpoint="https://s3.example.com/secret-path-token"
        )
        fake_storage = AsyncMock()
        fake_storage.check_bucket = AsyncMock(
            side_effect=RuntimeError(
                'Could not connect to the endpoint URL: "https://s3.example.com/secret-path-token/korgi-files"'
            )
        )
        with patch("src.cli.checks.S3Storage.from_settings", return_value=fake_storage):
            failed = await check_storage(path_settings, timeout=1.0)
        self.assertEqual(failed.status, "fail")
        self.assertNotIn("secret-path-token", failed.summary)
        self.assertIn(f"https://s3.example.com/{REDACTED}", failed.summary)


class RunDoctorTests(unittest.IsolatedAsyncioTestCase):
    async def test_healthy_report_includes_version_redacted_config_checks_and_scrubbed_logs(
        self,
    ) -> None:
        settings = _make_settings()
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "server.log"
            log_path.write_text(
                json.dumps(
                    {
                        "timestamp": "2026-12-01T12:00:00.000Z",
                        "level": "INFO",
                        "logger": "src.main",
                        "message": f"started with {SAMPLE_SECRETS['secret_key']}",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            with (
                patch(
                    "src.cli.doctor.check_database",
                    new=AsyncMock(
                        return_value=CheckResult("database", "ok", "Connected (3 ms)")
                    ),
                ),
                patch(
                    "src.cli.doctor.check_storage",
                    new=AsyncMock(
                        return_value=CheckResult("storage", "ok", "Bucket reachable")
                    ),
                ),
                patch(
                    "src.cli.doctor.check_openrouter",
                    new=AsyncMock(
                        return_value=CheckResult("openrouter", "ok", "API key valid")
                    ),
                ),
                patch(
                    "src.cli.doctor.check_local_server",
                    new=AsyncMock(
                        return_value=CheckResult(
                            "server", "skipped", "Server not listening"
                        )
                    ),
                ),
            ):
                report = await run_doctor(
                    log_lines=10, settings=settings, log_file_override=log_path
                )

        self.assertTrue(report.ok)
        text_output = report.to_text()
        json_output = json.dumps(report.to_dict())
        for label, secret in SAMPLE_SECRETS.items():
            self.assertNotIn(secret, text_output, f"Leaked {label} in text output")
            self.assertNotIn(secret, json_output, f"Leaked {label} in JSON output")

        self.assertIn("Korgi doctor (OK)", text_output)
        self.assertIn(report.version, text_output)
        self.assertEqual(len(report.recent_logs), 1)
        self.assertIn(REDACTED, report.recent_logs[0])

    async def test_failed_check_marks_report_not_ok(self) -> None:
        settings = _make_settings()
        with (
            patch(
                "src.cli.doctor.check_database",
                new=AsyncMock(
                    return_value=CheckResult("database", "fail", "Connection refused")
                ),
            ),
            patch(
                "src.cli.doctor.check_storage",
                new=AsyncMock(return_value=CheckResult("storage", "ok", "OK")),
            ),
            patch(
                "src.cli.doctor.check_openrouter",
                new=AsyncMock(return_value=CheckResult("openrouter", "ok", "OK")),
            ),
            patch(
                "src.cli.doctor.check_local_server",
                new=AsyncMock(return_value=CheckResult("server", "skipped", "Off")),
            ),
        ):
            report = await run_doctor(
                log_lines=0, settings=settings, log_file_override=None
            )

        self.assertFalse(report.ok)
        self.assertIn("ISSUES FOUND", report.to_text())

    async def test_invalid_config_does_not_crash_and_reports_errors(self) -> None:
        with (
            patch.dict(os.environ, {}, clear=True),
            patch(
                "src.cli.doctor.Settings",
                side_effect=lambda: Settings(_env_file=None),  # type: ignore[call-arg]
            ),
        ):
            report = await run_doctor(log_lines=0)

        self.assertFalse(report.ok)
        self.assertFalse(report.config["valid"])
        self.assertTrue(report.config["errors"])
        self.assertEqual(report.checks[0].name, "config")
        self.assertEqual(report.checks[0].status, "fail")


class CliEntrypointTests(unittest.TestCase):
    def test_cli_doctor_json_returns_zero_when_healthy(self) -> None:
        settings = _make_settings()
        with (
            patch(
                "src.cli.doctor._load_settings_for_doctor", return_value=(settings, [])
            ),
            patch(
                "src.cli.doctor.check_database",
                new=AsyncMock(return_value=CheckResult("database", "ok", "OK")),
            ),
            patch(
                "src.cli.doctor.check_storage",
                new=AsyncMock(return_value=CheckResult("storage", "ok", "OK")),
            ),
            patch(
                "src.cli.doctor.check_openrouter",
                new=AsyncMock(return_value=CheckResult("openrouter", "ok", "OK")),
            ),
            patch(
                "src.cli.doctor.check_local_server",
                new=AsyncMock(return_value=CheckResult("server", "ok", "OK")),
            ),
        ):
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = cli_main(["doctor", "--json", "--logs", "0"])

        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["recentLogs"], [])


if __name__ == "__main__":
    unittest.main()
