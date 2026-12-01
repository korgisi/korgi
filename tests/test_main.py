"""Startup checks for settings and the OpenRouter key."""

from __future__ import annotations

import os
import unittest
from unittest.mock import AsyncMock, patch

from src.core.openrouter import OpenRouterError, OpenRouterKeyRejectedError
from src.core.settings import Settings
from src.main import load_settings, verify_openrouter_key

BASE_ENV = {
    "DATABASE_URL": "postgres://db/app",
    "S3_BUCKET": "test-bucket",
    "S3_ACCESS_KEY_ID": "test-key",
    "S3_SECRET_ACCESS_KEY": "test-secret",
    "ADMIN_USERNAME": "admin",
    "ADMIN_PASSWORD": "correct horse battery",
    "OPENROUTER_API_KEY": "sk-or-test",
    "SECRET_KEY": "test-secret-key-0123456789abcdef",
}


class TestLoadSettingsStartup(unittest.TestCase):
    def _load_with_env(self, env: dict[str, str]) -> Settings:
        with (
            patch.dict(os.environ, env, clear=True),
            patch("src.main.Settings", lambda: Settings(_env_file=None)),  # type: ignore[call-arg]
        ):
            return load_settings()

    def test_valid_env_loads_settings(self) -> None:
        settings = self._load_with_env(BASE_ENV)
        self.assertEqual(settings.secret_key.get_secret_value(), BASE_ENV["SECRET_KEY"])

    def test_missing_secret_key_exits_clearly(self) -> None:
        env = {k: v for k, v in BASE_ENV.items() if k != "SECRET_KEY"}
        with self.assertRaises(SystemExit) as caught:
            self._load_with_env(env)
        message = str(caught.exception)
        self.assertIn("Invalid configuration:", message)
        self.assertIn("SECRET_KEY", message)

    def test_invalid_secret_key_exits_clearly(self) -> None:
        for bad in ("", "   ", "too-short"):
            env = {**BASE_ENV, "SECRET_KEY": bad}
            with self.assertRaises(SystemExit) as caught:
                self._load_with_env(env)
            message = str(caught.exception)
            self.assertIn("Invalid configuration:", message)
            self.assertIn("SECRET_KEY", message)


class TestVerifyOpenRouterKey(unittest.TestCase):
    def check(self, **mock: object) -> None:
        with (
            patch("src.main.OpenRouterClient.check_key", new=AsyncMock(**mock)),
            patch("src.main.OpenRouterClient.aclose", new=AsyncMock()),
        ):
            verify_openrouter_key("sk-or-test")

    def test_a_valid_key_passes(self) -> None:
        self.check(return_value=None)

    def test_a_rejected_key_stops_the_server_naming_the_variable(self) -> None:
        with self.assertRaises(SystemExit) as caught:
            self.check(side_effect=OpenRouterKeyRejectedError("rejected"))
        self.assertIn("OPENROUTER_API_KEY", str(caught.exception))

    def test_an_unreachable_openrouter_does_not_stop_the_server(self) -> None:
        with self.assertLogs("src.main", level="WARNING"):
            self.check(side_effect=OpenRouterError("unreachable"))


if __name__ == "__main__":
    unittest.main()
