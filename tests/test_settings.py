"""Settings validation at startup."""

from decimal import Decimal
import os
import unittest
from unittest.mock import patch

from auth_fakes import ADMIN_SETTINGS
from openrouter_fakes import OPENROUTER_SETTINGS
from pydantic import ValidationError
from secret_fakes import SECRET_SETTINGS
from storage_fakes import S3_SETTINGS

from src.core.chat_model import DEFAULT_CHAT_MODEL_ID, DEFAULT_SMALL_MODEL_ID
from src.core.config import resolve_database_url
from src.core.run_limits import (
    DEFAULT_CHILD_MAX_COST_USD,
    DEFAULT_CHILD_MAX_STEPS,
    DEFAULT_CHILD_TIMEOUT_SECONDS,
    DEFAULT_COMPACTION_MAX_CONTEXT_TOKENS,
    DEFAULT_MAX_COST_USD,
    DEFAULT_MAX_STEPS,
    DEFAULT_PRUNE_PROTECT_TOKENS,
    DEFAULT_TIMEOUT_SECONDS,
    DEFAULT_TOOL_OUTPUT_MAX_CHARS,
)
from src.core.settings import Settings

ARGON2_HASH = "$argon2id$v=19$m=65536,t=3,p=4$c2FsdHNhbHQ$aGFzaGhhc2hoYXNo"


def make(**values: object) -> Settings:
    return Settings(
        _env_file=None,
        **{
            **S3_SETTINGS,
            **ADMIN_SETTINGS,
            **OPENROUTER_SETTINGS,
            **SECRET_SETTINGS,
            **values,
        },
    )  # type: ignore[arg-type]


class TestSettings(unittest.TestCase):
    def test_defaults(self) -> None:
        settings = make(database_url="postgres://db/app")
        self.assertEqual(settings.server_name, "Korgi")
        self.assertEqual(settings.port, 8080)
        self.assertEqual(settings.log_level, "info")
        self.assertEqual(settings.openrouter_reasoning_effort, "medium")
        self.assertIsNone(settings.min_app_version)

    def test_openrouter_reasoning_effort_validation(self) -> None:
        self.assertEqual(
            make(
                database_url="postgres://db/app", openrouter_reasoning_effort="  HIGH "
            ).openrouter_reasoning_effort,
            "high",
        )
        self.assertEqual(
            make(
                database_url="postgres://db/app", openrouter_reasoning_effort="   "
            ).openrouter_reasoning_effort,
            "medium",
        )
        with self.assertRaises(ValidationError):
            make(database_url="postgres://db/app", openrouter_reasoning_effort="turbo")

    def test_database_url_is_required(self) -> None:
        with (
            patch.dict(os.environ, clear=False),
            self.assertRaises(ValidationError) as caught,
        ):
            for key in (
                "DATABASE_URL",
                "POSTGRES_HOST",
                "POSTGRES_USER",
                "POSTGRES_PASSWORD",
                "POSTGRES_DB",
            ):
                os.environ.pop(key, None)
            make()
        self.assertEqual(caught.exception.errors()[0]["loc"], ("database_url",))

    def test_database_url_built_from_postgres_parts_encodes_reserved_chars(
        self,
    ) -> None:
        from psycopg.conninfo import conninfo_to_dict
        from sqlalchemy.engine import make_url

        from src.db.engine import to_async_url

        raw_password = "kx@jj5/g?a#b:c%20d"
        with patch.dict(os.environ, clear=False):
            os.environ.pop("DATABASE_URL", None)
            settings = make(
                postgres_host="db",
                postgres_port=5432,
                postgres_user="korgi",
                postgres_password=raw_password,
                postgres_db="korgi",
            )

        self.assertNotIn(raw_password, repr(settings))
        self.assertEqual(
            make_url(to_async_url(settings.database_url)).password, raw_password
        )
        self.assertEqual(make_url(to_async_url(settings.database_url)).host, "db")
        self.assertEqual(
            conninfo_to_dict(settings.database_url)["password"], raw_password
        )
        self.assertEqual(
            resolve_database_url(
                {
                    "POSTGRES_HOST": "db",
                    "POSTGRES_PORT": "5432",
                    "POSTGRES_USER": "korgi",
                    "POSTGRES_PASSWORD": raw_password,
                    "POSTGRES_DB": "korgi",
                }
            ),
            settings.database_url,
        )

    def test_explicit_database_url_overrides_postgres_parts(self) -> None:
        settings = make(
            database_url="postgresql://explicit:plain-secret-pass@external:5432/prod",
            postgres_host="db",
            postgres_user="korgi",
            postgres_password="ignored",
            postgres_db="korgi",
        )
        self.assertEqual(
            settings.database_url,
            "postgresql://explicit:plain-secret-pass@external:5432/prod",
        )
        self.assertNotIn("plain-secret-pass", repr(settings))

    def test_plain_postgres_password_is_hidden_from_repr(self) -> None:
        raw_password = "plain-secret-password"
        with patch.dict(os.environ, clear=False):
            os.environ.pop("DATABASE_URL", None)
            settings = make(
                postgres_host="db",
                postgres_port=5432,
                postgres_user="korgi",
                postgres_password=raw_password,
                postgres_db="korgi",
            )
        self.assertIn(raw_password, settings.database_url)
        self.assertNotIn(raw_password, repr(settings))

    def test_storage_defaults(self) -> None:
        with patch.dict(os.environ, clear=False):
            for name in (
                "S3_REGION",
                "S3_ENDPOINT",
                "S3_PUBLIC_ENDPOINT",
                "S3_FORCE_PATH_STYLE",
            ):
                os.environ.pop(name, None)
            settings = make(database_url="x")
        self.assertEqual(settings.s3_region, "us-east-1")
        self.assertIsNone(settings.s3_endpoint)
        self.assertIsNone(settings.s3_public_endpoint)
        self.assertFalse(settings.s3_force_path_style)

    def test_bucket_and_credentials_are_required(self) -> None:
        for name in S3_SETTINGS:
            values = {k: v for k, v in S3_SETTINGS.items() if k != name}
            with (
                patch.dict(os.environ, clear=False),
                self.assertRaises(ValidationError) as caught,
            ):
                for key in S3_SETTINGS:
                    os.environ.pop(key.upper(), None)
                Settings(
                    _env_file=None,
                    database_url="x",
                    **ADMIN_SETTINGS,
                    **OPENROUTER_SETTINGS,
                    **SECRET_SETTINGS,
                    **values,
                )  # type: ignore[arg-type]
            self.assertEqual(caught.exception.errors()[0]["loc"], (name,))

    def test_admin_username_is_required(self) -> None:
        with (
            patch.dict(os.environ, clear=False),
            self.assertRaises(ValidationError) as caught,
        ):
            os.environ.pop("ADMIN_USERNAME", None)
            Settings(
                _env_file=None,
                database_url="x",
                admin_password="secret-1",
                **S3_SETTINGS,
                **OPENROUTER_SETTINGS,
                **SECRET_SETTINGS,
            )  # type: ignore[call-arg]
        self.assertEqual(caught.exception.errors()[0]["loc"], ("admin_username",))

    def test_exactly_one_admin_credential(self) -> None:
        with patch.dict(os.environ, clear=False):
            os.environ.pop("ADMIN_PASSWORD", None)
            os.environ.pop("ADMIN_PASSWORD_HASH", None)
            base = {
                "_env_file": None,
                "database_url": "x",
                "admin_username": "a",
                **S3_SETTINGS,
                **OPENROUTER_SETTINGS,
                **SECRET_SETTINGS,
            }
            with self.assertRaises(ValidationError):
                Settings(**base)  # type: ignore[arg-type]
            with self.assertRaises(ValidationError):
                Settings(**base, admin_password="p", admin_password_hash=ARGON2_HASH)  # type: ignore[arg-type]
            only_hash = Settings(**base, admin_password_hash=ARGON2_HASH)  # type: ignore[arg-type]
            blank_password = Settings(  # type: ignore[arg-type]
                **base, admin_password=" ", admin_password_hash=ARGON2_HASH
            )
        self.assertIsNone(only_hash.admin_password)
        self.assertIsNone(blank_password.admin_password)

    def test_admin_password_hash_must_be_argon2(self) -> None:
        with patch.dict(os.environ, clear=False):
            os.environ.pop("ADMIN_PASSWORD", None)
            with self.assertRaises(ValidationError):
                Settings(  # type: ignore[call-arg]
                    _env_file=None,
                    database_url="x",
                    admin_username="a",
                    admin_password_hash="plain",
                    **S3_SETTINGS,
                    **OPENROUTER_SETTINGS,
                    **SECRET_SETTINGS,
                )

    def test_models_default(self) -> None:
        settings = make(database_url="x")
        self.assertEqual(settings.default_model, DEFAULT_CHAT_MODEL_ID)
        self.assertEqual(settings.small_model, DEFAULT_SMALL_MODEL_ID)

    def test_models_can_be_set(self) -> None:
        settings = make(
            database_url="x", default_model=" ~openai/gpt ", small_model="~google/mini"
        )
        self.assertEqual(settings.default_model, "~openai/gpt")
        self.assertEqual(settings.small_model, "~google/mini")

    def test_blank_models_mean_the_defaults(self) -> None:
        settings = make(database_url="x", default_model=" ", small_model="")
        self.assertEqual(settings.default_model, DEFAULT_CHAT_MODEL_ID)
        self.assertEqual(settings.small_model, DEFAULT_SMALL_MODEL_ID)

    def test_openrouter_api_key_is_required(self) -> None:
        for value in (None, "", "  "):
            with (
                patch.dict(os.environ, clear=False),
                self.assertRaises(ValidationError) as caught,
            ):
                os.environ.pop("OPENROUTER_API_KEY", None)
                values = {**S3_SETTINGS, **ADMIN_SETTINGS, **SECRET_SETTINGS}
                if value is not None:
                    values["openrouter_api_key"] = value
                Settings(_env_file=None, database_url="x", **values)  # type: ignore[arg-type]
            self.assertEqual(
                caught.exception.errors()[0]["loc"], ("openrouter_api_key",)
            )

    def test_openrouter_api_key_is_trimmed_and_hidden(self) -> None:
        settings = make(database_url="x", openrouter_api_key=" sk-or-abc \n")
        self.assertEqual(settings.openrouter_api_key.get_secret_value(), "sk-or-abc")
        self.assertNotIn("sk-or-abc", repr(settings))

    def test_openrouter_attribution_enabled_defaults_true_and_can_opt_out(self) -> None:
        with patch.dict(os.environ, clear=False):
            os.environ.pop("OPENROUTER_ATTRIBUTION_ENABLED", None)
            self.assertTrue(make(database_url="x").openrouter_attribution_enabled)
        self.assertTrue(
            make(
                database_url="x", openrouter_attribution_enabled="  "
            ).openrouter_attribution_enabled
        )
        self.assertFalse(
            make(
                database_url="x", openrouter_attribution_enabled="false"
            ).openrouter_attribution_enabled
        )

    def test_secret_key_is_required_and_validated(self) -> None:
        for bad in (None, "", "   ", "too-short", "a" * 31, "a" * 20 + "\n" + "b" * 20):
            with (
                patch.dict(os.environ, clear=False),
                self.assertRaises(ValidationError) as caught,
            ):
                os.environ.pop("SECRET_KEY", None)
                values = {**S3_SETTINGS, **ADMIN_SETTINGS, **OPENROUTER_SETTINGS}
                if bad is not None:
                    values["secret_key"] = bad
                Settings(_env_file=None, database_url="x", **values)  # type: ignore[arg-type]
            self.assertEqual(caught.exception.errors()[0]["loc"], ("secret_key",))

    def test_secret_key_is_trimmed_and_hidden(self) -> None:
        raw = "0123456789abcdef0123456789abcdef"
        settings = make(database_url="x", secret_key=f" {raw} \n")
        self.assertEqual(settings.secret_key.get_secret_value(), raw)
        self.assertNotIn(raw, repr(settings))

    def test_blank_endpoint_means_aws(self) -> None:
        self.assertIsNone(make(database_url="x", s3_endpoint="  ").s3_endpoint)
        self.assertEqual(
            make(database_url="x", s3_endpoint=" http://minio:9000 ").s3_endpoint,
            "http://minio:9000",
        )
        self.assertIsNone(
            make(database_url="x", s3_public_endpoint="  ").s3_public_endpoint
        )
        self.assertEqual(
            make(
                database_url="x", s3_public_endpoint=" https://s3.example.com "
            ).s3_public_endpoint,
            "https://s3.example.com",
        )

    def test_min_app_version_must_be_a_version(self) -> None:
        with self.assertRaises(ValidationError):
            make(database_url="x", min_app_version="soon")
        self.assertEqual(
            make(database_url="x", min_app_version=" 1.4 ").min_app_version, "1.4"
        )
        self.assertIsNone(make(database_url="x", min_app_version="").min_app_version)

    def test_port_and_log_level(self) -> None:
        with self.assertRaises(ValidationError):
            make(database_url="x", port=70000)
        with self.assertRaises(ValidationError):
            make(database_url="x", log_level="loud")
        self.assertEqual(make(database_url="x", log_level="DEBUG").log_level, "debug")

    def test_run_limits_defaults_and_overrides(self) -> None:
        defaults = make(database_url="x")
        self.assertEqual(defaults.run_limits.max_steps, DEFAULT_MAX_STEPS)
        self.assertEqual(defaults.run_limits.max_cost_usd, DEFAULT_MAX_COST_USD)
        self.assertEqual(defaults.run_limits.timeout_seconds, DEFAULT_TIMEOUT_SECONDS)

        blank = make(
            database_url="x",
            run_max_steps=" ",
            run_max_cost_usd="  ",
            run_timeout_seconds="",
        )
        self.assertEqual(blank.run_limits, defaults.run_limits)

        custom = make(
            database_url="x",
            run_max_steps="12",
            run_max_cost_usd="0.75",
            run_timeout_seconds="90",
        )
        self.assertEqual(custom.run_limits.max_steps, 12)
        self.assertEqual(custom.run_limits.max_cost_usd, Decimal("0.75"))
        self.assertEqual(custom.run_limits.timeout_seconds, 90.0)

        for bad in (
            {"run_max_steps": 0},
            {"run_max_cost_usd": 0},
            {"run_timeout_seconds": 0},
        ):
            with self.assertRaises(ValidationError):
                make(database_url="x", **bad)

    def test_child_run_limits_defaults_and_overrides(self) -> None:
        defaults = make(database_url="x")
        self.assertEqual(defaults.child_run_limits.max_steps, DEFAULT_CHILD_MAX_STEPS)
        self.assertEqual(
            defaults.child_run_limits.max_cost_usd, DEFAULT_CHILD_MAX_COST_USD
        )
        self.assertEqual(
            defaults.child_run_limits.timeout_seconds, DEFAULT_CHILD_TIMEOUT_SECONDS
        )

        blank = make(
            database_url="x",
            child_run_max_steps=" ",
            child_run_max_cost_usd="  ",
            child_run_timeout_seconds="",
        )
        self.assertEqual(blank.child_run_limits, defaults.child_run_limits)

        custom = make(
            database_url="x",
            child_run_max_steps="6",
            child_run_max_cost_usd="0.25",
            child_run_timeout_seconds="45",
        )
        self.assertEqual(custom.child_run_limits.max_steps, 6)
        self.assertEqual(custom.child_run_limits.max_cost_usd, Decimal("0.25"))
        self.assertEqual(custom.child_run_limits.timeout_seconds, 45.0)

        for bad in (
            {"child_run_max_steps": 0},
            {"child_run_max_cost_usd": 0},
            {"child_run_timeout_seconds": 0},
        ):
            with self.assertRaises(ValidationError):
                make(database_url="x", **bad)

    def test_openrouter_provider_sort_setting(self) -> None:
        self.assertEqual(make(database_url="x").openrouter_provider_sort, "latency")
        self.assertEqual(
            make(database_url="x", openrouter_provider_sort="  ").openrouter_provider_sort,
            "latency",
        )
        for sort in ("latency", "throughput", "price"):
            self.assertEqual(
                make(
                    database_url="x", openrouter_provider_sort=f" {sort.upper()} "
                ).openrouter_provider_sort,
                sort,
            )
        with self.assertRaises(ValidationError):
            make(database_url="x", openrouter_provider_sort="random")

    def test_compaction_limit_settings(self) -> None:
        defaults = make(database_url="x")
        self.assertEqual(
            defaults.compaction_limits.max_context_tokens,
            DEFAULT_COMPACTION_MAX_CONTEXT_TOKENS,
        )
        self.assertEqual(
            defaults.compaction_limits.prune_protect_tokens,
            DEFAULT_PRUNE_PROTECT_TOKENS,
        )
        self.assertEqual(
            defaults.compaction_limits.tool_output_max_chars,
            DEFAULT_TOOL_OUTPUT_MAX_CHARS,
        )
        self.assertEqual(DEFAULT_TOOL_OUTPUT_MAX_CHARS, 100_000)

        blank = make(
            database_url="x",
            compaction_max_context_tokens=" ",
            prune_protect_tokens="",
            tool_output_max_chars="  ",
        )
        self.assertEqual(blank.compaction_limits, defaults.compaction_limits)

        custom = make(
            database_url="x",
            compaction_max_context_tokens="60000",
            prune_protect_tokens="16000",
            tool_output_max_chars="20000",
        )
        self.assertEqual(custom.compaction_limits.max_context_tokens, 60_000)
        self.assertEqual(custom.compaction_limits.prune_protect_tokens, 16_000)
        self.assertEqual(custom.compaction_limits.tool_output_max_chars, 20_000)

        for bad in (
            {"compaction_max_context_tokens": 0},
            {"prune_protect_tokens": -1},
            {"tool_output_max_chars": 0},
        ):
            with self.assertRaises(ValidationError):
                make(database_url="x", **bad)

    def test_push_relay_settings(self) -> None:
        disabled = make(database_url="x")
        self.assertIsNone(disabled.push_relay_url)
        self.assertIsNone(disabled.push_relay_secret)

        blank = make(database_url="x", push_relay_url="  ", push_relay_secret=" ")
        self.assertIsNone(blank.push_relay_url)
        self.assertIsNone(blank.push_relay_secret)

        enabled = make(
            database_url="x",
            push_relay_url=" https://push.korgi.si/ ",
            push_relay_secret=" my-server-relay-secret-123 ",
        )
        self.assertEqual(enabled.push_relay_url, "https://push.korgi.si")
        self.assertEqual(
            enabled.push_relay_secret.get_secret_value(), "my-server-relay-secret-123"
        )
        self.assertNotIn("my-server-relay-secret-123", repr(enabled))

        # Loopback HTTP is allowed for local development.
        for loopback in (
            "http://localhost:8081/",
            "http://127.0.0.1:8081",
            "http://[::1]:8081",
        ):
            local = make(
                database_url="x",
                push_relay_url=loopback,
                push_relay_secret="my-server-relay-secret-123",
            )
            self.assertEqual(local.push_relay_url, loopback.rstrip("/"))

        # URL without secret, non-loopback HTTP, non-HTTP scheme, or short secret fail validation.
        for bad in (
            {"push_relay_url": "https://push.korgi.si"},
            {
                "push_relay_url": "http://push.korgi.si",
                "push_relay_secret": "s" * 20,
            },
            {"push_relay_url": "https://", "push_relay_secret": "s" * 20},
            {
                "push_relay_url": "ftp://push.korgi.si",
                "push_relay_secret": "s" * 20,
            },
            {
                "push_relay_url": "https://push.korgi.si",
                "push_relay_secret": "short",
            },
        ):
            with self.assertRaises(ValidationError):
                make(database_url="x", **bad)

    def test_mcp_tools_ttl_seconds_defaults_and_overrides(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MCP_TOOLS_TTL_SECONDS", None)
            self.assertEqual(make(database_url="x").mcp_tools_ttl_seconds, 900)
            self.assertEqual(
                make(database_url="x", mcp_tools_ttl_seconds=" ").mcp_tools_ttl_seconds,
                900,
            )
            self.assertEqual(
                make(
                    database_url="x", mcp_tools_ttl_seconds="120"
                ).mcp_tools_ttl_seconds,
                120,
            )
            with self.assertRaises(ValidationError):
                make(database_url="x", mcp_tools_ttl_seconds=-1)


if __name__ == "__main__":
    unittest.main()
