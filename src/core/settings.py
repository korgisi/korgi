"""HTTP server settings, read from the environment (and `.env`)
and validated once at startup."""

from __future__ import annotations

from decimal import Decimal
from typing import Literal
from urllib.parse import urlparse

import httpx
from pydantic import Field, SecretStr, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.core.app_version import parse_app_version
from src.core.chat_model import (
    DEFAULT_CHAT_MODEL_ID,
    DEFAULT_OPENROUTER_PROVIDER_SORT,
    DEFAULT_REASONING_EFFORT,
    DEFAULT_RETRIEVAL_MODEL_ID,
    DEFAULT_SMALL_MODEL_ID,
    OpenRouterProviderSort,
    ReasoningEffort,
)
from src.core.config import PACKAGE_DIR, build_database_url
from src.core.generated_files import DEFAULT_MAX_GENERATED_FILE_BYTES
from src.core.run_limits import (
    DEFAULT_CHILD_MAX_COST_USD,
    DEFAULT_CHILD_MAX_STEPS,
    DEFAULT_CHILD_TIMEOUT_SECONDS,
    DEFAULT_COMPACTION_MAX_CONTEXT_TOKENS,
    DEFAULT_GOAL_MAX_COST_USD,
    DEFAULT_GOAL_MAX_DURATION_SECONDS,
    DEFAULT_GOAL_MAX_STEPS,
    DEFAULT_MAX_COST_USD,
    DEFAULT_MAX_STEPS,
    DEFAULT_PRUNE_PROTECT_TOKENS,
    DEFAULT_TIMEOUT_SECONDS,
    DEFAULT_TOOL_OUTPUT_MAX_CHARS,
    CompactionLimits,
    GoalLimits,
    RunLimits,
)
from src.core.run_rate_limit import (
    DEFAULT_DAILY_SPEND_LIMIT_USD,
    DEFAULT_MAX_CONCURRENT_RUNS,
    DEFAULT_RUN_RATE_LIMIT_PER_MINUTE,
)
from src.core.secrets import validate_secret_key
from src.core.urls import (
    DEFAULT_MCP_CATALOG_URL,
    DEFAULT_MCP_OAUTH_CLIENT_URI,
    DEFAULT_MCP_OAUTH_LOGO_URI,
    validate_https_metadata_url,
)
from src.mcp.catalog import DEFAULT_MCP_CATALOG_TTL_SECONDS
from src.mcp.pool import DEFAULT_TOOLS_CACHE_TTL_SECONDS

LogLevel = Literal["critical", "error", "warning", "info", "debug"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PACKAGE_DIR / ".env",
        extra="ignore",
    )

    database_url: str = Field(min_length=1, repr=False)
    postgres_host: str | None = None
    postgres_port: int = Field(default=5432, ge=1, le=65535)
    postgres_user: str | None = None
    postgres_password: SecretStr | None = None
    postgres_db: str | None = None
    server_name: str = Field(default="Korgi", min_length=1)
    min_app_version: str | None = None
    host: str = "0.0.0.0"
    port: int = Field(default=8080, ge=1, le=65535)
    log_level: LogLevel = "info"
    log_file: str | None = None
    s3_bucket: str = Field(min_length=1)
    s3_access_key_id: str = Field(min_length=1)
    s3_secret_access_key: str = Field(min_length=1)
    s3_region: str = Field(default="us-east-1", min_length=1)
    s3_endpoint: str | None = None
    s3_public_endpoint: str | None = None
    s3_force_path_style: bool = False
    openrouter_api_key: SecretStr
    openrouter_attribution_enabled: bool = True
    openrouter_reasoning_effort: ReasoningEffort = DEFAULT_REASONING_EFFORT
    secret_key: SecretStr
    default_model: str = Field(default=DEFAULT_CHAT_MODEL_ID, min_length=1)
    small_model: str = Field(default=DEFAULT_SMALL_MODEL_ID, min_length=1)
    retrieval_model: str = Field(default=DEFAULT_RETRIEVAL_MODEL_ID, min_length=1)
    openrouter_provider_sort: OpenRouterProviderSort = DEFAULT_OPENROUTER_PROVIDER_SORT
    run_max_steps: int = Field(default=DEFAULT_MAX_STEPS, ge=1)
    run_max_cost_usd: Decimal = Field(default=DEFAULT_MAX_COST_USD, gt=0)
    run_timeout_seconds: float = Field(default=DEFAULT_TIMEOUT_SECONDS, gt=0)
    child_run_max_steps: int = Field(default=DEFAULT_CHILD_MAX_STEPS, ge=1)
    child_run_max_cost_usd: Decimal = Field(default=DEFAULT_CHILD_MAX_COST_USD, gt=0)
    child_run_timeout_seconds: float = Field(
        default=DEFAULT_CHILD_TIMEOUT_SECONDS, gt=0
    )
    goal_max_cost_usd: Decimal = Field(default=DEFAULT_GOAL_MAX_COST_USD, gt=0)
    goal_max_steps: int = Field(default=DEFAULT_GOAL_MAX_STEPS, ge=1)
    goal_max_duration_seconds: int = Field(
        default=DEFAULT_GOAL_MAX_DURATION_SECONDS, ge=1
    )
    compaction_max_context_tokens: int = Field(
        default=DEFAULT_COMPACTION_MAX_CONTEXT_TOKENS, ge=1
    )
    prune_protect_tokens: int = Field(default=DEFAULT_PRUNE_PROTECT_TOKENS, ge=0)
    tool_output_max_chars: int = Field(default=DEFAULT_TOOL_OUTPUT_MAX_CHARS, ge=1)
    max_generated_file_bytes: int = Field(
        default=DEFAULT_MAX_GENERATED_FILE_BYTES, ge=1
    )
    run_rate_limit_per_minute: int = Field(
        default=DEFAULT_RUN_RATE_LIMIT_PER_MINUTE, ge=0
    )
    max_concurrent_runs: int = Field(default=DEFAULT_MAX_CONCURRENT_RUNS, ge=0)
    daily_spend_limit_usd: Decimal = Field(default=DEFAULT_DAILY_SPEND_LIMIT_USD, ge=0)
    admin_username: str = Field(min_length=1)
    admin_password: SecretStr | None = None
    admin_password_hash: SecretStr | None = None
    push_relay_url: str | None = None
    push_relay_secret: SecretStr | None = None
    public_url: str | None = None
    mcp_oauth_logo_uri: str = Field(default=DEFAULT_MCP_OAUTH_LOGO_URI, min_length=1)
    mcp_oauth_client_uri: str = Field(
        default=DEFAULT_MCP_OAUTH_CLIENT_URI, min_length=1
    )
    mcp_catalog_url: str | None = Field(default=DEFAULT_MCP_CATALOG_URL)
    mcp_catalog_ttl_seconds: int = Field(default=DEFAULT_MCP_CATALOG_TTL_SECONDS, ge=60)
    mcp_tools_ttl_seconds: int = Field(default=DEFAULT_TOOLS_CACHE_TTL_SECONDS, ge=0)

    @model_validator(mode="before")
    @classmethod
    def _build_database_url_from_postgres_parts(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        raw_url = data.get("database_url")
        if isinstance(raw_url, str) and raw_url.strip():
            return data
        host = (
            (data.get("postgres_host") or "").strip()
            if isinstance(data.get("postgres_host"), str)
            else ""
        )
        user = (
            (data.get("postgres_user") or "").strip()
            if isinstance(data.get("postgres_user"), str)
            else ""
        )
        raw_password = data.get("postgres_password")
        password = (
            raw_password.get_secret_value()
            if isinstance(raw_password, SecretStr)
            else raw_password
            if isinstance(raw_password, str)
            else ""
        )
        database = (
            (data.get("postgres_db") or "").strip()
            if isinstance(data.get("postgres_db"), str)
            else ""
        )
        if host and user and password and database:
            return {
                **data,
                "database_url": build_database_url(
                    host=host,
                    port=data.get("postgres_port") or 5432,
                    username=user,
                    password=password,
                    database=database,
                ),
            }
        return data

    @field_validator("openrouter_api_key", mode="before")
    @classmethod
    def _strip_openrouter_api_key(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @field_validator("openrouter_api_key")
    @classmethod
    def _check_openrouter_api_key(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value():
            raise ValueError("must not be empty")
        return value

    @field_validator("openrouter_attribution_enabled", mode="before")
    @classmethod
    def _blank_openrouter_attribution_is_true(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return True
        return value

    @field_validator("openrouter_reasoning_effort", mode="before")
    @classmethod
    def _normalize_reasoning_effort(cls, value: object) -> object:
        if isinstance(value, str):
            cleaned = value.strip().lower()
            return cleaned if cleaned else DEFAULT_REASONING_EFFORT
        return value

    @field_validator("secret_key", mode="before")
    @classmethod
    def _strip_secret_key(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @field_validator("secret_key")
    @classmethod
    def _check_secret_key(cls, value: SecretStr) -> SecretStr:
        validate_secret_key(value.get_secret_value())
        return value

    @field_validator("default_model", "small_model", "retrieval_model", mode="before")
    @classmethod
    def _blank_model_is_default(cls, value: object, info: ValidationInfo) -> object:
        if isinstance(value, str) and not value.strip():
            defaults = {
                "default_model": DEFAULT_CHAT_MODEL_ID,
                "small_model": DEFAULT_SMALL_MODEL_ID,
                "retrieval_model": DEFAULT_RETRIEVAL_MODEL_ID,
            }
            return defaults[info.field_name]
        return value.strip() if isinstance(value, str) else value

    @field_validator("openrouter_provider_sort", mode="before")
    @classmethod
    def _normalize_openrouter_provider_sort(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return DEFAULT_OPENROUTER_PROVIDER_SORT
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("admin_username", mode="before")
    @classmethod
    def _strip_admin_username(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @field_validator("admin_password", "admin_password_hash", mode="before")
    @classmethod
    def _blank_admin_secret_is_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("admin_password_hash")
    @classmethod
    def _check_admin_password_hash(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None and not value.get_secret_value().startswith("$argon2"):
            raise ValueError("must be an argon2 hash ($argon2id$...)")
        return value

    @model_validator(mode="after")
    def _check_admin_credential(self) -> Settings:
        if (self.admin_password is None) == (self.admin_password_hash is None):
            raise ValueError(
                "set exactly one of ADMIN_PASSWORD and ADMIN_PASSWORD_HASH"
            )
        return self

    @field_validator("s3_endpoint", "s3_public_endpoint", "log_file", mode="before")
    @classmethod
    def _blank_endpoint_is_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value.strip() if isinstance(value, str) else value

    @field_validator("push_relay_url", mode="before")
    @classmethod
    def _normalize_push_relay_url(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        if isinstance(value, str):
            cleaned = value.strip().rstrip("/")
            parsed = urlparse(cleaned)
            if parsed.scheme == "https" and parsed.hostname:
                return cleaned
            if parsed.scheme == "http" and parsed.hostname in {
                "localhost",
                "127.0.0.1",
                "::1",
            }:
                return cleaned
            raise ValueError(
                "must use https:// (http:// is allowed only for loopback hosts)"
            )
        return value

    @field_validator("public_url", mode="before")
    @classmethod
    def _normalize_public_url(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        if isinstance(value, str):
            cleaned = value.strip().rstrip("/")
            parsed = urlparse(cleaned)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                raise ValueError("must be an http:// or https:// URL with a hostname")
            try:
                _ = parsed.port
                httpx.URL(cleaned)
            except (ValueError, httpx.InvalidURL) as exc:
                raise ValueError("must be a valid http:// or https:// URL") from exc
            if parsed.username is not None or parsed.password is not None:
                raise ValueError("must not include credentials")
            if parsed.query or parsed.fragment:
                raise ValueError("must not include a query string or fragment")
            return cleaned
        return value

    @field_validator("mcp_oauth_logo_uri", "mcp_oauth_client_uri", mode="before")
    @classmethod
    def _validate_mcp_oauth_metadata_url(
        cls, value: object, info: ValidationInfo
    ) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return (
                DEFAULT_MCP_OAUTH_LOGO_URI
                if info.field_name == "mcp_oauth_logo_uri"
                else DEFAULT_MCP_OAUTH_CLIENT_URI
            )
        if isinstance(value, str):
            return validate_https_metadata_url(
                value, field_name=(info.field_name or "URL").upper()
            )
        return value

    @field_validator("mcp_catalog_url", mode="before")
    @classmethod
    def _normalize_mcp_catalog_url(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        if isinstance(value, str):
            cleaned = value.strip()
            parsed = urlparse(cleaned)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                raise ValueError("must be an http:// or https:// URL with a hostname")
            try:
                _ = parsed.port
                httpx.URL(cleaned)
            except (ValueError, httpx.InvalidURL) as exc:
                raise ValueError("must be a valid http:// or https:// URL") from exc
            if parsed.username is not None or parsed.password is not None:
                raise ValueError("must not include credentials")
            if parsed.fragment:
                raise ValueError("must not include a fragment")
            return cleaned
        return value

    @field_validator("mcp_catalog_ttl_seconds", mode="before")
    @classmethod
    def _blank_mcp_catalog_ttl_is_default(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return DEFAULT_MCP_CATALOG_TTL_SECONDS
        return value.strip() if isinstance(value, str) else value

    @field_validator("mcp_tools_ttl_seconds", mode="before")
    @classmethod
    def _blank_mcp_tools_ttl_is_default(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return DEFAULT_TOOLS_CACHE_TTL_SECONDS
        return value.strip() if isinstance(value, str) else value

    @field_validator("push_relay_secret", mode="before")
    @classmethod
    def _blank_push_relay_secret_is_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value.strip() if isinstance(value, str) else value

    @field_validator("push_relay_secret")
    @classmethod
    def _check_push_relay_secret(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None and len(value.get_secret_value()) < 16:
            raise ValueError("must be at least 16 characters")
        return value

    @model_validator(mode="after")
    def _check_push_relay_config(self) -> Settings:
        if self.push_relay_url is not None and self.push_relay_secret is None:
            raise ValueError("set PUSH_RELAY_SECRET when PUSH_RELAY_URL is set")
        return self

    @field_validator("min_app_version", mode="before")
    @classmethod
    def _check_min_app_version(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        if not isinstance(value, str) or parse_app_version(value) is None:
            raise ValueError("must look like 1, 1.4 or 1.4.2")
        return value.strip()

    @field_validator("log_level", mode="before")
    @classmethod
    def _lower_log_level(cls, value: object) -> object:
        return value.lower() if isinstance(value, str) else value

    @field_validator(
        "run_max_steps",
        "run_max_cost_usd",
        "run_timeout_seconds",
        "child_run_max_steps",
        "child_run_max_cost_usd",
        "child_run_timeout_seconds",
        "goal_max_cost_usd",
        "goal_max_steps",
        "goal_max_duration_seconds",
        "compaction_max_context_tokens",
        "prune_protect_tokens",
        "tool_output_max_chars",
        "max_generated_file_bytes",
        "run_rate_limit_per_minute",
        "max_concurrent_runs",
        "daily_spend_limit_usd",
        mode="before",
    )
    @classmethod
    def _blank_run_limit_is_default(cls, value: object, info: ValidationInfo) -> object:
        if isinstance(value, str) and not value.strip():
            defaults = {
                "run_max_steps": DEFAULT_MAX_STEPS,
                "run_max_cost_usd": DEFAULT_MAX_COST_USD,
                "run_timeout_seconds": DEFAULT_TIMEOUT_SECONDS,
                "child_run_max_steps": DEFAULT_CHILD_MAX_STEPS,
                "child_run_max_cost_usd": DEFAULT_CHILD_MAX_COST_USD,
                "child_run_timeout_seconds": DEFAULT_CHILD_TIMEOUT_SECONDS,
                "goal_max_cost_usd": DEFAULT_GOAL_MAX_COST_USD,
                "goal_max_steps": DEFAULT_GOAL_MAX_STEPS,
                "goal_max_duration_seconds": DEFAULT_GOAL_MAX_DURATION_SECONDS,
                "compaction_max_context_tokens": DEFAULT_COMPACTION_MAX_CONTEXT_TOKENS,
                "prune_protect_tokens": DEFAULT_PRUNE_PROTECT_TOKENS,
                "tool_output_max_chars": DEFAULT_TOOL_OUTPUT_MAX_CHARS,
                "max_generated_file_bytes": DEFAULT_MAX_GENERATED_FILE_BYTES,
                "run_rate_limit_per_minute": DEFAULT_RUN_RATE_LIMIT_PER_MINUTE,
                "max_concurrent_runs": DEFAULT_MAX_CONCURRENT_RUNS,
                "daily_spend_limit_usd": DEFAULT_DAILY_SPEND_LIMIT_USD,
            }
            return defaults[info.field_name]
        return value.strip() if isinstance(value, str) else value

    @property
    def run_limits(self) -> RunLimits:
        return RunLimits(
            max_steps=self.run_max_steps,
            max_cost_usd=self.run_max_cost_usd,
            timeout_seconds=self.run_timeout_seconds,
        )

    @property
    def child_run_limits(self) -> RunLimits:
        return RunLimits(
            max_steps=self.child_run_max_steps,
            max_cost_usd=self.child_run_max_cost_usd,
            timeout_seconds=self.child_run_timeout_seconds,
        )

    @property
    def goal_limits(self) -> GoalLimits:
        return GoalLimits(
            max_cost_usd=self.goal_max_cost_usd,
            max_steps=self.goal_max_steps,
            max_duration_seconds=self.goal_max_duration_seconds,
        )

    @property
    def compaction_limits(self) -> CompactionLimits:
        return CompactionLimits(
            max_context_tokens=self.compaction_max_context_tokens,
            prune_protect_tokens=self.prune_protect_tokens,
            tool_output_max_chars=self.tool_output_max_chars,
        )
