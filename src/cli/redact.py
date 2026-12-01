"""Secret redaction and URL sanitization helpers for CLI diagnostics."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from decimal import Decimal
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import SecretStr

from src.core.observability import TelemetryStatus, resolve_telemetry_status
from src.core.settings import Settings

REDACTED = "[redacted]"

_SECRET_FIELD_NAMES = frozenset(
    {
        "s3_access_key_id",
        "s3_secret_access_key",
        "openrouter_api_key",
        "secret_key",
        "admin_password",
        "admin_password_hash",
        "push_relay_secret",
    }
)
_SECRET_NAME_TOKENS = ("secret", "password", "token", "api_key", "private_key")
_URL_FIELD_NAMES = frozenset(
    {
        "database_url",
        "s3_endpoint",
        "s3_public_endpoint",
        "public_url",
        "push_relay_url",
    }
)
_URL_FIELDS_PRESERVE_PATH = frozenset({"database_url"})
_SENSITIVE_QUERY_TOKENS = (
    "pass",
    "secret",
    "token",
    "key",
    "auth",
    "cred",
    "sig",
    "session",
)
_SENSITIVE_QUERY_EXACT = frozenset({"code", "state"})
_SENSITIVE_ENV_VARS = (
    "OPENROUTER_API_KEY",
    "SECRET_KEY",
    "ADMIN_PASSWORD",
    "ADMIN_PASSWORD_HASH",
    "S3_ACCESS_KEY_ID",
    "S3_SECRET_ACCESS_KEY",
    "PUSH_RELAY_SECRET",
    "OTEL_EXPORTER_OTLP_HEADERS",
    "OTEL_EXPORTER_OTLP_TRACES_HEADERS",
    "OTEL_EXPORTER_OTLP_LOGS_HEADERS",
)

_AUTH_HEADER_RE = re.compile(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{6,}")
_URL_USERINFO_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/\s@]+)@")
_QUERY_PARAM_RE = re.compile(r"([?&])([A-Za-z0-9._-]+)=([^&\s\"'<>#]+)")


def _is_sensitive_query_key(key: str) -> bool:
    lower = key.lower()
    return lower in _SENSITIVE_QUERY_EXACT or any(
        token in lower for token in _SENSITIVE_QUERY_TOKENS
    )


def redact_url(raw: str, *, preserve_path: bool = False) -> str:
    """Strip credentials, sensitive query params, and (by default) non-root paths from a URL."""
    parts = urlsplit(raw)
    if not parts.scheme or not parts.hostname:
        return REDACTED if ("@" in raw or "://" in raw) else raw

    host = parts.hostname
    if ":" in host:
        host = f"[{host}]"
    netloc = f"{host}:{parts.port}" if parts.port is not None else host
    if parts.username is not None or parts.password is not None:
        netloc = f"***@{netloc}"

    sanitized_params: list[tuple[str, str]] = []
    for key, value in parse_qsl(parts.query, keep_blank_values=True):
        if _is_sensitive_query_key(key):
            sanitized_params.append((key, "***"))
        else:
            sanitized_params.append((key, value))

    path = parts.path
    if not preserve_path and path and path != "/":
        path = f"/{REDACTED}"

    return urlunsplit((parts.scheme, netloc, path, urlencode(sanitized_params), ""))


def telemetry_config_dict(status: TelemetryStatus) -> dict[str, Any]:
    return {
        "enabled": status.enabled,
        "sdk_disabled": status.sdk_disabled,
        "traces_enabled": status.traces_enabled,
        "logs_enabled": status.logs_enabled,
        "service_name": status.service_name,
        "traces_endpoint": status.traces_endpoint,
        "logs_endpoint": status.logs_endpoint,
        "headers": REDACTED if status.headers_configured else None,
    }


def redacted_config(
    settings: Settings, telemetry: TelemetryStatus | None = None
) -> dict[str, Any]:
    """Serialize `Settings` with every secret replaced by `[redacted]`."""
    out: dict[str, Any] = {}
    for name in Settings.model_fields:
        value = getattr(settings, name)
        if value is None:
            out[name] = None
        elif (
            isinstance(value, SecretStr)
            or name in _SECRET_FIELD_NAMES
            or any(token in name for token in _SECRET_NAME_TOKENS)
        ):
            out[name] = REDACTED
        elif name in _URL_FIELD_NAMES:
            out[name] = redact_url(
                str(value), preserve_path=name in _URL_FIELDS_PRESERVE_PATH
            )
        elif isinstance(value, Decimal):
            out[name] = str(value)
        else:
            out[name] = value

    out["telemetry"] = telemetry_config_dict(telemetry or resolve_telemetry_status())
    return out


def collect_known_secrets(settings: Settings | None) -> list[str]:
    """Gather secret strings from settings and env so they can be scrubbed from logs."""
    secrets: set[str] = set()
    if settings is not None:
        for name in Settings.model_fields:
            value = getattr(settings, name)
            if isinstance(value, SecretStr):
                secret = value.get_secret_value()
                if len(secret) >= 6:
                    secrets.add(secret)
            elif (
                name in _SECRET_FIELD_NAMES
                and isinstance(value, str)
                and len(value) >= 6
            ):
                secrets.add(value)
        db_parts = urlsplit(settings.database_url)
        if db_parts.password and len(db_parts.password) >= 6:
            secrets.add(db_parts.password)

    for env_name in _SENSITIVE_ENV_VARS:
        raw = os.getenv(env_name, "").strip()
        if len(raw) >= 6:
            secrets.add(raw)

    db_env = os.getenv("DATABASE_URL", "").strip()
    if db_env:
        parsed = urlsplit(db_env)
        if parsed.password and len(parsed.password) >= 6:
            secrets.add(parsed.password)

    return sorted(secrets, key=len, reverse=True)


def redact_configured_urls(text_value: str, settings: Settings | None) -> str:
    """Replace raw configured URLs in text with their redacted equivalents."""
    if settings is None:
        return text_value
    cleaned = text_value
    for field_name in _URL_FIELD_NAMES:
        raw = getattr(settings, field_name, None)
        if not raw:
            continue
        raw_str = str(raw)
        redacted = redact_url(
            raw_str, preserve_path=field_name in _URL_FIELDS_PRESERVE_PATH
        )
        if redacted != raw_str:
            cleaned = cleaned.replace(raw_str, redacted)
            trimmed = raw_str.rstrip("/")
            if trimmed and trimmed != raw_str:
                cleaned = cleaned.replace(trimmed, redacted)
    return cleaned


def _redact_query_match(match: re.Match[str]) -> str:
    prefix, key, value = match.group(1), match.group(2), match.group(3)
    if _is_sensitive_query_key(key):
        return f"{prefix}{key}={REDACTED}"
    return f"{prefix}{key}={value}"


def scrub_secrets(
    text_value: str, secrets: Iterable[str], settings: Settings | None = None
) -> str:
    """Remove known secret values, configured URL credentials/paths, auth headers, and sensitive query params."""
    cleaned = redact_configured_urls(text_value, settings)
    for secret in secrets:
        if secret:
            cleaned = cleaned.replace(secret, REDACTED)
    cleaned = _AUTH_HEADER_RE.sub(rf"\1 {REDACTED}", cleaned)
    cleaned = _URL_USERINFO_RE.sub(r"\1***@", cleaned)
    cleaned = _QUERY_PARAM_RE.sub(_redact_query_match, cleaned)
    return cleaned
