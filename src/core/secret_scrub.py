"""Shared secret-scrubbing and secret-pattern detection for agent tools."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable
from urllib.parse import unquote, urlsplit

REDACTED = "[REDACTED]"

_MIN_FREEFORM_SCRUB_LEN = 4
_MIN_ENV_SECRET_LEN = 6

_SENSITIVE_ENV_VARS = (
    "OPENROUTER_API_KEY",
    "SECRET_KEY",
    "ADMIN_PASSWORD",
    "ADMIN_PASSWORD_HASH",
    "POSTGRES_PASSWORD",
    "S3_ACCESS_KEY_ID",
    "S3_SECRET_ACCESS_KEY",
    "PUSH_RELAY_SECRET",
    "OTEL_EXPORTER_OTLP_HEADERS",
    "OTEL_EXPORTER_OTLP_TRACES_HEADERS",
    "OTEL_EXPORTER_OTLP_LOGS_HEADERS",
)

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

_AUTH_HEADER_RE = re.compile(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{6,}")
_MEMORY_AUTH_HEADER_CONTEXT_RE = re.compile(
    r"(?i)\b(?:authorization|proxy-authorization)\s*[:=]\s*(?:Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{8,}"
)
_MEMORY_AUTH_SCHEME_RE = re.compile(
    r"(?i)\b(?:Bearer|Basic)\s+([A-Za-z0-9._~+/=-]{12,})"
)
_URL_USERINFO_RE = re.compile(r"(?<![A-Za-z0-9+.-])([a-zA-Z][a-zA-Z0-9+.-]*://)([^/\s@]+)@")
_URL_PASSWORD_USERINFO_RE = re.compile(
    r"(?<![A-Za-z0-9+.-])[a-zA-Z][a-zA-Z0-9+.-]*://[^/\s:@]+:[^/\s@]+@"
)
_QUERY_PARAM_RE = re.compile(r"([?&])([A-Za-z0-9._-]+)=([^&\s\"'<>#]+)")

_PEM_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|$)"
)

_TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    # OpenRouter, Anthropic, OpenAI, Stripe keys
    re.compile(r"\bsk-or-v1-[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bsk-ant-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\b(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b"),
    # GitHub / GitLab tokens
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bglpat-[A-Za-z0-9_-]{16,}\b"),
    # AWS access key IDs
    re.compile(r"\b(?:AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16}\b"),
    # Google API keys
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
    # Slack tokens
    re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
    # Common SaaS / package registry tokens
    re.compile(r"\btvly-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgsk_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\blin_api_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\b(?:secret|ntn)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bnpm_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bpypi-[A-Za-z0-9_-]{20,}\b"),
    # JSON Web Tokens
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
)

_EXPLICIT_SECRET_ASSIGN_RE = re.compile(
    r"(?i)\b(?:password|passwd|pwd|api[_ -]?key|secret[_ -]?key|access[_ -]?token"
    r"|refresh[_ -]?token|auth[_ -]?token|bearer[_ -]?token|client[_ -]?secret"
    r"|private[_ -]?key)['\"`]?\s*[:=]\s*(['\"`]?)([^\s'\"`,;]{6,})"
)
_PROSE_SECRET_ASSIGN_RE = re.compile(
    r"(?i)\b(?:password|passwd|pwd|api[_ -]?key|secret[_ -]?key|access[_ -]?token"
    r"|refresh[_ -]?token|auth[_ -]?token|bearer[_ -]?token|client[_ -]?secret"
    r"|private[_ -]?key)\s+is\s+(['\"`]?)([^\s'\"`,;]{6,})"
)
_NON_SECRET_WORDS = frozenset(
    {
        "always",
        "backed",
        "changed",
        "configured",
        "different",
        "disabled",
        "enabled",
        "encrypted",
        "expired",
        "hidden",
        "managed",
        "missing",
        "needed",
        "optional",
        "private",
        "protected",
        "public",
        "redacted",
        "required",
        "rotated",
        "saved",
        "shared",
        "stored",
        "strong",
        "synced",
        "unknown",
        "updated",
        "usually",
    }
)


def _looks_like_credential_token(value: str) -> bool:
    """Return True when `value` has credential-like structure (digits, symbols,
    or mixed-case characters) rather than being a plain single-case English word."""
    has_digit = any(ch.isdigit() for ch in value)
    has_symbol = any(not ch.isalnum() for ch in value)
    has_mixed_case = any(ch.islower() for ch in value) and any(
        ch.isupper() for ch in value[1:]
    )
    return has_digit or has_symbol or has_mixed_case


def _is_sensitive_query_key(key: str) -> bool:
    lower = key.lower()
    return lower in _SENSITIVE_QUERY_EXACT or any(
        token in lower for token in _SENSITIVE_QUERY_TOKENS
    )


def _redact_query_match(match: re.Match[str]) -> str:
    prefix, key, value = match.group(1), match.group(2), match.group(3)
    if _is_sensitive_query_key(key):
        return f"{prefix}{key}={REDACTED}"
    return f"{prefix}{key}={value}"


def collect_runtime_secrets() -> tuple[str, ...]:
    """Gather configured server secrets from the process environment."""
    secrets: set[str] = set()
    for env_name in _SENSITIVE_ENV_VARS:
        raw = os.getenv(env_name, "").strip()
        if len(raw) >= _MIN_ENV_SECRET_LEN:
            secrets.add(raw)

    db_env = os.getenv("DATABASE_URL", "").strip()
    if db_env:
        parsed = urlsplit(db_env)
        for password in (parsed.password, unquote(parsed.password or "")):
            if password and len(password) >= _MIN_ENV_SECRET_LEN:
                secrets.add(password)

    return tuple(sorted(secrets, key=len, reverse=True))


def _add_secret_variants(candidates: set[str], value: str) -> None:
    if not value:
        return
    candidates.add(repr(value.encode("utf-8")))
    candidates.add(repr(value))
    if len(value) >= _MIN_FREEFORM_SCRUB_LEN:
        candidates.add(value)
        json_escaped = json.dumps(value, ensure_ascii=False)[1:-1]
        if json_escaped != value:
            candidates.add(json_escaped)


def expand_secret_needles(secrets: Iterable[str]) -> tuple[str, ...]:
    """Expand raw secret values into concrete substrings to scrub (longest first)."""
    candidates: set[str] = set()
    for raw in secrets:
        if not raw:
            continue
        _add_secret_variants(candidates, raw)
        stripped = raw.strip()
        if stripped != raw and stripped:
            _add_secret_variants(candidates, stripped)
        lowered = stripped.lower()
        for scheme in ("bearer ", "basic "):
            if lowered.startswith(scheme):
                token = stripped[len(scheme) :].strip()
                if token:
                    _add_secret_variants(candidates, token)
    return tuple(sorted(candidates, key=len, reverse=True))


def scrub_error_text(
    text: str,
    *,
    extra_secrets: Iterable[str] = (),
) -> str:
    """Scrub runtime secrets, caller-supplied secrets, auth headers, URL credentials,
    sensitive query parameters, and well-known token patterns from tool error text."""
    if not text:
        return text
    needles = expand_secret_needles((*collect_runtime_secrets(), *extra_secrets))
    cleaned = text
    for needle in needles:
        if needle in cleaned:
            cleaned = cleaned.replace(needle, REDACTED)
    cleaned = _PEM_PRIVATE_KEY_RE.sub(REDACTED, cleaned)
    for pattern in _TOKEN_PATTERNS:
        cleaned = pattern.sub(REDACTED, cleaned)
    cleaned = _AUTH_HEADER_RE.sub(rf"\1 {REDACTED}", cleaned)
    if "://" in cleaned:
        cleaned = _URL_USERINFO_RE.sub(r"\1***@", cleaned)
    cleaned = _QUERY_PARAM_RE.sub(_redact_query_match, cleaned)
    return cleaned


def scrub_exception(
    exc: BaseException,
    *,
    extra_secrets: Iterable[str] = (),
) -> str:
    """Return a scrubbed string representation of `exc` suitable for tool error payloads."""
    return scrub_error_text(str(exc), extra_secrets=extra_secrets)


def contains_secret_pattern(text: str) -> bool:
    """Return True if `text` contains an obvious credential, API key, token, or
    runtime secret that should not be persisted in user memory."""
    if not text:
        return False
    for secret in collect_runtime_secrets():
        if secret in text:
            return True
    if _PEM_PRIVATE_KEY_RE.search(text):
        return True
    for pattern in _TOKEN_PATTERNS:
        if pattern.search(text):
            return True
    if _MEMORY_AUTH_HEADER_CONTEXT_RE.search(text):
        return True
    for match in _MEMORY_AUTH_SCHEME_RE.finditer(text):
        if _looks_like_credential_token(match.group(1)):
            return True
    if "://" in text and _URL_PASSWORD_USERINFO_RE.search(text):
        return True
    for match in _EXPLICIT_SECRET_ASSIGN_RE.finditer(text):
        quote, raw_value = match.group(1), match.group(2)
        value = raw_value.rstrip(".,!?;:")
        if len(value) < 6:
            continue
        if quote or value.lower() not in _NON_SECRET_WORDS:
            return True
    for match in _PROSE_SECRET_ASSIGN_RE.finditer(text):
        quote, raw_value = match.group(1), match.group(2)
        value = raw_value.rstrip(".,!?;:")
        if len(value) < 6 or value.lower() in _NON_SECRET_WORDS:
            continue
        if quote or _looks_like_credential_token(value):
            return True
    return False
