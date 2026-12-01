"""Push relay client and AES-256-GCM payload encryption.

Self-hosted servers do not hold Apple's APNs signing key; they send pushes
through the stateless push relay (`PUSH_RELAY_URL`, authenticated with
`PUSH_RELAY_SECRET`). Push is disabled when `PUSH_RELAY_URL` is unset.

Payloads carry only IDs and a generic localized fallback alert (`mutable-content: 1`).
When a device registered an optional 32-byte AES-256-GCM key, the rich preview
(`title`, `subtitle`, `body`) is encrypted into an opaque `encrypted` field that
only the app's Notification Service Extension can decrypt; plaintext chat
content never leaves the server via the relay.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any

import httpx
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT_SECONDS = 10
TITLE_MAX_CHARS = 120
BODY_MAX_CHARS = 240
ENCRYPTION_KEY_BYTES = 32
_NONCE_BYTES = 12

_relay_config: PushRelayConfig | None = None
_client: httpx.AsyncClient | None = None


@dataclass(frozen=True)
class PushRelayConfig:
    url: str
    secret: str

    @property
    def server_id(self) -> str:
        return server_id_for_secret(self.secret)


@dataclass(frozen=True)
class PushContent:
    """Private notification preview; encrypted for the device, never sent in plaintext."""

    title: str
    body: str | None = None
    subtitle: str | None = None


@dataclass(frozen=True)
class PushMessage:
    # Generic, non-sensitive fallback alert when the NSE cannot decrypt or fetch.
    fallback_title: str
    fallback_body: str | None = None
    # Private preview encrypted with the device's AES-256-GCM key when available.
    content: PushContent | None = None
    # Groups notifications of one chat together on the device.
    thread_id: str | None = None
    # A newer push with the same id replaces the older one on the device.
    collapse_id: str | None = None
    # IDs and kind next to `aps`, for the app and NSE to route and fetch.
    data: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PushResult:
    token: str
    status: int
    reason: str | None = None
    dead: bool = False

    @property
    def ok(self) -> bool:
        return self.status == 200 and not self.dead


def server_id_for_secret(secret: str) -> str:
    """Public identifier advertised on `GET /api/v1/server` so the app can bind
    its relay token to this server without learning `PUSH_RELAY_SECRET`."""
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def configure_push_relay(url: str | None, secret: str | None) -> None:
    global _relay_config
    cleaned_url = (url or "").strip().rstrip("/")
    cleaned_secret = (secret or "").strip()
    if cleaned_url and cleaned_secret:
        _relay_config = PushRelayConfig(url=cleaned_url, secret=cleaned_secret)
    else:
        _relay_config = None


def get_push_relay_config() -> PushRelayConfig | None:
    return _relay_config


def push_enabled() -> bool:
    return _relay_config is not None


def validate_encryption_key(value: str) -> str:
    """Validate and normalize a base64-encoded 32-byte AES-256 key."""
    cleaned = value.strip()
    try:
        raw = base64.b64decode(cleaned, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("encryptionKey must be valid base64") from exc
    if len(raw) != ENCRYPTION_KEY_BYTES:
        raise ValueError(f"encryptionKey must decode to {ENCRYPTION_KEY_BYTES} bytes")
    return base64.b64encode(raw).decode("ascii")


def encrypt_push_content(content: PushContent, key_b64: str) -> str:
    """Encrypt `content` with AES-256-GCM; returns base64(`nonce || ciphertext || tag`)."""
    raw_key = base64.b64decode(key_b64, validate=True)
    if len(raw_key) != ENCRYPTION_KEY_BYTES:
        raise ValueError(f"encryptionKey must decode to {ENCRYPTION_KEY_BYTES} bytes")
    inner: dict[str, str] = {"title": content.title[:TITLE_MAX_CHARS]}
    if content.subtitle:
        inner["subtitle"] = content.subtitle[:TITLE_MAX_CHARS]
    if content.body:
        inner["body"] = content.body[:BODY_MAX_CHARS]
    plaintext = json.dumps(inner, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    nonce = os.urandom(_NONCE_BYTES)
    ciphertext = AESGCM(raw_key).encrypt(nonce, plaintext, None)
    return base64.b64encode(nonce + ciphertext).decode("ascii")


def build_relay_payload(
    message: PushMessage, *, encryption_key: str | None = None
) -> dict[str, Any]:
    """Build the APNs payload forwarded through the relay: IDs + generic
    fallback alert (`mutable-content: 1`) + optional encrypted preview."""
    alert: dict[str, str] = {"title": message.fallback_title[:TITLE_MAX_CHARS]}
    if message.fallback_body:
        alert["body"] = message.fallback_body[:TITLE_MAX_CHARS]
    aps: dict[str, Any] = {
        "alert": alert,
        "sound": "default",
        "mutable-content": 1,
    }
    if message.thread_id:
        aps["thread-id"] = message.thread_id
    payload: dict[str, Any] = {**message.data, "aps": aps}
    if encryption_key and message.content is not None:
        try:
            payload["encrypted"] = encrypt_push_content(message.content, encryption_key)
        except Exception as exc:  # noqa: BLE001 — fall back to IDs-only push on encryption failure
            logger.warning(
                "Failed to encrypt push preview (%s); sending IDs only",
                type(exc).__name__,
            )
    return payload


def get_client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS)
    return _client


async def close_push_client() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


async def send_push(
    token: str,
    message: PushMessage,
    *,
    encryption_key: str | None = None,
) -> PushResult:
    """Send `message` to one device's relay token. Never raises."""
    relay = get_push_relay_config()
    if relay is None:
        return PushResult(token=token, status=0, reason="PushRelayNotConfigured")
    body: dict[str, Any] = {
        "token": token,
        "payload": build_relay_payload(message, encryption_key=encryption_key),
    }
    if message.collapse_id:
        body["collapseId"] = message.collapse_id[:64]
    headers = {"authorization": f"Bearer {relay.secret}"}
    try:
        response = await get_client().post(
            f"{relay.url}/push", json=body, headers=headers
        )
    except Exception as exc:  # noqa: BLE001 — push delivery is best-effort and must never raise
        logger.warning("Push relay request failed: %s", type(exc).__name__)
        return PushResult(token=token, status=0, reason=type(exc).__name__)

    try:
        data = response.json()
    except ValueError:
        data = None

    if response.status_code == 200 and isinstance(data, dict):
        apns_status = int(data.get("status", 200))
        dead = bool(data.get("dead", False))
        reason = data.get("reason") if isinstance(data.get("reason"), str) else None
        if not data.get("ok", False):
            logger.warning(
                "Push relay reported delivery failure: status=%s dead=%s reason=%s",
                apns_status,
                dead,
                reason,
            )
        return PushResult(token=token, status=apns_status, reason=reason, dead=dead)

    error_code: str | None = None
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict) and isinstance(err.get("code"), str):
            error_code = err["code"]
        elif isinstance(data.get("reason"), str):
            error_code = data["reason"]
    dead = response.status_code == 400 and error_code == "invalid_token"
    logger.warning(
        "Push relay rejected request: status=%s code=%s",
        response.status_code,
        error_code,
    )
    return PushResult(
        token=token,
        status=response.status_code,
        reason=error_code,
        dead=dead,
    )
