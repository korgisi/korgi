"""Encrypted secret storage and masking helpers, keyed from `SECRET_KEY`.

Provides AES-256-GCM encryption/decryption and display-masking primitives
(e.g. `tvly-…a91f`) for persisting sensitive values such as MCP headers and
OAuth tokens without storing plaintext in Postgres.

Encryption uses AES-256-GCM with a 256-bit key derived from `SECRET_KEY` via
HKDF-SHA256, a fresh 96-bit random nonce per encryption, and a versioned
`enc:v1:` envelope. Optional `context` strings (and mapping entry keys) are
encoded into domain-tagged authenticated associated data (AAD) so ciphertexts
cannot be swapped across records, contexts, or mapping entries.
"""

from __future__ import annotations

import base64
import json
import os
import re
from collections.abc import Mapping
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

MIN_SECRET_KEY_LENGTH = 32
ENCRYPTED_PREFIX = "enc:v1:"

_KDF_SALT = b"korgi-secret-store-v1"
_KDF_INFO = b"secret-store-aes256gcm-v1"
_BOUNDARY_HMAC_KDF_INFO = b"untrusted-boundary-hmac-v1"
_NONCE_BYTES = 12
_TAG_BYTES = 16
_BASE64URL_RE = re.compile(r"^[A-Za-z0-9_-]+$")

_MASK_ELLIPSIS = "\u2026"
_MASK_PLACEHOLDER = "••••"
_MIN_SUFFIX_ONLY_LENGTH = 12
_MIN_PREFIX_AND_SUFFIX_LENGTH = 16
_DEFAULT_PREFIX_CHARS = 4
_SUFFIX_CHARS = 4
_BEARER_PREFIX = "bearer "

_store: SecretStore | None = None


class SecretError(Exception):
    """Base exception for encrypted secret store errors."""


class InvalidSecretKeyError(SecretError, ValueError):
    """Raised when `SECRET_KEY` is missing, too short, or malformed."""


class SecretNotConfiguredError(SecretError, RuntimeError):
    """Raised when secret encryption/decryption is used before `configure_secrets`."""


class SecretDecryptionError(SecretError):
    """Raised when ciphertext is malformed, corrupted, or encrypted with a different key/context."""


def validate_secret_key(secret_key: object) -> str:
    """Validate and normalize `SECRET_KEY`, raising `InvalidSecretKeyError` if unusable."""
    if not isinstance(secret_key, str):
        raise InvalidSecretKeyError("must be a string")
    cleaned = secret_key.strip()
    if not cleaned:
        raise InvalidSecretKeyError(
            "must not be empty (generate one with `openssl rand -hex 32`)"
        )
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise InvalidSecretKeyError("must not contain control characters")
    if len(cleaned) < MIN_SECRET_KEY_LENGTH:
        raise InvalidSecretKeyError(
            f"must be at least {MIN_SECRET_KEY_LENGTH} characters "
            "(generate one with `openssl rand -hex 32`)"
        )
    return cleaned


def _derive_subkey(secret_key: str, *, info: bytes) -> bytes:
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=_KDF_SALT,
        info=info,
    )
    return hkdf.derive(secret_key.encode("utf-8"))


def _derive_aead_key(secret_key: str) -> bytes:
    return _derive_subkey(secret_key, info=_KDF_INFO)


def _encode_aad(*parts: str | None) -> bytes:
    return json.dumps(parts, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _aad_for_context(context: str | None) -> bytes:
    return _encode_aad("enc:v1", "value", context)


def _aad_for_mapping_entry(context: str | None, key: str) -> bytes:
    return _encode_aad("enc:v1", "mapping", context, key)


class SecretStore:
    """AES-256-GCM cipher bound to a validated `SECRET_KEY`."""

    def __init__(self, secret_key: str) -> None:
        cleaned = validate_secret_key(secret_key)
        self._aead = AESGCM(_derive_aead_key(cleaned))
        self._boundary_hmac_key = _derive_subkey(cleaned, info=_BOUNDARY_HMAC_KDF_INFO)

    @property
    def boundary_hmac_key(self) -> bytes:
        return self._boundary_hmac_key

    def __repr__(self) -> str:
        return "SecretStore(<configured>)"

    def _encrypt_with_aad(self, plaintext: str, aad: bytes) -> str:
        if not isinstance(plaintext, str):
            raise TypeError("Secret plaintext must be a str")
        nonce = os.urandom(_NONCE_BYTES)
        ciphertext = self._aead.encrypt(nonce, plaintext.encode("utf-8"), aad)
        body = base64.urlsafe_b64encode(nonce + ciphertext).rstrip(b"=").decode("ascii")
        return f"{ENCRYPTED_PREFIX}{body}"

    def _decrypt_with_aad(self, token: str, aad: bytes) -> str:
        if not isinstance(token, str) or not token.startswith(ENCRYPTED_PREFIX):
            raise SecretDecryptionError(
                "Secret ciphertext has an invalid or unsupported prefix"
            )
        body = token[len(ENCRYPTED_PREFIX) :]
        if not body or not _BASE64URL_RE.match(body):
            raise SecretDecryptionError("Malformed secret ciphertext encoding")
        padding = "=" * (-len(body) % 4)
        try:
            raw = base64.urlsafe_b64decode(body + padding)
        except (ValueError, TypeError) as exc:
            raise SecretDecryptionError("Malformed secret ciphertext encoding") from exc
        if len(raw) < _NONCE_BYTES + _TAG_BYTES:
            raise SecretDecryptionError("Truncated secret ciphertext")
        nonce, ciphertext = raw[:_NONCE_BYTES], raw[_NONCE_BYTES:]
        try:
            plaintext = self._aead.decrypt(nonce, ciphertext, aad)
        except InvalidTag as exc:
            raise SecretDecryptionError(
                "Secret decryption failed: wrong key, wrong context, or corrupted ciphertext"
            ) from exc
        try:
            return plaintext.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SecretDecryptionError("Decrypted secret is not valid UTF-8") from exc

    def encrypt(self, plaintext: str, *, context: str | None = None) -> str:
        """Encrypt `plaintext` into a versioned `enc:v1:<base64url>` string."""
        return self._encrypt_with_aad(plaintext, _aad_for_context(context))

    def decrypt(self, token: str, *, context: str | None = None) -> str:
        """Decrypt an `enc:v1:` token, raising `SecretDecryptionError` on any failure."""
        return self._decrypt_with_aad(token, _aad_for_context(context))

    def encrypt_json(self, payload: Any, *, context: str | None = None) -> str:
        """Serialize `payload` as compact JSON and encrypt it."""
        encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        return self.encrypt(encoded, context=context)

    def decrypt_json(self, token: str, *, context: str | None = None) -> Any:
        """Decrypt and JSON-decode a secret payload."""
        raw = self.decrypt(token, context=context)
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise SecretDecryptionError("Decrypted secret is not valid JSON") from exc

    def encrypt_mapping(
        self,
        values: Mapping[str, str],
        *,
        context: str | None = None,
    ) -> dict[str, str]:
        """Encrypt each value in a string mapping, binding each entry's key into AAD."""
        return {
            key: self._encrypt_with_aad(value, _aad_for_mapping_entry(context, key))
            for key, value in values.items()
        }

    def decrypt_mapping(
        self,
        values: Mapping[str, str],
        *,
        context: str | None = None,
    ) -> dict[str, str]:
        """Decrypt a mapping produced by `encrypt_mapping`."""
        return {
            key: self._decrypt_with_aad(value, _aad_for_mapping_entry(context, key))
            for key, value in values.items()
        }


def configure_secrets(secret_key: str | None) -> SecretStore | None:
    """Install (or clear, when `None`) the process-wide `SecretStore`."""
    global _store
    if secret_key is None:
        _store = None
        return None
    _store = SecretStore(secret_key)
    return _store


def get_secret_store() -> SecretStore:
    """Return the configured `SecretStore`, raising if startup did not configure one."""
    if _store is None:
        raise SecretNotConfiguredError(
            "Secret store is not configured; call configure_secrets() at startup"
        )
    return _store


def get_boundary_hmac_key() -> bytes | None:
    """Return the domain-separated HMAC key for untrusted-data boundary IDs, or None."""
    return _store.boundary_hmac_key if _store is not None else None


def is_encrypted_secret(value: str) -> bool:
    """Return True if `value` carries the versioned encrypted secret prefix."""
    return isinstance(value, str) and value.startswith(ENCRYPTED_PREFIX)


def encrypt_secret(plaintext: str, *, context: str | None = None) -> str:
    return get_secret_store().encrypt(plaintext, context=context)


def decrypt_secret(token: str, *, context: str | None = None) -> str:
    return get_secret_store().decrypt(token, context=context)


def encrypt_secret_json(payload: Any, *, context: str | None = None) -> str:
    return get_secret_store().encrypt_json(payload, context=context)


def decrypt_secret_json(token: str, *, context: str | None = None) -> Any:
    return get_secret_store().decrypt_json(token, context=context)


def encrypt_secret_mapping(
    values: Mapping[str, str],
    *,
    context: str | None = None,
) -> dict[str, str]:
    return get_secret_store().encrypt_mapping(values, context=context)


def decrypt_secret_mapping(
    values: Mapping[str, str],
    *,
    context: str | None = None,
) -> dict[str, str]:
    return get_secret_store().decrypt_mapping(values, context=context)


def _mask_token(token: str) -> str:
    length = len(token)
    if length == 0:
        return ""
    if length < _MIN_SUFFIX_ONLY_LENGTH:
        return _MASK_PLACEHOLDER
    suffix = token[-_SUFFIX_CHARS:]
    if length < _MIN_PREFIX_AND_SUFFIX_LENGTH:
        return f"{_MASK_ELLIPSIS}{suffix}"
    prefix_len = _DEFAULT_PREFIX_CHARS
    for idx in range(2, 6):
        if token[idx] in ("-", "_"):
            prefix_len = idx + 1
            break
    return f"{token[:prefix_len]}{_MASK_ELLIPSIS}{suffix}"


def mask_secret(value: str) -> str:
    """Return a display-safe masked representation of a secret (e.g. `tvly-…a91f`).

    Short secrets are replaced with fixed bullets so neither characters nor exact
    length leak. `Bearer <token>` header values preserve the public scheme name
    and mask the token.
    """
    if not value:
        return ""
    if value[: len(_BEARER_PREFIX)].lower() == _BEARER_PREFIX:
        scheme = value[: len(_BEARER_PREFIX)]
        token = value[len(_BEARER_PREFIX) :]
        if token and not token[0].isspace():
            return f"{scheme}{_mask_token(token)}"
        return _MASK_PLACEHOLDER
    return _mask_token(value)


def mask_secret_mapping(values: Mapping[str, str]) -> dict[str, str]:
    """Return a copy of `values` with every value passed through `mask_secret`."""
    return {key: mask_secret(value) for key, value in values.items()}
