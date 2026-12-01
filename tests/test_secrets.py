"""Unit tests for the encrypted secret store and secret masking helpers."""

from __future__ import annotations

import base64
import unittest
from unittest.mock import AsyncMock, MagicMock

from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import create_async_engine

from auth_fakes import ADMIN_SETTINGS
from openrouter_fakes import OPENROUTER_SETTINGS
from secret_fakes import SECRET_SETTINGS
from storage_fakes import S3_SETTINGS

from src.api.app import create_app
from src.core.secrets import (
    ENCRYPTED_PREFIX,
    InvalidSecretKeyError,
    SecretDecryptionError,
    SecretNotConfiguredError,
    SecretStore,
    configure_secrets,
    decrypt_secret,
    decrypt_secret_json,
    decrypt_secret_mapping,
    encrypt_secret,
    encrypt_secret_json,
    encrypt_secret_mapping,
    get_secret_store,
    is_encrypted_secret,
    mask_secret,
    mask_secret_mapping,
    validate_secret_key,
)
from src.core.settings import Settings

KEY_A = "a" * 32 + "-primary-secret-key"
KEY_B = "b" * 32 + "-different-secret-key"


class TestValidateSecretKey(unittest.TestCase):
    def test_accepts_and_trims_valid_keys(self) -> None:
        raw = "0123456789abcdef0123456789abcdef"
        self.assertEqual(validate_secret_key(f"  {raw}\n"), raw)

    def test_rejects_missing_short_or_malformed_keys(self) -> None:
        for bad in (
            None,
            123,
            "",
            "   ",
            "short",
            "x" * 31,
            "a" * 20 + "\n" + "b" * 20,
            "a" * 20 + "\x00" + "b" * 20,
        ):
            with self.assertRaises(InvalidSecretKeyError):
                validate_secret_key(bad)

    def test_store_rejects_invalid_key_and_hides_key_in_repr(self) -> None:
        with self.assertRaises(InvalidSecretKeyError):
            SecretStore("too-short")
        store = SecretStore(KEY_A)
        self.assertNotIn(KEY_A, repr(store))


class TestSecretStoreEncryption(unittest.TestCase):
    def setUp(self) -> None:
        self.store = SecretStore(KEY_A)

    def test_encrypt_decrypt_round_trip(self) -> None:
        for plaintext in (
            "",
            "tvly-dev-1234567890abcdefa91f",
            "Bearer sk-or-v1-abc123",
            "секрет-ключ-🔐",
            "x" * 4096,
        ):
            token = self.store.encrypt(plaintext)
            self.assertTrue(is_encrypted_secret(token))
            self.assertTrue(token.startswith(ENCRYPTED_PREFIX))
            self.assertNotIn(plaintext, token) if plaintext else None
            self.assertEqual(self.store.decrypt(token), plaintext)

    def test_encryption_uses_random_nonces(self) -> None:
        first = self.store.encrypt("same-secret")
        second = self.store.encrypt("same-secret")
        self.assertNotEqual(first, second)
        self.assertEqual(self.store.decrypt(first), "same-secret")
        self.assertEqual(self.store.decrypt(second), "same-secret")

    def test_wrong_key_fails_clearly(self) -> None:
        other = SecretStore(KEY_B)
        token = self.store.encrypt("top-secret")
        with self.assertRaises(SecretDecryptionError):
            other.decrypt(token)

    def test_context_aad_binding(self) -> None:
        token = self.store.encrypt("oauth-access-token", context="mcp:srv1:oauth")
        self.assertEqual(
            self.store.decrypt(token, context="mcp:srv1:oauth"),
            "oauth-access-token",
        )
        for wrong_context in (None, "", "mcp:srv2:oauth"):
            with self.assertRaises(SecretDecryptionError):
                self.store.decrypt(token, context=wrong_context)

    def test_tampered_or_malformed_ciphertext_fails_clearly(self) -> None:
        token = self.store.encrypt("sensitive-value")
        body = token[len(ENCRYPTED_PREFIX) :]
        padding = "=" * (-len(body) % 4)
        raw = bytearray(base64.urlsafe_b64decode(body + padding))
        raw[-1] ^= 0x01
        tampered = ENCRYPTED_PREFIX + base64.urlsafe_b64encode(bytes(raw)).rstrip(
            b"="
        ).decode("ascii")
        truncated = ENCRYPTED_PREFIX + base64.urlsafe_b64encode(b"short").rstrip(
            b"="
        ).decode("ascii")

        for bad in (
            "",
            "tvly-plaintext-not-encrypted",
            "enc:v2:abc",
            ENCRYPTED_PREFIX,
            f"{ENCRYPTED_PREFIX}not!valid!base64",
            truncated,
            tampered,
        ):
            with self.assertRaises(SecretDecryptionError):
                self.store.decrypt(bad)

    def test_encrypt_and_decrypt_json(self) -> None:
        payload = {
            "access_token": "tok_live_123",
            "refresh_token": "ref_live_456",
            "expires_at": 1790000000,
            "scopes": ["read", "write"],
        }
        token = self.store.encrypt_json(payload, context="mcp:srv1:oauth")
        self.assertEqual(
            self.store.decrypt_json(token, context="mcp:srv1:oauth"),
            payload,
        )
        non_json = self.store.encrypt("not-json{")
        with self.assertRaises(SecretDecryptionError):
            self.store.decrypt_json(non_json)

    def test_encrypt_and_decrypt_mapping_binds_keys(self) -> None:
        headers = {
            "Authorization": "Bearer tvly-1234567890abcdefa91f",
            "X-Api-Key": "exa-9999999999999999",
        }
        encrypted = self.store.encrypt_mapping(headers, context="mcp:srv1:headers")
        self.assertEqual(set(encrypted), set(headers))
        for raw_val, enc_val in zip(headers.values(), encrypted.values(), strict=True):
            self.assertTrue(is_encrypted_secret(enc_val))
            self.assertNotIn(raw_val, enc_val)

        self.assertEqual(
            self.store.decrypt_mapping(encrypted, context="mcp:srv1:headers"),
            headers,
        )

        # Swapping ciphertexts between keys must fail authentication.
        swapped = {
            "Authorization": encrypted["X-Api-Key"],
            "X-Api-Key": encrypted["Authorization"],
        }
        with self.assertRaises(SecretDecryptionError):
            self.store.decrypt_mapping(swapped, context="mcp:srv1:headers")

        # Wrong mapping context must fail authentication.
        with self.assertRaises(SecretDecryptionError):
            self.store.decrypt_mapping(encrypted, context="mcp:srv2:headers")

    def test_mapping_aad_prevents_boundary_and_none_context_collisions(self) -> None:
        # Splitting a colon across context and key must not collide.
        colon_enc = self.store.encrypt_mapping({"b:c": "secret"}, context="a")
        self.assertEqual(
            self.store.decrypt_mapping(colon_enc, context="a"),
            {"b:c": "secret"},
        )
        with self.assertRaises(SecretDecryptionError):
            self.store.decrypt_mapping({"c": colon_enc["b:c"]}, context="a:b")

        # None context must stay distinct from explicit string contexts like "key" or "".
        none_enc = self.store.encrypt_mapping({"token": "secret"}, context=None)
        self.assertEqual(
            self.store.decrypt_mapping(none_enc, context=None),
            {"token": "secret"},
        )
        for other_context in ("key", "", "null"):
            with self.assertRaises(SecretDecryptionError):
                self.store.decrypt_mapping(none_enc, context=other_context)

        # Single-value ciphertexts must not decrypt as mapping entries and vice versa.
        single = self.store.encrypt("secret", context="a:b")
        with self.assertRaises(SecretDecryptionError):
            self.store.decrypt_mapping({"b": single}, context="a")
        with self.assertRaises(SecretDecryptionError):
            self.store.decrypt(colon_enc["b:c"], context="a:b:c")


class TestProcessWideSecretHelpers(unittest.TestCase):
    def tearDown(self) -> None:
        configure_secrets(None)

    def test_unconfigured_raises_clear_error(self) -> None:
        configure_secrets(None)
        with self.assertRaises(SecretNotConfiguredError):
            get_secret_store()
        with self.assertRaises(SecretNotConfiguredError):
            encrypt_secret("x")
        with self.assertRaises(SecretNotConfiguredError):
            decrypt_secret("enc:v1:abc")

    def test_module_helpers_delegate_to_configured_store(self) -> None:
        configure_secrets(KEY_A)
        token = encrypt_secret("hello", context="ctx")
        self.assertEqual(decrypt_secret(token, context="ctx"), "hello")

        blob = encrypt_secret_json({"token": "abc"}, context="oauth")
        self.assertEqual(decrypt_secret_json(blob, context="oauth"), {"token": "abc"})

        mapping = encrypt_secret_mapping({"API_KEY": "secret-val"}, context="env")
        self.assertEqual(
            decrypt_secret_mapping(mapping, context="env"),
            {"API_KEY": "secret-val"},
        )

    def test_app_lifespan_configures_and_clears_secrets(self) -> None:
        configure_secrets(None)
        settings = Settings(  # type: ignore[call-arg]
            _env_file=None,
            database_url="postgres://db/app",
            **S3_SETTINGS,
            **ADMIN_SETTINGS,
            **OPENROUTER_SETTINGS,
            **SECRET_SETTINGS,
        )
        run_engine = MagicMock(recover=AsyncMock(), shutdown=AsyncMock())
        app = create_app(
            settings,
            engine=create_async_engine("sqlite+aiosqlite://"),
            run_engine=run_engine,
        )
        with TestClient(app):
            token = encrypt_secret("mcp-key")
            self.assertEqual(app.state.secrets.decrypt(token), "mcp-key")
            self.assertEqual(decrypt_secret(token), "mcp-key")
        with self.assertRaises(SecretNotConfiguredError):
            get_secret_store()


class TestMaskSecret(unittest.TestCase):
    def test_masks_prefixed_api_keys(self) -> None:
        self.assertEqual(mask_secret("tvly-1234567890abcdefa91f"), "tvly-…a91f")
        self.assertEqual(mask_secret("sk-or-v1-1234567890abcdef9999"), "sk-…9999")
        self.assertEqual(mask_secret("ghp_1234567890abcdef9876"), "ghp_…9876")
        self.assertEqual(mask_secret("lin_api_1234567890abcdef1234"), "lin_…1234")

    def test_masks_unprefixed_long_secrets(self) -> None:
        self.assertEqual(mask_secret("0123456789abcdef"), "0123…cdef")
        self.assertEqual(mask_secret("abcdef12345678909876"), "abcd…9876")

    def test_masks_bearer_header_values(self) -> None:
        self.assertEqual(
            mask_secret("Bearer tvly-1234567890abcdefa91f"),
            "Bearer tvly-…a91f",
        )
        self.assertEqual(mask_secret("bearer short"), "bearer ••••")
        self.assertEqual(mask_secret("Bearer "), "••••")

    def test_masks_medium_and_short_secrets_without_leaking(self) -> None:
        self.assertEqual(mask_secret("123456789012"), "…9012")
        self.assertEqual(mask_secret("123456789012345"), "…2345")
        for short in ("a", "ab", "secret", "12345678901"):
            self.assertEqual(mask_secret(short), "••••")
        self.assertEqual(mask_secret(""), "")

    def test_mask_secret_mapping(self) -> None:
        original = {
            "Authorization": "Bearer tvly-1234567890abcdefa91f",
            "X-Short": "tiny",
        }
        masked = mask_secret_mapping(original)
        self.assertEqual(
            masked,
            {
                "Authorization": "Bearer tvly-…a91f",
                "X-Short": "••••",
            },
        )
        self.assertEqual(original["X-Short"], "tiny")


if __name__ == "__main__":
    unittest.main()
