"""Encrypted token storage for MCP OAuth servers.

Implements the MCP SDK's `TokenStorage` protocol backed by `mcp_server.oauth_tokens`
encrypted at rest with `SECRET_KEY` via `src.core.secrets`.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from mcp.client.auth import TokenStorage
from mcp.shared.auth import (
    OAuthClientInformationFull,
    OAuthMetadata,
    OAuthToken,
    ProtectedResourceMetadata,
)
from mcp.shared.auth_utils import calculate_token_expiry
from src.core.secrets import (
    SecretDecryptionError,
    decrypt_secret_json,
    encrypt_secret_json,
)
from src.domain.mcp_server.models import (
    MCP_AUTH_STATE_AUTHENTICATED,
    MCP_AUTH_STATE_NEEDS_AUTH,
    UNSET,
)
from src.domain.mcp_server.repository import McpServerRepository

LoadOAuthBlobFn = Callable[[str], Awaitable[str | None]]
SaveOAuthBlobFn = Callable[[str, str | None, Any, Any, Any], Awaitable[None]]
OnOAuthPersistedFn = Callable[[str | None, "StoredOAuthState | None"], None]


class OAuthTokenStorageError(RuntimeError):
    """Raised when an OAuth credential write fails because the server was
    deleted, revoked, or updated concurrently by another request."""


class StoredOAuthState(BaseModel):
    """Encrypted payload stored in `mcp_server.oauth_tokens`."""

    tokens: OAuthToken | None = None
    token_expires_at: float | None = None
    client_info: OAuthClientInformationFull | None = None
    oauth_metadata: OAuthMetadata | None = None
    protected_resource_metadata: ProtectedResourceMetadata | None = None
    auth_server_url: str | None = None
    token_endpoint: str | None = None
    redirect_uri: str | None = None
    include_resource: bool = False
    client_registration: Literal["dcr", "manual"] | None = None


def server_oauth_context(server_id: str) -> str:
    return f"mcp:{server_id}:oauth"


def encrypt_oauth_state(server_id: str, state: StoredOAuthState) -> str:
    """Encrypt an MCP server's OAuth tokens, client registration, and metadata."""
    payload = state.model_dump(mode="json", exclude_none=True)
    return encrypt_secret_json(payload, context=server_oauth_context(server_id))


def decrypt_oauth_state(
    server_id: str, ciphertext: str | None
) -> StoredOAuthState | None:
    """Decrypt and validate an MCP server's stored OAuth state."""
    if not ciphertext:
        return None
    raw = decrypt_secret_json(ciphertext, context=server_oauth_context(server_id))
    if not isinstance(raw, dict):
        raise SecretDecryptionError("Decrypted OAuth state is not a JSON object")
    try:
        return StoredOAuthState.model_validate(raw)
    except ValidationError as exc:
        raise SecretDecryptionError("Decrypted OAuth state is malformed") from exc


def collect_oauth_secret_values(state: StoredOAuthState | None) -> tuple[str, ...]:
    """Extract token and client secret strings so error formatters can scrub them."""
    if state is None:
        return ()
    values: list[str] = []
    if state.tokens is not None:
        if state.tokens.access_token:
            values.append(state.tokens.access_token)
        if state.tokens.refresh_token:
            values.append(state.tokens.refresh_token)
    if state.client_info is not None and state.client_info.client_secret:
        values.append(state.client_info.client_secret)
    return tuple(values)


async def _default_load_blob(server_id: str) -> str | None:
    server = await McpServerRepository.get_by_id(server_id)
    return server.oauth_tokens if server is not None else None


async def _default_save_blob(
    server_id: str,
    encrypted_blob: str | None,
    auth_state: Any,
    last_error: Any,
    expected_oauth_tokens: Any = UNSET,
    expected_oauth_generation: Any = UNSET,
) -> None:
    updated = await McpServerRepository.set_oauth_tokens(
        server_id,
        encrypted_blob,
        auth_state=auth_state,
        last_error=last_error,
        expected_oauth_tokens=expected_oauth_tokens,
        expected_oauth_generation=expected_oauth_generation,
    )
    if updated is None:
        raise OAuthTokenStorageError(
            f"OAuth credentials for MCP server {server_id} could not be saved "
            "(server was removed or credentials changed concurrently)"
        )


class EncryptedMcpTokenStorage(TokenStorage):
    """`TokenStorage` backed by encrypted Postgres storage on `mcp_server`.

    Uses optimistic concurrency against both the encrypted `oauth_tokens`
    ciphertext (which carries a fresh random AES-GCM nonce per write) and
    `oauth_generation` so a stale refresh or `needs_auth` clear cannot
    overwrite a revocation or a newer refresh.
    """

    def __init__(
        self,
        server_id: str,
        *,
        initial_state: StoredOAuthState | None = None,
        initial_blob: str | None | Any = UNSET,
        initial_generation: int | Any = UNSET,
        load_blob: LoadOAuthBlobFn = _default_load_blob,
        save_blob: SaveOAuthBlobFn = _default_save_blob,
        on_persisted: OnOAuthPersistedFn | None = None,
    ) -> None:
        self._server_id = server_id
        self._state: StoredOAuthState | None = initial_state
        self._current_blob: Any = initial_blob
        self._current_generation: Any = initial_generation
        self._load_blob = load_blob
        self._save_blob = save_blob
        self._on_persisted = on_persisted

    def capture_write_fence(self) -> tuple[Any, Any]:
        """Return `(expected_blob, expected_generation)` captured before an async refresh."""
        return self._current_blob, self._current_generation

    async def get_state(self, *, refresh: bool = False) -> StoredOAuthState | None:
        if self._state is not None and not refresh:
            return self._state
        if self._load_blob is _default_load_blob:
            server = await McpServerRepository.get_by_id(self._server_id)
            ciphertext = server.oauth_tokens if server is not None else None
            self._current_blob = ciphertext
            self._current_generation = (
                (getattr(server, "oauth_generation", 0) or 0)
                if server is not None
                else UNSET
            )
        else:
            ciphertext = await self._load_blob(self._server_id)
            self._current_blob = ciphertext
        if not ciphertext:
            self._state = None
            return None
        self._state = decrypt_oauth_state(self._server_id, ciphertext)
        return self._state

    async def save_state(
        self,
        state: StoredOAuthState,
        *,
        auth_state: Any = UNSET,
        last_error: Any = UNSET,
        expected_blob: Any = UNSET,
        expected_generation: Any = UNSET,
    ) -> str:
        encrypted = encrypt_oauth_state(self._server_id, state)
        fence_blob = self._current_blob if expected_blob is UNSET else expected_blob
        fence_generation = (
            self._current_generation
            if expected_generation is UNSET
            else expected_generation
        )
        if self._save_blob is _default_save_blob:
            await _default_save_blob(
                self._server_id,
                encrypted,
                auth_state,
                last_error,
                fence_blob,
                fence_generation,
            )
        else:
            await self._save_blob(
                self._server_id,
                encrypted,
                auth_state,
                last_error,
                fence_blob,
            )
        self._state = state
        self._current_blob = encrypted
        if self._on_persisted is not None:
            self._on_persisted(encrypted, state)
        return encrypted

    async def get_tokens(self) -> OAuthToken | None:
        state = await self.get_state()
        return state.tokens if state is not None else None

    async def set_tokens(
        self,
        tokens: OAuthToken,
        *,
        expected_blob: Any = UNSET,
        expected_generation: Any = UNSET,
    ) -> None:
        current = self._state if self._state is not None else StoredOAuthState()
        # RFC 6749 §6: authorization servers that do not rotate refresh tokens
        # omit `refresh_token` in refresh responses; keep the existing one.
        if (
            tokens.refresh_token is None
            and current.tokens is not None
            and current.tokens.refresh_token is not None
        ):
            tokens = tokens.model_copy(
                update={"refresh_token": current.tokens.refresh_token}
            )
        updated = current.model_copy(
            update={
                "tokens": tokens,
                "token_expires_at": calculate_token_expiry(tokens.expires_in),
            }
        )
        await self.save_state(
            updated,
            auth_state=MCP_AUTH_STATE_AUTHENTICATED,
            last_error=None,
            expected_blob=expected_blob,
            expected_generation=expected_generation,
        )

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        state = await self.get_state()
        return state.client_info if state is not None else None

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        current = await self.get_state() or StoredOAuthState()
        updated = current.model_copy(update={"client_info": client_info})
        await self.save_state(updated)

    async def mark_needs_auth(self, error: str | None = None) -> None:
        """Clear expired/invalid tokens and mark the server `needs_auth`."""
        current = self._state if self._state is not None else StoredOAuthState()
        cleared = current.model_copy(update={"tokens": None, "token_expires_at": None})
        await self.save_state(
            cleared,
            auth_state=MCP_AUTH_STATE_NEEDS_AUTH,
            last_error=error,
        )
