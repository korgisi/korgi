from __future__ import annotations

import asyncio
import importlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from pydantic_ai.tools import ToolDefinition

from src.deps import RunDeps
from src.tools import http_allowlist
from src.tools.generic_http_fetch import (
    MAX_RESPONSE_BYTES,
    MAX_TIMEOUT_MS,
    MIN_TIMEOUT_MS,
    generic_http_fetch,
)
from src.workflow import agents

fetch_mod = importlib.import_module("src.tools.generic_http_fetch")


class _ChunkedTransport(httpx.AsyncBaseTransport):
    def __init__(
        self,
        chunks: list[bytes],
        *,
        headers: dict[str, str] | None = None,
        status_code: int = 200,
    ) -> None:
        self._chunks = chunks
        self._headers = headers or {"content-type": "text/plain; charset=utf-8"}
        self._status_code = status_code
        self.chunks_yielded = 0
        self.last_timeout: httpx.Timeout | None = None

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.last_timeout = request.extensions.get("timeout")

        class _Stream(httpx.AsyncByteStream):
            def __init__(self, outer: _ChunkedTransport) -> None:
                self._outer = outer

            async def __aiter__(self):
                for chunk in self._outer._chunks:
                    self._outer.chunks_yielded += 1
                    yield chunk

        return httpx.Response(
            self._status_code,
            headers=self._headers,
            stream=_Stream(self),
            request=request,
        )


class TestGenericHttpFetchCaps(unittest.IsolatedAsyncioTestCase):
    async def test_response_body_is_truncated_at_max_response_bytes(self) -> None:
        transport = _ChunkedTransport(
            [b"a" * 600, b"b" * 600, b"c" * 600],
            headers={"content-type": "text/plain"},
        )
        with (
            patch.object(http_allowlist, "ALLOWED_HOSTS", frozenset({"api.example.com"})),
            patch.object(fetch_mod, "ALLOWED_HOSTS", frozenset({"api.example.com"})),
            patch.object(fetch_mod, "MAX_RESPONSE_BYTES", 1000),
            patch.object(
                fetch_mod,
                "AllowlistTransport",
                side_effect=lambda: http_allowlist.AllowlistTransport(inner=transport),
            ),
        ):
            result = await generic_http_fetch("https://api.example.com/data")

        self.assertTrue(result.ok)
        self.assertTrue(result.truncated)
        self.assertIn("[truncated response body at 1000 bytes]", result.body)
        # Stopped reading after the second chunk crossed the 1000-byte cap.
        self.assertEqual(transport.chunks_yielded, 2)

    async def test_timeout_ms_is_clamped_to_bounds(self) -> None:
        recorded_timeouts: list[httpx.Timeout] = []
        original_client = httpx.AsyncClient

        def _capture_client(*args, **kwargs):
            recorded_timeouts.append(kwargs["timeout"])
            return original_client(*args, **kwargs)

        transport = _ChunkedTransport([b'{"ok": true}'], headers={"content-type": "application/json"})
        with (
            patch.object(http_allowlist, "ALLOWED_HOSTS", frozenset({"api.example.com"})),
            patch.object(fetch_mod, "ALLOWED_HOSTS", frozenset({"api.example.com"})),
            patch.object(
                fetch_mod,
                "AllowlistTransport",
                side_effect=lambda: http_allowlist.AllowlistTransport(inner=transport),
            ),
            patch.object(fetch_mod.httpx, "AsyncClient", side_effect=_capture_client),
        ):
            high = await generic_http_fetch(
                "https://api.example.com/data", timeout_ms=999_999
            )
            low = await generic_http_fetch(
                "https://api.example.com/data", timeout_ms=10
            )

        self.assertTrue(high.ok)
        self.assertFalse(high.truncated)
        self.assertTrue(low.ok)
        self.assertEqual(recorded_timeouts[0].read, MAX_TIMEOUT_MS / 1000.0)
        self.assertEqual(recorded_timeouts[1].read, MIN_TIMEOUT_MS / 1000.0)
        self.assertGreater(MAX_RESPONSE_BYTES, 0)

    def test_generic_http_fetch_hidden_while_allowlist_is_empty(self) -> None:
        tool_defs = [
            ToolDefinition(name="calculate", description=""),
            ToolDefinition(name="generic_http_fetch", description=""),
        ]
        ctx = SimpleNamespace(deps=RunDeps(thread_id="c1", incognito=False))

        with patch.object(http_allowlist, "ALLOWED_HOSTS", frozenset()):
            hidden = asyncio.run(
                agents.hide_incognito_tools(ctx, tool_defs)  # type: ignore[arg-type]
            )
        self.assertEqual([t.name for t in hidden], ["calculate"])

        with patch.object(
            http_allowlist, "ALLOWED_HOSTS", frozenset({"api.example.com"})
        ):
            visible = asyncio.run(
                agents.hide_incognito_tools(ctx, tool_defs)  # type: ignore[arg-type]
            )
        self.assertEqual([t.name for t in visible], ["calculate", "generic_http_fetch"])

    async def test_json_with_utf8_bom_parses_from_raw_bytes(self) -> None:
        bom_json = b'\xef\xbb\xbf{"status": "ok", "count": 3}'
        transport = _ChunkedTransport(
            [bom_json],
            headers={"content-type": "application/json"},
        )
        with (
            patch.object(http_allowlist, "ALLOWED_HOSTS", frozenset({"api.example.com"})),
            patch.object(fetch_mod, "ALLOWED_HOSTS", frozenset({"api.example.com"})),
            patch.object(
                fetch_mod,
                "AllowlistTransport",
                side_effect=lambda: http_allowlist.AllowlistTransport(inner=transport),
            ),
        ):
            result = await generic_http_fetch("https://api.example.com/bom")

        self.assertTrue(result.ok)
        self.assertFalse(result.truncated)
        self.assertIn("status: ok", result.body)
        self.assertIn("count: 3", result.body)

    async def test_total_fetch_timeout_aborts_slow_drip_stream(self) -> None:
        class _SlowStreamTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                class _SlowStream(httpx.AsyncByteStream):
                    async def __aiter__(self):
                        for _ in range(10):
                            await asyncio.sleep(0.05)
                            yield b"x"

                return httpx.Response(
                    200,
                    headers={"content-type": "text/plain"},
                    stream=_SlowStream(),
                    request=request,
                )

        with (
            patch.object(http_allowlist, "ALLOWED_HOSTS", frozenset({"api.example.com"})),
            patch.object(fetch_mod, "ALLOWED_HOSTS", frozenset({"api.example.com"})),
            patch.object(fetch_mod, "MIN_TIMEOUT_MS", 50),
            patch.object(
                fetch_mod,
                "AllowlistTransport",
                side_effect=lambda: http_allowlist.AllowlistTransport(
                    inner=_SlowStreamTransport()
                ),
            ),
        ):
            result = await generic_http_fetch(
                "https://api.example.com/slow", timeout_ms=80
            )

        self.assertFalse(result.ok)
        self.assertEqual(result.status, 0)
        self.assertIn("TimeoutError", result.body)
