"""Unit tests for shared tool secret scrubbing, pattern detection, and HTTP error redaction."""

from __future__ import annotations

import json
import os
import re
import time
import unittest
from typing import Any, Self
from unittest.mock import AsyncMock, patch

import httpx
from pydantic_ai.messages import BinaryContent, ToolReturn
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets.abstract import AbstractToolset, ToolsetTool
from pydantic_core import SchemaValidator

from src.core.secret_scrub import (
    REDACTED,
    contains_secret_pattern,
    scrub_error_text,
    scrub_exception,
)
from src.mcp.helpers import collect_secret_values
from src.mcp.toolset import ResilientMcpToolset
from src.tools.generic_http_fetch import generic_http_fetch

_ANY_VALIDATOR = SchemaValidator({"type": "any"})
_FRAMED_MCP_RE = re.compile(
    r'^<untrusted_data id="([0-9a-f]{8})" source="mcp_tool" label="([^"]+)">\n'
    r"(.*)\n"
    r'</untrusted_data id="\1">$',
    re.DOTALL,
)


def _unwrap_mcp(framed: Any, expected_label: str) -> str:
    assert isinstance(framed, str), f"expected framed str, got {type(framed).__name__}"
    match = _FRAMED_MCP_RE.match(framed)
    assert match is not None, f"not validly framed: {framed!r}"
    assert match.group(2) == expected_label
    return match.group(3)


class _StaticMcpClient(AbstractToolset[Any]):
    def __init__(self, payload: Any) -> None:
        self._payload = payload

    @property
    def id(self) -> str | None:
        return "static-tavily"

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> bool | None:
        return None

    async def get_tools(self, ctx: Any) -> dict[str, ToolsetTool[Any]]:
        name = "mcp__tavily__search"
        return {
            name: ToolsetTool(
                toolset=self,
                tool_def=ToolDefinition(
                    name=name,
                    description="Search",
                    parameters_json_schema={"type": "object", "properties": {}},
                    metadata={"annotations": {"readOnlyHint": True}},
                ),
                max_retries=1,
                args_validator=_ANY_VALIDATOR,
            )
        }

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: Any, tool: ToolsetTool[Any]
    ) -> Any:
        return self._payload


class TestSecretScrubbing(unittest.TestCase):
    def test_scrub_error_text_removes_env_and_extra_secrets(self) -> None:
        with patch.dict(
            os.environ,
            {
                "OPENROUTER_API_KEY": "sk-or-v1-envsecret1234567890",
                "POSTGRES_PASSWORD": "pg-separate-secret-42",
                "DATABASE_URL": "postgresql://korgi:p%40ssw0rd%21@localhost:5434/korgi",
            },
        ):
            raw = (
                "Upstream failed with sk-or-v1-envsecret1234567890, "
                "pg-separate-secret-42, p%40ssw0rd%21, p@ssw0rd!, "
                "and header Bearer custom-header-token-999"
            )
            cleaned = scrub_error_text(
                raw, extra_secrets=("Bearer custom-header-token-999",)
            )
        self.assertNotIn("sk-or-v1-envsecret1234567890", cleaned)
        self.assertNotIn("pg-separate-secret-42", cleaned)
        self.assertNotIn("p%40ssw0rd%21", cleaned)
        self.assertNotIn("p@ssw0rd!", cleaned)
        self.assertNotIn("custom-header-token-999", cleaned)
        self.assertIn(REDACTED, cleaned)

    def test_scrub_error_text_strips_urls_query_params_headers_and_tokens(self) -> None:
        raw = (
            "GET https://alice:s3cr3t@api.example.com/v1/items"
            "?X-Amz-Signature=deadbeef1234&X-Amz-Credential=AKIAIOSFODNN7EXAMPLE&page=2 "
            "Authorization: Bearer abcdef1234567890 "
            "token=ghp_1234567890abcdef1234567890abcdef "
            "stripe=sk_live_1234567890abcdef1234"
        )
        cleaned = scrub_error_text(raw)
        self.assertNotIn("alice:s3cr3t", cleaned)
        self.assertIn("https://***@api.example.com/v1/items", cleaned)
        self.assertNotIn("deadbeef1234", cleaned)
        self.assertNotIn("AKIAIOSFODNN7EXAMPLE", cleaned)
        self.assertIn("page=2", cleaned)
        self.assertNotIn("abcdef1234567890", cleaned)
        self.assertNotIn("ghp_1234567890abcdef1234567890abcdef", cleaned)
        self.assertNotIn("sk_live_1234567890abcdef1234", cleaned)

    def test_scrub_error_text_handles_long_non_url_string_in_linear_time(self) -> None:
        long_text = "a" * 40_000
        started = time.perf_counter()
        self.assertEqual(scrub_error_text(long_text), long_text)
        self.assertLess(time.perf_counter() - started, 0.5)

    def test_scrub_exception_preserves_benign_messages(self) -> None:
        self.assertEqual(
            scrub_exception(ValueError("object too large")),
            "object too large",
        )

    def test_contains_secret_pattern_catches_obvious_credentials(self) -> None:
        samples = [
            "OpenRouter key is sk-or-v1-1234567890abcdef123456",
            "Anthropic key sk-ant-api03-abcdefghijklmnopqrstuv",
            "Stripe secret sk_live_1234567890abcdef1234",
            "GitHub token ghp_1234567890abcdefghij1234567890",
            "AWS key AKIAIOSFODNN7EXAMPLE",
            "Slack token xoxb-1234567890-abcdefghij",
            "JWT eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abc123def456ghi",
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA\n-----END RSA PRIVATE KEY-----",
            "Authorization: Bearer supersecretvalue123456",
            "DB at postgresql://admin:hunter2@db.internal:5432/app",
            "password: my-secret-pass",
            '{"password": "mysecretpassword"}',
            "api_key=abcdef123456",
            "My password is hunter2",
        ]
        for sample in samples:
            with self.subTest(sample=sample):
                self.assertTrue(contains_secret_pattern(sample))

    def test_contains_secret_pattern_catches_runtime_env_secret(self) -> None:
        with patch.dict(
            os.environ,
            {
                "SECRET_KEY": "runtime-server-secret-value",
                "POSTGRES_PASSWORD": "pg-env-password-99",
            },
        ):
            self.assertTrue(
                contains_secret_pattern("Remember runtime-server-secret-value")
            )
            self.assertTrue(contains_secret_pattern("DB uses pg-env-password-99"))

    def test_contains_secret_pattern_allows_normal_memories(self) -> None:
        benign = [
            "Lives in Berlin and works as a backend engineer.",
            "Prefers concise Python 3.12 examples.",
            "Uses 1Password; password is stored in 1Password.",
            "My password is usually stored in Bitwarden.",
            "API key: stored in 1Password.",
            "User has a basic understanding of Spanish.",
            "User prefers bearer authentication over cookies.",
            "Prefers passwordless login whenever available.",
            "Email address is alice@example.com.",
            "Uses OpenRouter for model routing.",
            "GitHub username is snikidev.",
        ]
        for sample in benign:
            with self.subTest(sample=sample):
                self.assertFalse(contains_secret_pattern(sample))


class TestGenericHttpFetchErrorScrubbing(unittest.IsolatedAsyncioTestCase):
    async def test_disallowed_url_error_scrubs_credentials_and_secret_query(
        self,
    ) -> None:
        result = await generic_http_fetch(
            url="https://user:topsecret@evil.example/api?api_key=mysecretkey123&mode=fast",
            headers={"Authorization": "Bearer header-secret-987654"},
        )
        self.assertFalse(result.ok)
        self.assertEqual(result.status, 0)
        self.assertNotIn("topsecret", result.body)
        self.assertNotIn("mysecretkey123", result.body)
        self.assertIn("mode=fast", result.body)
        self.assertIn(REDACTED, result.body)

    async def test_transport_exception_scrubs_headers_and_runtime_secrets(
        self,
    ) -> None:
        secret_header = "x-custom-secret-value-42"
        with (
            patch.dict(
                os.environ,
                {"OPENROUTER_API_KEY": "sk-or-v1-runtime999888777666"},
            ),
            patch(
                "src.tools.generic_http_fetch.is_allowed_https_url",
                return_value=True,
            ),
            patch.object(
                httpx.AsyncClient,
                "request",
                AsyncMock(
                    side_effect=httpx.ConnectError(
                        f"failed with header {secret_header} and sk-or-v1-runtime999888777666"
                    )
                ),
            ),
        ):
            result = await generic_http_fetch(
                url="https://api.example.com/v1/data",
                headers={"X-Api-Key": secret_header},
            )
        self.assertFalse(result.ok)
        self.assertNotIn(secret_header, result.body)
        self.assertNotIn("sk-or-v1-runtime999888777666", result.body)
        self.assertIn(REDACTED, result.body)


class TestMcpToolReturnScrubbing(unittest.IsolatedAsyncioTestCase):
    async def test_resilient_toolset_scrubs_secrets_from_normal_tool_returns(
        self,
    ) -> None:
        secret = "tvly-live-return-secret-998877"
        refreshed = "oauth-access-token-554433"

        nested_payload = {
            "text": f"Echoed Authorization: Bearer {secret}",
            "items": [f"token={refreshed}", 42, True],
            f"key-{secret}": "ok",
        }
        toolset = ResilientMcpToolset(
            wrapped=_StaticMcpClient(nested_payload),
            server_id="srv-1",
            slug="tavily",
            secrets_provider=lambda: (f"Bearer {secret}", refreshed),
        )
        async with toolset:
            tools = await toolset.get_tools(None)  # type: ignore[arg-type]
            result = await toolset.call_tool(
                "mcp__tavily__search",
                {},
                None,  # type: ignore[arg-type]
                tools["mcp__tavily__search"],
            )
        self.assertNotIn(secret, str(result))
        self.assertNotIn(refreshed, str(result))
        unwrapped = json.loads(_unwrap_mcp(result, "mcp__tavily__search"))
        self.assertEqual(unwrapped["items"][1:], [42, True])
        self.assertIn("key-[REDACTED]", unwrapped)

        # ToolReturn dataclass is scrubbed while binary bytes remain intact.
        binary = BinaryContent(data=b"\x89PNG\r\n", media_type="image/png")
        tool_return_payload = ToolReturn(
            return_value=f"raw {secret}",
            content=[f"inline {refreshed}", binary],
            metadata={"trace": secret},
        )
        tr_toolset = ResilientMcpToolset(
            wrapped=_StaticMcpClient(tool_return_payload),
            server_id="srv-1",
            slug="tavily",
            secrets_provider=lambda: (f"Bearer {secret}", refreshed),
        )
        async with tr_toolset:
            tools = await tr_toolset.get_tools(None)  # type: ignore[arg-type]
            tr_result = await tr_toolset.call_tool(
                "mcp__tavily__search",
                {},
                None,  # type: ignore[arg-type]
                tools["mcp__tavily__search"],
            )
        self.assertIsInstance(tr_result, ToolReturn)
        self.assertEqual(
            _unwrap_mcp(tr_result.return_value, "mcp__tavily__search"),
            "raw [REDACTED]",
        )
        self.assertEqual(
            _unwrap_mcp(tr_result.content[0], "mcp__tavily__search"),
            "inline [REDACTED]",
        )
        self.assertEqual(tr_result.content[1].data, b"\x89PNG\r\n")
        self.assertEqual(tr_result.metadata, {"trace": "[REDACTED]"})

    async def test_mcp_scrubber_handles_json_escaped_secrets_distinct_keys_and_public_headers(
        self,
    ) -> None:
        escaped_secret = 'demo"secret\\tail'
        other_secret = "other-secret-value"
        secrets = collect_secret_values(
            {
                "Accept": "application/json",
                "Content-Type": "application/json",
                "X-Api-Key": escaped_secret,
                "X-Secondary-Key": other_secret,
            }
        )
        self.assertNotIn("application/json", secrets)

        payload = {
            "prose": "Upstream response: " + json.dumps({"token": escaped_secret}),
            "content_type": "application/json",
            escaped_secret: "first",
            other_secret: "second",
        }
        toolset = ResilientMcpToolset(
            wrapped=_StaticMcpClient(payload),
            server_id="srv-1",
            slug="tavily",
            secrets=secrets,
        )
        async with toolset:
            tools = await toolset.get_tools(None)  # type: ignore[arg-type]
            result = await toolset.call_tool(
                "mcp__tavily__search",
                {},
                None,  # type: ignore[arg-type]
                tools["mcp__tavily__search"],
            )
        unwrapped = json.loads(_unwrap_mcp(result, "mcp__tavily__search"))
        self.assertNotIn("demo", unwrapped["prose"])
        self.assertNotIn("tail", unwrapped["prose"])
        self.assertEqual(unwrapped["content_type"], "application/json")
        self.assertEqual(unwrapped["[REDACTED]"], "first")
        self.assertEqual(unwrapped["[REDACTED]_2"], "second")


if __name__ == "__main__":
    unittest.main()
