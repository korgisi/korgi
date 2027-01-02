"""OpenRouter client: model list parsing and caching, key check."""

from __future__ import annotations

import asyncio
import unittest

import httpx

from src.core.openrouter import (
    OPENROUTER_APP_CATEGORIES,
    OPENROUTER_APP_TITLE,
    OPENROUTER_APP_URL,
    OpenRouterClient,
    OpenRouterError,
    OpenRouterKeyRejectedError,
    configure_openrouter_attribution,
    openrouter_attribution_headers,
    parse_model,
    price_per_million,
)

GROK = {
    "id": "~x-ai/grok-latest",
    "name": "xAI: Grok",
    "context_length": 500000,
    "architecture": {"input_modalities": ["text", "image", "file"]},
    "pricing": {"prompt": "0.000002", "completion": "0.000006"},
    "supported_parameters": ["temperature", "tools", "reasoning"],
}
ROUTER = {
    "id": "openrouter/auto",
    "name": "Auto Router",
    "context_length": 2000000,
    "architecture": {"input_modalities": ["text"]},
    "pricing": {"prompt": "-1", "completion": "-1"},
    "supported_parameters": [],
}


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Upstream:
    """A scripted OpenRouter: answers each request with the next response."""

    def __init__(self, *responses: httpx.Response | Exception) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        response = (
            self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        )
        if isinstance(response, Exception):
            raise response
        return response


def models_response(*models: dict) -> httpx.Response:
    return httpx.Response(200, json={"data": list(models)})


def make_client(upstream: Upstream, clock: FakeClock | None = None) -> OpenRouterClient:
    return OpenRouterClient(
        "sk-or-test",
        transport=httpx.MockTransport(upstream),
        models_ttl=100,
        clock=clock or FakeClock(),
    )


class TestParseModel(unittest.TestCase):
    def test_reads_context_pricing_and_capabilities(self) -> None:
        model = parse_model(GROK)
        assert model is not None
        self.assertEqual(model.id, "~x-ai/grok-latest")
        self.assertEqual(model.name, "xAI: Grok")
        self.assertEqual(model.context_length, 500000)
        self.assertEqual(model.prompt_price, 2.0)
        self.assertEqual(model.completion_price, 6.0)
        self.assertTrue(model.tools)
        self.assertTrue(model.images)
        self.assertTrue(model.reasoning)
        self.assertEqual(model.input_modalities, ("text", "image", "file"))
        self.assertEqual(model.output_modalities, ("text",))

    def test_parses_and_normalizes_output_modalities(self) -> None:
        model = parse_model(
            {
                "id": "google/gemini-image",
                "name": "Gemini Image",
                "architecture": {
                    "input_modalities": ["text", "image"],
                    "output_modalities": ["Text", "image", "image", "", "AUDIO"],
                },
            }
        )
        assert model is not None
        self.assertEqual(model.input_modalities, ("text", "image"))
        self.assertEqual(model.output_modalities, ("text", "image", "audio"))

        fallback = parse_model(
            {
                "id": "google/text-only",
                "architecture": {"output_modalities": []},
            }
        )
        assert fallback is not None
        self.assertEqual(fallback.input_modalities, ("text",))
        self.assertEqual(fallback.output_modalities, ("text",))

    def test_router_models_have_no_price_and_no_capabilities(self) -> None:
        model = parse_model(ROUTER)
        assert model is not None
        self.assertIsNone(model.prompt_price)
        self.assertIsNone(model.completion_price)
        self.assertFalse(model.tools)
        self.assertFalse(model.images)
        self.assertFalse(model.reasoning)

    def test_missing_fields_fall_back(self) -> None:
        model = parse_model({"id": "a/b"})
        assert model is not None
        self.assertEqual(model.name, "a/b")
        self.assertIsNone(model.context_length)
        self.assertIsNone(model.prompt_price)

    def test_entries_without_an_id_are_dropped(self) -> None:
        self.assertIsNone(parse_model({"name": "x"}))
        self.assertIsNone(parse_model({"id": ""}))

    def test_price_conversion(self) -> None:
        self.assertEqual(price_per_million("0.00000075"), 0.75)
        self.assertEqual(price_per_million("0"), 0.0)
        for value in (None, "", "free", "-1"):
            self.assertIsNone(price_per_million(value))


class TestListModels(unittest.IsolatedAsyncioTestCase):
    async def test_fetches_with_the_key_and_skips_bad_entries(self) -> None:
        upstream = Upstream(models_response(GROK, {"name": "no id"}, ROUTER))
        client = make_client(upstream)
        self.addAsyncCleanup(client.aclose)

        models = await client.list_models()

        self.assertEqual(
            [m.id for m in models], ["~x-ai/grok-latest", "openrouter/auto"]
        )
        self.assertEqual(upstream.requests[0].url.path, "/api/v1/models")
        self.assertEqual(
            upstream.requests[0].headers["authorization"], "Bearer sk-or-test"
        )
        self.assertEqual(
            upstream.requests[0].headers["http-referer"], OPENROUTER_APP_URL
        )
        self.assertEqual(
            upstream.requests[0].headers["x-openrouter-title"], OPENROUTER_APP_TITLE
        )
        self.assertEqual(
            upstream.requests[0].headers["x-openrouter-categories"],
            OPENROUTER_APP_CATEGORIES,
        )
        self.assertNotIn("x-openrouter-app-visibility", upstream.requests[0].headers)

    async def test_output_modalities_for_strips_prefix_and_variant(self) -> None:
        image_model = {
            **GROK,
            "id": "google/gemini-image",
            "architecture": {
                "input_modalities": ["text"],
                "output_modalities": ["image", "text"],
            },
        }
        client = make_client(Upstream(models_response(image_model)))
        self.addAsyncCleanup(client.aclose)

        self.assertEqual(
            await client.output_modalities_for("openrouter:google/gemini-image"),
            ("image", "text"),
        )
        self.assertEqual(
            await client.output_modalities_for("google/gemini-image:free"),
            ("image", "text"),
        )
        self.assertEqual(
            await client.output_modalities_for("unknown/model"),
            (),
        )

    def test_models_schema_serializes_output_modalities_camel_case(self) -> None:
        from src.api.schemas.models import (
            ModelCapabilities,
            ModelOption,
            ModelPricing,
        )

        option = ModelOption(
            id="google/gemini-image",
            name="Gemini Image",
            context_length=128000,
            pricing=ModelPricing(prompt=0.5, completion=2.0),
            capabilities=ModelCapabilities(tools=False, images=True, reasoning=False),
            output_modalities=["image", "text"],
        )
        dumped = option.model_dump(by_alias=True)
        self.assertEqual(dumped["outputModalities"], ["image", "text"])

    async def test_serves_the_cache_until_the_ttl_ends(self) -> None:
        updated_grok = {**GROK, "name": "xAI: Grok v2"}
        upstream = Upstream(models_response(GROK), models_response(updated_grok))
        clock = FakeClock()
        client = make_client(upstream, clock)
        self.addAsyncCleanup(client.aclose)

        first = await client.list_models()
        self.assertEqual([m.name for m in first], ["xAI: Grok"])
        clock.now += 99
        await client.list_models()
        self.assertEqual(len(upstream.requests), 1)

        # Past TTL: returns the stale cached value immediately and refreshes in the background.
        clock.now += 2
        stale = await client.list_models()
        self.assertEqual([m.name for m in stale], ["xAI: Grok"])
        assert client._fetch_task is not None
        await client._fetch_task
        self.assertEqual(len(upstream.requests), 2)
        refreshed = await client.list_models()
        self.assertEqual([m.name for m in refreshed], ["xAI: Grok v2"])

    async def test_serves_the_last_list_when_a_refresh_fails(self) -> None:
        upstream = Upstream(models_response(GROK), httpx.Response(503))
        clock = FakeClock()
        client = make_client(upstream, clock)
        self.addAsyncCleanup(client.aclose)
        await client.list_models()

        clock.now += 101
        models = await client.list_models()
        assert client._fetch_task is not None
        await client._fetch_task

        self.assertEqual([m.id for m in models], ["~x-ai/grok-latest"])
        self.assertEqual(len(upstream.requests), 2)
        # Backed off for MODELS_RETRY_SECONDS (60s), so calling at +30s does not retry yet.
        clock.now += 30
        await client.list_models()
        self.assertIsNone(client._fetch_task)
        self.assertEqual(len(upstream.requests), 2)
        # Retried once the 60s retry window passes, not after the full TTL.
        clock.now += 31
        await client.list_models()
        assert client._fetch_task is not None
        await client._fetch_task
        self.assertEqual(len(upstream.requests), 3)

    async def test_expired_ttl_does_not_block_on_slow_upstream_and_deduplicates(
        self,
    ) -> None:
        refresh_started = asyncio.Event()
        refresh_gate = asyncio.Event()
        calls = 0
        updated_grok = {**GROK, "context_length": 1_000_000}

        class GatedTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(
                self, request: httpx.Request
            ) -> httpx.Response:
                nonlocal calls
                calls += 1
                if calls == 1:
                    return models_response(GROK)
                refresh_started.set()
                await refresh_gate.wait()
                return models_response(updated_grok)

        clock = FakeClock()
        client = OpenRouterClient(
            "sk-or-test",
            transport=GatedTransport(),
            models_ttl=100,
            clock=clock,
        )
        self.addAsyncCleanup(client.aclose)

        self.assertEqual(await client.context_length_for("~x-ai/grok-latest"), 500000)
        self.assertEqual(calls, 1)

        # Expire TTL while the upstream /models endpoint is blocked behind refresh_gate.
        clock.now += 150
        stale_len = await asyncio.wait_for(
            client.context_length_for("~x-ai/grok-latest"),
            timeout=0.1,
        )
        self.assertEqual(stale_len, 500000)
        concurrent_lists = await asyncio.wait_for(
            asyncio.gather(*(client.list_models() for _ in range(8))),
            timeout=0.1,
        )
        for items in concurrent_lists:
            self.assertEqual(items[0].context_length, 500000)

        await asyncio.wait_for(refresh_started.wait(), timeout=1.0)
        # Only one deduplicated background refresh was started despite 9 stale reads.
        self.assertEqual(calls, 2)
        self.assertFalse(refresh_gate.is_set())

        refresh_gate.set()
        if client._fetch_task is not None:
            await client._fetch_task
        self.assertEqual(
            await client.context_length_for("~x-ai/grok-latest"), 1_000_000
        )
        self.assertEqual(calls, 2)

    async def test_raises_when_there_is_no_list_yet(self) -> None:
        for response in (
            httpx.Response(500),
            httpx.Response(200, json={"unexpected": True}),
            httpx.Response(200, json={"data": None}),
            httpx.Response(200, json={"data": "error"}),
            httpx.ConnectError("down"),
        ):
            client = make_client(Upstream(response))
            with self.assertRaises(OpenRouterError):
                await client.list_models()
            await client.aclose()

    async def test_malformed_swr_refresh_preserves_cached_catalog_and_backs_off(
        self,
    ) -> None:
        upstream = Upstream(
            models_response(GROK),
            httpx.Response(200, json={"data": None}),
            httpx.Response(200, json={"data": "error"}),
        )
        clock = FakeClock()
        client = make_client(upstream, clock)
        self.addAsyncCleanup(client.aclose)

        self.assertEqual(
            [m.id for m in await client.list_models()], ["~x-ai/grok-latest"]
        )

        # Expired TTL + `{"data": null}` keeps the cached catalog and backs off 60s.
        clock.now += 101
        stale = await client.list_models()
        assert client._fetch_task is not None
        await client._fetch_task
        self.assertEqual([m.id for m in stale], ["~x-ai/grok-latest"])
        self.assertEqual(
            [m.id for m in await client.list_models()], ["~x-ai/grok-latest"]
        )
        self.assertEqual(len(upstream.requests), 2)

        clock.now += 30
        await client.list_models()
        self.assertIsNone(client._fetch_task)
        self.assertEqual(len(upstream.requests), 2)

        # Past the 60s retry window, `{"data": "error"}` also keeps the catalog intact.
        clock.now += 31
        await client.list_models()
        assert client._fetch_task is not None
        await client._fetch_task
        self.assertEqual(
            [m.id for m in await client.list_models()], ["~x-ai/grok-latest"]
        )
        self.assertEqual(len(upstream.requests), 3)

    async def test_a_rejected_key_is_reported_as_such(self) -> None:
        client = make_client(Upstream(httpx.Response(401, json={"error": {}})))
        self.addAsyncCleanup(client.aclose)
        with self.assertRaises(OpenRouterKeyRejectedError):
            await client.list_models()

    async def test_context_length_for_reads_cached_model_list(self) -> None:
        updated_grok = {**GROK, "context_length": 1_000_000}
        upstream = Upstream(
            models_response(GROK, ROUTER, {"id": "a/b"}),
            models_response(updated_grok),
        )
        clock = FakeClock()
        client = make_client(upstream, clock)
        self.addAsyncCleanup(client.aclose)

        self.assertEqual(await client.context_length_for("~x-ai/grok-latest"), 500000)
        self.assertEqual(
            await client.context_length_for("openrouter:~x-ai/grok-latest"), 500000
        )
        self.assertEqual(
            await client.context_length_for("  openrouter:~x-ai/grok-latest  "),
            500000,
        )
        self.assertEqual(
            await client.context_length_for("openrouter:~x-ai/grok-latest:nitro"),
            500000,
        )
        self.assertIsNone(await client.context_length_for("a/b"))
        self.assertIsNone(await client.context_length_for("unknown/model"))
        self.assertEqual(len(upstream.requests), 1)

        # Past TTL: serves cached context length immediately and updates once SWR finishes.
        clock.now += 101
        self.assertEqual(await client.context_length_for("~x-ai/grok-latest"), 500000)
        assert client._fetch_task is not None
        await client._fetch_task
        self.assertEqual(
            await client.context_length_for("~x-ai/grok-latest"), 1_000_000
        )
        self.assertIsNone(await client.context_length_for("openrouter/auto"))
        self.assertEqual(len(upstream.requests), 2)


class TestCheckKey(unittest.IsolatedAsyncioTestCase):
    async def test_accepts_a_valid_key(self) -> None:
        upstream = Upstream(httpx.Response(200, json={"data": {}}))
        client = make_client(upstream)
        self.addAsyncCleanup(client.aclose)
        await client.check_key()
        self.assertEqual(upstream.requests[0].url.path, "/api/v1/key")

    async def test_rejects_a_refused_key(self) -> None:
        for status in (401, 403):
            client = make_client(Upstream(httpx.Response(status)))
            with self.assertRaises(OpenRouterKeyRejectedError):
                await client.check_key()
            await client.aclose()

    async def test_an_unreachable_openrouter_is_not_a_rejection(self) -> None:
        for response in (httpx.ConnectError("down"), httpx.Response(500)):
            client = make_client(Upstream(response))
            with self.assertRaises(OpenRouterError) as caught:
                await client.check_key()
            self.assertNotIsInstance(caught.exception, OpenRouterKeyRejectedError)
            await client.aclose()


class TestAttributionHeaders(unittest.IsolatedAsyncioTestCase):
    def tearDown(self) -> None:
        configure_openrouter_attribution(True)

    def test_defaults_include_public_attribution_headers(self) -> None:
        self.assertEqual(
            openrouter_attribution_headers(),
            {
                "HTTP-Referer": OPENROUTER_APP_URL,
                "X-OpenRouter-Title": OPENROUTER_APP_TITLE,
                "X-OpenRouter-Categories": OPENROUTER_APP_CATEGORIES,
            },
        )
        self.assertNotIn(
            "X-OpenRouter-App-Visibility", openrouter_attribution_headers()
        )

    def test_opt_out_returns_empty_headers(self) -> None:
        configure_openrouter_attribution(False)
        self.assertEqual(openrouter_attribution_headers(), {})
        self.assertEqual(
            openrouter_attribution_headers(enabled=True),
            {
                "HTTP-Referer": OPENROUTER_APP_URL,
                "X-OpenRouter-Title": OPENROUTER_APP_TITLE,
                "X-OpenRouter-Categories": OPENROUTER_APP_CATEGORIES,
            },
        )

    async def test_client_omits_attribution_headers_when_disabled(self) -> None:
        upstream = Upstream(httpx.Response(200, json={"data": {}}))
        client = OpenRouterClient(
            "sk-or-test",
            transport=httpx.MockTransport(upstream),
            attribution_enabled=False,
        )
        self.addAsyncCleanup(client.aclose)

        await client.check_key()

        headers = upstream.requests[0].headers
        self.assertEqual(headers["authorization"], "Bearer sk-or-test")
        self.assertNotIn("http-referer", headers)
        self.assertNotIn("x-openrouter-title", headers)
        self.assertNotIn("x-openrouter-categories", headers)


class TestInputModalitiesAndToolsCache(unittest.IsolatedAsyncioTestCase):
    async def test_caches_input_modalities_and_tools_with_single_fetch(self) -> None:
        upstream = Upstream(models_response(GROK, ROUTER))
        client = make_client(upstream)
        self.addAsyncCleanup(client.aclose)

        self.assertEqual(
            await client.input_modalities_for("openrouter:~x-ai/grok-latest"),
            ("text", "image", "file"),
        )
        self.assertEqual(
            client.cached_input_modalities_for("~x-ai/grok-latest:free"),
            ("text", "image", "file"),
        )
        self.assertTrue(await client.supports_tools("~x-ai/grok-latest"))
        self.assertFalse(await client.supports_tools("openrouter/auto"))
        self.assertIsNone(await client.supports_tools("unknown/model"))
        self.assertEqual(await client.input_modalities_for("unknown/model"), ())
        self.assertEqual(len(upstream.requests), 1)


if __name__ == "__main__":
    unittest.main()
