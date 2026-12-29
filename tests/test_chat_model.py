from __future__ import annotations

import unittest

import httpx
from pydantic_ai.models.openrouter import OpenRouterModel

from src.core.chat_model import (
    DEFAULT_CHAT_MODEL_ID,
    DEFAULT_REASONING_EFFORT,
    DEFAULT_SMALL_MODEL_ID,
    bare_openrouter_model_id,
    chat_model_id,
    configure_models,
    configure_reasoning_effort,
    default_chat_model,
    default_reasoning_effort,
    openrouter_model,
    openrouter_model_settings,
    openrouter_reasoning_config,
    resolve_reasoning_model_settings,
    small_model,
    to_openrouter_model,
)
from src.core.openrouter import (
    OPENROUTER_APP_CATEGORIES,
    OPENROUTER_APP_TITLE,
    OPENROUTER_APP_URL,
    OpenRouterClient,
    configure_openrouter,
    configure_openrouter_attribution,
)


class TestToOpenrouterModel(unittest.TestCase):
    def test_prefixes_model_ids(self) -> None:
        self.assertEqual(
            to_openrouter_model("~anthropic/claude-sonnet-latest"),
            "openrouter:~anthropic/claude-sonnet-latest",
        )

    def test_keeps_openrouter_prefix(self) -> None:
        self.assertEqual(
            to_openrouter_model("openrouter:moonshotai/kimi-k3"),
            "openrouter:moonshotai/kimi-k3",
        )

    def test_bare_openrouter_model_id_strips_prefix_and_whitespace(self) -> None:
        self.assertEqual(
            bare_openrouter_model_id("  openrouter:moonshotai/kimi-k3  "),
            "moonshotai/kimi-k3",
        )
        self.assertEqual(
            bare_openrouter_model_id("~deepseek/deepseek-flash-latest"),
            "~deepseek/deepseek-flash-latest",
        )


class TestSharedOpenrouterModel(unittest.IsolatedAsyncioTestCase):
    async def asyncTearDown(self) -> None:
        configure_openrouter(None)

    async def test_constructs_openrouter_models_sharing_configured_provider(
        self,
    ) -> None:
        client = OpenRouterClient(
            "sk-or-test",
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(200, json={"data": []})
            ),
        )
        self.addAsyncCleanup(client.aclose)
        configure_openrouter(client)

        m1 = openrouter_model("openrouter:anthropic/claude-sonnet-4.5")
        m2 = openrouter_model("moonshotai/kimi-k3.2-flash")
        self.assertIsInstance(m1, OpenRouterModel)
        self.assertIsInstance(m2, OpenRouterModel)
        assert isinstance(m1, OpenRouterModel) and isinstance(m2, OpenRouterModel)
        self.assertEqual(m1.model_name, "anthropic/claude-sonnet-4.5")
        self.assertEqual(m2.model_name, "moonshotai/kimi-k3.2-flash")
        self.assertIs(m1._provider, client.provider)
        self.assertIs(m2._provider, client.provider)
        self.assertIs(m1.client, m2.client)
        self.assertIs(m1.client._client, client.http_client)
        # Non-slashed placeholder model names fall back cleanly without raising ValueError.
        self.assertEqual(openrouter_model("fake-model"), "openrouter:fake-model")


class TestConfiguredModels(unittest.TestCase):
    def tearDown(self) -> None:
        configure_models(
            default_model=DEFAULT_CHAT_MODEL_ID, small_model=DEFAULT_SMALL_MODEL_ID
        )

    def test_built_in_defaults(self) -> None:
        self.assertEqual(
            default_chat_model(), to_openrouter_model(DEFAULT_CHAT_MODEL_ID)
        )
        self.assertEqual(small_model(), to_openrouter_model(DEFAULT_SMALL_MODEL_ID))

    def test_configured_models_replace_the_defaults(self) -> None:
        configure_models(default_model="~openai/gpt", small_model="~google/mini")
        self.assertEqual(default_chat_model(), "openrouter:~openai/gpt")
        self.assertEqual(small_model(), "openrouter:~google/mini")
        self.assertEqual(chat_model_id(None), "~openai/gpt")
        self.assertEqual(chat_model_id("~x/own"), "~x/own")


class TestChatModelId(unittest.TestCase):
    def test_any_model_id_is_kept(self) -> None:
        for model_id in ("~openai/gpt", "vendor/not-in-a-catalog", "x/y:free"):
            self.assertEqual(chat_model_id(model_id), model_id)

    def test_whitespace_is_stripped(self) -> None:
        self.assertEqual(chat_model_id("  ~openai/gpt "), "~openai/gpt")

    def test_omitted_falls_back_to_default(self) -> None:
        for model_id in (None, "", "  "):
            self.assertEqual(chat_model_id(model_id), DEFAULT_CHAT_MODEL_ID)


class TestOpenrouterModelSettings(unittest.TestCase):
    def tearDown(self) -> None:
        configure_openrouter_attribution(True)

    def test_includes_attribution_headers_by_default(self) -> None:
        settings = openrouter_model_settings(parallel_tool_calls=True)
        self.assertTrue(settings["parallel_tool_calls"])
        self.assertEqual(
            settings["extra_headers"],
            {
                "HTTP-Referer": OPENROUTER_APP_URL,
                "X-OpenRouter-Title": OPENROUTER_APP_TITLE,
                "X-OpenRouter-Categories": OPENROUTER_APP_CATEGORIES,
            },
        )

    def test_omits_extra_headers_when_attribution_disabled(self) -> None:
        configure_openrouter_attribution(False)
        settings = openrouter_model_settings(parallel_tool_calls=True)
        self.assertTrue(settings["parallel_tool_calls"])
        self.assertNotIn("extra_headers", settings)

    def test_reasoning_effort_populates_openrouter_reasoning(self) -> None:
        self.assertEqual(
            openrouter_reasoning_config("low"),
            {"effort": "low", "exclude": False},
        )
        self.assertEqual(
            openrouter_reasoning_config("none"),
            {"effort": "none", "exclude": True},
        )
        settings = openrouter_model_settings(reasoning_effort="none")
        self.assertEqual(
            settings["openrouter_reasoning"],
            {"effort": "none", "exclude": True},
        )


class TestResolveReasoningModelSettings(unittest.IsolatedAsyncioTestCase):
    def tearDown(self) -> None:
        configure_openrouter(None)
        configure_reasoning_effort(DEFAULT_REASONING_EFFORT)

    async def test_applies_reasoning_only_for_reasoning_capable_models(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "deepseek/deepseek-flash-latest",
                            "name": "DeepSeek Flash",
                            "context_length": 128000,
                            "supported_parameters": ["tools", "reasoning"],
                        },
                        {
                            "id": "openai/gpt-4o-mini",
                            "name": "GPT-4o Mini",
                            "context_length": 128000,
                            "supported_parameters": ["tools"],
                        },
                    ]
                },
            )

        client = OpenRouterClient("test-key", transport=httpx.MockTransport(handler))
        configure_openrouter(client)
        configure_reasoning_effort("low")
        self.assertEqual(default_reasoning_effort(), "low")

        reasoning_settings = await resolve_reasoning_model_settings(
            "openrouter:deepseek/deepseek-flash-latest"
        )
        self.assertEqual(
            reasoning_settings,
            {"openrouter_reasoning": {"effort": "low", "exclude": False}},
        )

        non_reasoning_settings = await resolve_reasoning_model_settings(
            "openrouter:openai/gpt-4o-mini"
        )
        self.assertIsNone(non_reasoning_settings)
        await client.aclose()


if __name__ == "__main__":
    unittest.main()
