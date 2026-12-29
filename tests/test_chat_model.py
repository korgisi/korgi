from __future__ import annotations

import asyncio
import os
import unittest
from unittest.mock import patch

from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.tools import ToolDefinition

from src.core.chat_model import (
    DEFAULT_CHAT_MODEL_ID,
    DEFAULT_OPENROUTER_PROVIDER_SORT,
    DEFAULT_SMALL_MODEL_ID,
    chat_model_id,
    configure_models,
    configure_openrouter_provider_sort,
    default_chat_model,
    openrouter_model_settings,
    openrouter_provider_sort,
    small_model,
    to_openrouter_model,
)
from src.core.openrouter import (
    OPENROUTER_APP_CATEGORIES,
    OPENROUTER_APP_TITLE,
    OPENROUTER_APP_URL,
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


class TestConfiguredModels(unittest.TestCase):
    def tearDown(self) -> None:
        configure_models(
            default_model=DEFAULT_CHAT_MODEL_ID, small_model=DEFAULT_SMALL_MODEL_ID
        )

    def test_built_in_defaults(self) -> None:
        self.assertEqual(default_chat_model(), to_openrouter_model(DEFAULT_CHAT_MODEL_ID))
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
        configure_openrouter_provider_sort(DEFAULT_OPENROUTER_PROVIDER_SORT)

    def test_includes_attribution_headers_by_default(self) -> None:
        settings = openrouter_model_settings(parallel_tool_calls=True)
        self.assertTrue(settings["parallel_tool_calls"])
        self.assertEqual(
            settings["openrouter_provider"],
            {"sort": "latency", "allow_fallbacks": True},
        )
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

    def test_sticky_session_id_and_cache_control_and_fresh_dicts(self) -> None:
        self.assertEqual(openrouter_provider_sort(), "latency")
        configure_openrouter_provider_sort("throughput")
        first = openrouter_model_settings(
            session_id=" chat-42 ",
            parallel_tool_calls=True,
            cache_control=True,
        )
        second = openrouter_model_settings(
            session_id="chat-42",
            parallel_tool_calls=True,
            cache_control=True,
        )
        self.assertEqual(
            first["openrouter_provider"],
            {"sort": "throughput", "allow_fallbacks": True},
        )
        self.assertTrue(first["openrouter_cache_instructions"])
        self.assertTrue(first["openrouter_cache_tool_definitions"])
        self.assertTrue(first["openrouter_cache_messages"])
        self.assertEqual(first["extra_body"], {"session_id": "chat-42"})
        self.assertEqual(first["extra_headers"]["x-session-id"], "chat-42")
        self.assertEqual(first["extra_headers"]["HTTP-Referer"], OPENROUTER_APP_URL)

        first["extra_body"]["mutated"] = True  # type: ignore[index]
        self.assertNotIn("mutated", second["extra_body"])  # type: ignore[operator]

    def test_openrouter_model_serialization_for_anthropic_and_gemini(self) -> None:
        async def serialize(model_id: str) -> tuple[dict, list[dict], list[dict]]:
            with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
                model = OpenRouterModel(model_id)
            settings = openrouter_model_settings(
                session_id="chat-sticky-1",
                parallel_tool_calls=True,
                cache_control=True,
            )
            params = ModelRequestParameters(
                function_tools=[ToolDefinition(name="calculate", description="Math")],
                allow_text_output=True,
            )
            prepared_settings, prepared_params = model.prepare_request(settings, params)
            request = ModelRequest(
                parts=[UserPromptPart(content="Hello")],
                instructions="Static system instructions",
            )
            messages = await model._map_messages(
                [request], prepared_params, model_settings=prepared_settings
            )
            tools, _ = model._get_tool_choice(prepared_settings, prepared_params)
            return dict(prepared_settings), list(messages), list(tools or [])

        claude_settings, claude_msgs, claude_tools = asyncio.run(
            serialize("anthropic/claude-sonnet-4.5")
        )
        self.assertEqual(
            claude_settings["extra_body"],
            {
                "session_id": "chat-sticky-1",
                "provider": {"sort": "latency", "allow_fallbacks": True},
            },
        )
        self.assertEqual(
            claude_settings["extra_headers"]["x-session-id"], "chat-sticky-1"
        )
        self.assertEqual(
            claude_msgs[0]["content"][-1]["cache_control"]["type"], "ephemeral"
        )
        self.assertEqual(
            claude_msgs[-1]["content"][-1]["cache_control"]["type"], "ephemeral"
        )
        self.assertEqual(claude_tools[-1]["cache_control"]["type"], "ephemeral")

        gemini_settings, gemini_msgs, _ = asyncio.run(
            serialize("google/gemini-2.5-flash")
        )
        self.assertEqual(
            gemini_settings["extra_body"],
            {
                "session_id": "chat-sticky-1",
                "provider": {"sort": "latency", "allow_fallbacks": True},
            },
        )
        self.assertEqual(
            gemini_settings["extra_headers"]["x-session-id"], "chat-sticky-1"
        )
        self.assertEqual(
            gemini_msgs[0]["content"][-1]["cache_control"], {"type": "ephemeral"}
        )
        self.assertEqual(
            gemini_msgs[-1]["content"][-1]["cache_control"], {"type": "ephemeral"}
        )


if __name__ == "__main__":
    unittest.main()
