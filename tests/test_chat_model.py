from __future__ import annotations

import unittest

from src.core.chat_model import (
    DEFAULT_CHAT_MODEL_ID,
    DEFAULT_SMALL_MODEL_ID,
    chat_model_id,
    configure_models,
    default_chat_model,
    small_model,
    to_openrouter_model,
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


if __name__ == "__main__":
    unittest.main()
