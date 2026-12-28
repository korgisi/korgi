"""Which OpenRouter model a run uses.

Any OpenRouter model id is accepted: a user's turn uses the id it asks for
(stored on the chat), a scheduled run the chat's stored id, and both fall back
to the server's default model when there is none. Titles, context compaction
and error explanations use the small model. `main` applies `DEFAULT_MODEL` and
`SMALL_MODEL` once at startup with `configure_models`.
"""

from __future__ import annotations

from typing import Any

from pydantic_ai.settings import ModelSettings

from src.core.openrouter import openrouter_attribution_headers

DEFAULT_CHAT_MODEL_ID = "~deepseek/deepseek-flash-latest"
DEFAULT_SMALL_MODEL_ID = "~deepseek/deepseek-flash-latest"

_default_model_id = DEFAULT_CHAT_MODEL_ID
_small_model_id = DEFAULT_SMALL_MODEL_ID


def configure_models(*, default_model: str, small_model: str) -> None:
    global _default_model_id, _small_model_id
    _default_model_id = default_model
    _small_model_id = small_model


def to_openrouter_model(model_id: str) -> str:
    return model_id if model_id.startswith("openrouter:") else f"openrouter:{model_id}"


def default_chat_model() -> str:
    return to_openrouter_model(_default_model_id)


def small_model() -> str:
    return to_openrouter_model(_small_model_id)


def chat_model_id(model_id: str | None) -> str:
    """`model_id` without surrounding whitespace, or the default when empty."""
    return (model_id or "").strip() or _default_model_id


def openrouter_model_settings(**overrides: Any) -> ModelSettings:
    """Build `ModelSettings` carrying OpenRouter attribution headers when enabled."""
    settings: dict[str, Any] = dict(overrides)
    headers = openrouter_attribution_headers()
    if headers:
        existing = dict(settings.get("extra_headers") or {})
        settings["extra_headers"] = {**headers, **existing}
    return ModelSettings(**settings)
