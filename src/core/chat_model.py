"""Which OpenRouter model and routing/caching settings a run uses.

Any OpenRouter model id is accepted: a user's turn uses the id it asks for
(stored on the chat), a scheduled run the chat's stored id, and both fall back
to the server's default model when there is none. Titles, context compaction
and error explanations use the small model. `main` applies `DEFAULT_MODEL`,
`SMALL_MODEL`, and `OPENROUTER_PROVIDER_SORT` once at startup.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic_ai.models.openrouter import OpenRouterModelSettings

from src.core.openrouter import openrouter_attribution_headers

OpenRouterProviderSort = Literal["latency", "throughput", "price"]

DEFAULT_CHAT_MODEL_ID = "~deepseek/deepseek-flash-latest"
DEFAULT_SMALL_MODEL_ID = "~deepseek/deepseek-flash-latest"
DEFAULT_OPENROUTER_PROVIDER_SORT: OpenRouterProviderSort = "latency"

_default_model_id = DEFAULT_CHAT_MODEL_ID
_small_model_id = DEFAULT_SMALL_MODEL_ID
_openrouter_provider_sort: OpenRouterProviderSort = DEFAULT_OPENROUTER_PROVIDER_SORT


def configure_models(*, default_model: str, small_model: str) -> None:
    global _default_model_id, _small_model_id
    _default_model_id = default_model
    _small_model_id = small_model


def configure_openrouter_provider_sort(sort: OpenRouterProviderSort) -> None:
    global _openrouter_provider_sort
    _openrouter_provider_sort = sort


def openrouter_provider_sort() -> OpenRouterProviderSort:
    return _openrouter_provider_sort


def to_openrouter_model(model_id: str) -> str:
    return model_id if model_id.startswith("openrouter:") else f"openrouter:{model_id}"


def default_chat_model() -> str:
    return to_openrouter_model(_default_model_id)


def small_model() -> str:
    return to_openrouter_model(_small_model_id)


def chat_model_id(model_id: str | None) -> str:
    """`model_id` without surrounding whitespace, or the default when empty."""
    return (model_id or "").strip() or _default_model_id


def openrouter_model_settings(
    *,
    session_id: str | None = None,
    cache_control: bool = False,
    provider_sort: OpenRouterProviderSort | None = None,
    **overrides: Any,
) -> OpenRouterModelSettings:
    """Build fresh `OpenRouterModelSettings` carrying attribution headers,
    provider sorting, optional prompt-cache breakpoints, and optional sticky
    `session_id` routing.

    Returns new nested `extra_body`/`extra_headers` dicts on every call because
    pydantic-ai's OpenRouter adapter mutates them in place per request.
    """
    settings: dict[str, Any] = dict(overrides)
    if "openrouter_provider" not in settings:
        settings["openrouter_provider"] = {
            "sort": provider_sort or _openrouter_provider_sort,
            "allow_fallbacks": True,
        }
    if cache_control:
        settings.setdefault("openrouter_cache_instructions", True)
        settings.setdefault("openrouter_cache_tool_definitions", True)
        settings.setdefault("openrouter_cache_messages", True)

    headers = openrouter_attribution_headers()
    existing_headers = dict(settings.get("extra_headers") or {})
    merged_headers = {**headers, **existing_headers}

    cleaned_session_id = (session_id or "").strip()
    if cleaned_session_id:
        existing_body = dict(settings.get("extra_body") or {})
        existing_body["session_id"] = cleaned_session_id
        settings["extra_body"] = existing_body
        merged_headers["x-session-id"] = cleaned_session_id

    if merged_headers:
        settings["extra_headers"] = merged_headers

    return OpenRouterModelSettings(**settings)  # type: ignore[return-value]
