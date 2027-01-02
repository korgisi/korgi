"""Which OpenRouter model and routing/caching settings a run uses.

Any OpenRouter model id is accepted: a user's turn uses the id it asks for
(stored on the chat), a scheduled run the chat's stored id, and both fall back
to the server's default model when there is none. Titles, context compaction
and error explanations use the small model. `main` applies `DEFAULT_MODEL`,
`SMALL_MODEL`, and `OPENROUTER_PROVIDER_SORT` once at startup.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic_ai.models import Model
from pydantic_ai.models.openrouter import (
    OpenRouterModel,
    OpenRouterModelSettings,
    OpenRouterReasoning,
)
from pydantic_ai.providers.openrouter import OpenRouterProvider

from src.core.openrouter import (
    OpenRouterError,
    bare_openrouter_model_id,
    get_openrouter,
    get_openrouter_provider,
    openrouter_attribution_headers,
)
from src.core.openrouter_multimodal import KorgiOpenRouterModel

ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh"]

OpenRouterProviderSort = Literal["latency", "throughput", "price"]

DEFAULT_CHAT_MODEL_ID = "~deepseek/deepseek-flash-latest"
DEFAULT_SMALL_MODEL_ID = "~deepseek/deepseek-flash-latest"
DEFAULT_RETRIEVAL_MODEL_ID = "google/gemini-3.5-flash-lite"
DEFAULT_OPENROUTER_PROVIDER_SORT: OpenRouterProviderSort = "latency"
DEFAULT_REASONING_EFFORT: ReasoningEffort = "medium"

_default_model_id = DEFAULT_CHAT_MODEL_ID
_small_model_id = DEFAULT_SMALL_MODEL_ID
_retrieval_model_id = DEFAULT_RETRIEVAL_MODEL_ID
_openrouter_provider_sort: OpenRouterProviderSort = DEFAULT_OPENROUTER_PROVIDER_SORT
_reasoning_effort: ReasoningEffort = DEFAULT_REASONING_EFFORT


def configure_models(
    *,
    default_model: str,
    small_model: str,
    retrieval_model: str | None = None,
) -> None:
    global _default_model_id, _small_model_id, _retrieval_model_id
    _default_model_id = default_model
    _small_model_id = small_model
    if retrieval_model is not None:
        _retrieval_model_id = retrieval_model


def configure_openrouter_provider_sort(sort: OpenRouterProviderSort) -> None:
    global _openrouter_provider_sort
    _openrouter_provider_sort = sort


def openrouter_provider_sort() -> OpenRouterProviderSort:
    return _openrouter_provider_sort


def configure_reasoning_effort(effort: ReasoningEffort) -> None:
    global _reasoning_effort
    _reasoning_effort = effort


def default_reasoning_effort() -> ReasoningEffort:
    return _reasoning_effort


def to_openrouter_model(model_id: str) -> str:
    return model_id if model_id.startswith("openrouter:") else f"openrouter:{model_id}"


def openrouter_model(
    model_id: str,
    *,
    provider: OpenRouterProvider | None = None,
) -> OpenRouterModel | str:
    """Construct an `OpenRouterModel` bound to the shared HTTP/2
    `OpenRouterProvider` when configured, falling back to the prefixed model
    identifier in standalone unit tests without a lifespan provider."""
    bare = bare_openrouter_model_id(model_id)
    if not bare:
        return model_id
    active_provider = provider if provider is not None else get_openrouter_provider()
    # `OpenRouterProvider.model_profile` splits on `/` (`provider/model`) and
    # raises `ValueError` eagerly in `OpenRouterModel.__init__` without one.
    if active_provider is not None and "/" in bare:
        client = get_openrouter()
        input_modalities = (
            client.cached_input_modalities_for(bare) if client is not None else None
        )
        return KorgiOpenRouterModel(
            bare,
            provider=active_provider,
            input_modalities=input_modalities,
        )
    return to_openrouter_model(bare)


def agent_run_model(agent: Any, model_id: str) -> OpenRouterModel | str | None:
    """Resolve `model_id` through the shared OpenRouter provider unless `agent`
    already carries a concrete `Model` instance (e.g. `ScriptedModel` in scenarios)."""
    if isinstance(getattr(agent, "model", None), Model):
        return None
    return openrouter_model(model_id)


def default_chat_model() -> str:
    return to_openrouter_model(_default_model_id)


def small_model() -> str:
    return to_openrouter_model(_small_model_id)


def retrieval_model_id(override: str | None = None) -> str:
    """Bare OpenRouter model id for multimodal attachment retrieval."""
    cleaned = bare_openrouter_model_id(override) if override else ""
    return cleaned or bare_openrouter_model_id(_retrieval_model_id)


def retrieval_model(override: str | None = None) -> str:
    return to_openrouter_model(retrieval_model_id(override))


def chat_model_id(model_id: str | None) -> str:
    """`model_id` without surrounding whitespace, or the default when empty."""
    return (model_id or "").strip() or _default_model_id


def openrouter_reasoning_config(effort: ReasoningEffort) -> OpenRouterReasoning:
    """Build an OpenRouter `reasoning` payload for the requested effort level."""
    if effort == "none":
        return OpenRouterReasoning(effort="none", exclude=True)
    return OpenRouterReasoning(effort=effort, exclude=False)


def openrouter_model_settings(
    *,
    session_id: str | None = None,
    cache_control: bool = False,
    provider_sort: OpenRouterProviderSort | None = None,
    reasoning_effort: ReasoningEffort | None = None,
    **overrides: Any,
) -> OpenRouterModelSettings:
    """Build fresh `OpenRouterModelSettings` carrying attribution headers,
    provider sorting, optional prompt-cache breakpoints, optional reasoning
    config, and optional sticky `session_id` routing.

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
    if reasoning_effort is not None and "openrouter_reasoning" not in settings:
        settings["openrouter_reasoning"] = openrouter_reasoning_config(reasoning_effort)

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


def merge_openrouter_model_settings(
    base: OpenRouterModelSettings,
    override: OpenRouterModelSettings,
) -> OpenRouterModelSettings:
    """Merge `override` into `base`, deep-merging `extra_body` and `extra_headers`
    so nested routing keys like `session_id` and `modalities` coexist."""
    merged: dict[str, Any] = {**base, **override}
    for key in ("extra_body", "extra_headers"):
        base_nested = base.get(key)
        override_nested = override.get(key)
        if isinstance(base_nested, dict) or isinstance(override_nested, dict):
            merged[key] = {**(base_nested or {}), **(override_nested or {})}
    return OpenRouterModelSettings(**merged)  # type: ignore[return-value]


async def resolve_multimodal_model_settings(
    model_id: str | None,
) -> OpenRouterModelSettings | None:
    """Request `modalities` for models that advertise native image generation.

    Audio is intentionally omitted here so normal text turns on
    audio-capable chat models do not force spoken output.
    """
    if not model_id:
        return None
    client = get_openrouter()
    if client is None:
        return None
    try:
        output_modalities = await client.output_modalities_for(model_id)
    except OpenRouterError:
        return None
    if "image" not in output_modalities:
        return None
    modalities = ["image", "text"] if "text" in output_modalities else ["image"]
    return OpenRouterModelSettings(extra_body={"modalities": modalities})


async def resolve_reasoning_model_settings(
    model_id: str | None,
    *,
    effort: ReasoningEffort | None = None,
) -> OpenRouterModelSettings | None:
    """Return a per-run `openrouter_reasoning` override when `model_id` supports reasoning."""
    if not model_id:
        return None
    client = get_openrouter()
    if client is None:
        return None
    try:
        supported = await client.supports_reasoning(model_id)
    except OpenRouterError:
        return None
    if not supported:
        return None
    resolved_effort = effort if effort is not None else default_reasoning_effort()
    return OpenRouterModelSettings(
        openrouter_reasoning=openrouter_reasoning_config(resolved_effort)
    )
