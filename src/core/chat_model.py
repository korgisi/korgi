"""Which OpenRouter model a run uses.

Any OpenRouter model id is accepted: a user's turn uses the id it asks for
(stored on the chat), a scheduled run the chat's stored id, and both fall back
to the server's default model when there is none. Titles, context compaction
and error explanations use the small model. `main` applies `DEFAULT_MODEL` and
`SMALL_MODEL` once at startup with `configure_models`.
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

ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh"]

DEFAULT_CHAT_MODEL_ID = "~deepseek/deepseek-flash-latest"
DEFAULT_SMALL_MODEL_ID = "~deepseek/deepseek-flash-latest"
DEFAULT_REASONING_EFFORT: ReasoningEffort = "medium"

_default_model_id = DEFAULT_CHAT_MODEL_ID
_small_model_id = DEFAULT_SMALL_MODEL_ID
_reasoning_effort: ReasoningEffort = DEFAULT_REASONING_EFFORT


def configure_models(*, default_model: str, small_model: str) -> None:
    global _default_model_id, _small_model_id
    _default_model_id = default_model
    _small_model_id = small_model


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
        return OpenRouterModel(bare, provider=active_provider)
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
    reasoning_effort: ReasoningEffort | None = None,
    **overrides: Any,
) -> OpenRouterModelSettings:
    """Build `OpenRouterModelSettings` carrying attribution headers and optional reasoning config."""
    settings: dict[str, Any] = dict(overrides)
    if reasoning_effort is not None and "openrouter_reasoning" not in settings:
        settings["openrouter_reasoning"] = openrouter_reasoning_config(reasoning_effort)
    headers = openrouter_attribution_headers()
    if headers:
        existing = dict(settings.get("extra_headers") or {})
        settings["extra_headers"] = {**headers, **existing}
    return OpenRouterModelSettings(**settings)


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
