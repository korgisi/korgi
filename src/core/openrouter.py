"""OpenRouter client for the server's own key: the model list and a key check.

Model calls go through pydantic-ai, which reads `OPENROUTER_API_KEY` itself;
this client only covers what the API serves besides chat completions.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_APP_URL = "https://korgi.si"
OPENROUTER_APP_TITLE = "Korgi"
OPENROUTER_APP_CATEGORIES = "personal-agent"
MODELS_TTL_SECONDS = 3600
MODELS_RETRY_SECONDS = 60
REQUEST_TIMEOUT_SECONDS = 15.0
TOKENS_PER_MILLION = 1_000_000


class OpenRouterError(Exception):
    """OpenRouter could not be reached or answered with an error."""


class OpenRouterKeyRejectedError(OpenRouterError):
    """OpenRouter refused the API key (401 or 403)."""


@dataclass(frozen=True)
class ModelInfo:
    id: str
    name: str
    context_length: int | None
    prompt_price: float | None
    completion_price: float | None
    tools: bool
    images: bool
    reasoning: bool


def price_per_million(value: Any) -> float | None:
    """USD per million tokens from OpenRouter's per-token price string. Router
    models report `-1` (the price depends on the model picked): no price."""
    try:
        per_token = float(value)
    except (TypeError, ValueError):
        return None
    if per_token < 0:
        return None
    return round(per_token * TOKENS_PER_MILLION, 6)


def parse_model(raw: dict[str, Any]) -> ModelInfo | None:
    model_id = raw.get("id")
    if not isinstance(model_id, str) or not model_id:
        return None
    pricing = raw.get("pricing") or {}
    supported = raw.get("supported_parameters") or []
    modalities = (raw.get("architecture") or {}).get("input_modalities") or []
    context_length = raw.get("context_length")
    return ModelInfo(
        id=model_id,
        name=str(raw.get("name") or model_id),
        context_length=context_length if isinstance(context_length, int) else None,
        prompt_price=price_per_million(pricing.get("prompt")),
        completion_price=price_per_million(pricing.get("completion")),
        tools="tools" in supported,
        images="image" in modalities,
        reasoning="reasoning" in supported,
    )


def raise_for_status(response: httpx.Response) -> None:
    if response.status_code in (401, 403):
        raise OpenRouterKeyRejectedError("OpenRouter rejected the API key")
    if response.is_error:
        raise OpenRouterError(f"OpenRouter answered {response.status_code}")


class OpenRouterClient:
    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = OPENROUTER_BASE_URL,
        transport: httpx.AsyncBaseTransport | None = None,
        models_ttl: float = MODELS_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        attribution_enabled: bool | None = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._transport = transport
        self._models_ttl = models_ttl
        self._clock = clock
        self._attribution_enabled = attribution_enabled
        self._http: httpx.AsyncClient | None = None
        self._models: list[ModelInfo] | None = None
        self._context_lengths: dict[str, int] = {}
        self._reasoning_models: dict[str, bool] = {}
        self._models_fetched_at = 0.0
        self._models_lock = asyncio.Lock()

    def _client(self) -> httpx.AsyncClient:
        if self._http is None:
            headers = {
                "Authorization": f"Bearer {self._api_key}",
                **openrouter_attribution_headers(enabled=self._attribution_enabled),
            }
            self._http = httpx.AsyncClient(
                base_url=self._base_url,
                headers=headers,
                timeout=REQUEST_TIMEOUT_SECONDS,
                transport=self._transport,
            )
        return self._http

    async def aclose(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    async def check_key(self) -> None:
        """Raises `OpenRouterKeyRejectedError` for a key OpenRouter refuses and
        `OpenRouterError` when it cannot be asked."""
        try:
            response = await self._client().get("/key")
        except httpx.HTTPError as error:
            raise OpenRouterError(f"OpenRouter is unreachable: {error}") from error
        raise_for_status(response)

    async def list_models(self) -> list[ModelInfo]:
        """The live model list, cached for `models_ttl`. When a refresh fails
        the last list is served; with none yet the error is raised."""
        async with self._models_lock:
            if (
                self._models is not None
                and self._clock() - self._models_fetched_at < self._models_ttl
            ):
                return self._models
            try:
                self._models = await self._fetch_models()
                self._context_lengths = {
                    model.id: model.context_length
                    for model in self._models
                    if isinstance(model.context_length, int) and model.context_length > 0
                }
                self._reasoning_models = {
                    model.id: model.reasoning for model in self._models
                }
                self._models_fetched_at = self._clock()
            except OpenRouterError:
                if self._models is None:
                    raise
                logger.warning("OpenRouter model refresh failed; serving the cached list")
                self._models_fetched_at = (
                    self._clock() - self._models_ttl + MODELS_RETRY_SECONDS
                )
            return self._models

    async def _fetch_models(self) -> list[ModelInfo]:
        try:
            response = await self._client().get("/models")
        except httpx.HTTPError as error:
            raise OpenRouterError(f"OpenRouter is unreachable: {error}") from error
        raise_for_status(response)
        try:
            data = response.json()["data"]
        except (ValueError, KeyError, TypeError) as error:
            raise OpenRouterError("OpenRouter sent an unreadable model list") from error
        models = (parse_model(raw) for raw in data if isinstance(raw, dict))
        return [model for model in models if model is not None]

    async def context_length_for(self, model_id: str) -> int | None:
        """Context window size of `model_id` from the cached OpenRouter model list."""
        bare = model_id.removeprefix("openrouter:").strip()
        if not bare:
            return None
        await self.list_models()
        length = self._context_lengths.get(bare)
        if length is None and ":" in bare:
            length = self._context_lengths.get(bare.split(":", 1)[0])
        return length

    async def supports_reasoning(self, model_id: str) -> bool:
        """Whether `model_id` advertises OpenRouter `reasoning` parameter support."""
        bare = model_id.removeprefix("openrouter:").strip()
        if not bare:
            return False
        await self.list_models()
        supported = self._reasoning_models.get(bare)
        if supported is None and ":" in bare:
            supported = self._reasoning_models.get(bare.split(":", 1)[0])
        return bool(supported)


_openrouter: OpenRouterClient | None = None
_attribution_enabled: bool = True


def configure_openrouter_attribution(enabled: bool) -> None:
    global _attribution_enabled
    _attribution_enabled = enabled


def openrouter_attribution_headers(*, enabled: bool | None = None) -> dict[str, str]:
    """HTTP headers identifying Korgi to OpenRouter for Logs and public rankings.

    Returns an empty dict when attribution is disabled via
    `OPENROUTER_ATTRIBUTION_ENABLED=false`. Intentionally omits
    `X-OpenRouter-App-Visibility: hidden` so the app registers publicly.
    """
    active = _attribution_enabled if enabled is None else enabled
    if not active:
        return {}
    return {
        "HTTP-Referer": OPENROUTER_APP_URL,
        "X-OpenRouter-Title": OPENROUTER_APP_TITLE,
        "X-OpenRouter-Categories": OPENROUTER_APP_CATEGORIES,
    }


def configure_openrouter(client: OpenRouterClient | None) -> None:
    global _openrouter
    _openrouter = client


def get_openrouter() -> OpenRouterClient | None:
    return _openrouter
