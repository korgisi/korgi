"""OpenRouter client and shared HTTP/2 provider for the server's own key.

Holds one lifespan-scoped HTTP/2 `httpx.AsyncClient` and `OpenRouterProvider`
shared across model inference, `/key` verification, and non-blocking
stale-while-revalidate `/models` lookups.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx
from openai import AsyncOpenAI
from pydantic_ai.models import get_user_agent
from pydantic_ai.providers.openrouter import OpenRouterProvider

logger = logging.getLogger(__name__)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_APP_URL = "https://korgi.si"
OPENROUTER_APP_TITLE = "Korgi"
OPENROUTER_APP_CATEGORIES = "personal-agent"
OPENROUTER_MAX_CONNECTIONS = 100
OPENROUTER_MAX_KEEPALIVE_CONNECTIONS = 20
OPENROUTER_KEEPALIVE_EXPIRY_SECONDS = 45.0
OPENROUTER_PROVIDER_TIMEOUT_SECONDS = 600.0
OPENROUTER_CONNECT_TIMEOUT_SECONDS = 5.0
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
    input_modalities: tuple[str, ...] = ("text",)
    output_modalities: tuple[str, ...] = ("text",)


def _normalize_modalities(raw_modalities: Any) -> tuple[str, ...]:
    if not isinstance(raw_modalities, list):
        return ("text",)
    normalized = tuple(
        dict.fromkeys(
            item.strip().lower()
            for item in raw_modalities
            if isinstance(item, str) and item.strip()
        )
    )
    return normalized or ("text",)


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
    architecture = raw.get("architecture") or {}
    input_modalities = _normalize_modalities(architecture.get("input_modalities"))
    output_modalities = _normalize_modalities(architecture.get("output_modalities"))
    context_length = raw.get("context_length")
    return ModelInfo(
        id=model_id,
        name=str(raw.get("name") or model_id),
        context_length=context_length if isinstance(context_length, int) else None,
        prompt_price=price_per_million(pricing.get("prompt")),
        completion_price=price_per_million(pricing.get("completion")),
        tools="tools" in supported,
        images="image" in input_modalities,
        reasoning="reasoning" in supported,
        input_modalities=input_modalities,
        output_modalities=output_modalities,
    )


def raise_for_status(response: httpx.Response) -> None:
    if response.status_code in (401, 403):
        raise OpenRouterKeyRejectedError("OpenRouter rejected the API key")
    if response.is_error:
        raise OpenRouterError(f"OpenRouter answered {response.status_code}")


def bare_openrouter_model_id(model_id: str) -> str:
    """Strip any leading `openrouter:` prefix and surrounding whitespace."""
    return model_id.strip().removeprefix("openrouter:").strip()


def _consume_task_exception(task: asyncio.Task[Any]) -> None:
    if not task.cancelled():
        _ = task.exception()


def build_openrouter_http_client(
    *, transport: httpx.AsyncBaseTransport | None = None
) -> httpx.AsyncClient:
    """Create the shared HTTP/2 connection pool used for OpenRouter traffic.

    `keepalive_expiry` is raised above httpx's 5s default so connections survive
    normal user reading/typing pauses and multi-step tool executions, while
    staying safely below upstream CDN HTTP/2 idle timeouts (since httpcore does
    not probe idle HTTP/2 sockets for server-initiated disconnects before reuse).
    """
    return httpx.AsyncClient(
        http2=True,
        limits=httpx.Limits(
            max_connections=OPENROUTER_MAX_CONNECTIONS,
            max_keepalive_connections=OPENROUTER_MAX_KEEPALIVE_CONNECTIONS,
            keepalive_expiry=OPENROUTER_KEEPALIVE_EXPIRY_SECONDS,
        ),
        timeout=httpx.Timeout(
            OPENROUTER_PROVIDER_TIMEOUT_SECONDS,
            connect=OPENROUTER_CONNECT_TIMEOUT_SECONDS,
        ),
        headers={"User-Agent": get_user_agent()},
        transport=transport,
    )


class OpenRouterClient:
    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = OPENROUTER_BASE_URL,
        transport: httpx.AsyncBaseTransport | None = None,
        http_client: httpx.AsyncClient | None = None,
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
        self._http: httpx.AsyncClient | None = http_client
        self._owns_http = http_client is None
        self._provider: OpenRouterProvider | None = None
        self._models: list[ModelInfo] | None = None
        self._context_lengths: dict[str, int] = {}
        self._reasoning_models: dict[str, bool] = {}
        self._tools_models: dict[str, bool] = {}
        self._input_modalities: dict[str, tuple[str, ...]] = {}
        self._output_modalities: dict[str, tuple[str, ...]] = {}
        self._models_fetched_at = 0.0
        self._fetch_task: asyncio.Task[list[ModelInfo]] | None = None
        self._prewarm_task: asyncio.Task[None] | None = None

    @property
    def http_client(self) -> httpx.AsyncClient:
        return self._client()

    @property
    def provider(self) -> OpenRouterProvider:
        http_client = self._client()
        if self._provider is None:
            self._provider = OpenRouterProvider(
                openai_client=AsyncOpenAI(
                    base_url=self._base_url,
                    api_key=self._api_key,
                    http_client=http_client,
                )
            )
        return self._provider

    def _client(self) -> httpx.AsyncClient:
        if self._http is None or (self._owns_http and self._http.is_closed):
            self._http = build_openrouter_http_client(transport=self._transport)
            self._owns_http = True
            self._provider = None
        return self._http

    def _request_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            **openrouter_attribution_headers(enabled=self._attribution_enabled),
        }

    def start_prewarm(self) -> asyncio.Task[None]:
        """Warm the shared HTTP/2 connection pool and `/models` cache in the
        background without blocking server startup."""
        _ = self.provider
        if self._prewarm_task is None or self._prewarm_task.done():
            task = asyncio.create_task(self._prewarm())
            task.add_done_callback(_consume_task_exception)
            self._prewarm_task = task
        return self._prewarm_task

    async def _prewarm(self) -> None:
        try:
            await self.list_models()
        except asyncio.CancelledError:
            raise
        except (OpenRouterError, httpx.HTTPError) as exc:
            logger.debug("OpenRouter startup prewarm skipped: %s", exc)
        finally:
            if self._prewarm_task is asyncio.current_task():
                self._prewarm_task = None

    async def aclose(self) -> None:
        tasks = [
            task
            for task in (self._prewarm_task, self._fetch_task)
            if task is not None and not task.done()
        ]
        self._prewarm_task = None
        self._fetch_task = None
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._provider = None
        if self._http is not None and self._owns_http:
            await self._http.aclose()
            self._http = None

    async def check_key(self) -> None:
        """Raises `OpenRouterKeyRejectedError` for a key OpenRouter refuses and
        `OpenRouterError` when it cannot be asked."""
        try:
            response = await self._client().get(
                f"{self._base_url}/key",
                headers=self._request_headers(),
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        except httpx.HTTPError as error:
            raise OpenRouterError(f"OpenRouter is unreachable: {error}") from error
        raise_for_status(response)

    def _start_fetch_task(self) -> asyncio.Task[list[ModelInfo]]:
        if self._fetch_task is None or self._fetch_task.done():
            task = asyncio.create_task(self._refresh_models())
            task.add_done_callback(_consume_task_exception)
            self._fetch_task = task
        return self._fetch_task

    async def _refresh_models(self) -> list[ModelInfo]:
        try:
            models = await self._fetch_models()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if self._models is None:
                if isinstance(exc, OpenRouterError):
                    raise
                raise OpenRouterError(f"OpenRouter model fetch failed: {exc}") from exc
            logger.warning(
                "OpenRouter model refresh failed; serving the cached list: %s", exc
            )
            self._models_fetched_at = (
                self._clock() - self._models_ttl + MODELS_RETRY_SECONDS
            )
            return self._models
        finally:
            if self._fetch_task is asyncio.current_task():
                self._fetch_task = None
        self._models = models
        self._context_lengths = {
            model.id: model.context_length
            for model in models
            if isinstance(model.context_length, int) and model.context_length > 0
        }
        self._reasoning_models = {model.id: model.reasoning for model in models}
        self._tools_models = {model.id: model.tools for model in models}
        self._input_modalities = {
            model.id: model.input_modalities for model in models
        }
        self._output_modalities = {
            model.id: model.output_modalities for model in models
        }
        self._models_fetched_at = self._clock()
        return models

    async def list_models(self) -> list[ModelInfo]:
        """The live model list, cached for `models_ttl` with non-blocking
        stale-while-revalidate background refresh once populated."""
        if self._models is not None:
            if self._clock() - self._models_fetched_at >= self._models_ttl:
                self._start_fetch_task()
            return self._models
        return await asyncio.shield(self._start_fetch_task())

    async def _fetch_models(self) -> list[ModelInfo]:
        try:
            response = await self._client().get(
                f"{self._base_url}/models",
                headers=self._request_headers(),
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        except httpx.HTTPError as error:
            raise OpenRouterError(f"OpenRouter is unreachable: {error}") from error
        raise_for_status(response)
        try:
            data = response.json()["data"]
        except (ValueError, KeyError, TypeError) as error:
            raise OpenRouterError("OpenRouter sent an unreadable model list") from error
        if not isinstance(data, list):
            raise OpenRouterError("OpenRouter sent an unreadable model list")
        models = (parse_model(raw) for raw in data if isinstance(raw, dict))
        return [model for model in models if model is not None]

    async def context_length_for(self, model_id: str) -> int | None:
        """Context window size of `model_id` from the cached OpenRouter model list."""
        bare = bare_openrouter_model_id(model_id)
        if not bare:
            return None
        await self.list_models()
        length = self._context_lengths.get(bare)
        if length is None and ":" in bare:
            length = self._context_lengths.get(bare.split(":", 1)[0])
        return length

    async def supports_reasoning(self, model_id: str) -> bool:
        """Whether `model_id` advertises OpenRouter `reasoning` parameter support."""
        bare = bare_openrouter_model_id(model_id)
        if not bare:
            return False
        await self.list_models()
        supported = self._reasoning_models.get(bare)
        if supported is None and ":" in bare:
            supported = self._reasoning_models.get(bare.split(":", 1)[0])
        return bool(supported)

    def cached_input_modalities_for(self, model_id: str) -> tuple[str, ...] | None:
        """Cached input modalities for `model_id` without triggering a fetch."""
        bare = bare_openrouter_model_id(model_id)
        if not bare:
            return None
        modalities = self._input_modalities.get(bare)
        if modalities is None and ":" in bare:
            modalities = self._input_modalities.get(bare.split(":", 1)[0])
        return modalities

    async def input_modalities_for(self, model_id: str) -> tuple[str, ...]:
        """Normalized input modalities advertised by `model_id`, or `()` if unknown."""
        bare = bare_openrouter_model_id(model_id)
        if not bare:
            return ()
        await self.list_models()
        return self.cached_input_modalities_for(bare) or ()

    async def supports_tools(self, model_id: str) -> bool | None:
        """Whether `model_id` advertises OpenRouter `tools` parameter support,
        or `None` when the model is not in the catalog."""
        bare = bare_openrouter_model_id(model_id)
        if not bare:
            return None
        await self.list_models()
        supported = self._tools_models.get(bare)
        if supported is None and ":" in bare:
            supported = self._tools_models.get(bare.split(":", 1)[0])
        return supported

    async def output_modalities_for(self, model_id: str) -> tuple[str, ...]:
        """Normalized output modalities advertised by `model_id`, or `()` if unknown."""
        bare = bare_openrouter_model_id(model_id)
        if not bare:
            return ()
        await self.list_models()
        modalities = self._output_modalities.get(bare)
        if modalities is None and ":" in bare:
            modalities = self._output_modalities.get(bare.split(":", 1)[0])
        return modalities or ()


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


def get_openrouter_provider() -> OpenRouterProvider | None:
    if isinstance(_openrouter, OpenRouterClient):
        return _openrouter.provider
    return None
