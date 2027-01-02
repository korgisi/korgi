from __future__ import annotations

from src.api.errors import ApiError, ApiErrorCode
from src.api.schemas.models import (
    ModelCapabilities,
    ModelList,
    ModelOption,
    ModelPricing,
)
from src.core.openrouter import ModelInfo, OpenRouterClient, OpenRouterError


class ModelsService:
    def __init__(self, openrouter: OpenRouterClient, default_model: str) -> None:
        self._openrouter = openrouter
        self._default_model = default_model

    async def list(self) -> ModelList:
        try:
            models = await self._openrouter.list_models()
        except OpenRouterError as error:
            raise ApiError(
                ApiErrorCode.UPSTREAM_ERROR,
                f"The model list could not be loaded from OpenRouter: {error}",
            ) from error
        return ModelList(
            default_model=self._default_model,
            models=[self._option(model) for model in models],
        )

    @staticmethod
    def _option(model: ModelInfo) -> ModelOption:
        return ModelOption(
            id=model.id,
            name=model.name,
            context_length=model.context_length,
            pricing=ModelPricing(
                prompt=model.prompt_price, completion=model.completion_price
            ),
            capabilities=ModelCapabilities(
                tools=model.tools, images=model.images, reasoning=model.reasoning
            ),
            input_modalities=list(model.input_modalities),
            output_modalities=list(model.output_modalities),
        )
