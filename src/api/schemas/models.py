from pydantic import Field

from src.api.schemas.base import ApiModel


class ModelPricing(ApiModel):
    prompt: float | None
    """USD per million input tokens; null when the price depends on the model
    a router picks."""
    completion: float | None
    """USD per million output tokens."""


class ModelCapabilities(ApiModel):
    tools: bool
    images: bool
    reasoning: bool


class ModelOption(ApiModel):
    id: str
    name: str
    context_length: int | None
    pricing: ModelPricing
    capabilities: ModelCapabilities
    input_modalities: list[str] = Field(default_factory=lambda: ["text"])
    output_modalities: list[str] = Field(default_factory=lambda: ["text"])


class ModelList(ApiModel):
    default_model: str
    """The model a chat uses until the user picks another one."""
    models: list[ModelOption]
