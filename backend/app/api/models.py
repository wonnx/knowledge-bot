"""LLM model listing endpoint.

Returns available models based on which API keys are configured
in the server environment.
"""

from fastapi import APIRouter

from app.api.schemas import ModelInfo, ModelsResponse
from app.core.config import settings
from app.services.llm import DEFAULT_MODELS

router = APIRouter(prefix="/models", tags=["models"])

SUPPORTED_MODELS = [
    ModelInfo(
        id="claude-sonnet-4-20250514",
        provider="anthropic",
        display_name="Claude Sonnet 4",
        available=False,
    ),
    ModelInfo(
        id="gpt-4o",
        provider="openai",
        display_name="GPT-4o",
        available=False,
    ),
]

MODEL_TO_PROVIDER = {m.id: m.provider for m in SUPPORTED_MODELS}


@router.get("", response_model=ModelsResponse)
async def list_models() -> ModelsResponse:
    """List available LLM models.

    Returns all supported models with availability status based on
    whether the corresponding API key is configured.
    """
    key_available = {
        "anthropic": bool(settings.anthropic_api_key),
        "openai": bool(settings.openai_api_key),
    }

    models = [
        ModelInfo(
            id=m.id,
            provider=m.provider,
            display_name=m.display_name,
            available=key_available.get(m.provider, False),
        )
        for m in SUPPORTED_MODELS
    ]

    default_model_id = settings.llm_model or DEFAULT_MODELS.get(
        settings.llm_provider, ""
    )

    return ModelsResponse(models=models, default_model_id=default_model_id)
