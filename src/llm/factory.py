"""Build an LLMClient by role ('main' or 'aux') based on Config."""
from __future__ import annotations

from typing import Literal

from src.llm.base import LLMClient


Role = Literal["main", "aux"]


def build_llm(role: Role, config) -> LLMClient:
    """Construct the appropriate LLMClient for the given role.

    config is the dataclass from `config.py`.
    """
    if role == "main":
        provider = config.main_provider
        model = config.main_model
    elif role == "aux":
        provider = config.aux_provider
        model = config.aux_model
    else:
        raise ValueError(f"Unknown role: {role}")

    api_key = config.api_key_for(provider)
    if not api_key:
        raise RuntimeError(
            f"No API key configured for provider '{provider}'. "
            f"Set {provider.upper()}_API_KEY in .env"
        )

    provider = provider.lower()
    if provider == "deepseek":
        from src.llm.deepseek import DeepSeekClient
        return DeepSeekClient(model=model, api_key=api_key)
    if provider == "openai":
        from src.llm.openai_client import OpenAIClient
        return OpenAIClient(model=model, api_key=api_key)
    if provider == "anthropic":
        from src.llm.anthropic_client import AnthropicClient
        return AnthropicClient(model=model, api_key=api_key)

    raise ValueError(f"Unsupported provider: {provider}")
