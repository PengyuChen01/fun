from __future__ import annotations

from typing import Any, Callable

from .base import LLMClient


class LLMClientFactory:
    """Abstract factory dispatching to a concrete LLMClient by provider name."""

    _registry: dict[str, Callable[[dict[str, Any]], LLMClient]] = {}

    @classmethod
    def register(
        cls, provider: str, builder: Callable[[dict[str, Any]], LLMClient]
    ) -> None:
        cls._registry[provider.lower()] = builder

    @classmethod
    def create(cls, provider: str, config: dict[str, Any]) -> LLMClient:
        key = provider.lower()
        builder = cls._registry.get(key)
        if builder is None:
            builder = _DEFAULT_BUILDERS.get(key)
        if builder is None:
            raise ValueError(f"Unknown LLM provider: {provider!r}")
        return builder(config)


def _build_anthropic(config: dict[str, Any]) -> LLMClient:
    from .anthropic import AnthropicClient

    return AnthropicClient(config)


def _build_gemini(config: dict[str, Any]) -> LLMClient:
    from .gemini import GeminiClient

    return GeminiClient(config)


def _build_azure(config: dict[str, Any]) -> LLMClient:
    from .azure import AzureOpenAIClient

    return AzureOpenAIClient(config)


_DEFAULT_BUILDERS: dict[str, Callable[[dict[str, Any]], LLMClient]] = {
    "anthropic": _build_anthropic,
    "gemini": _build_gemini,
    "google": _build_gemini,
    "azure": _build_azure,
    "azure_openai": _build_azure,
}
