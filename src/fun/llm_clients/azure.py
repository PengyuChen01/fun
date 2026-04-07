from __future__ import annotations

from typing import Any

from .base import LLMClient, Message


class AzureOpenAIClient(LLMClient):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        from openai import AsyncAzureOpenAI

        self._client = AsyncAzureOpenAI(
            api_key=config.get("api_key"),
            azure_endpoint=config["azure_endpoint"],
            api_version=config.get("api_version", "2024-06-01"),
        )
        # For Azure, `model` is the deployment name.
        self.deployment = config.get("deployment", self.model)

    async def complete(self, messages: list[Message], **kwargs: Any) -> str:
        resp = await self._client.chat.completions.create(
            model=self.deployment,
            messages=[{"role": m["role"], "content": m["content"]} for m in messages],
            temperature=kwargs.get("temperature", self.config.get("temperature", 0.7)),
        )
        return resp.choices[0].message.content or ""
