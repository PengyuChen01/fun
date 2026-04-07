from __future__ import annotations

from typing import Any

from .base import LLMClient, Message


class AnthropicClient(LLMClient):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        from anthropic import AsyncAnthropic

        self._client = AsyncAnthropic(api_key=config.get("api_key"))
        self.max_tokens = int(config.get("max_tokens", 1024))

    async def complete(self, messages: list[Message], **kwargs: Any) -> str:
        system, rest = self._split_system(messages)
        resp = await self._client.messages.create(
            model=self.model,
            system=system or None,
            messages=[{"role": m["role"], "content": m["content"]} for m in rest],
            max_tokens=kwargs.get("max_tokens", self.max_tokens),
            temperature=kwargs.get("temperature", self.config.get("temperature", 0.7)),
        )
        # resp.content is a list of content blocks; concatenate text blocks.
        parts = []
        for block in resp.content:
            text = getattr(block, "text", None)
            if text:
                parts.append(text)
        return "".join(parts)
