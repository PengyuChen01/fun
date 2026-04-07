from __future__ import annotations

from typing import Any

from .base import LLMClient, Message


class GeminiClient(LLMClient):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        import google.generativeai as genai

        if api_key := config.get("api_key"):
            genai.configure(api_key=api_key)
        system, _ = self._split_system_from_config(config)
        self._genai = genai
        self._model = genai.GenerativeModel(
            model_name=self.model,
            system_instruction=system or None,
        )

    @staticmethod
    def _split_system_from_config(config: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        return config.get("system_prompt", ""), config

    async def complete(self, messages: list[Message], **kwargs: Any) -> str:
        # Gemini uses "user"/"model" roles. Treat any system msg as prepended instruction.
        system, rest = self._split_system(messages)
        contents = []
        for m in rest:
            role = "model" if m["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [m["content"]]})
        # If a fresh system instruction came in, rebuild model on the fly.
        model = self._model
        if system:
            model = self._genai.GenerativeModel(
                model_name=self.model, system_instruction=system
            )
        resp = await model.generate_content_async(
            contents,
            generation_config={
                "temperature": kwargs.get(
                    "temperature", self.config.get("temperature", 0.7)
                ),
            },
        )
        return resp.text or ""
