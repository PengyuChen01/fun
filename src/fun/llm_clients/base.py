from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, TypedDict


class Message(TypedDict):
    role: str  # "system" | "user" | "assistant"
    content: str


class LLMClient(ABC):
    """Abstract LLM client. Concrete subclasses wrap a vendor SDK."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.model: str = config["model"]

    @abstractmethod
    async def complete(self, messages: list[Message], **kwargs: Any) -> str:
        ...

    @staticmethod
    def _split_system(messages: list[Message]) -> tuple[str, list[Message]]:
        system_parts = [m["content"] for m in messages if m["role"] == "system"]
        rest = [m for m in messages if m["role"] != "system"]
        return "\n".join(system_parts), rest
