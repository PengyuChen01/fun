"""Fault-tolerant async LLM call wrapper with retry, fallback, and error-chapter detection."""
from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Sequence

from fun.llm_clients.base import LLMClient, Message

AsyncCompleter = Callable[[list[Message]], Awaitable[str]]
ErrorPredicate = Callable[[str], bool]


class LLMCallError(RuntimeError):
    """Raised when all retries and fallbacks are exhausted."""


def _default_error_predicate(text: str) -> bool:
    return text.lstrip().startswith("ERROR:")


@dataclass
class LLMCallWrapper:
    """Wraps a chain of LLM clients with retry + fallback + error-chapter detection."""

    clients: Sequence[LLMClient]
    max_attempts: int = 5
    base_delay: float = 0.01
    max_delay: float = 1.0
    error_predicate: ErrorPredicate | None = None
    error_regex: str | None = None
    sleep: Callable[[float], Awaitable[None]] = field(default=asyncio.sleep)

    def __post_init__(self) -> None:
        if not self.clients:
            raise ValueError("LLMCallWrapper requires at least one client")
        self._compiled_regex = re.compile(self.error_regex) if self.error_regex else None

    def _is_error_response(self, text: str) -> bool:
        if self.error_predicate and self.error_predicate(text):
            return True
        if self._compiled_regex and self._compiled_regex.search(text):
            return True
        if self.error_predicate is None and self._compiled_regex is None:
            return _default_error_predicate(text)
        return False

    async def complete(self, messages: list[Message], **kwargs: Any) -> str:
        last_exc: Exception | None = None
        for tier_idx, client in enumerate(self.clients):
            for attempt in range(self.max_attempts):
                try:
                    text = await client.complete(messages, **kwargs)
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                else:
                    if not self._is_error_response(text):
                        return text
                    last_exc = LLMCallError(
                        f"error-chapter response from tier {tier_idx} attempt {attempt}"
                    )
                delay = min(self.max_delay, self.base_delay * (2 ** attempt))
                await self.sleep(delay)
        raise LLMCallError(
            f"LLMCallWrapper exhausted {len(self.clients)} tiers x {self.max_attempts} attempts"
        ) from last_exc


def make_resilient_llm(
    clients: Sequence[LLMClient],
    **kwargs: Any,
) -> LLMCallWrapper:
    """Factory helper for agents that want fault-tolerant LLM calls."""
    return LLMCallWrapper(clients=list(clients), **kwargs)
