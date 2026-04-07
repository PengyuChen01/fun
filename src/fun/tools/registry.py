from __future__ import annotations

from typing import Any, Callable


class ToolRegistry:
    """Stub tool registry."""

    def __init__(self) -> None:
        self._tools: dict[str, Callable[..., Any]] = {}

    def register(self, name: str, fn: Callable[..., Any]) -> None:
        self._tools[name] = fn

    def get(self, name: str) -> Callable[..., Any] | None:
        return self._tools.get(name)
