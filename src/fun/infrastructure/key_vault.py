"""In-memory secret cache with pluggable async fetcher and prewarm-with-retry."""
from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Optional

FetchSecret = Callable[[str], Awaitable[str]]


async def _default_env_fetch(name: str) -> str:
    # Mirror Settings field names: lookup uppercase env var.
    val = os.environ.get(name) or os.environ.get(name.upper())
    if val is None:
        raise KeyError(f"secret not found in env: {name}")
    return val


@dataclass
class KeyVault:
    fetch_secret: FetchSecret = _default_env_fetch
    max_attempts: int = 3
    base_delay: float = 0.05
    _cache: dict[str, str] = field(default_factory=dict)

    def get_secret(self, name: str) -> str:
        if name not in self._cache:
            raise KeyError(f"secret not prewarmed: {name}")
        return self._cache[name]

    async def _fetch_with_retry(self, name: str) -> str:
        last_exc: Optional[BaseException] = None
        for attempt in range(self.max_attempts):
            try:
                return await self.fetch_secret(name)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt + 1 >= self.max_attempts:
                    break
                await asyncio.sleep(self.base_delay * (2 ** attempt))
        assert last_exc is not None
        raise last_exc

    async def startup_prewarm(self, names: list[str]) -> None:
        for name in names:
            self._cache[name] = await self._fetch_with_retry(name)


_singleton: KeyVault | None = None


def get_key_vault() -> KeyVault:
    global _singleton
    if _singleton is None:
        _singleton = KeyVault()
    return _singleton


def reset_key_vault() -> None:
    global _singleton
    _singleton = None
