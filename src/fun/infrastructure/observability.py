"""Observability: traceable decorator + blob artifact uploader."""
from __future__ import annotations

import asyncio
import functools
import os
from typing import Any, Callable


def traceable(name: str | None = None, run_type: str = "chain") -> Callable:
    """Decorator that delegates to langsmith.traceable when LANGSMITH_API_KEY is set,
    otherwise a no-op pass-through preserving sync/async signature."""

    def decorator(func: Callable) -> Callable:
        if os.environ.get("LANGSMITH_API_KEY"):
            try:
                from langsmith import traceable as ls_traceable  # type: ignore

                return ls_traceable(name=name or func.__name__, run_type=run_type)(func)
            except ImportError:
                pass

        if asyncio.iscoroutinefunction(func):
            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                return await func(*args, **kwargs)

            return async_wrapper

        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            return func(*args, **kwargs)

        return sync_wrapper

    return decorator


class BlobArtifactUploader:
    def __init__(self, blob_client: Any, container: str = "artifacts") -> None:
        self._client = blob_client
        self._container = container

    def upload_artifact(
        self,
        name: str,
        data: bytes | str,
        content_type: str = "application/json",
    ) -> str:
        if isinstance(data, str):
            data = data.encode("utf-8")
        self._client.upload_blob(name, data)
        return f"blob://{self._container}/{name}"


_uploader: BlobArtifactUploader | None = None


def get_uploader() -> BlobArtifactUploader | None:
    global _uploader
    if not os.environ.get("BLOB_STORAGE_CONN"):
        return None
    if _uploader is None:
        # Lazy: caller may patch in their own client; default to None client guard.
        return None
    return _uploader
