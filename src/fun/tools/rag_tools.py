"""Stub RAG tools. All require a `data_universe_id` filter."""
from __future__ import annotations

from typing import Any


class MissingDataUniverseError(ValueError):
    """Raised when a RAG tool is invoked without a data_universe_id."""


def _require_universe(data_universe_id: str | None) -> str:
    if not data_universe_id:
        raise MissingDataUniverseError(
            "data_universe_id is required for all RAG tool calls"
        )
    return data_universe_id


def semantic_search(query: str, data_universe_id: str | None = None, **_: Any) -> dict:
    uid = _require_universe(data_universe_id)
    return {"tool": "semantic_search", "universe": uid, "query": query, "hits": []}


def by_chapter(chapter: str, data_universe_id: str | None = None, **_: Any) -> dict:
    uid = _require_universe(data_universe_id)
    return {"tool": "by_chapter", "universe": uid, "chapter": chapter, "text": ""}


def by_chunk(chunk_id: str, data_universe_id: str | None = None, **_: Any) -> dict:
    uid = _require_universe(data_universe_id)
    return {"tool": "by_chunk", "universe": uid, "chunk_id": chunk_id, "text": ""}


def by_page(page: int, data_universe_id: str | None = None, **_: Any) -> dict:
    uid = _require_universe(data_universe_id)
    return {"tool": "by_page", "universe": uid, "page": page, "text": ""}


def full_text(query: str, data_universe_id: str | None = None, **_: Any) -> dict:
    uid = _require_universe(data_universe_id)
    return {"tool": "full_text", "universe": uid, "query": query, "matches": []}


RAG_TOOLS = {
    "semantic_search": semantic_search,
    "by_chapter": by_chapter,
    "by_chunk": by_chunk,
    "by_page": by_page,
    "full_text": full_text,
}
