"""Stack-based document snapshot manager for transactional edits."""
from __future__ import annotations

from typing import Generic, TypeVar

T = TypeVar("T")


class DocumentSnapshotManager(Generic[T]):
    """LIFO stack of document snapshots supporting push/peek/rollback/commit."""

    def __init__(self) -> None:
        self._stack: list[T] = []

    def __len__(self) -> int:
        return len(self._stack)

    def push(self, doc: T) -> None:
        self._stack.append(doc)

    def peek(self) -> T:
        if not self._stack:
            raise IndexError("snapshot stack is empty")
        return self._stack[-1]

    def rollback(self) -> T:
        if not self._stack:
            raise IndexError("snapshot stack is empty")
        return self._stack.pop()

    def commit(self) -> None:
        self._stack.clear()
