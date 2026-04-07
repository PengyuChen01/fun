"""Durable task orchestration with retry, persistence, and callbacks.

Lightweight in-process implementation: activities are async callables, state is
held in a pluggable `TaskStore` (default in-memory), and completion notifications
go through a pluggable `CallbackPoster` (default uses `httpx.AsyncClient`).
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Protocol

from fun.infrastructure.observability import traceable


ActivityFn = Callable[[], Awaitable[Any]]


@dataclass
class Activity:
    name: str
    fn: ActivityFn
    max_attempts: int = 3
    backoff_seconds: float = 0.1


@dataclass
class TaskRecord:
    task_id: str
    status: str = "pending"  # pending | running | succeeded | failed
    callback_url: str | None = None
    results: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


class TaskStore(Protocol):
    async def put(self, record: TaskRecord) -> None: ...
    async def get(self, task_id: str) -> TaskRecord | None: ...
    async def update(self, task_id: str, **fields: Any) -> TaskRecord: ...


class InMemoryTaskStore:
    def __init__(self) -> None:
        self._data: dict[str, TaskRecord] = {}
        self._lock = asyncio.Lock()

    async def put(self, record: TaskRecord) -> None:
        async with self._lock:
            self._data[record.task_id] = record

    async def get(self, task_id: str) -> TaskRecord | None:
        async with self._lock:
            return self._data.get(task_id)

    async def update(self, task_id: str, **fields: Any) -> TaskRecord:
        async with self._lock:
            record = self._data[task_id]
            for k, v in fields.items():
                setattr(record, k, v)
            return record


class CallbackPoster(Protocol):
    async def post(self, url: str, payload: dict) -> None: ...


class HttpxCallbackPoster:
    def __init__(self, client: Any | None = None) -> None:
        self._client = client

    async def post(self, url: str, payload: dict) -> None:
        import httpx

        if self._client is not None:
            await self._client.post(url, json=payload)
            return
        async with httpx.AsyncClient() as client:
            await client.post(url, json=payload)


class DurableOrchestrator:
    def __init__(
        self,
        store: TaskStore | None = None,
        callback_poster: CallbackPoster | None = None,
    ) -> None:
        self.store: TaskStore = store or InMemoryTaskStore()
        self.callback_poster: CallbackPoster = callback_poster or HttpxCallbackPoster()
        self._activities: dict[str, list[Activity]] = {}

    async def submit(
        self,
        task_id: str,
        activities: list[Activity],
        callback_url: str | None = None,
    ) -> TaskRecord:
        record = TaskRecord(task_id=task_id, callback_url=callback_url)
        await self.store.put(record)
        self._activities[task_id] = list(activities)
        return record

    async def get_status(self, task_id: str) -> TaskRecord | None:
        return await self.store.get(task_id)

    @traceable(name="orchestration.durable.run")
    async def run(self, task_id: str) -> TaskRecord:
        activities = self._activities.get(task_id, [])
        record = await self.store.update(task_id, status="running")
        try:
            for activity in activities:
                result = await self._run_activity(activity)
                record.results[activity.name] = result
            record = await self.store.update(
                task_id, status="succeeded", results=record.results
            )
            await self._post_callback(
                record.callback_url,
                {"task_id": task_id, "status": "succeeded", "result": record.results},
            )
        except Exception as exc:  # noqa: BLE001
            record = await self.store.update(
                task_id, status="failed", error=str(exc)
            )
            await self._post_callback(
                record.callback_url,
                {"task_id": task_id, "status": "failed", "error": str(exc)},
            )
        return record

    async def _run_activity(self, activity: Activity) -> Any:
        last_exc: Exception | None = None
        for attempt in range(activity.max_attempts):
            try:
                return await activity.fn()
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt + 1 >= activity.max_attempts:
                    break
                await asyncio.sleep(activity.backoff_seconds * (2 ** attempt))
        assert last_exc is not None
        raise last_exc

    async def _post_callback(self, url: str | None, payload: dict) -> None:
        if not url:
            return
        try:
            await self.callback_poster.post(url, payload)
        except Exception:  # noqa: BLE001
            pass
