from __future__ import annotations

import asyncio

import pytest

from fun.orchestration.durable import (
    Activity,
    DurableOrchestrator,
    InMemoryTaskStore,
)


class FakePoster:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    async def post(self, url: str, payload: dict) -> None:
        self.calls.append((url, payload))


def _run(coro):
    return asyncio.get_event_loop().run_until_complete(coro) if False else asyncio.run(coro)


def test_happy_path_with_callback():
    poster = FakePoster()
    orch = DurableOrchestrator(store=InMemoryTaskStore(), callback_poster=poster)

    async def act() -> str:
        return "ok"

    async def go():
        await orch.submit("t1", [Activity("a", act)], callback_url="http://cb")
        record = await orch.run("t1")
        return record

    record = _run(go())
    assert record.status == "succeeded"
    assert record.results == {"a": "ok"}
    assert poster.calls == [("http://cb", {"task_id": "t1", "status": "succeeded", "result": {"a": "ok"}})]


def test_retry_then_success():
    attempts = {"n": 0}

    async def flaky() -> str:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RuntimeError("boom")
        return "done"

    orch = DurableOrchestrator(callback_poster=FakePoster())

    async def go():
        await orch.submit(
            "t2", [Activity("flaky", flaky, max_attempts=5, backoff_seconds=0)]
        )
        return await orch.run("t2")

    record = _run(go())
    assert record.status == "succeeded"
    assert record.results == {"flaky": "done"}
    assert attempts["n"] == 3


def test_retry_exhaustion_failure_callback():
    poster = FakePoster()
    orch = DurableOrchestrator(callback_poster=poster)

    async def always_fail() -> None:
        raise ValueError("nope")

    async def go():
        await orch.submit(
            "t3",
            [Activity("bad", always_fail, max_attempts=2, backoff_seconds=0)],
            callback_url="http://cb",
        )
        return await orch.run("t3")

    record = _run(go())
    assert record.status == "failed"
    assert record.error == "nope"
    assert poster.calls[0][1] == {"task_id": "t3", "status": "failed", "error": "nope"}


def test_status_transitions():
    orch = DurableOrchestrator(callback_poster=FakePoster())

    async def act() -> int:
        return 1

    async def go():
        rec = await orch.submit("t4", [Activity("a", act)])
        pending_status = rec.status
        record = await orch.run("t4")
        after = await orch.get_status("t4")
        return pending_status, record, after

    pending_status, record, after = _run(go())
    assert pending_status == "pending"
    assert record.status == "succeeded"
    assert after.status == "succeeded"
