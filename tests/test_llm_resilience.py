"""Tests for LLMCallWrapper and DocumentSnapshotManager + RedlineAgent integration."""
from __future__ import annotations

import asyncio
from typing import Any

import pytest

from fun.agents.redline_agent import RedlineAgent
from fun.infrastructure.doc_snapshot import DocumentSnapshotManager
from fun.infrastructure.llm_resilience import (
    LLMCallError,
    LLMCallWrapper,
    make_resilient_llm,
)
from fun.llm_clients.base import LLMClient, Message


class FakeClient(LLMClient):
    def __init__(self, name: str, responses: list[Any]) -> None:
        super().__init__({"model": name})
        self.responses = list(responses)
        self.calls = 0

    async def complete(self, messages: list[Message], **kwargs: Any) -> str:
        self.calls += 1
        if not self.responses:
            raise RuntimeError("no responses left")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


async def _noop_sleep(_d: float) -> None:
    return None


def run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


def test_retry_then_success():
    client = FakeClient("a", [RuntimeError("boom"), RuntimeError("boom"), "ok"])
    wrapper = LLMCallWrapper([client], max_attempts=5, sleep=_noop_sleep)
    assert run(wrapper.complete([])) == "ok"
    assert client.calls == 3


def test_retries_fail_then_downgrade_succeeds():
    bad = FakeClient("primary", [RuntimeError("x")] * 5)
    good = FakeClient("fallback", ["yes"])
    wrapper = LLMCallWrapper([bad, good], max_attempts=5, sleep=_noop_sleep)
    assert run(wrapper.complete([])) == "yes"
    assert bad.calls == 5
    assert good.calls == 1


def test_full_chain_exhaustion_raises():
    a = FakeClient("a", [RuntimeError("x")] * 5)
    b = FakeClient("b", [RuntimeError("y")] * 5)
    wrapper = LLMCallWrapper([a, b], max_attempts=5, sleep=_noop_sleep)
    with pytest.raises(LLMCallError):
        run(wrapper.complete([]))
    assert a.calls == 5
    assert b.calls == 5


def test_error_chapter_detection_triggers_retry():
    client = FakeClient("a", ["ERROR: nope", "ERROR: still", "fine"])
    wrapper = LLMCallWrapper([client], max_attempts=5, sleep=_noop_sleep)
    assert run(wrapper.complete([])) == "fine"
    assert client.calls == 3


def test_error_regex_predicate():
    client = FakeClient("a", ["<bad>", "ok"])
    wrapper = LLMCallWrapper(
        [client], max_attempts=3, sleep=_noop_sleep, error_regex=r"<bad>"
    )
    assert run(wrapper.complete([])) == "ok"


def test_make_resilient_llm_factory():
    client = FakeClient("a", ["hi"])
    wrapper = make_resilient_llm([client], sleep=_noop_sleep)
    assert isinstance(wrapper, LLMCallWrapper)
    assert run(wrapper.complete([])) == "hi"


def test_snapshot_manager_basic():
    m: DocumentSnapshotManager[str] = DocumentSnapshotManager()
    m.push("v1")
    m.push("v2")
    assert m.peek() == "v2"
    assert m.rollback() == "v2"
    assert m.peek() == "v1"
    m.commit()
    assert len(m) == 0
    with pytest.raises(IndexError):
        m.peek()


def test_redline_snapshot_rollback_on_tool_failure():
    def llm(messages, temperature):
        return {
            "content": "",
            "tool_calls": [{"name": "insert_text", "args": {}}],
        }

    def boom(**_kwargs):
        raise RuntimeError("tool failed")

    agent = RedlineAgent(llm=llm, tools={"insert_text": boom}, max_steps=2)
    with pytest.raises(RuntimeError):
        agent.redline("orig")
    assert len(agent.snapshots) == 0


def test_redline_snapshot_commit_clears_stack():
    def llm(messages, temperature):
        return {
            "content": '{"done": true, "document": "final"}',
            "tool_calls": [],
        }

    agent = RedlineAgent(llm=llm, max_steps=2)
    assert agent.redline("orig") == "final"
    assert len(agent.snapshots) == 0
