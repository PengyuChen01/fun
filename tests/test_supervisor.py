"""Tests for the LangGraph supervisor pattern with mocked LLM + tools."""
from __future__ import annotations

import pytest

from fun.orchestration.supervisor import build_supervisor_graph
from fun.tools.rag_tools import (
    MissingDataUniverseError,
    RAG_TOOLS,
    semantic_search,
)


class ScriptedLLM:
    """Mock LLM that returns canned responses in order, recording temperatures."""

    def __init__(self, script):
        self.script = list(script)
        self.calls: list[float] = []

    def __call__(self, messages, temperature):
        self.calls.append(temperature)
        if not self.script:
            return {"content": ""}
        return self.script.pop(0)


def test_rag_tool_requires_data_universe_id():
    with pytest.raises(MissingDataUniverseError):
        semantic_search(query="hello")
    out = semantic_search(query="hello", data_universe_id="u1")
    assert out["universe"] == "u1"


def test_all_rag_tools_enforce_universe():
    for name, fn in RAG_TOOLS.items():
        with pytest.raises(MissingDataUniverseError):
            # call with a dummy required arg per tool
            if name == "by_chapter":
                fn(chapter="x")
            elif name == "by_chunk":
                fn(chunk_id="x")
            elif name == "by_page":
                fn(page=1)
            else:
                fn(query="x")


def test_supervisor_routes_retrieval_then_analysis_then_finish():
    supervisor = ScriptedLLM(
        [
            {"content": "retrieval"},
            {"content": "analysis"},
            {"content": "finish"},
        ]
    )
    retrieval = ScriptedLLM(
        [
            {
                "content": "found stuff",
                "tool_calls": [
                    {"name": "semantic_search", "args": {"query": "topic"}}
                ],
            }
        ]
    )
    analysis = ScriptedLLM([{"content": "here is my analysis"}])

    app, agents = build_supervisor_graph(supervisor, retrieval, analysis)

    initial = {
        "messages": [{"role": "user", "content": "tell me about X"}],
        "data_universe_id": "universe-42",
    }
    final = app.invoke(initial)

    roles = [m.get("name") or m.get("role") for m in final["messages"]]
    assert "retrieval" in roles
    assert "analysis" in roles
    # Tool call recorded
    tool_msgs = [m for m in final["messages"] if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    assert "universe-42" in tool_msgs[0]["content"]

    # Temperatures verified
    assert agents["retrieval"].temperature == 0.0
    assert agents["analysis"].temperature == 1.0
    assert retrieval.calls == [0.0]
    assert analysis.calls == [1.0]


def test_retrieval_tool_call_missing_universe_raises():
    """If state has no data_universe_id, the underlying tool should reject the call."""
    supervisor = ScriptedLLM([{"content": "retrieval"}, {"content": "finish"}])
    retrieval = ScriptedLLM(
        [
            {
                "content": "",
                "tool_calls": [{"name": "semantic_search", "args": {"query": "q"}}],
            }
        ]
    )
    analysis = ScriptedLLM([])

    app, _ = build_supervisor_graph(supervisor, retrieval, analysis)

    with pytest.raises(MissingDataUniverseError):
        app.invoke({"messages": [{"role": "user", "content": "hi"}]})
