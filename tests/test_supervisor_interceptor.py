from __future__ import annotations

from fun.orchestration.supervisor import build_supervisor_graph
from fun.tools.interceptor import ToolInterceptor


def test_retrieval_routes_through_interceptor():
    seen: dict = {}

    def fake_search(**kwargs):
        seen.update(kwargs)
        return [{"doc": "hit"}]

    tools = {"search": fake_search}

    def supervisor_llm(messages, temp):
        return {"content": "retrieval"}

    def retrieval_llm(messages, temp):
        return {"content": "", "tool_calls": [{"name": "search", "args": {"q": "hello"}}]}

    def analysis_llm(messages, temp):
        return {"content": "done"}

    ic = ToolInterceptor(allowlist={"search"}, permissions={"search": {"retrieval"}})
    _, agents = build_supervisor_graph(
        supervisor_llm, retrieval_llm, analysis_llm, rag_tools=tools, interceptor=ic
    )
    state = {"messages": [{"role": "user", "content": "hi"}], "data_universe_id": "du-42"}
    out = agents["retrieval"].step(state)
    assert seen == {"q": "hello", "data_universe_id": "du-42"}
    assert any(m.get("role") == "tool" for m in out["messages"])
