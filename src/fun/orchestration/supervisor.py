"""LangGraph Supervisor pattern: routes between Retrieval and Analysis sub-agents.

Kept intentionally lightweight — this is an exploratory project. The LLM is wrapped
behind a simple callable so tests can mock it without touching real providers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, TypedDict

from langgraph.graph import END, StateGraph

from fun.tools.interceptor import ToolInterceptor
from fun.tools.rag_tools import RAG_TOOLS

Route = Literal["retrieval", "analysis", "finish"]

# An LLMFn takes (messages, temperature) and returns a dict:
#   {"content": str, "tool_calls": [{"name": str, "args": dict}, ...]}
LLMFn = Callable[[list[dict], float], dict]


class SupervisorState(TypedDict, total=False):
    messages: list[dict]
    next: Route
    data_universe_id: str


@dataclass
class SubAgent:
    name: str
    temperature: float
    llm: LLMFn
    tools: dict[str, Callable[..., Any]] = field(default_factory=dict)
    interceptor: ToolInterceptor | None = None

    def step(self, state: SupervisorState) -> SupervisorState:
        messages = list(state.get("messages", []))
        response = self.llm(messages, self.temperature)
        content = response.get("content", "")
        tool_calls = response.get("tool_calls", []) or []

        # Execute any tool calls (retrieval agent only). Inject data_universe_id
        # from state so the supervisor enforces the filter at the boundary.
        for call in tool_calls:
            tool = self.tools.get(call["name"])
            if tool is None:
                raise ValueError(f"{self.name} requested unknown tool: {call['name']}")
            args = dict(call.get("args", {}))
            if self.interceptor is not None:
                result = self.interceptor.invoke(
                    call["name"],
                    tool,
                    args,
                    agent=self.name,
                    data_universe_id=state.get("data_universe_id"),
                )
            else:
                if "data_universe_id" not in args and state.get("data_universe_id"):
                    args["data_universe_id"] = state["data_universe_id"]
                result = tool(**args)
            messages.append(
                {"role": "tool", "name": call["name"], "content": str(result)}
            )

        if content:
            messages.append({"role": "assistant", "name": self.name, "content": content})
        return {"messages": messages}


def build_supervisor_graph(
    supervisor_llm: LLMFn,
    retrieval_llm: LLMFn,
    analysis_llm: LLMFn,
    rag_tools: dict[str, Callable[..., Any]] | None = None,
    interceptor: ToolInterceptor | None = None,
):
    """Build a LangGraph StateGraph implementing the supervisor pattern.

    The supervisor LLM returns `{"content": "<route>"}` where route is one of
    `retrieval`, `analysis`, or `finish`.
    """
    tools = rag_tools if rag_tools is not None else RAG_TOOLS

    retrieval = SubAgent(
        name="retrieval",
        temperature=0.0,
        llm=retrieval_llm,
        tools=tools,
        interceptor=interceptor,
    )
    analysis = SubAgent(name="analysis", temperature=1.0, llm=analysis_llm, tools={})

    def supervisor_node(state: SupervisorState) -> SupervisorState:
        decision = supervisor_llm(list(state.get("messages", [])), 0.0)
        route = (decision.get("content") or "finish").strip().lower()
        if route not in ("retrieval", "analysis", "finish"):
            route = "finish"
        return {"next": route}  # type: ignore[return-value]

    def route_from_supervisor(state: SupervisorState) -> str:
        nxt = state.get("next", "finish")
        return END if nxt == "finish" else nxt

    graph = StateGraph(SupervisorState)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("retrieval", retrieval.step)
    graph.add_node("analysis", analysis.step)

    graph.set_entry_point("supervisor")
    graph.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {"retrieval": "retrieval", "analysis": "analysis", END: END},
    )
    graph.add_edge("retrieval", "supervisor")
    graph.add_edge("analysis", "supervisor")

    return graph.compile(), {"retrieval": retrieval, "analysis": analysis}
