"""Thin wrapper around the supervisor LangGraph for chat-style interaction."""
from __future__ import annotations

from fun.infrastructure.observability import traceable
from fun.orchestration.supervisor import LLMFn, build_supervisor_graph


class ConversationAgent:
    def __init__(
        self,
        supervisor_llm: LLMFn,
        retrieval_llm: LLMFn,
        analysis_llm: LLMFn,
        data_universe_id: str,
    ) -> None:
        self.data_universe_id = data_universe_id
        self.graph, _ = build_supervisor_graph(
            supervisor_llm, retrieval_llm, analysis_llm
        )

    @traceable(name="agent.conversation")
    def chat(self, user_message: str) -> str:
        state = {
            "messages": [{"role": "user", "content": user_message}],
            "data_universe_id": self.data_universe_id,
        }
        result = self.graph.invoke(state)
        for msg in reversed(result.get("messages", [])):
            if msg.get("role") == "assistant":
                return msg.get("content", "")
        return ""
