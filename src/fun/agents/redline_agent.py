"""ReAct-style redline agent with MCP Word tool stubs and snapshot/rollback."""
from __future__ import annotations

import json
from typing import Any, Callable

from fun.infrastructure.doc_snapshot import DocumentSnapshotManager
from fun.infrastructure.observability import traceable
from fun.orchestration.supervisor import LLMFn


def _insert_text(**kwargs: Any) -> dict:
    return {"op": "insert_text", "ok": True, "args": kwargs}


def _delete_text(**kwargs: Any) -> dict:
    return {"op": "delete_text", "ok": True, "args": kwargs}


def _accept_revision(**kwargs: Any) -> dict:
    return {"op": "accept_revision", "ok": True, "args": kwargs}


DEFAULT_WORD_TOOLS: dict[str, Callable[..., Any]] = {
    "insert_text": _insert_text,
    "delete_text": _delete_text,
    "accept_revision": _accept_revision,
}


class RedlineAgent:
    def __init__(
        self,
        llm: LLMFn,
        tools: dict[str, Callable[..., Any]] | None = None,
        max_steps: int = 16,
    ) -> None:
        self.llm = llm
        self.tools = dict(DEFAULT_WORD_TOOLS)
        if tools:
            self.tools.update(tools)
        self.max_steps = max_steps
        self.snapshots: DocumentSnapshotManager[str] = DocumentSnapshotManager()

    def snapshot(self, doc: str) -> None:
        self.snapshots.push(doc)

    def rollback(self) -> str:
        return self.snapshots.rollback()

    @traceable(name="agent.redline")
    def redline(self, document: str) -> str:
        self.snapshot(document)
        current = document
        messages: list[dict] = [
            {
                "role": "system",
                "content": (
                    "Redline the document using the Word tools. Return JSON "
                    "{\"done\": true, \"document\": \"...\"} when finished."
                ),
            },
            {"role": "user", "content": document},
        ]
        for _ in range(self.max_steps):
            response = self.llm(messages, 0.0)
            content = response.get("content", "") or ""
            tool_calls = response.get("tool_calls", []) or []

            for call in tool_calls:
                tool = self.tools.get(call["name"])
                if tool is None:
                    current = self.rollback()
                    raise ValueError(f"unknown tool: {call['name']}")
                try:
                    result = tool(**call.get("args", {}))
                except Exception:
                    current = self.rollback()
                    raise
                messages.append(
                    {"role": "tool", "name": call["name"], "content": str(result)}
                )

            if content:
                messages.append({"role": "assistant", "content": content})
                try:
                    parsed = json.loads(content)
                except json.JSONDecodeError:
                    parsed = None
                if isinstance(parsed, dict) and parsed.get("done"):
                    result_doc = parsed.get("document", current)
                    self.snapshots.commit()
                    return result_doc
        return current
