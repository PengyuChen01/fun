"""ReAct-style schema extraction agent with wall-clock timeout."""
from __future__ import annotations

import json
import time
from typing import Any, Callable

from fun.infrastructure.observability import traceable
from fun.orchestration.supervisor import LLMFn


class SchemaExtractionAgent:
    def __init__(
        self,
        llm: LLMFn,
        tools: dict[str, Callable[..., Any]],
        timeout_seconds: float = 30 * 60,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.timeout_seconds = timeout_seconds

    @traceable(name="agent.schema_extraction")
    def extract(self, document: str) -> dict:
        messages: list[dict] = [
            {
                "role": "system",
                "content": (
                    "Extract a structured schema from the document. Use tools as "
                    "needed. When done, return JSON {\"done\": true, \"schema\": {...}}."
                ),
            },
            {"role": "user", "content": document},
        ]
        deadline = time.monotonic() + self.timeout_seconds
        while True:
            if time.monotonic() >= deadline:
                raise TimeoutError("SchemaExtractionAgent exceeded wall-clock timeout")
            response = self.llm(messages, 0.0)
            content = response.get("content", "") or ""
            tool_calls = response.get("tool_calls", []) or []

            for call in tool_calls:
                tool = self.tools.get(call["name"])
                if tool is None:
                    raise ValueError(f"unknown tool: {call['name']}")
                result = tool(**call.get("args", {}))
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
                    return parsed.get("schema", {})
