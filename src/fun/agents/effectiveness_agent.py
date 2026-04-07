"""Two-pass effectiveness agent: per-doc extraction then deterministic reconcile."""
from __future__ import annotations

import json

from fun.infrastructure.observability import traceable
from fun.orchestration.supervisor import LLMFn


class EffectivenessAgent:
    def __init__(self, llm: LLMFn) -> None:
        self.llm = llm

    def _extract(self, document: str) -> list[str]:
        messages = [
            {
                "role": "system",
                "content": (
                    "Extract candidate effectiveness clauses from the document. "
                    "Respond with JSON {\"clauses\": [\"...\", ...]}."
                ),
            },
            {"role": "user", "content": document},
        ]
        response = self.llm(messages, 0.0)
        data = json.loads(response.get("content", "") or "{}")
        return list(data.get("clauses", []))

    @staticmethod
    def _normalize(text: str) -> str:
        return " ".join(text.lower().split()).strip()

    @traceable(name="agent.effectiveness")
    def evaluate(self, documents: list[str]) -> list[dict]:
        # Pass 1: per-document extraction.
        per_doc: list[list[str]] = [self._extract(doc) for doc in documents]

        # Pass 2: deterministic reconcile by normalized text.
        merged: dict[str, dict] = {}
        for doc_idx, clauses in enumerate(per_doc):
            seen_in_doc: set[str] = set()
            for clause in clauses:
                key = self._normalize(clause)
                if not key or key in seen_in_doc:
                    continue
                seen_in_doc.add(key)
                entry = merged.setdefault(
                    key, {"text": clause, "sources": [], "score": 0}
                )
                entry["sources"].append(doc_idx)
                entry["score"] = len(entry["sources"])
        return list(merged.values())
