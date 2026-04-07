"""Rule evaluation agent producing structured Pydantic output."""
from __future__ import annotations

import json

from pydantic import BaseModel

from fun.infrastructure.observability import traceable
from fun.orchestration.supervisor import LLMFn


class RuleEvaluation(BaseModel):
    rule_id: str
    passed: bool
    rationale: str
    evidence: list[str]


class RuleEvaluationAgent:
    def __init__(self, llm: LLMFn) -> None:
        self.llm = llm

    @traceable(name="agent.rule_evaluation")
    def evaluate(self, rule: dict, context: str) -> RuleEvaluation:
        messages = [
            {
                "role": "system",
                "content": (
                    "Evaluate the rule against the context. Respond with JSON "
                    "matching keys: rule_id, passed, rationale, evidence."
                ),
            },
            {"role": "user", "content": json.dumps({"rule": rule, "context": context})},
        ]
        response = self.llm(messages, 0.0)
        raw = response.get("content", "")
        data = json.loads(raw)
        return RuleEvaluation.model_validate(data)
