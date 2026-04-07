"""Unit tests for the 5 agent types. All LLMs are faked."""
from __future__ import annotations

import json

import pytest

from fun.agents import (
    ConversationAgent,
    EffectivenessAgent,
    RedlineAgent,
    RuleEvaluation,
    RuleEvaluationAgent,
    SchemaExtractionAgent,
)


def test_conversation_agent_returns_last_assistant_message():
    def supervisor_llm(messages, temp):
        # First call -> route to analysis. Second call -> finish.
        if any(m.get("name") == "analysis" for m in messages):
            return {"content": "finish"}
        return {"content": "analysis"}

    def analysis_llm(messages, temp):
        return {"content": "Hello from analysis."}

    def retrieval_llm(messages, temp):
        return {"content": ""}

    agent = ConversationAgent(
        supervisor_llm, retrieval_llm, analysis_llm, data_universe_id="du-1"
    )
    out = agent.chat("hi")
    assert out == "Hello from analysis."


def test_rule_evaluation_agent_parses_structured_output():
    def llm(messages, temp):
        return {
            "content": json.dumps(
                {
                    "rule_id": "R1",
                    "passed": True,
                    "rationale": "looks fine",
                    "evidence": ["doc:1", "doc:2"],
                }
            )
        }

    agent = RuleEvaluationAgent(llm)
    result = agent.evaluate({"id": "R1"}, "context text")
    assert isinstance(result, RuleEvaluation)
    assert result.rule_id == "R1"
    assert result.passed is True
    assert result.evidence == ["doc:1", "doc:2"]


def test_schema_extraction_agent_happy_path():
    calls = {"n": 0}

    def llm(messages, temp):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"tool_calls": [{"name": "lookup", "args": {"q": "x"}}], "content": ""}
        return {"content": json.dumps({"done": True, "schema": {"field": "string"}})}

    tools = {"lookup": lambda q: {"hits": [q]}}
    agent = SchemaExtractionAgent(llm, tools, timeout_seconds=5)
    schema = agent.extract("doc body")
    assert schema == {"field": "string"}


def test_schema_extraction_agent_timeout():
    def llm(messages, temp):
        return {"content": "still thinking"}  # never returns done

    agent = SchemaExtractionAgent(llm, tools={}, timeout_seconds=0.05)
    with pytest.raises(TimeoutError):
        agent.extract("doc")


def test_redline_agent_happy_path():
    def llm(messages, temp):
        return {
            "tool_calls": [{"name": "insert_text", "args": {"text": "hi"}}],
            "content": json.dumps({"done": True, "document": "redlined"}),
        }

    agent = RedlineAgent(llm)
    out = agent.redline("original")
    assert out == "redlined"


def test_redline_agent_rolls_back_on_tool_error():
    def bad_tool(**kwargs):
        raise RuntimeError("boom")

    def llm(messages, temp):
        return {"tool_calls": [{"name": "insert_text", "args": {}}], "content": ""}

    agent = RedlineAgent(llm, tools={"insert_text": bad_tool})
    with pytest.raises(RuntimeError):
        agent.redline("original-doc")
    # Snapshot stack should have been popped during rollback.
    assert len(agent.snapshots) == 0


def test_effectiveness_agent_reconciles_across_documents():
    def llm(messages, temp):
        # Same clause appears in both docs (different casing/whitespace).
        user = messages[-1]["content"]
        if "doc1" in user:
            return {"content": json.dumps({"clauses": ["Termination at will", "Unique to A"]})}
        return {"content": json.dumps({"clauses": ["termination  at  WILL", "Unique to B"]})}

    agent = EffectivenessAgent(llm)
    results = agent.evaluate(["doc1 body", "doc2 body"])
    by_text = {r["text"].lower().strip(): r for r in results}
    # Reconciled clause should have score 2.
    termination = next(
        r for k, r in by_text.items() if k.startswith("termination")
    )
    assert termination["score"] == 2
    assert sorted(termination["sources"]) == [0, 1]
    # Unique clauses should have score 1.
    assert any(r["score"] == 1 for r in results)
