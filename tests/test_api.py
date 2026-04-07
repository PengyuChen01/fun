from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from fun.api.app import create_app  # noqa: E402
from fun.orchestration.durable import DurableOrchestrator  # noqa: E402


class StubConversationAgent:
    def chat(self, message: str) -> str:
        return f"echo:{message}"


class StubRuleResult:
    def __init__(self, rule_id: str) -> None:
        self.rule_id = rule_id

    def model_dump(self) -> dict:
        return {"rule_id": self.rule_id, "passed": True, "rationale": "ok", "evidence": []}


class StubRuleAgent:
    def evaluate(self, rule: dict, context: str) -> StubRuleResult:
        return StubRuleResult(rule.get("id", "r1"))


class StubSchemaAgent:
    def extract(self, document: str) -> dict:
        return {"doc_len": len(document)}


def stub_factory(name: str):
    return {
        "conversation": StubConversationAgent(),
        "rule-evaluation": StubRuleAgent(),
        "schema-extraction": StubSchemaAgent(),
    }[name]


class FakePoster:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    async def post(self, url: str, payload: dict) -> None:
        self.calls.append((url, payload))


@pytest.fixture
def client_and_poster():
    poster = FakePoster()
    orch = DurableOrchestrator(callback_poster=poster)
    app = create_app(orchestrator=orch, agent_factory=stub_factory)
    return TestClient(app), poster


def test_conversation_endpoint(client_and_poster):
    client, _ = client_and_poster
    r = client.post("/agents/conversation", json={"message": "hi"})
    assert r.status_code == 200
    assert r.json() == {"reply": "echo:hi"}


def test_rule_evaluation_endpoint(client_and_poster):
    client, _ = client_and_poster
    r = client.post(
        "/agents/rule-evaluation",
        json={"rule": {"id": "r9"}, "context": "ctx"},
    )
    assert r.status_code == 200
    assert r.json()["rule_id"] == "r9"


def test_schema_extraction_endpoint(client_and_poster):
    client, _ = client_and_poster
    r = client.post("/agents/schema-extraction", json={"document": "abcd"})
    assert r.status_code == 200
    assert r.json() == {"schema": {"doc_len": 4}}


def test_task_submit_and_status(client_and_poster):
    client, poster = client_and_poster
    r = client.post(
        "/tasks",
        json={
            "activities": ["conversation"],
            "callback_url": "http://cb",
            "payload": {"message": "yo"},
        },
    )
    assert r.status_code == 202
    task_id = r.json()["task_id"]

    status = client.get(f"/tasks/{task_id}")
    assert status.status_code == 200
    body = status.json()
    assert body["status"] == "succeeded"
    assert body["results"] == {"conversation": "echo:yo"}
    assert poster.calls and poster.calls[0][0] == "http://cb"


def test_task_not_found(client_and_poster):
    client, _ = client_and_poster
    assert client.get("/tasks/nope").status_code == 404
