"""FastAPI routes wiring agents into the durable orchestrator."""
from __future__ import annotations

import uuid
from typing import Any, Callable

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from pydantic import BaseModel

from fun.orchestration.durable import Activity, DurableOrchestrator


class ConversationRequest(BaseModel):
    message: str
    data_universe_id: str | None = None


class RuleEvaluationRequest(BaseModel):
    rule: dict
    context: str


class SchemaExtractionRequest(BaseModel):
    document: str


class TaskSubmitRequest(BaseModel):
    activities: list[str]
    callback_url: str | None = None
    payload: dict[str, Any] = {}


def _factory(request: Request) -> Callable[[str], Any]:
    factory = request.app.state.agent_factory
    if factory is None:
        raise HTTPException(status_code=503, detail="agent_factory not configured")
    return factory


def _orchestrator(request: Request) -> DurableOrchestrator:
    orch = request.app.state.orchestrator
    if orch is None:
        raise HTTPException(status_code=503, detail="orchestrator not configured")
    return orch


def build_router() -> APIRouter:
    router = APIRouter()

    @router.post("/agents/conversation")
    async def conversation(req: ConversationRequest, request: Request) -> dict:
        agent = _factory(request)("conversation")
        reply = agent.chat(req.message)
        return {"reply": reply}

    @router.post("/agents/rule-evaluation")
    async def rule_evaluation(req: RuleEvaluationRequest, request: Request) -> dict:
        agent = _factory(request)("rule-evaluation")
        result = agent.evaluate(req.rule, req.context)
        return result.model_dump() if hasattr(result, "model_dump") else dict(result)

    @router.post("/agents/schema-extraction")
    async def schema_extraction(
        req: SchemaExtractionRequest, request: Request
    ) -> dict:
        agent = _factory(request)("schema-extraction")
        return {"schema": agent.extract(req.document)}

    @router.post("/tasks", status_code=202)
    async def submit_task(
        req: TaskSubmitRequest,
        request: Request,
        background_tasks: BackgroundTasks,
    ) -> dict:
        orch = _orchestrator(request)
        factory = request.app.state.agent_factory

        task_id = uuid.uuid4().hex
        activities: list[Activity] = [
            _make_activity(name, factory, req.payload) for name in req.activities
        ]
        await orch.submit(task_id, activities, req.callback_url)
        background_tasks.add_task(orch.run, task_id)
        return {"task_id": task_id, "status": "accepted"}

    @router.get("/tasks/{task_id}")
    async def get_task(task_id: str, request: Request) -> dict:
        orch = _orchestrator(request)
        record = await orch.get_status(task_id)
        if record is None:
            raise HTTPException(status_code=404, detail="task not found")
        return {
            "task_id": record.task_id,
            "status": record.status,
            "results": record.results,
            "error": record.error,
        }

    return router


def _make_activity(
    name: str, factory: Callable[[str], Any] | None, payload: dict
) -> Activity:
    async def _run() -> Any:
        if factory is None:
            return {"name": name, "payload": payload}
        agent = factory(name)
        if name == "conversation":
            return agent.chat(payload.get("message", ""))
        if name == "rule-evaluation":
            result = agent.evaluate(payload.get("rule", {}), payload.get("context", ""))
            return result.model_dump() if hasattr(result, "model_dump") else result
        if name == "schema-extraction":
            return agent.extract(payload.get("document", ""))
        raise ValueError(f"unknown activity: {name}")

    return Activity(name=name, fn=_run)
