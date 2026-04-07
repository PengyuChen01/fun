"""FastAPI app factory."""
from __future__ import annotations

from typing import Any, Callable

from fastapi import FastAPI

from fun.api.routes import build_router
from fun.orchestration.durable import DurableOrchestrator


def create_app(
    orchestrator: DurableOrchestrator | None = None,
    agent_factory: Callable[[str], Any] | None = None,
) -> FastAPI:
    app = FastAPI(title="fun")
    app.state.orchestrator = orchestrator or DurableOrchestrator()
    app.state.agent_factory = agent_factory
    app.include_router(build_router())
    return app
