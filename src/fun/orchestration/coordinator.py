from fun.infrastructure.observability import traceable


class Coordinator:
    """Orchestrates agents, tools, and LLM calls. Stub."""

    def __init__(self) -> None:
        pass

    @traceable(name="orchestration.coordinator.run")
    async def run(self, agent_id: str, user_message: str) -> str:
        raise NotImplementedError
