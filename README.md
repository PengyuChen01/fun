# fun

Layered Python service scaffold.

## Layout

```
src/fun/
  api/             FastAPI router stub
  orchestration/   Coordinator that wires agents + tools + LLMs
  agents/          Agent base class + DB-backed AgentConfig
  llm_clients/     Abstract LLMClient + Anthropic / Gemini / Azure OpenAI
                   concrete clients, dispatched by LLMClientFactory
  tools/           Tool registry stub
  infrastructure/  SQLAlchemy engine/session + pydantic-settings
tests/             Smoke tests (SDKs mocked, no live keys needed)
```

## LLM factory

```python
from fun.llm_clients.factory import LLMClientFactory

client = LLMClientFactory.create("anthropic", {"model": "claude-opus-4-6", "api_key": "..."})
text = await client.complete([{"role": "user", "content": "hi"}])
```

Supported providers: `anthropic`, `gemini` (alias `google`), `azure` (alias `azure_openai`).
