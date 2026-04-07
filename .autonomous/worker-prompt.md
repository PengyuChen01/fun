I received a task from the project owner. Running as `claude -p` (non-interactive).

Project: /home/chen/fun
Task: Scaffold a Python project with layered architecture and implement an LLM Abstract Factory. Create `pyproject.toml` (Python 3.11+, deps: pydantic, httpx, sqlalchemy, anthropic, google-generativeai, openai (for Azure)) and the package layout under `src/fun/`:
  - `api/` (FastAPI stub: `__init__.py`, `routes.py` with empty router)
  - `orchestration/` (stub coordinator class)
  - `agents/` (base `Agent` class + DB-driven `AgentConfig` pydantic model + `load_agent_config(agent_id, session)` loader stub against a SQLAlchemy `agent_configs` table with columns id, name, provider, model, system_prompt, temperature)
  - `llm_clients/` — **the focus**: implement `base.py` with abstract `LLMClient` (async `complete(messages, **kwargs) -> str`), `azure.py`, `gemini.py`, `anthropic.py` concrete clients, and `factory.py` with `LLMClientFactory.create(provider: str, config: dict) -> LLMClient` dispatching by provider name. Each client wraps its SDK and normalizes message format.
  - `tools/` (stub registry)
  - `infrastructure/` (stub `db.py` with SQLAlchemy engine/session setup, `settings.py` with pydantic-settings BaseSettings reading API keys from env)
  - `tests/` with one smoke test per llm_client using mocked SDK calls
Add `__init__.py` everywhere, a brief `README.md` update describing layout, and ensure `python -c "from fun.llm_clients.factory import LLMClientFactory"` works (install in editable mode is not required — just import structure must be valid).

Context: This is sprint 1, empty repo (only README.md). No existing code. Make sensible choices; prefer minimal stubs over speculative complexity, but the LLM factory must be real working code (just not requiring live API keys).

I don't have AskUserQuestion. The project owner is monitoring .autonomous/comms.json.

To ask: `python3 -c "import json; json.dump({'status':'waiting','questions':[{'question':'...','header':'...','options':[{'label':'...'}],'multiSelect':False}],'rec':'A'}, open('.autonomous/comms.json','w'))"`
To wait: `python3 -c "import json,time;\nwhile True:\n d=json.load(open('.autonomous/comms.json'))\n if d.get('status')=='answered':\n  for a in d.get('answers',[]):print(a)\n  break\n time.sleep(3)"`

When done: `python3 -c "import json; json.dump({'status':'done','summary':'...'}, open('.autonomous/comms.json','w'))"`

If you discover an out-of-scope issue, log it:
  `bash "/home/chen/autonomous-skill/scripts/backlog.sh" add "/home/chen/fun" "Title" "Detail" worker`
