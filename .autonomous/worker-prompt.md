I'm running as `claude -p` non-interactive for the project owner.

Project: /home/chen/fun
Sprint 7 task: Add observability infrastructure.

1. Create `src/fun/infrastructure/observability.py` with:
   - `@traceable(name=None, run_type="chain")` decorator. If `LANGSMITH_API_KEY` env var is set, delegate to `langsmith.traceable` (import lazily, fall back to no-op on ImportError). If not set, return a no-op pass-through that preserves function signature and works for both sync and async functions.
   - `BlobArtifactUploader` class: constructor takes a blob client (duck-typed — anything with `upload_blob(name, data)`); method `upload_artifact(name: str, data: bytes | str, content_type: str = "application/json") -> str` returning a blob URI (e.g. `blob://container/name`). Accept optional `container` arg. Handle str→bytes encoding.
   - Module-level `get_uploader()` returning a singleton (or None if `BLOB_STORAGE_CONN` env var unset).

2. Decorate the main entrypoints of each agent in `src/fun/agents/*.py` (the public `run`/`process`/`execute` method — read each file to find it) with `@traceable(name="agent.<name>")`.

3. Decorate orchestrator activities in `src/fun/orchestration/durable.py` and `coordinator.py` similarly.

4. Tests in `tests/test_observability.py`:
   - traceable no-op fallback works (sync + async) when env unset
   - BlobArtifactUploader uploads with mocked blob client (use unittest.mock), verifies bytes encoding and returned URI
   - get_uploader returns None when env unset

Run `pytest tests/test_observability.py -x` and ensure it passes. Then commit with message "sprint 7: observability (traceable + blob uploader)".

Comms protocol:
- To ask: `python3 -c "import json; json.dump({'status':'waiting','questions':[{'question':'...','header':'...','options':[{'label':'A'}],'multiSelect':False}],'rec':'A'}, open('.autonomous/comms.json','w'))"`
- To wait for answer: poll `.autonomous/comms.json` for status=='answered'.
- When done: `python3 -c "import json; json.dump({'status':'done','summary':'...'}, open('.autonomous/comms.json','w'))"`
