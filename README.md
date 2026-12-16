# Agentic RAG Workbench

A local-first demo of three ideas, built from scratch on [Ollama](https://ollama.com/):

1. **Agentic RAG:** the model decides which tools to call (semantic search, list, read) in a bounded loop, then answers with sources.
2. **MCP:** the same read-only tools are exposed through a [Model Context Protocol](https://modelcontextprotocol.io/) server.
3. **Approval-gated changes:** a model drafts a change, but a human must approve it before it is written.

Independent portfolio project using fictional sample data.

## Architecture

```text
question -> agent loop (max N rounds)
              |-- search_catalog  (embeddings, cosine similarity)
              |-- list_entities
              |-- get_entity
           -> answer + sources + steps

request -> model drafts change -> pending -> approved -> applied -> reverted
                                     |                     |
                                  rejected     drift check, dry-run, audit log

MCP client -> mcp_server (read-only tools only, no write tool)
```

## Setup (PowerShell)

```powershell
ollama pull qwen2.5-coder:7b
ollama pull nomic-embed-text
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
pytest
```

The chat model must support tool calling. If tool calls never happen, try another tool-capable model via `CHAT_MODEL`.

## Run the API

```powershell
uvicorn portfolio_ai.api:app --app-dir src --host 127.0.0.1 --port 8000
```

Interactive docs: <http://127.0.0.1:8000/docs>

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/assistant/ask `
  -ContentType "application/json" `
  -Body '{"question":"Which entity holds the amount due?"}'
```

The response includes the `answer`, `sources` and the `steps` (tool calls) the agent took.

## Change workflow

```powershell
$p = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/workbench/proposals `
  -ContentType "application/json" `
  -Body '{"entity_id":"customer","request":"Clarify who a customer can be."}'
$p   # review before/after

Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/workbench/proposals/$($p.id)/approve"
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/workbench/proposals/$($p.id)/apply"
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/workbench/proposals/$($p.id)/revert"
```

Every transition is appended to `data/audit.jsonl`.

## Run the MCP server

```powershell
python -m portfolio_ai.mcp_server
```

Register it in an MCP client as a stdio server with command `python` and args `-m portfolio_ai.mcp_server` (use the venv's Python path). Tools: `search_catalog`, `list_entities`, `get_entity`.

## Configuration

| Variable | Default |
|----------|---------|
| `OLLAMA_URL` | `http://localhost:11434` |
| `CHAT_MODEL` | `qwen2.5-coder:7b` |
| `EMBED_MODEL` | `nomic-embed-text` |
| `CATALOG_PATH` | `data/catalog.json` |
| `AUDIT_PATH` | `data/audit.jsonl` |
| `MAX_TOOL_ITERATIONS` | `6` |

## Tests

`pytest` runs without Ollama. Tests use a fake embedder and a scripted model. They cover ranking, the iteration cap, tool errors returned as data, approval order, drift rejection, dry-run, revert and the audit trail.

## Design decisions

- **Bounded loop:** a hard iteration cap stops runaway tool calls.
- **Tool errors are data:** the model can recover from a bad call.
- **Read-only MCP:** writes are never exposed to MCP clients.
- **Untrusted model output:** drafts are parsed and length-checked before they become proposals.
- **Drift check:** applying fails if the entity changed after the proposal.

## Limitations

- One chunk per entity and an in-memory index, so this does not scale to large catalogs.
- Proposals are held in memory, but the audit log persists.
- No authentication. Keep it on loopback.
- Not evaluated beyond the unit tests.

## Next steps

Chunk-level retrieval, a persisted store, SSE streaming, a retrieval evaluation set, and a small UI showing a before/after diff.
