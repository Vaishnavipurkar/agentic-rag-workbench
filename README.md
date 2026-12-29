# Agentic RAG Workbench

A local-first demo of an AI assistant and an approval-gated change workflow, built with Python, FastAPI, SQLite, and Ollama.

The project demonstrates three related ideas:

- **Agentic RAG:** the model can call read-only catalog tools in a bounded loop, then answer with the sources it used.
- **MCP:** the same read-only catalog tools are exposed through a Model Context Protocol server.
- **Approval-gated changes:** the model can draft a change, but a person must approve it before it can be applied.

This is an independent portfolio project using fictional sample data.

## Architecture

```text
Assistant question
       |
       v
Bounded agent loop
  |-- search_catalog   -> embedding retrieval
  |-- list_entities    -> catalog lookup
  |-- get_entity       -> catalog lookup
       |
       v
Answer + sources + tool steps
       |
       +--> SSE stream --> browser UI
       |
       +--> conversation history in SQLite

Change request
       |
       v
Model drafts a change
       |
       v
pending --> approved --> applied --> reverted
    |                       |
 rejected            drift check + audit log

MCP client --> read-only catalog tools
```

## Features

- Local model calls through Ollama; no hosted model API is required.
- Embedding-based retrieval using `nomic-embed-text`.
- Chunk-level retrieval with dense similarity and lexical re-scoring.
- A bounded tool-calling loop with an iteration limit.
- Responses include sources and the tools used.
- Server-sent events (SSE) for the Assistant endpoint.
- SQLite persistence for conversations, messages, and proposals.
- A Workbench workflow with approval, rejection, apply, revert, dry-run, drift protection, and an audit log.
- Multi-step plans organized into dependency waves.
- A read-only MCP server exposing catalog tools.
- An optional API-key check.
- A small browser UI for asking questions.

## Project structure

```text
data/
  catalog.json                 Fictional sample application metadata
  eval/
    retrieval.jsonl            Queries and expected retrieval results

scripts/
  eval_retrieval.py            Compares retrieval ranking metrics

src/portfolio_ai/
  api.py                       FastAPI endpoints, SSE, and UI mounting
  agent.py                     Bounded model/tool-calling loop
  catalog.py                   Catalog reads and controlled description writes
  config.py                    Environment-based configuration
  mcp_server.py                Read-only MCP tools
  ollama_client.py             Ollama chat and embedding requests
  planner.py                   Dependency validation and multi-wave plans
  retrieval.py                 Chunking, vector search, and re-scoring
  security.py                  Optional API-key validation
  store.py                     SQLite conversations, messages, proposals
  tools.py                     Shared read-only tool definitions and dispatch
  workbench.py                 Approval-gated proposals and audit events
  static/
    index.html                 Browser chat interface

tests/
  test_agent.py
  test_planner.py
  test_retrieval.py
  test_store.py
  test_workbench.py
```

## Requirements

- Python 3.10 or later
- [Ollama](https://ollama.com/) installed and running locally
- A chat model that supports tool calling
- `nomic-embed-text` for embeddings

Pull the default models:

```powershell
ollama pull qwen2.5-coder:7b
ollama pull nomic-embed-text
```

If the chat model you choose does not support Ollama tool calling, the agent cannot use its tools. Select a compatible model and set `CHAT_MODEL` accordingly.

## Install

From the repository root, in PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

The `.env.example` file documents settings, but the application does not load `.env` automatically. Set environment variables in the shell before starting the server. For example:

```powershell
$env:OLLAMA_URL = "http://localhost:11434"
$env:CHAT_MODEL = "qwen2.5-coder:7b"
$env:EMBED_MODEL = "nomic-embed-text"
```

## Run the API and UI

Start the server:

```powershell
uvicorn portfolio_ai.api:app --app-dir src --host 127.0.0.1 --port 8000
```

Open the API documentation at <http://127.0.0.1:8000/docs> or the UI at <http://127.0.0.1:8000/ui/>.

Keep the server bound to `127.0.0.1` for local use. This demo is not intended to be exposed publicly.

## Ask the Assistant

The non-streaming endpoint returns the answer, sources, and tool steps:

```powershell
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/assistant/ask `
  -ContentType "application/json" `
  -Body '{"question":"Which entity contains the amount due?"}'
```

The streaming endpoint accepts an optional conversation ID. Omit it to create a conversation; reuse the returned ID to continue that conversation.

```powershell
curl.exe -N -X POST http://127.0.0.1:8000/assistant/stream `
  -H "Content-Type: application/json" `
  -d '{"question":"Which entity contains the amount due?"}'
```

The SSE endpoint emits these event types:

| Event | Meaning |
|---|---|
| `meta` | Conversation ID |
| `tool` | A tool the agent called |
| `token` | A piece of the final answer |
| `done` | Final answer, sources, and completion status |
| `error` | Error encountered while processing the stream |

The current implementation obtains the model's completed answer before splitting it into `token` events. It demonstrates SSE transport, but **does not stream tokens directly from Ollama as they are generated**.

Conversation endpoints:

```text
GET /conversations
GET /conversations/{conversation_id}
```

## Propose and apply a change

Create a proposal for a catalog entity:

```powershell
$proposal = Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/workbench/proposals `
  -ContentType "application/json" `
  -Body '{"entity_id":"customer","request":"Clarify who a customer can be."}'

$proposal
```

Review the proposal's `before` and `after` values. It remains pending until explicitly approved.

Approve and apply it:

```powershell
$id = $proposal.id

Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/workbench/proposals/$id/approve"

Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/workbench/proposals/$id/apply"
```

Other proposal actions:

```text
GET  /workbench/proposals/{proposal_id}
POST /workbench/proposals/{proposal_id}/reject
POST /workbench/proposals/{proposal_id}/revert
```

Applying checks that the original description has not changed since the proposal was created. A stale proposal is rejected instead of overwriting newer data.

## Multi-step plans

Create a plan:

```powershell
$plan = Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/workbench/plans `
  -ContentType "application/json" `
  -Body '{"goal":"Improve the descriptions of customer and case records."}'

$plan
```

Review the generated steps and dependency waves, then approve and execute the plan:

```powershell
$planId = $plan.id

Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/workbench/plans/$planId/approve"

Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/workbench/plans/$planId/execute"
```

Plan endpoints:

```text
POST /workbench/plans
GET  /workbench/plans/{plan_id}
POST /workbench/plans/{plan_id}/approve
POST /workbench/plans/{plan_id}/execute
```

Execution creates ordinary pending proposals for the plan's steps. Each proposal still requires its own approval before it can be applied. Plans are currently held in memory; proposals are persisted.

## Run the MCP server

Start the MCP server over stdio:

```powershell
python -m portfolio_ai.mcp_server
```

Configure an MCP-compatible client to launch the command `python` with arguments:

```text
-m
portfolio_ai.mcp_server
```

Run it with the project's virtual-environment Python and make sure its working directory and configuration point to the project data.

The server exposes only these read-only tools:

- `search_catalog`
- `list_entities`
- `get_entity`

It does not expose a write or apply tool. Changes go through the Workbench API's approval workflow.

## Authentication

Set `API_KEY` before starting the API to require a shared key:

```powershell
$env:API_KEY = "replace-with-a-long-random-value"
uvicorn portfolio_ai.api:app --app-dir src --host 127.0.0.1 --port 8000
```

Send the key with API requests using the `X-API-Key` header. The UI has an API-key field for this purpose.

If `API_KEY` is unset, authentication is disabled. This is a simple shared-secret check, **not user accounts or per-user authorization**. Do not use it as the only protection for a public deployment.

## Configuration

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server URL |
| `CHAT_MODEL` | `qwen2.5-coder:7b` | Chat and tool-calling model |
| `EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `CATALOG_PATH` | `data/catalog.json` | Catalog JSON file |
| `AUDIT_PATH` | `data/audit.jsonl` | Workbench audit log |
| `DB_PATH` | `data/workbench.sqlite` | SQLite database |
| `MAX_TOOL_ITERATIONS` | `6` | Maximum tool-calling rounds |
| `API_KEY` | unset | Optional API key; unset disables authentication |

## Retrieval evaluation

The evaluation dataset is `data/eval/retrieval.jsonl`. Each line contains a query and the expected entity ID.

Run the evaluation:

```powershell
python scripts/eval_retrieval.py
```

The script reports `hit@1`, `hit@3`, and mean reciprocal rank (MRR) with lexical re-scoring disabled and enabled. Record the results and the model used when publishing; retrieval metrics can vary with the embedding model and dataset.

### Recorded results

Run with embedding model `nomic-embed-text` and chat model `qwen2.5-coder:7b` (via Ollama) on `data/eval/retrieval.jsonl`:

| Ranking                 | Hit@1 | Hit@3 | MRR  |
|-------------------------|-------|-------|------|
| Dense only              | 0.75  | 1.00  | 0.88 |
| Dense + lexical re-rank | 1.00  | 1.00  | 1.00 |

- Dense retrieval alone ranked the correct entity first for 75% of queries.
- Both methods had the correct entity in the top three for every query.
- Lexical re-ranking ranked the correct entity first for every query.

The dataset is small, so these scores show the approach works on this sample. They are not a production quality guarantee. The evaluation script only uses the embedding model; the chat model is listed to record the environment.

## Tests

Run the tests:

```powershell
pytest
```

The tests are designed to run without calling Ollama. They use a fake embedder or scripted chat responses to test retrieval, agent iteration limits, persistence, plan validation, approval order, stale-change protection, dry-run behavior, and revert behavior.

## AI and engineering concepts demonstrated

- Retrieval-augmented generation (RAG)
- Embeddings and cosine similarity
- Chunking and hybrid lexical/dense ranking
- Agentic tool calling with a maximum iteration count
- MCP tool exposure
- Server-sent events
- Conversation history and SQLite persistence
- Structured output parsing and validation
- Human approval before writes
- Drift detection, dry-run, audit logging, and revert
- Dependency graphs and multi-wave planning
- API-key authentication

## Limitations

- The catalog is fictional JSON data, not a production knowledge source.
- The embedding index is in memory and must be rebuilt after a restart or catalog change.
- Retrieval chunks are generated from entity descriptions and fields; this is not a general document-ingestion pipeline.
- The evaluation dataset is small and is not a measure of production answer quality.
- SSE events split a completed answer; token generation itself is not streamed from Ollama.
- Proposals are persisted, but plans and their execution state are in memory.
- API-key authentication is shared-secret authentication, not user identity or role-based access control.
- The UI is a minimal demo, not a production frontend.
- There is no multi-user isolation or public-deployment security hardening.

## License

See the `LICENSE` file. Only license code and content that you have the right to publish.
