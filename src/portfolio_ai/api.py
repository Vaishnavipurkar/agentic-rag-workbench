from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agent import run_agent, stream_agent
from .catalog import Catalog
from .config import Settings, load_settings
from .ollama_client import OllamaClient
from .planner import Planner
from .retrieval import VectorIndex
from .security import require_api_key
from .store import Store
from .tools import ToolRegistry
from .workbench import Workbench, draft_description

STATIC = Path(__file__).resolve().parent / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    conversation_id: str | None = None


class ProposalRequest(BaseModel):
    entity_id: str = Field(min_length=1, max_length=100)
    request: str = Field(min_length=5, max_length=2000)


class PlanRequest(BaseModel):
    goal: str = Field(min_length=5, max_length=2000)


def sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def create_app(settings: Settings | None = None, client: Any = None, dry_run: bool = False) -> FastAPI:
    settings = settings or load_settings()
    client = client or OllamaClient(settings.ollama_url, settings.chat_model, settings.embed_model)
    catalog = Catalog(settings.catalog_path)
    store = Store(settings.db_path)
    index = VectorIndex(catalog, client.embed)
    registry = ToolRegistry(catalog, index)
    workbench = Workbench(catalog, settings.audit_path, dry_run=dry_run, store=store)
    planner = Planner(client, catalog, workbench)

    app = FastAPI(title="Agentic RAG Workbench", version="0.3.0",
                  dependencies=[Depends(require_api_key)])

    def unreachable(exc: Exception) -> HTTPException:
        return HTTPException(502, f"Could not reach Ollama: {exc.__class__.__name__}")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/assistant/ask")
    async def ask(body: AskRequest) -> dict[str, Any]:
        try:
            return asdict(await run_agent(client, registry, body.question, settings.max_tool_iterations))
        except httpx.HTTPError as exc:
            raise unreachable(exc) from exc

    @app.post("/assistant/stream")
    async def stream(body: AskRequest) -> StreamingResponse:
        if body.conversation_id and not store.conversation_exists(body.conversation_id):
            raise HTTPException(404, "Unknown conversation.")
        conversation_id = body.conversation_id or store.create_conversation(body.question)
        history = store.messages(conversation_id)

        async def events():
            yield sse("meta", {"conversation_id": conversation_id})
            try:
                async for event, data in stream_agent(
                        client, registry, body.question, history, settings.max_tool_iterations):
                    if event == "done":
                        store.add_message(conversation_id, "user", body.question)
                        store.add_message(conversation_id, "assistant", data["answer"])
                    yield sse(event, data)
            except httpx.HTTPError as exc:
                yield sse("error", {"message": f"Could not reach Ollama: {exc.__class__.__name__}"})

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache"})

    @app.get("/conversations")
    async def conversations() -> list[dict[str, Any]]:
        return store.list_conversations()

    @app.get("/conversations/{conversation_id}")
    async def conversation(conversation_id: str) -> list[dict[str, str]]:
        if not store.conversation_exists(conversation_id):
            raise HTTPException(404, "Unknown conversation.")
        return store.messages(conversation_id, limit=200)

    @app.post("/workbench/proposals")
    async def create_proposal(body: ProposalRequest) -> dict[str, Any]:
        try:
            entity = catalog.entity(body.entity_id)
            draft = await draft_description(client, entity, body.request)
            return workbench.to_dict(workbench.propose(body.entity_id, body.request, draft))
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except httpx.HTTPError as exc:
            raise unreachable(exc) from exc

    @app.get("/workbench/proposals/{proposal_id}")
    async def get_proposal(proposal_id: str) -> dict[str, Any]:
        try:
            return workbench.to_dict(workbench.get(proposal_id))
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    def transition(action: str):
        async def handler(proposal_id: str) -> dict[str, Any]:
            try:
                result = workbench.to_dict(getattr(workbench, action)(proposal_id))
            except KeyError as exc:
                raise HTTPException(404, str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc
            if action in ("apply", "revert"):
                index.invalidate()  # the catalog changed, so the embeddings are stale
            return result
        return handler

    for action in ("approve", "reject", "apply", "revert"):
        app.post(f"/workbench/proposals/{{proposal_id}}/{action}")(transition(action))

    @app.post("/workbench/plans")
    async def create_plan(body: PlanRequest) -> dict[str, Any]:
        try:
            return asdict(await planner.draft(body.goal))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except httpx.HTTPError as exc:
            raise unreachable(exc) from exc

    @app.get("/workbench/plans/{plan_id}")
    async def get_plan(plan_id: str) -> dict[str, Any]:
        try:
            return asdict(planner.get(plan_id))
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/workbench/plans/{plan_id}/approve")
    async def approve_plan(plan_id: str) -> dict[str, Any]:
        try:
            return asdict(planner.approve(plan_id))
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/workbench/plans/{plan_id}/execute")
    async def execute_plan(plan_id: str) -> dict[str, Any]:
        try:
            return asdict(await planner.execute(plan_id))
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        except httpx.HTTPError as exc:
            raise unreachable(exc) from exc

    if STATIC.exists():
        app.mount("/ui", StaticFiles(directory=STATIC, html=True), name="ui")

    return app


app = create_app()
