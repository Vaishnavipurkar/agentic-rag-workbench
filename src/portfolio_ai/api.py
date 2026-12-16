from __future__ import annotations

from dataclasses import asdict
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .agent import run_agent
from .catalog import Catalog
from .config import Settings, load_settings
from .ollama_client import OllamaClient
from .retrieval import VectorIndex
from .tools import ToolRegistry
from .workbench import Workbench, draft_description


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)


class ProposalRequest(BaseModel):
    entity_id: str = Field(min_length=1, max_length=100)
    request: str = Field(min_length=5, max_length=2000)


def create_app(settings: Settings | None = None, client: Any = None, dry_run: bool = False) -> FastAPI:
    settings = settings or load_settings()
    client = client or OllamaClient(settings.ollama_url, settings.chat_model, settings.embed_model)
    catalog = Catalog(settings.catalog_path)
    index = VectorIndex(catalog, client.embed)
    registry = ToolRegistry(catalog, index)
    workbench = Workbench(catalog, settings.audit_path, dry_run=dry_run)

    app = FastAPI(title="Agentic RAG Workbench", version="0.2.0")

    def unreachable(exc: Exception) -> HTTPException:
        return HTTPException(502, f"Could not reach Ollama: {exc.__class__.__name__}")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/assistant/ask")
    async def ask(body: AskRequest) -> dict[str, Any]:
        try:
            result = await run_agent(client, registry, body.question, settings.max_tool_iterations)
        except httpx.HTTPError as exc:
            raise unreachable(exc) from exc
        return asdict(result)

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

    def transition(action: str):
        async def handler(proposal_id: str) -> dict[str, Any]:
            try:
                return workbench.to_dict(getattr(workbench, action)(proposal_id))
            except KeyError as exc:
                raise HTTPException(404, str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc
        return handler

    @app.get("/workbench/proposals/{proposal_id}")
    async def get_proposal(proposal_id: str) -> dict[str, Any]:
        try:
            return workbench.to_dict(workbench.get(proposal_id))
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    for action in ("approve", "reject", "apply", "revert"):
        app.post(f"/workbench/proposals/{{proposal_id}}/{action}")(transition(action))

    return app


app = create_app()
