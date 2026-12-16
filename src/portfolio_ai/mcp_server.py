from __future__ import annotations

import json

from mcp.server.fastmcp import FastMCP

from .catalog import Catalog
from .config import load_settings
from .ollama_client import OllamaClient
from .retrieval import VectorIndex
from .tools import ToolRegistry

settings = load_settings()
_client = OllamaClient(settings.ollama_url, settings.chat_model, settings.embed_model)
_catalog = Catalog(settings.catalog_path)
_registry = ToolRegistry(_catalog, VectorIndex(_catalog, _client.embed))

mcp = FastMCP("catalog")


# Read-only on purpose: no write tool is exposed over MCP. Changes go through
# the approval-gated Workbench API, where a human approves them.
@mcp.tool()
async def search_catalog(query: str) -> str:
    """Semantic search over catalog entities."""
    return (await _registry.call("search_catalog", {"query": query})).content


@mcp.tool()
async def list_entities() -> str:
    """List every entity id and name."""
    return (await _registry.call("list_entities", {})).content


@mcp.tool()
async def get_entity(entity_id: str) -> str:
    """Read the full definition of one entity."""
    return (await _registry.call("get_entity", {"entity_id": entity_id})).content


if __name__ == "__main__":
    mcp.run()  # stdio transport
