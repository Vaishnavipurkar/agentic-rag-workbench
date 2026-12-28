from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .catalog import Catalog
from .retrieval import VectorIndex

# Shared by the agent loop and the MCP server so both expose the same allow-list.
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_catalog",
            "description": "Semantic search over entities. Use first to locate relevant entities.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_entities",
            "description": "List every entity id and name.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_entity",
            "description": "Read the full definition of one entity by id.",
            "parameters": {
                "type": "object",
                "properties": {"entity_id": {"type": "string"}},
                "required": ["entity_id"],
            },
        },
    },
]


@dataclass
class ToolResult:
    content: str
    entity_ids: list[str] = field(default_factory=list)


class ToolRegistry:
    """Read-only tools. Failures come back as data so the model can recover."""

    def __init__(self, catalog: Catalog, index: VectorIndex):
        self._catalog = catalog
        self._index = index
        self.schemas = TOOL_SCHEMAS

    async def call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        try:
            if name == "search_catalog":
                query = str(arguments.get("query", "")).strip()
                if not query:
                    return _error("query is required")
                hits = await self._index.search(query)
                return ToolResult(json.dumps(hits), [h["entity_id"] for h in hits])
            if name == "list_entities":
                return ToolResult(json.dumps(self._catalog.list_entities()))
            if name == "get_entity":
                entity_id = str(arguments.get("entity_id", ""))
                entity = self._catalog.entity(entity_id)
                return ToolResult(json.dumps(entity), [entity["id"]])
            return _error(f"unknown tool: {name}")
        except KeyError as exc:
            return _error(str(exc))


def _error(message: str) -> ToolResult:
    return ToolResult(json.dumps({"error": message}))
