from __future__ import annotations

import math
from typing import Awaitable, Callable

from .catalog import Catalog

Embedder = Callable[[list[str]], Awaitable[list[list[float]]]]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def entity_text(entity: dict) -> str:
    fields = "; ".join(f"{f['name']} ({f['type']}): {f['description']}" for f in entity["fields"])
    return f"{entity['name']}: {entity['description']} Fields: {fields}"


class VectorIndex:
    """In-memory embedding index: one chunk per entity, built lazily, rebuilt on demand."""

    def __init__(self, catalog: Catalog, embed: Embedder):
        self._catalog = catalog
        self._embed = embed
        self._ids: list[str] = []
        self._texts: list[str] = []
        self._vectors: list[list[float]] = []

    @property
    def built(self) -> bool:
        return bool(self._vectors)

    async def build(self) -> None:
        entities = self._catalog.read().get("entities", [])
        texts = [entity_text(e) for e in entities]
        vectors = await self._embed(texts) if texts else []
        self._ids = [e["id"] for e in entities]
        self._texts = texts
        self._vectors = vectors

    async def search(self, query: str, k: int = 3, min_score: float = 0.0) -> list[dict]:
        if not self.built:
            await self.build()
        query_vector = (await self._embed([query]))[0]
        scored = [
            {"entity_id": entity_id, "score": round(cosine(query_vector, vector), 4), "text": text}
            for entity_id, text, vector in zip(self._ids, self._texts, self._vectors)
        ]
        scored.sort(key=lambda item: item["score"], reverse=True)
        return [item for item in scored[:k] if item["score"] >= min_score]
