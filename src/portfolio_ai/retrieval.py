from __future__ import annotations

import math
import re
from typing import Awaitable, Callable

from .catalog import Catalog

Embedder = Callable[[list[str]], Awaitable[list[list[float]]]]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def chunk_text(text: str, size: int = 800, overlap: int = 100) -> list[str]:
    """Fixed-size character windows with overlap, for long documents."""
    if size <= overlap:
        raise ValueError("size must be greater than overlap")
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return chunks


def entity_chunks(entity: dict) -> list[tuple[str, str]]:
    """One header chunk plus one chunk per field, all tagged with the entity id."""
    chunks = [(entity["id"], f"{entity['name']}: {entity['description']}")]
    for f in entity["fields"]:
        chunks.append((entity["id"],
                       f"{entity['name']}.{f['name']} ({f['type']}): {f['description']}"))
    return chunks


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2}


class VectorIndex:
    """In-memory chunk index with hybrid re-scoring (dense cosine + keyword overlap)."""

    def __init__(self, catalog: Catalog, embed: Embedder):
        self._catalog = catalog
        self._embed = embed
        self._ids: list[str] = []
        self._texts: list[str] = []
        self._vectors: list[list[float]] = []

    @property
    def built(self) -> bool:
        return bool(self._vectors)

    def invalidate(self) -> None:
        self._ids, self._texts, self._vectors = [], [], []

    async def build(self) -> None:
        pairs = [c for e in self._catalog.read().get("entities", []) for c in entity_chunks(e)]
        self._ids = [p[0] for p in pairs]
        self._texts = [p[1] for p in pairs]
        self._vectors = await self._embed(self._texts) if pairs else []

    async def search(self, query: str, k: int = 3, min_score: float = 0.0,
                     rerank: bool = True) -> list[dict]:
        if not self.built:
            await self.build()
        query_vector = (await self._embed([query]))[0]
        query_words = _words(query)
        candidates = []
        for entity_id, text, vector in zip(self._ids, self._texts, self._vectors):
            dense = cosine(query_vector, vector)
            lexical = len(query_words & _words(text)) / len(query_words) if query_words else 0.0
            score = 0.7 * dense + 0.3 * lexical if rerank else dense
            candidates.append({"entity_id": entity_id, "score": round(score, 4), "text": text})
        candidates.sort(key=lambda item: item["score"], reverse=True)
        return [c for c in candidates[:k] if c["score"] >= min_score]
