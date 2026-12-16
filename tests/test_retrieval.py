import json
import re
import zlib

import pytest

from portfolio_ai.catalog import Catalog
from portfolio_ai.retrieval import VectorIndex, cosine


async def fake_embed(texts):
    vectors = []
    for text in texts:
        vector = [0.0] * 64
        for word in re.findall(r"[a-z]+", text.lower()):
            vector[zlib.crc32(word.encode()) % 64] += 1
        vectors.append(vector)
    return vectors


@pytest.fixture
def catalog(tmp_path):
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps({"entities": [
        {"id": "customer", "name": "Customer", "description": "People receiving services.",
         "fields": [{"name": "Email", "type": "string", "description": "Contact email address."}]},
        {"id": "invoice", "name": "Invoice", "description": "A bill for completed work.",
         "fields": [{"name": "Amount", "type": "decimal", "description": "Total amount due."}]},
    ]}), encoding="utf-8")
    return Catalog(path)


def test_cosine_of_identical_vectors_is_one():
    assert cosine([1, 2], [1, 2]) == pytest.approx(1.0)


def test_cosine_of_zero_vector_is_zero():
    assert cosine([0, 0], [1, 2]) == 0.0


async def test_search_ranks_the_relevant_entity_first(catalog):
    index = VectorIndex(catalog, fake_embed)
    hits = await index.search("how much is the amount due on the bill")
    assert hits[0]["entity_id"] == "invoice"


async def test_min_score_filters_irrelevant_results(catalog):
    index = VectorIndex(catalog, fake_embed)
    assert await index.search("zzzz qqqq", min_score=0.5) == []
