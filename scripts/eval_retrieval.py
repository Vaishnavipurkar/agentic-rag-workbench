import asyncio
import json
import sys

from portfolio_ai.catalog import Catalog
from portfolio_ai.config import load_settings
from portfolio_ai.ollama_client import OllamaClient
from portfolio_ai.retrieval import VectorIndex


async def main(path: str) -> None:
    settings = load_settings()
    client = OllamaClient(settings.ollama_url, settings.chat_model, settings.embed_model)
    index = VectorIndex(Catalog(settings.catalog_path), client.embed)
    cases = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]

    for rerank in (False, True):
        hit1 = hit3 = reciprocal = 0.0
        for case in cases:
            hits = await index.search(case["query"], k=10, rerank=rerank)
            ranked = list(dict.fromkeys(h["entity_id"] for h in hits))
            if case["expected"] in ranked:
                rank = ranked.index(case["expected"]) + 1
                hit1 += rank == 1
                hit3 += rank <= 3
                reciprocal += 1 / rank
        n = len(cases)
        print(f"rerank={rerank}: hit@1={hit1/n:.2f} hit@3={hit3/n:.2f} MRR={reciprocal/n:.2f}")


asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "data/eval/retrieval.jsonl"))
