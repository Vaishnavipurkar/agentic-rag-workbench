import json

from fastapi.testclient import TestClient

from portfolio_ai.api import create_app
from portfolio_ai.catalog import Catalog
from portfolio_ai.config import Settings


class FakeClient:
    async def chat(self, messages, tools=None, json_mode=False):
        return {"content": json.dumps({
            "description": "A customer is a person or organization receiving services."
        })}

    async def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


def test_stale_proposal_returns_conflict_and_preserves_catalog(tmp_path):
    catalog_path = tmp_path / "catalog.json"
    original = "Stores a person or organization receiving services."
    catalog_path.write_text(json.dumps({"entities": [{
        "id": "customer",
        "name": "Customer",
        "description": original,
        "fields": [],
    }]}), encoding="utf-8")
    settings = Settings(
        ollama_url="http://localhost:11434",
        chat_model="fake",
        embed_model="fake",
        catalog_path=catalog_path,
        audit_path=tmp_path / "audit.jsonl",
        max_tool_iterations=6,
        db_path=tmp_path / "workbench.sqlite",
    )

    with TestClient(create_app(settings, client=FakeClient())) as http:
        created = http.post("/workbench/proposals", json={
            "entity_id": "customer",
            "request": "Clarify what a customer means.",
        })
        assert created.status_code == 200
        proposal_id = created.json()["id"]

        Catalog(catalog_path).set_description(
            "customer", original, "Changed directly after the proposal was drafted."
        )

        approved = http.post(f"/workbench/proposals/{proposal_id}/approve")
        assert approved.status_code == 200

        applied = http.post(f"/workbench/proposals/{proposal_id}/apply")
        assert applied.status_code == 409
        assert applied.json()["detail"] == (
            "The entity changed since the proposal was created."
        )
        assert Catalog(catalog_path).entity("customer")["description"] == (
            "Changed directly after the proposal was drafted."
        )


class TextToolClient(FakeClient):
    def __init__(self):
        self.n = 0

    async def chat(self, messages, tools=None, json_mode=False):
        self.n += 1
        if self.n % 2:
            return {"role": "assistant",
                    "content": '{"name":"get_entity","arguments":{"entity_id":"Customer"}}'}
        return {"role": "assistant", "content": "Customer has an id field."}


def _settings(tmp_path):
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps({"entities": [{
        "id": "customer", "name": "Customer", "description": "People.",
        "fields": [{"name": "id"}]}]}), encoding="utf-8")
    return Settings(ollama_url="x", chat_model="f", embed_model="f", catalog_path=catalog_path,
                    audit_path=tmp_path / "a.jsonl", max_tool_iterations=6,
                    db_path=tmp_path / "w.sqlite")


def test_ask_executes_text_tool_call(tmp_path):
    with TestClient(create_app(_settings(tmp_path), client=TextToolClient())) as http:
        body = http.post("/assistant/ask", json={"question": "What fields does Customer have?"}).json()
    assert body["answer"] == "Customer has an id field."
    assert body["sources"] == ["customer"]


def test_stream_executes_text_tool_call(tmp_path):
    with TestClient(create_app(_settings(tmp_path), client=TextToolClient())) as http:
        text = http.post("/assistant/stream", json={"question": "What fields does Customer have?"}).text
    assert "event: tool" in text
    assert "get_entity" in text and "Customer has an id field." in text
    assert '"answer": "{' not in text
