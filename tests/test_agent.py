import json

from portfolio_ai.agent import run_agent
from portfolio_ai.catalog import Catalog
from portfolio_ai.tools import ToolRegistry


class ScriptedClient:
    """Plays back canned model messages, so the loop is tested without Ollama."""

    def __init__(self, messages):
        self.messages = list(messages)
        self.calls = 0

    async def chat(self, messages, tools=None, json_mode=False):
        self.calls += 1
        return self.messages.pop(0) if self.messages else self.messages_last

    @property
    def messages_last(self):
        return {"role": "assistant", "content": "",
                "tool_calls": [{"function": {"name": "list_entities", "arguments": {}}}]}


class NoIndex:
    async def search(self, query, k=3, min_score=0.0):
        return []


def make_registry(tmp_path):
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps({"entities": [
        {"id": "customer", "name": "Customer", "description": "People.", "fields": []}]}),
        encoding="utf-8")
    return ToolRegistry(Catalog(path), NoIndex())


def tool_call(name, arguments):
    return {"role": "assistant", "content": "",
            "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


async def test_agent_calls_a_tool_then_answers(tmp_path):
    client = ScriptedClient([
        tool_call("get_entity", {"entity_id": "customer"}),
        {"role": "assistant", "content": "Customer stores people."},
    ])
    result = await run_agent(client, make_registry(tmp_path), "What is a customer?")

    assert result.answer == "Customer stores people."
    assert result.sources == ["customer"]
    assert result.steps[0]["tool"] == "get_entity"
    assert not result.truncated


async def test_agent_stops_at_the_iteration_limit(tmp_path):
    client = ScriptedClient([])  # always asks for another tool call
    result = await run_agent(client, make_registry(tmp_path), "loop forever", max_iterations=3)

    assert result.truncated
    assert client.calls == 3


async def test_unknown_entity_is_returned_as_data_not_raised(tmp_path):
    registry = make_registry(tmp_path)
    result = await registry.call("get_entity", {"entity_id": "missing"})
    assert "error" in json.loads(result.content)
