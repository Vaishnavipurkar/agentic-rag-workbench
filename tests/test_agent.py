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


async def test_text_tool_call_is_executed_not_returned_as_answer(tmp_path):
    client = ScriptedClient([
        {"role": "assistant", "content": '{"name":"get_entity","arguments":{"entity_id":"Customer"}}'},
        {"role": "assistant", "content": "Customer has no fields."},
    ])
    result = await run_agent(client, make_registry(tmp_path), "What fields does Customer have?")

    assert result.answer == "Customer has no fields."
    assert result.sources == ["customer"]
    assert result.steps == [{"tool": "get_entity", "arguments": {"entity_id": "Customer"}}]


async def test_fenced_and_string_argument_tool_calls_are_parsed(tmp_path):
    client = ScriptedClient([
        {"role": "assistant",
         "content": '```json\n{"name": "get_entity", "parameters": {"entity_id": "customer"}}\n```'},
        {"role": "assistant", "content": "done"},
    ])
    result = await run_agent(client, make_registry(tmp_path), "q?")
    assert result.answer == "done" and result.sources == ["customer"]


async def test_tool_result_is_sent_back_to_the_model(tmp_path):
    seen = []

    class Spy(ScriptedClient):
        async def chat(self, messages, tools=None, json_mode=False):
            seen.append([m["role"] for m in messages])
            return await super().chat(messages, tools, json_mode)

    client = Spy([
        {"role": "assistant", "content": '{"name":"get_entity","arguments":{"entity_id":"Customer"}}'},
        {"role": "assistant", "content": "ok"},
    ])
    await run_agent(client, make_registry(tmp_path), "q?")
    assert seen[1][-2:] == ["assistant", "tool"]


async def test_plain_json_answer_that_is_not_a_tool_call_is_kept(tmp_path):
    client = ScriptedClient([{"role": "assistant", "content": '{"name":"Bob","arguments":{}}'}])
    result = await run_agent(client, make_registry(tmp_path), "q?")
    assert result.answer == '{"name":"Bob","arguments":{}}'


def test_entity_lookup_is_case_insensitive(tmp_path):
    entity = make_registry(tmp_path)._catalog.entity("Customer")
    assert entity["id"] == "customer"
