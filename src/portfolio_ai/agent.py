from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from .tools import ToolRegistry

SYSTEM_PROMPT = (
    "You answer questions about a sample application catalog. "
    "Use the tools to find and read entities. Answer only from tool results; "
    "if they do not contain the answer, say so. Do not invent fields."
)


class ChatClient(Protocol):
    async def chat(self, messages: list[dict[str, Any]], tools: Any = None, json_mode: bool = False) -> dict[str, Any]: ...


@dataclass
class AgentResult:
    answer: str
    sources: list[str] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)
    truncated: bool = False


async def run_agent(
    client: ChatClient, registry: ToolRegistry, question: str, max_iterations: int = 6
) -> AgentResult:
    """Bounded tool-calling loop: the model decides what to retrieve, up to max_iterations rounds."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    steps: list[dict[str, Any]] = []
    sources: list[str] = []

    for _ in range(max_iterations):
        message = await client.chat(messages, tools=registry.schemas)
        calls = extract_tool_calls(message, registry)
        _record_assistant(messages, message, calls)

        if not calls:
            return AgentResult(message.get("content", ""), _unique(sources), steps)

        for call in calls:
            function = call["function"]
            name = function["name"]
            arguments = function["arguments"]
            result = await registry.call(name, arguments)
            sources.extend(result.entity_ids)
            steps.append({"tool": name, "arguments": arguments})
            messages.append({"role": "tool", "tool_name": name, "content": result.content})

    return AgentResult(
        "Stopped: the tool-call limit was reached before an answer was produced.",
        _unique(sources),
        steps,
        truncated=True,
    )


def _unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def _as_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return {}
    return raw if isinstance(raw, dict) else {}


def _call_from_object(obj: Any, known: set[str]) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    if isinstance(obj.get("function"), dict):
        obj = obj["function"]
    name = obj.get("name")
    if name not in known:
        return None
    return {"function": {"name": name,
                         "arguments": _as_arguments(obj.get("arguments", obj.get("parameters")))}}


def extract_tool_calls(message: dict[str, Any], registry: ToolRegistry) -> list[dict[str, Any]]:
    """Returns the tool calls in a model message.

    Smaller local models often emit the call as JSON text in `content` instead of the
    structured `tool_calls` field; that text is a request to run a tool, not an answer.
    """
    known = {s["function"]["name"] for s in registry.schemas}
    native = message.get("tool_calls") or []
    if native:
        return [{"function": {"name": c["function"]["name"],
                              "arguments": _as_arguments(c["function"].get("arguments"))}}
                for c in native]
    text = (message.get("content") or "").strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    if not text.startswith(("{", "[")):
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return []
    objects = parsed if isinstance(parsed, list) else [parsed]
    calls = [_call_from_object(o, known) for o in objects]
    return calls if calls and all(calls) else []


def _record_assistant(messages: list[dict[str, Any]], message: dict[str, Any],
                      calls: list[dict[str, Any]]) -> None:
    if message.get("tool_calls") or not calls:
        messages.append(message)
    else:
        messages.append({"role": "assistant", "content": "", "tool_calls": calls})


async def stream_agent(client, registry, question, history=None, max_iterations=6):
    """Yields (event, data) pairs: tool, token, done."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, *(history or []),
                {"role": "user", "content": question}]
    sources: list[str] = []
    for _ in range(max_iterations):
        message = await client.chat(messages, tools=registry.schemas)
        calls = extract_tool_calls(message, registry)
        _record_assistant(messages, message, calls)
        if not calls:
            answer = message.get("content", "")
            for piece in re.findall(r"\S+\s*", answer):
                yield "token", {"text": piece}
            yield "done", {"answer": answer, "sources": _unique(sources), "truncated": False}
            return
        for call in calls:
            name = call["function"]["name"]
            arguments = call["function"]["arguments"]
            result = await registry.call(name, arguments)
            sources.extend(result.entity_ids)
            yield "tool", {"tool": name, "arguments": arguments}
            messages.append({"role": "tool", "tool_name": name, "content": result.content})
    note = "Stopped: the tool-call limit was reached before an answer was produced."
    yield "token", {"text": note}
    yield "done", {"answer": note, "sources": _unique(sources), "truncated": True}
