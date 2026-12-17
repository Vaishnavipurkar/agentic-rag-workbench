from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from .tools import ToolRegistry

import re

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
        messages.append(message)
        calls = message.get("tool_calls") or []

        if not calls:
            return AgentResult(message.get("content", ""), _unique(sources), steps)

        for call in calls:
            function = call["function"]
            name = function["name"]
            arguments = function.get("arguments") or {}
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


async def stream_agent(client, registry, question, history=None, max_iterations=6):
    """Yields (event, data) pairs: tool, token, done."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, *(history or []),
                {"role": "user", "content": question}]
    sources: list[str] = []
    for _ in range(max_iterations):
        message = await client.chat(messages, tools=registry.schemas)
        messages.append(message)
        calls = message.get("tool_calls") or []
        if not calls:
            answer = message.get("content", "")
            for piece in re.findall(r"\S+\s*", answer):
                yield "token", {"text": piece}
            yield "done", {"answer": answer, "sources": _unique(sources), "truncated": False}
            return
        for call in calls:
            name = call["function"]["name"]
            arguments = call["function"].get("arguments") or {}
            result = await registry.call(name, arguments)
            sources.extend(result.entity_ids)
            yield "tool", {"tool": name, "arguments": arguments}
            messages.append({"role": "tool", "tool_name": name, "content": result.content})
    note = "Stopped: the tool-call limit was reached before an answer was produced."
    yield "token", {"text": note}
    yield "done", {"answer": note, "sources": _unique(sources), "truncated": True}
