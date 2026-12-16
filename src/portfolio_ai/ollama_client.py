from __future__ import annotations

from typing import Any

import httpx


class OllamaClient:
    def __init__(self, url: str, chat_model: str, embed_model: str, timeout: float = 120):
        self.url = url.rstrip("/")
        self.chat_model = chat_model
        self.embed_model = embed_model
        self.timeout = timeout

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.chat_model,
            "stream": False,
            "messages": messages,
        }
        if tools:
            payload["tools"] = tools
        if json_mode:
            payload["format"] = "json"

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(f"{self.url}/api/chat", json=payload)
            response.raise_for_status()
            return response.json()["message"]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.url}/api/embed",
                json={"model": self.embed_model, "input": texts},
            )
            response.raise_for_status()
            return response.json()["embeddings"]
