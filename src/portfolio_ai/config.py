from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    ollama_url: str
    chat_model: str
    embed_model: str
    catalog_path: Path
    audit_path: Path
    max_tool_iterations: int
    db_path: Path


def load_settings() -> Settings:
    return Settings(
        ollama_url=os.getenv("OLLAMA_URL", "http://localhost:11434"),
        chat_model=os.getenv("CHAT_MODEL", "qwen2.5-coder:7b"),
        embed_model=os.getenv("EMBED_MODEL", "nomic-embed-text"),
        catalog_path=Path(os.getenv("CATALOG_PATH", ROOT / "data" / "catalog.json")),
        audit_path=Path(os.getenv("AUDIT_PATH", ROOT / "data" / "audit.jsonl")),
        max_tool_iterations=int(os.getenv("MAX_TOOL_ITERATIONS", "6")),
        db_path=Path(os.getenv("DB_PATH", ROOT / "data" / "workbench.sqlite")),
    )
