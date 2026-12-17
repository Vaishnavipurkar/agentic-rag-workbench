from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id),
    role TEXT NOT NULL, content TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS proposals (id TEXT PRIMARY KEY, data TEXT NOT NULL);
"""


class Store:
    """SQLite persistence for conversations, messages and proposals."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            conn.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def _run(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with closing(self._connect()) as conn:
            rows = conn.execute(sql, params).fetchall()
            conn.commit()
            return rows

    def create_conversation(self, title: str) -> str:
        conversation_id = str(uuid.uuid4())
        self._run("INSERT INTO conversations VALUES (?, ?, ?)",
                  (conversation_id, title[:80], time.time()))
        return conversation_id

    def conversation_exists(self, conversation_id: str) -> bool:
        return bool(self._run("SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)))

    def list_conversations(self) -> list[dict[str, Any]]:
        rows = self._run("SELECT id, title, created FROM conversations ORDER BY created DESC")
        return [dict(r) for r in rows]

    def add_message(self, conversation_id: str, role: str, content: str) -> None:
        self._run("INSERT INTO messages (conversation_id, role, content, created) VALUES (?, ?, ?, ?)",
                  (conversation_id, role, content, time.time()))

    def messages(self, conversation_id: str, limit: int = 20) -> list[dict[str, str]]:
        rows = self._run(
            "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY id DESC LIMIT ?",
            (conversation_id, limit))
        return [dict(r) for r in reversed(rows)]

    def save_proposal(self, data: dict[str, Any]) -> None:
        self._run("INSERT OR REPLACE INTO proposals VALUES (?, ?)", (data["id"], json.dumps(data)))

    def load_proposal(self, proposal_id: str) -> dict[str, Any] | None:
        rows = self._run("SELECT data FROM proposals WHERE id = ?", (proposal_id,))
        return json.loads(rows[0]["data"]) if rows else None
