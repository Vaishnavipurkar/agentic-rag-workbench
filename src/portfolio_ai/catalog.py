from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


class Catalog:
    """JSON-backed sample metadata. The only write is set_description."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def read(self) -> dict[str, Any]:
        return json.loads(self.path.read_text(encoding="utf-8"))

    def list_entities(self) -> list[dict[str, str]]:
        return [
            {"id": e["id"], "name": e["name"]} for e in self.read().get("entities", [])
        ]

    def entity(self, entity_id: str) -> dict[str, Any]:
        entities = self.read().get("entities", [])
        for entity in entities:
            if entity["id"] == entity_id:
                return entity
        # Models often send the display name ("Customer") instead of the id ("customer").
        wanted = str(entity_id).strip().casefold()
        for entity in entities:
            if wanted in (entity["id"].casefold(), str(entity.get("name", "")).casefold()):
                return entity
        raise KeyError(f"Unknown entity: {entity_id}")

    def set_description(self, entity_id: str, expected: str, replacement: str) -> None:
        data = self.read()
        entity = next(
            (e for e in data.get("entities", []) if e["id"] == entity_id), None
        )
        if entity is None:
            raise KeyError(f"Unknown entity: {entity_id}")
        # Drift check: refuse to overwrite a value changed since it was read.
        if entity["description"] != expected:
            raise ValueError("The entity changed since the proposal was created.")

        entity["description"] = replacement
        temporary = self.path.with_name(self.path.name + ".tmp")
        temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, self.path)
