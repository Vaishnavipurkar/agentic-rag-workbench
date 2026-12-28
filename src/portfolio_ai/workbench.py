from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .agent import ChatClient
from .catalog import Catalog

# pending -> approved -> applied -> reverted ; pending -> rejected
MAX_DESCRIPTION = 500


@dataclass
class Proposal:
    id: str
    entity_id: str
    request: str
    before: str
    after: str
    status: str = "pending"


class Workbench:
    """Approval-gated change workflow with drift protection, dry-run and an audit trail."""

    def __init__(self, catalog: Catalog, audit_path: Path, dry_run: bool = False,
                 store: Any = None):
        self.store = store
        self.catalog = catalog
        self.audit_path = Path(audit_path)
        self.dry_run = dry_run
        self.proposals: dict[str, Proposal] = {}

    def _audit(self, event: str, proposal: Proposal, **extra: Any) -> None:
        if self.store:
            self.store.save_proposal(asdict(proposal))
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        record = {"ts": time.time(), "event": event, "proposal": proposal.id,
                  "entity": proposal.entity_id, **extra}
        with self.audit_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    def get(self, proposal_id: str) -> Proposal:
        if proposal_id in self.proposals:
            return self.proposals[proposal_id]
        data = self.store.load_proposal(proposal_id) if self.store else None
        if data is None:
            raise KeyError(f"Unknown proposal: {proposal_id}")
        proposal = self.proposals[proposal_id] = Proposal(**data)
        return proposal

    def propose(self, entity_id: str, request: str, description: str) -> Proposal:
        entity = self.catalog.entity(entity_id)
        description = description.strip()
        if not description or len(description) > MAX_DESCRIPTION:
            raise ValueError(f"Description must be 1-{MAX_DESCRIPTION} characters.")
        if description == entity["description"]:
            raise ValueError("The proposal does not change the description.")
        proposal = Proposal(str(uuid.uuid4()), entity_id, request, entity["description"], description)
        self.proposals[proposal.id] = proposal
        self._audit("proposed", proposal)
        return proposal

    def approve(self, proposal_id: str) -> Proposal:
        proposal = self.get(proposal_id)
        if proposal.status != "pending":
            raise ValueError("Only pending proposals can be approved.")
        proposal.status = "approved"
        self._audit("approved", proposal)
        return proposal

    def reject(self, proposal_id: str) -> Proposal:
        proposal = self.get(proposal_id)
        if proposal.status != "pending":
            raise ValueError("Only pending proposals can be rejected.")
        proposal.status = "rejected"
        self._audit("rejected", proposal)
        return proposal

    def apply(self, proposal_id: str) -> Proposal:
        proposal = self.get(proposal_id)
        if proposal.status != "approved":
            raise ValueError("Approve the proposal before applying it.")
        if self.dry_run:
            self._audit("dry_run_apply", proposal)
            return proposal
        self.catalog.set_description(proposal.entity_id, proposal.before, proposal.after)
        proposal.status = "applied"
        self._audit("applied", proposal)
        return proposal

    def revert(self, proposal_id: str) -> Proposal:
        proposal = self.get(proposal_id)
        if proposal.status != "applied":
            raise ValueError("Only applied proposals can be reverted.")
        self.catalog.set_description(proposal.entity_id, proposal.after, proposal.before)
        proposal.status = "reverted"
        self._audit("reverted", proposal)
        return proposal

    def to_dict(self, proposal: Proposal) -> dict[str, Any]:
        return asdict(proposal)


async def draft_description(client: ChatClient, entity: dict[str, Any], request: str) -> str:
    """Asks the model for a new description. Its output is untrusted and validated here."""
    prompt = (
        'Return only JSON like {"description": "..."} improving the entity description. '
        "Do not change the name or fields, and do not add facts not present. "
        f"Max {MAX_DESCRIPTION} characters.\n\nEntity:\n{json.dumps(entity)}\n\nRequest: {request}"
    )
    reply = await client.chat([{"role": "user", "content": prompt}], json_mode=True)
    try:
        description = json.loads(reply["content"])["description"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError("The model did not return valid description JSON.") from exc
    if not isinstance(description, str):
        raise ValueError("The model's description must be a string.")
    return description
