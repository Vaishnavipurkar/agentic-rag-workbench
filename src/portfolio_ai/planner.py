from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass, field
from typing import Any

from .agent import ChatClient
from .catalog import Catalog
from .workbench import Workbench, draft_description

MAX_STEPS = 8


@dataclass
class Plan:
    id: str
    goal: str
    steps: list[dict[str, Any]]
    waves: list[list[str]]
    status: str = "pending"  # pending -> approved -> executed
    results: list[dict[str, Any]] = field(default_factory=list)


def validate_steps(raw: Any, catalog: Catalog) -> list[dict[str, Any]]:
    steps = raw.get("steps") if isinstance(raw, dict) else None
    if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_STEPS:
        raise ValueError(f"A plan needs 1-{MAX_STEPS} steps.")
    clean, ids = [], set()
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError("Each step must be an object.")
        step_id = str(step.get("id", "")).strip()
        entity_id = str(step.get("entity_id", ""))
        goal = str(step.get("goal", "")).strip()
        depends = step.get("depends_on", [])
        if not step_id or step_id in ids or not goal or not isinstance(depends, list):
            raise ValueError("Steps need a unique id, a goal, and a depends_on list.")
        try:
            catalog.entity(entity_id)
        except KeyError as exc:
            raise ValueError(str(exc)) from exc
        ids.add(step_id)
        clean.append({"id": step_id, "entity_id": entity_id, "goal": goal,
                      "depends_on": [str(d) for d in depends]})
    if any(not set(s["depends_on"]) <= ids for s in clean):
        raise ValueError("A step depends on an unknown step.")
    return clean


def compute_waves(steps: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Layers steps so each wave only depends on earlier waves; steps within a wave are independent."""
    remaining = {s["id"]: s for s in steps}
    done: set[str] = set()
    waves = []
    while remaining:
        ready = [s for s in remaining.values() if set(s["depends_on"]) <= done]
        if not ready:
            raise ValueError("The plan has a dependency cycle.")
        waves.append(ready)
        done |= {s["id"] for s in ready}
        for step in ready:
            del remaining[step["id"]]
    return waves


class Planner:
    def __init__(self, client: ChatClient, catalog: Catalog, workbench: Workbench):
        self.client, self.catalog, self.workbench = client, catalog, workbench
        self.plans: dict[str, Plan] = {}

    def get(self, plan_id: str) -> Plan:
        try:
            return self.plans[plan_id]
        except KeyError:
            raise KeyError(f"Unknown plan: {plan_id}") from None

    async def draft(self, goal: str) -> Plan:
        prompt = (
            'Return only JSON: {"steps":[{"id":"s1","entity_id":"...","goal":"...","depends_on":[]}]}. '
            f"Plan at most {MAX_STEPS} description edits. Use only these entities: "
            f"{json.dumps(self.catalog.list_entities())}. Use depends_on when one edit must "
            f"follow another.\n\nGoal: {goal}"
        )
        reply = await self.client.chat([{"role": "user", "content": prompt}], json_mode=True)
        try:
            raw = json.loads(reply["content"])
        except json.JSONDecodeError as exc:
            raise ValueError("The model did not return valid plan JSON.") from exc
        steps = validate_steps(raw, self.catalog)
        waves = [[s["id"] for s in wave] for wave in compute_waves(steps)]
        plan = Plan(str(uuid.uuid4()), goal, steps, waves)
        self.plans[plan.id] = plan
        return plan

    def approve(self, plan_id: str) -> Plan:
        plan = self.get(plan_id)
        if plan.status != "pending":
            raise ValueError("Only pending plans can be approved.")
        plan.status = "approved"
        return plan

    async def execute(self, plan_id: str) -> Plan:
        """Runs wave by wave. Each step becomes a normal pending proposal, still needing its own approval."""
        plan = self.get(plan_id)
        if plan.status != "approved":
            raise ValueError("Approve the plan before executing it.")
        by_id = {s["id"]: s for s in plan.steps}
        context: list[str] = []

        for number, wave_ids in enumerate(plan.waves, 1):
            async def run(step: dict[str, Any]) -> dict[str, Any]:
                request = (f"{plan.goal}. Step: {step['goal']}. "
                           f"Already planned: {'; '.join(context) or 'nothing'}")
                try:
                    entity = self.catalog.entity(step["entity_id"])
                    description = await draft_description(self.client, entity, request)
                    proposal = self.workbench.propose(step["entity_id"], request, description)
                    return {"step": step["id"], "wave": number, "status": "proposed",
                            "proposal": proposal.id}
                except (KeyError, ValueError) as exc:
                    return {"step": step["id"], "wave": number, "status": "failed", "error": str(exc)}

            steps = [by_id[i] for i in wave_ids]
            results = await asyncio.gather(*(run(s) for s in steps))
            plan.results.extend(results)
            context.extend(f"{s['entity_id']}: {s['goal']}"
                           for s, r in zip(steps, results) if r["status"] == "proposed")

        plan.status = "executed"
        return plan
