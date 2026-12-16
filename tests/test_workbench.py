import json

import pytest

from portfolio_ai.catalog import Catalog
from portfolio_ai.workbench import Workbench


@pytest.fixture
def parts(tmp_path):
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps({"entities": [
        {"id": "customer", "name": "Customer", "description": "Stores customers.", "fields": []}]}),
        encoding="utf-8")
    catalog = Catalog(path)
    return catalog, Workbench(catalog, tmp_path / "audit.jsonl")


def make_proposal(workbench):
    return workbench.propose("customer", "clarify", "Stores people and organizations.")


def test_cannot_apply_before_approval(parts):
    _, workbench = parts
    with pytest.raises(ValueError, match="Approve"):
        workbench.apply(make_proposal(workbench).id)


def test_approved_proposal_is_applied(parts):
    catalog, workbench = parts
    proposal = make_proposal(workbench)
    workbench.approve(proposal.id)
    workbench.apply(proposal.id)
    assert catalog.entity("customer")["description"] == "Stores people and organizations."


def test_stale_proposal_is_rejected(parts):
    catalog, workbench = parts
    proposal = make_proposal(workbench)
    workbench.approve(proposal.id)
    catalog.set_description("customer", "Stores customers.", "Changed elsewhere.")
    with pytest.raises(ValueError, match="changed"):
        workbench.apply(proposal.id)


def test_dry_run_never_writes(parts):
    catalog, workbench = parts
    workbench.dry_run = True
    proposal = make_proposal(workbench)
    workbench.approve(proposal.id)
    workbench.apply(proposal.id)
    assert catalog.entity("customer")["description"] == "Stores customers."


def test_revert_restores_the_original(parts):
    catalog, workbench = parts
    proposal = make_proposal(workbench)
    workbench.approve(proposal.id)
    workbench.apply(proposal.id)
    workbench.revert(proposal.id)
    assert catalog.entity("customer")["description"] == "Stores customers."


def test_every_step_is_audited(parts):
    _, workbench = parts
    proposal = make_proposal(workbench)
    workbench.approve(proposal.id)
    events = [json.loads(line)["event"] for line in workbench.audit_path.read_text().splitlines()]
    assert events == ["proposed", "approved"]


def test_identical_description_is_rejected(parts):
    _, workbench = parts
    with pytest.raises(ValueError):
        workbench.propose("customer", "noop", "Stores customers.")
