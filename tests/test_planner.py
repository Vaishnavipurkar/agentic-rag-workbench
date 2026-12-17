import pytest

from portfolio_ai.planner import compute_waves


def step(step_id, depends=()):
    return {"id": step_id, "entity_id": "x", "goal": "g", "depends_on": list(depends)}


def test_independent_steps_share_a_wave():
    waves = compute_waves([step("a"), step("b"), step("c", ["a", "b"])])
    assert [sorted(s["id"] for s in w) for w in waves] == [["a", "b"], ["c"]]


def test_cycle_is_rejected():
    with pytest.raises(ValueError, match="cycle"):
        compute_waves([step("a", ["b"]), step("b", ["a"])])
