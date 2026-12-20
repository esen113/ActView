"""Shared semantic reuse requires runtime provenance, never a benchmark tag."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from tot.planner.plan_actions import plan_step_satisfaction
from tests.test_schema_graphagent_v2 import agent_state
from tests.test_sft_schema_transitions_v2 import _rollout


def _case(uid="class1"):
    step = {"uid": uid, "kind": "classset", "produces": "S3", "classset": {"type": "example.class"}}
    state = {"sets_meta": {"S3": {"by_step": uid, "type": "example.class",
                                 "actual": {"type": "example.class"},
                                 "backend_expr": {"op": "class", "type": "example.class"}}}}
    return step, state


@pytest.mark.parametrize("uid", ["class1", 0])
def test_exact_receipt_reuses_without_any_benchmark_or_agent(uid):
    step, state = _case(uid)
    original = deepcopy(state)
    proof = plan_step_satisfaction(step, state)
    assert proof["step_uid"] == uid and proof["produces"] == "S3"
    proof["backend_expr"]["type"] = "changed"
    assert state == original


@pytest.mark.parametrize("part,value", [
    ("by_step", "other"), ("actual", {"type": "other.class"}),
    ("backend_expr", {"op": "class", "type": "other.class"}),
    ("backend_expr", {"op": "ids", "ids": ["entity1"]}), ("backend_expr", None),
])
def test_same_class_or_members_without_exact_provenance_is_not_a_proof(part, value):
    step, state = _case()
    state["sets_meta"]["S3"][part] = value
    assert plan_step_satisfaction(step, state) is None


@pytest.mark.parametrize("change", [{"uid": None}, {"uid": ""}, {"produces": "other"}, {"kind": "hop"}])
def test_missing_identity_or_unimplemented_semantic_kind_does_not_reuse(change):
    step, state = _case()
    step.update(change)
    assert plan_step_satisfaction(step, state) is None


def test_sft_consumer_reuses_exact_receipt_without_a_planner_source_branch(agent_state):
    agent, state = agent_state
    finished = []
    agent.detector = SimpleNamespace(mark_finished=finished.append)
    agent.planner_source = "unrelated_plan_adapter"
    state["sets_meta"]["S0"].update(by_step=0, type="example.class",
                                   backend_expr={"op": "class", "type": "example.class"})
    rollout = _rollout(agent, state)
    rollout.run([
        {"uid": 0, "kind": "classset", "produces": "S0", "classset": {"type": "example.class"}},
        {"uid": "compare", "kind": "filter", "filter": {"from_set": "S0", "attr": "field.f0", "op": ">", "value": 120}},
    ])
    assert finished == [0]
    assert [action["name"] for action in rollout.env.actions] == ["Expand", "Filter"]
    assert not rollout.warning_events
