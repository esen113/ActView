"""Hop lowering depends on source proof, never dataset/planner provenance."""

import pytest

from tot.agent.GraphAgent import GraphAgent
from tot.planner.plan_actions import PlanExecutionView, plan_action_adapter, plan_step_set_references


class _NoBackend:
    def _inverse_relation(self, relation):
        pytest.fail("Hop adaptation queried a backend inverse")

    def __getattr__(self, name):
        pytest.fail("Hop adaptation queried the backend: " + name)


def _runtime_view(meta, planner_source=""):
    agent = GraphAgent.__new__(GraphAgent)
    agent.gfunc = _NoBackend()
    agent.set_id_remap = False
    agent.planner_source = planner_source
    return agent._plan_action_execution_view({"sets_meta": meta})


@pytest.mark.parametrize("planner_source", ["", "grailqa_graph_query", "freebase_sql2linear", "kqapro_kopl"])
@pytest.mark.parametrize("meta,executable", [
    ({"members": [], "size": 0, "members_limited": False}, True),
    ({"members": ["m.only"], "size": 1, "members_limited": False}, True),
    ({"members": ["m.a", "m.b"], "size": 2, "members_limited": False}, True),
    ({"members": [], "materialization_status": "deferred",
      "backend_expr": {"op": "class", "type": "people.person"}}, True),
    ({"members": ["m.preview"], "size": 1000, "members_limited": True,
      "backend_expr": {"op": "class", "type": "people.person"}}, True),
    ({"members": ["m.preview"], "size": 1000, "members_limited": True}, False),
    ({"members": [], "size": 1000, "materialization_status": "deferred"}, False),
    ({"members": ["m.preview"], "size": 2}, False),
    ({}, False),
])
def test_runtime_source_proof_is_provenance_independent(planner_source, meta, executable):
    result = plan_action_adapter.materialize({
        "kind": "hop", "hop": {"bind_from": "S0", "rel": "people.person.parents"},
    }, _runtime_view({"S0": meta}, planner_source))
    if executable:
        assert result.wire_action == {
            "name": "ForwardHop", "args": {"from_set": "S0", "rel": "people.person.parents", "k": 1},
        }
    else:
        assert result is None


@pytest.mark.parametrize("source_key", ["bind_from", "from_set"])
def test_unproved_named_source_cannot_borrow_an_unrelated_requirement(source_key):
    result = plan_action_adapter.materialize({
        "kind": "hop", "requires": ["Sother"],
        "hop": {source_key: "Smissing", "rel": "people.person.parents"},
    }, _runtime_view({"Sother": {"members": ["m.other"], "size": 1}}))
    assert result is None


def test_hop_uses_resolved_complete_public_handle_without_reading_members():
    def forbidden(_ref):
        pytest.fail("set-level Hop must not inspect members")

    view = PlanExecutionView(
        resolve_member_ref=lambda ref: {"P0": "runtime.0"}.get(ref, ref),
        display_set=lambda ref: {"runtime.0": "S0"}.get(ref, ref),
        has_complete_set=lambda ref: ref == "runtime.0", members=forbidden,
    )
    result = plan_action_adapter.materialize({
        "kind": "hop", "requires": ["P0"], "hop": {"rel": "rel.parent", "reverse": True},
    }, view)
    assert result.wire_action == {"name": "ReverseHop", "args": {"from_set": "S0", "rel": "rel.parent", "k": 1}}


@pytest.mark.parametrize("src", ["m.a", ["m.a"], ["m.a", "m.b"]])
def test_explicit_entity_intent_never_becomes_a_set_intent(src):
    step = {"kind": "hop", "requires": ["Sunrelated"], "hop": {"src": src, "rel": "rel.parent"}}
    result = plan_action_adapter.materialize(step, _runtime_view({}))
    assert result.wire_action == {
        "name": "ForwardHop", "args": {"src": [src] if isinstance(src, str) else src, "rel": "rel.parent", "k": 1},
    }
    assert plan_step_set_references(step) == ("hop", [])


@pytest.mark.parametrize("cfg", [
    {"src": []}, {"src": None}, {"src": ""}, {"src": ["m.a"], "bind_from": "S0"},
])
def test_missing_or_ambiguous_explicit_source_fails_closed(cfg):
    assert plan_action_adapter.materialize({"kind": "hop", "hop": dict(cfg, rel="rel.parent")},
                                           _runtime_view({})) is None


def test_set_reference_inspection_includes_from_set_alias():
    assert plan_step_set_references({"kind": "hop", "hop": {"from_set": "S0", "rel": "rel.parent"}}) == ("hop", ["S0"])
