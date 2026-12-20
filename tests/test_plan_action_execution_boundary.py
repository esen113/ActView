"""Plan/SFT adaptation never runs a second denotation implementation."""

import ast
from dataclasses import fields
from pathlib import Path

import pytest

from tot.planner.plan_actions import PlanActionMaterialization, PlanExecutionView, plan_action_adapter


def test_sft_has_no_retired_denotation_helpers():
    source = Path(__file__).resolve().parents[1] / "tot/sft/generate_freebase_plan_sft.py"
    module = ast.parse(source.read_text(encoding="utf-8"))
    definitions = {node.name for node in module.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    assert definitions.isdisjoint({
        "safe_float", "compute_hop_targets", "compute_filter", "compute_order", "compute_node_feature", "topk",
    })
    # Name presentation still has live users; it is not removed with execution.
    assert "fetch_name" in definitions


def test_execution_view_exposes_no_denotation_callbacks_or_predicted_results():
    assert {field.name for field in fields(PlanExecutionView)}.isdisjoint({
        "compute_hop", "compute_filter", "compute_order", "compute_topk",
    })
    assert {field.name for field in fields(PlanActionMaterialization)} == {"planner_action", "semantic_intent"}


@pytest.mark.parametrize("step,expected", [
    ({"kind": "filter", "filter": {"from_set": "P0", "attr": "field.height", "op": ">", "value": 12}},
     {"name": "Filter", "args": {"from_set": "S0", "attr": "field.height", "op": ">", "value": 12}}),
    ({"kind": "filter", "filter": {
        "from_set": "P0", "attr": "overlap", "op": "", "value": ["event.start", "event.end", "current", "current"],
     }}, {"name": "Filter", "args": {
         "from_set": "S0", "attr": "overlap", "op": "", "value": ["event.start", "event.end", "current", "current"],
     }}),
    ({"kind": "orderby", "orderby": {"from_set": "P0", "attr": "field.height", "dir": "DESC"}},
     {"name": "OrderBy", "args": {"from_set": "S0", "attr": "field.height", "dir": "DESC"}}),
    ({"kind": "topk", "topk": {"from_set": "P0", "k": 1, "include_ties": True}},
     {"name": "TopK", "args": {"from_set": "S0", "k": 1, "include_ties": True}}),
    *[({"kind": name.lower(), name.lower(): {"sets": ["P0", "P1"]}},
       {"name": name, "args": {"sets": ["S0", "S1"]}}) for name in ("Union", "Intersect", "Diff")],
    ({"kind": "count", "count": {"from_set": "P0"}}, {"name": "Count", "args": {"from_set": "S0"}}),
    ({"kind": "classset", "classset": {"type": "people.person"}},
     {"name": "ClassSet", "args": {"type": "people.person"}}),
])
def test_set_actions_preserve_wire_without_reading_or_predicting_members(step, expected):
    def forbidden(_ref):
        pytest.fail("set action adaptation must not inspect denotations")

    resolve = lambda ref: {"P0": "S0", "P1": "S1"}.get(ref, ref)
    view = PlanExecutionView(resolve_ref=resolve, resolve_member_ref=resolve, members=forbidden, has_backend_expr=forbidden)
    result = plan_action_adapter.materialize(dict(step, produces="P2"), view)
    assert result.wire_action == expected
    if expected["name"] == "Filter" and expected["args"]["attr"] != "overlap":
        assert result.semantic_intent.materialize() == expected
    else:
        assert result.semantic_intent is None


@pytest.mark.parametrize("complete", [False, True])
def test_hop_requires_complete_set_proof_without_pruning(complete):
    members = ["m.a", "m.b"]
    view = PlanExecutionView(members=lambda _ref: members, has_complete_set=lambda _ref: complete)
    result = plan_action_adapter.materialize({
        "kind": "hop", "hop": {"bind_from": "S0", "rel": "people.person.parents", "reverse": True, "k": 2},
    }, view)
    if complete:
        assert result.wire_action == {
            "name": "ReverseHop", "args": {"from_set": "S0", "rel": "people.person.parents", "k": 2},
        }
    else:
        assert result is None
    assert members == ["m.a", "m.b"]


def test_node_feature_keeps_explicit_set_and_single_entity_adaptation():
    view = PlanExecutionView(members=lambda _ref: ())
    from_set = plan_action_adapter.materialize({
        "kind": "node_feature", "node_feature": {"from_set": "S0", "attr": "field.height"},
    }, view)
    single = plan_action_adapter.materialize({
        "kind": "node_feature", "node_feature": {"id": "m.a", "attr": "name"},
    }, view)
    assert from_set.wire_action == {"name": "NodeFeature", "args": {"from_set": "S0", "attr": "field.height"}}
    assert single.wire_action == {"name": "NodeFeature", "args": {"ids": ["m.a"], "attr": "name"}}
