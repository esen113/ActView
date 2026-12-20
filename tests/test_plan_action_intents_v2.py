"""Adapters preserve semantics; public disclosure is compiled by grounding."""

import copy

import pytest

from tot.planner.kqapro_kopl_to_plan import compile_program
from tot.planner.plan_actions import PlanExecutionView, plan_action_adapter, plan_step_set_references, remap_plan_step_references
from tot.protocol.catalog import SchemaEntry
from tot.protocol.evidence import EvidenceFrontier, EvidenceFrontierBuilder
from tot.protocol.grounding import grounding_planner
from tot.protocol.intents import ClassReference, FeatureReference, FilterIntent, ObservationLiteral, QuestionLiteral, SemanticActionIntent


def _view(**kwargs):
    def resolve(value):
        return {"P0": "S0", "P1": "S1"}.get(value, value)
    return PlanExecutionView(resolve_ref=resolve, resolve_member_ref=resolve, **kwargs)


def _filter(value=10, **cfg):
    return {"kind": "filter", "requires": ["P0"], "filter": {
        "from_set": "P0", "attr": "field.height", "op": ">", "value": value, **cfg,
    }}


def _frontier(*, question="Which heights exceed 10?", observed=None):
    source = {"source": "observation", "step": 1}
    frontier = EvidenceFrontier(
        question=question,
        sets={"S0": source, "S1": source},
        fields={f"set:{sid}": {"field.height": source} for sid in ("S0", "S1")},
        schema_frontiers={f"entity_set:{sid}": {
            "entries": [SchemaEntry("field.height", ("filter", "order", "project"), value_types=("type.int",)).to_dict()],
            "bindings": [{"entry_id": "field.height", "capabilities": ["filter", "order", "project"], "value_types": ["type.int"]}],
            "source": source,
        } for sid in ("S0", "S1")},
    )
    if observed is not None:
        frontier.feature_reads = {"set:S1": {"field.height": {
            "status": "complete", "complete": True,
            "values": [{"value": value, "datatype": "type.int"} for value in observed],
        }}}
        frontier.values = {"set:S1": {"field.height": {str(value): source for value in observed}}}
    return frontier


def test_constant_filter_is_schema_plus_question_literal_not_nodefeature():
    materialized = plan_action_adapter.materialize(
        _filter(value_source=QuestionLiteral(10).to_dict()), _view())
    assert isinstance(materialized.semantic_intent, FilterIntent)
    assert materialized.semantic_intent.value_source == QuestionLiteral(10)
    assert materialized.wire_action["args"]["value"] == 10
    ready = grounding_planner.plan(materialized.wire_action, _frontier(), semantic_intent=materialized.semantic_intent)
    assert ready.status == "ready"
    assert ready.prerequisites == ()


def test_absent_gold_constant_fails_closed_even_if_adapter_declares_question_literal():
    materialized = plan_action_adapter.materialize(
        _filter(value_source=QuestionLiteral(10).to_dict()), _view())
    plan = grounding_planner.plan(materialized.wire_action, _frontier(question="Which height is larger?"), semantic_intent=materialized.semantic_intent)
    assert plan.status == "unresolved"
    assert plan.reason == "question_literal_not_visible"
    assert plan.prerequisites == ()


def test_deferred_reference_never_reads_adapter_observed_values_or_placeholder():
    calls = []
    step = _filter(value_source=FeatureReference(from_set="P1", attr="field.height").to_dict())
    step["filter"].pop("value")
    original = copy.deepcopy(step)
    view = _view()
    view.observed_values = lambda *args: calls.append(args)
    materialized = plan_action_adapter.materialize(step, view)
    assert calls == []
    assert step == original
    assert materialized.planner_action is None
    assert "value" not in materialized.semantic_intent.schema_action()["args"]
    assert materialized.semantic_intent.value_source.from_set == "S1"
    assert plan_step_set_references(step, resolve_ref=_view().resolve_ref) == ("filter", ["S0", "S1"])
    with pytest.raises(ValueError, match="materialization_deferred"):
        materialized.wire_action
    plan = grounding_planner.plan(None, _frontier(), semantic_intent=materialized.semantic_intent)
    assert plan.next_action == {"name": "NodeFeature", "args": {"from_set": "S1", "attr": "field.height"}}
    assert plan.intended_action == {}
    ready = grounding_planner.plan(None, _frontier(observed=[17]), semantic_intent=materialized.semantic_intent)
    assert ready.status == "ready"
    assert ready.intended_action["args"]["value"] == 17
    assert ready.intended_action["args"]["value_type"] == "type.int"


@pytest.mark.parametrize("observed,reason", [([], "missing"), ([17, 18], "ambiguous")])
def test_deferred_reference_cardinality_is_grounding_not_adapter_policy(observed, reason):
    step = _filter(value_source=FeatureReference(from_set="P1", attr="field.height").to_dict())
    step["filter"].pop("value")
    materialized = plan_action_adapter.materialize(step, _view())
    plan = grounding_planner.plan(None, _frontier(observed=observed), semantic_intent=materialized.semantic_intent)
    assert plan.status == "unresolved"
    assert plan.reason == f"feature_reference_value_{reason}"
    assert plan.prerequisites == ()


def test_dynamic_interval_remains_structured_and_retains_reference_dependency():
    step = _filter(
        value=("candidate.start", "candidate.end", "reference_interval", "reference_interval"),
        attr="overlap", op="", dynamic_bounds={"reference_set": "P1", "start_attr": "reference.start", "end_attr": "reference.end"},
    )
    materialized = plan_action_adapter.materialize(step, _view())
    assert materialized.semantic_intent is None
    assert materialized.wire_action["args"]["value"] == list(step["filter"]["value"])
    assert materialized.wire_action["args"]["dynamic_bounds"]["reference_set"] == "S1"
    assert plan_step_set_references(step, resolve_ref=_view().resolve_ref) == ("filter", ["S0", "S1"])


def test_explicit_observation_source_remaps_only_identity_and_stays_off_wire():
    source = ObservationLiteral(10, scope_kind="set", scope_id="P1", field="field.height")
    materialized = plan_action_adapter.materialize(_filter(value_source=source.to_dict()), _view())
    assert materialized.semantic_intent.value_source.scope_id == "S1"
    assert not ({"value_source", "value_sources"} & materialized.wire_action["args"].keys())


def test_class_filter_uses_registry_class_requirement_not_question_literal():
    materialized = plan_action_adapter.materialize(_filter("human", attr="pred:instance_of", op="=="), _view())
    assert materialized.semantic_intent.value_source == ClassReference("human")


def test_orderby_and_answer_nodefeature_do_not_gain_disclosure_dependencies():
    sort = plan_action_adapter.materialize({"kind": "sort", "sort": {"from_set": "P0", "attr": "field.height", "dir": "DESC"}}, _view())
    answer = plan_action_adapter.materialize({"kind": "node_feature_scan", "node_feature_scan": {"from_set": "P0", "attr": "field.height"}}, _view())
    assert sort.wire_action["name"] == "OrderBy"
    assert answer.wire_action["name"] == "NodeFeature"
    assert sort.semantic_intent is answer.semantic_intent is None


def test_kqa_attribute_qualifier_and_verify_values_keep_semantic_sources():
    output = compile_program(program=[
        {"function": "FindAll", "inputs": [], "dependencies": []},
        {"function": "FilterNum", "inputs": ["height", "10", ">"], "dependencies": [0]},
        {"function": "QFilterYear", "inputs": ["point in time", "2001", "="], "dependencies": [1]},
        {"function": "QueryAttr", "inputs": ["height"], "dependencies": [2]},
        {"function": "VerifyNum", "inputs": ["12", ">"], "dependencies": [3]},
    ])
    assert output.status == "executable"
    candidates = [step for step in output.stage_linear_steps if "value_sources" in step.get(step["kind"], {})]
    assert len(candidates) == 3
    for step in candidates:
        materialized = plan_action_adapter.materialize(step, PlanExecutionView())
        assert isinstance(materialized.semantic_intent, SemanticActionIntent)
        assert isinstance(materialized.semantic_intent.value_source, QuestionLiteral)
        assert "value_sources" not in materialized.wire_action["args"]
    assert all(step["kind"] not in {"expand", "expandseq", "node_feature", "node_feature_scan"} for step in output.stage_linear_steps)


def test_kqa_concept_keeps_public_class_reference_and_no_taxonomy_gt():
    output = compile_program(program=[
        {"function": "FindAll", "inputs": [], "dependencies": []},
        {"function": "FilterConcept", "inputs": ["city"], "dependencies": [0]},
    ])
    materialized = plan_action_adapter.materialize(output.stage_linear_steps[-1], PlanExecutionView())
    assert materialized.semantic_intent.value_source == ClassReference("city")
    assert materialized.wire_action == {"name": "Filter", "args": {"from_set": "S0", "attr": "pred:instance_of", "op": "==", "value": "city"}}


def test_typed_dynamic_value_preserves_explicit_reference_without_fake_gold():
    step = {"kind": "matchfact", "matchfact": {"from_set": "P0", "scope": "qualifier", "qualifier_key": "qual:year", "op": ">", "output": "current", "value_sources": {
        "args.value": FeatureReference(from_set="P1", attr="field.year").to_dict(),
    }}}
    materialized = plan_action_adapter.materialize(step, _view())
    assert materialized.planner_action is None
    assert materialized.semantic_intent.value_source.from_set == "S1"
    assert materialized.semantic_intent.materialize(2001)["args"]["value"] == 2001
    assert plan_step_set_references(step, resolve_ref=_view().resolve_ref) == ("matchfact", ["S0", "S1"])


@pytest.mark.parametrize("deferred", [False, True])
def test_typed_matchfact_keeps_public_handles_after_internal_runtime_resolution(deferred):
    view = PlanExecutionView(
        resolve_ref=lambda ref: {"S0": "runtime.0", "S1": "runtime.1"}.get(ref, ref),
        display_set=lambda ref: {"runtime.0": "S0", "runtime.1": "S1"}.get(ref, ref),
    )
    cfg = {"from_set": "S0", "scope": "attribute", "key": "field.height", "op": ">", "output": "head"}
    if deferred:
        cfg["value_sources"] = {"args.value": FeatureReference(from_set="S1", attr="field.height").to_dict()}
    else:
        cfg["value"] = 10
    materialized = plan_action_adapter.materialize({"kind": "matchfact", "matchfact": cfg}, view)
    assert materialized.semantic_intent.schema_action()["args"]["from_set"] == "S0"
    if deferred:
        assert materialized.planner_action is None
        assert materialized.semantic_intent.value_source.from_set == "S1"
    else:
        assert materialized.wire_action["args"]["from_set"] == "S0"
    ready = grounding_planner.plan(
        materialized.wire_action if materialized.planner_action else None,
        _frontier(observed=[17]), semantic_intent=materialized.semantic_intent,
    )
    assert ready.status == "ready", ready.to_dict()
    assert ready.next_action["args"]["from_set"] == "S0"


def test_plan_handle_binding_never_rewrites_literal_or_schema_id_collisions():
    step = {"kind": "matchfact", "requires": ["P0"], "produces": "P1", "matchfact": {
        "from_set": "P0", "scope": "attribute", "key": "P0", "value": "P0",
        "value_sources": {"args.value": QuestionLiteral("P0").to_dict()},
    }}
    mapped = remap_plan_step_references(step, resolve_ref=_view().resolve_ref)
    assert mapped["requires"] == ["S0"] and mapped["matchfact"]["from_set"] == "S0"
    assert mapped["produces"] == "P1"
    assert mapped["matchfact"]["key"] == mapped["matchfact"]["value"] == "P0"
    assert mapped["matchfact"]["value_sources"]["args.value"]["value"] == "P0"


@pytest.mark.parametrize("public_candidate", [True, False])
def test_starting_entity_name_requires_public_evidence_not_literal_question_identity(public_candidate):
    name = "Los Angeles Film Critics Association Award for Best Actor"
    step = {"kind": "project", "project": {"source": "named_entities", "name": name}}
    materialized = plan_action_adapter.materialize(step, PlanExecutionView())
    assert materialized.semantic_intent is None
    frontier = EvidenceFrontierBuilder.from_observation_records(
        entries=(), question="Who won the LA Film Critics Best Actor Award?",
        public_observation_values={name: {"kind": "observation", "surface": "starting_entity"}} if public_candidate else {},
    )
    plan = grounding_planner.plan(materialized.wire_action, frontier)
    assert (plan.status == "ready") is public_candidate
    assert bool(plan.next_action) is public_candidate
