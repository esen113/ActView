from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import pytest

from tot.protocol.authorization import authorize, schema_operator_requirements
from tot.protocol.actions import action_registry
from tot.protocol.catalog import SchemaBinding, SchemaEntry
from tot.protocol.evidence import EvidenceFrontierBuilder, schema_frontier_observation
from tot.protocol.grounding import GROUNDING_PLAN_VERSION, grounding_planner
from tot.protocol.intents import (
    ClassReference, FeatureReference, FilterIntent, ObservationLiteral,
    ProtocolConstant, PublicLiteral, QuestionLiteral, SemanticActionIntent, UnsupportedGoldOnly,
    coerce_semantic_intent,
)
from tot.protocol.profiles import profile_registry
from tests.test_schema_evidence_v2 import surface, evidence, _alias_surface

PROFILE = profile_registry.resolve("cwq")


def _frontier(*, fields=("target",), reference_fields=("reference",), relations=(), categories=(),
              reference_categories=(), reads=None, question="Which item is greater than 2000?",
              types=("float",), reference_values=None):
    records = {}
    for scope_id, keys, category_ids in (("S0", fields, categories), ("S1", reference_fields, reference_categories)):
        base = surface(scope_id=scope_id, entries=False, categories=category_ids)
        entries = [SchemaEntry(key, ("filter", "order", "project"), value_types=types,
                               scope_kinds=("entity_set",)) for key in keys]
        entries += [SchemaEntry(key, ("hop",), scope_kinds=("entity_set",), directions=("forward",))
                    for key in (relations if scope_id == "S0" else ())]
        bindings = [SchemaBinding(entry.public_id, entry.capabilities,
                                  "forward" if "hop" in entry.capabilities else "", entry.value_types) for entry in entries]
        frontier = replace(base, entries=tuple(entries), visible_entry_ids=tuple(entry.public_id for entry in entries),
                           bindings=tuple(bindings))
        row = schema_frontier_observation(frontier)
        if scope_id == "S1" and reads is not None:
            row["feature_reads"] = {"reference": deepcopy(reads)}
        if scope_id == "S1" and reference_values is not None:
            row["feat_values"] = {"reference": reference_values}
        records[scope_id] = row
    return EvidenceFrontierBuilder.from_observation_records(
        entries=[{"observation_id": "O1", "shown_sets": records}], question=question)


def _read(values=(), *, status="complete", datatype="float"):
    return {"status": status, "complete": status == "complete",
            "values": [{"value": value, "datatype": datatype} for value in values]}


def _filter(value="2000"):
    return {"name": "Filter", "args": {"from_set": "S0", "attr": "target", "op": ">", "value": value}}


def _dynamic(*, value=None, value_type=""):
    return FilterIntent(from_set="S0", attr="target", op=">", value=value, value_type=value_type,
                        value_source=FeatureReference(from_set="S1", attr="reference"))


def _probe(action, *, reference=False):
    return {"checked": True, "required": True, "ok": True,
            "catalog_contract_version": "schema_disclosure_v2",
            "grounding_action": deepcopy(action),
            "next_expand_action": {"name": "Expand", "args": {
                "from_set": "S1" if reference else "S0", "category_ids": ["category"]}}}


def test_ready_action_preserves_wire_alias_and_uses_runtime_authorization():
    action = {"name": "ForwardHop", "args": {"from_set": "S0", "rel": "relation"}}
    original = deepcopy(action)
    frontier = _frontier(relations=("relation",))
    plan = grounding_planner.plan(action, frontier, profile=PROFILE)
    assert plan.ready and plan.intended_action == original and action == original
    assert plan.authorization == authorize(original, frontier, profile=PROFILE)
    assert plan.next_action == original and plan.transition_kind == "semantic_action"


@pytest.mark.parametrize("control,reason", [
    ({"set": "S0", "state": "pending_decision", "source_available": False}, "large_set_source_incomplete"),
    ({"set": "S0", "state": "pending_bucket_select", "source_available": True}, "large_set_bucket_select_required"),
    ({"set": "hidden", "state": "pending_decision", "source_available": True}, "set_not_visible"),
])
def test_runtime_control_never_selects_buckets_or_promotes_missing_source(control, reason):
    plan = grounding_planner.plan(_filter(), _frontier(), runtime_control=control)
    assert plan.status == "unresolved" and plan.reason == reason
    assert not plan.prerequisites


def test_question_filter_and_orderby_never_insert_nodefeature():
    frontier = _frontier()
    for action in (_filter(), {"name": "OrderBy", "args": {"from_set": "S0", "attr": "target", "dir": "DESC"}}):
        plan = grounding_planner.plan(action, frontier, profile=PROFILE)
        assert plan.ready and not plan.prerequisites
    hidden_value = grounding_planner.plan(_filter("1999"), frontier, profile=PROFILE)
    assert not hidden_value.ready and not hidden_value.prerequisites
    assert hidden_value.reason == "setop_value_not_visible"


def test_explicit_value_read_cannot_authorize_a_missing_or_incomplete_target():
    action = _filter("1999")
    intent = FilterIntent.from_action(action, value_source=PublicLiteral("1999"),
                                     evidence_request={"from_set": "S0", "attr": "target"})
    frontier = _frontier()
    plan = grounding_planner.plan(action, frontier, semantic_intent=intent)
    assert plan.next_action == {"name": "NodeFeature", "args": {"from_set": "S0", "attr": "target"}}
    assert not authorize(action, frontier).allowed
    for status in ("complete", "incomplete"):
        after = replace(frontier, feature_reads={"set:S0": {"target": _read([12, 15], status=status)}})
        blocked = grounding_planner.plan(action, after, semantic_intent=intent)
        assert blocked.next_action is None and blocked.reason == "filter_value_evidence_unavailable"
    with pytest.raises(ValueError, match="evidence_request_invalid"):
        FilterIntent.from_action(action, value_source=UnsupportedGoldOnly("1999"),
                                 evidence_request={"from_set": "S0", "attr": "target"})


def test_declared_inverse_prefers_publicly_ready_representation_without_changing_semantics():
    from tot.planner.plan_actions import PlanExecutionView, plan_action_adapter
    step = {"kind": "hop", "hop": {"from_set": "S0", "rel": "parent", "reverse": True}}
    view = PlanExecutionView(has_complete_set=lambda _: True, inverse_relation=lambda rel: "child" if rel == "parent" else None)
    materialized = plan_action_adapter.materialize(step, view)
    frontier = _frontier(relations=("child",))
    plan = grounding_planner.choose_equivalent((grounding_planner.plan(action, frontier), proof)
                                               for action, intent, proof in materialized.action_options(view))
    assert plan.ready and plan.next_action["name"] == "ForwardHop"
    assert plan.next_action["args"]["rel"] == "child"
    assert plan.source_equivalence["kind"] == "declared_logical_inverse"
    view.inverse_relation = lambda _: None
    assert len(list(materialized.action_options(view))) == 1


def test_lazy_choice_keeps_future_inverse_proof_without_preparing_the_inverse():
    from tot.planner.plan_actions import PlanExecutionView, plan_action_adapter
    step = {"kind": "hop", "hop": {"from_set": "S0", "rel": "parent"}}
    view = PlanExecutionView(has_complete_set=lambda _: True,
                             inverse_relation=lambda rel: "child" if rel == "parent" else None)
    options = list(plan_action_adapter.materialize(step, view).action_options(view))
    calls = []
    def prepare(choice):
        action, intent = choice
        calls.append(deepcopy(action))
        assert action["args"]["rel"] == "parent", "The inverse must stay unprepared"
        return grounding_planner.plan(action, _frontier(relations=("parent",)), semantic_intent=intent)
    selected = grounding_planner.choose_equivalent(
        (((action, intent), proof) for action, intent, proof in options), prepare=prepare,
    )
    assert selected.ready and selected.next_action == options[0][0]
    assert calls == [options[0][0]]
    assert selected.source_equivalence == options[1][2]
    # Existing callers still submit already-prepared plans and retain proof.
    legacy = grounding_planner.choose_equivalent(
        (grounding_planner.plan(action, _frontier(relations=("parent",))), proof)
        for action, _intent, proof in options
    )
    assert legacy.next_action == selected.next_action
    assert legacy.source_equivalence == selected.source_equivalence


def test_lazy_choice_prepares_inverse_when_original_is_not_public():
    from tot.planner.plan_actions import PlanExecutionView, plan_action_adapter
    step = {"kind": "hop", "hop": {"from_set": "S0", "rel": "parent", "reverse": True}}
    view = PlanExecutionView(has_complete_set=lambda _: True,
                             inverse_relation=lambda rel: "child" if rel == "parent" else None)
    options = list(plan_action_adapter.materialize(step, view).action_options(view))
    calls = []
    def prepare(choice):
        action, intent = choice
        calls.append(action["args"]["rel"])
        return grounding_planner.plan(action, _frontier(relations=("child",)), semantic_intent=intent)
    selected = grounding_planner.choose_equivalent(
        (((action, intent), proof) for action, intent, proof in options), prepare=prepare,
    )
    assert calls == ["parent", "child"]
    assert selected.ready and selected.next_action == options[1][0]
    assert selected.source_equivalence == options[1][2]


def test_lazy_choice_preserves_prerequisite_priority_and_order_when_no_action_is_ready():
    blocked = grounding_planner.plan(_filter("1999"), _frontier())
    assert not blocked.ready
    first = replace(blocked, status="prerequisites", reason="first")
    second = replace(blocked, status="prerequisites", reason="second")
    prepared = {"blocked": blocked, "first": first, "second": second}
    calls = []
    def prepare(choice):
        calls.append(choice)
        return prepared[choice]
    selected = grounding_planner.choose_equivalent(
        ((key, {}) for key in prepared), prepare=prepare,
    )
    assert calls == list(prepared) and selected is first


@pytest.mark.parametrize("prepare", [None, lambda _: pytest.fail("Empty choices cannot be prepared")])
def test_lazy_and_legacy_empty_choices_keep_the_existing_error(prepare):
    with pytest.raises(ValueError, match="grounding_action_options_empty"):
        grounding_planner.choose_equivalent(iter(()), prepare=prepare)


def test_typed_matchfact_does_not_retain_an_automatic_value_probe_path():
    action = {"name": "MatchFact", "args": {"from_set": "S0", "scope": "attribute", "key": "target",
                                          "value": "1999", "op": "=", "value_type": "float"}}
    plan = grounding_planner.plan(action, _frontier())
    assert plan.status == "unresolved" and not plan.prerequisites


def test_missing_target_schema_expands_once_before_any_value_source():
    calls = []
    intent = _dynamic()
    def navigate(action):
        calls.append(deepcopy(action))
        return _probe(action)
    plan = grounding_planner.plan(None, _frontier(fields=(), categories=("category",)),
                                  semantic_intent=intent, catalog_navigator=navigate)
    assert plan.transition_kind == "schema_disclosure"
    assert plan.next_action["name"] == "Expand"
    assert calls[0]["name"] == "Filter" and "value" not in calls[0]["args"]
    assert plan.intended_action == {}


def test_deferred_intent_emits_reference_nodefeature_without_placeholder_value():
    intent = _dynamic()
    assert "value" not in intent.to_dict()
    assert "value" not in intent.schema_action()["args"]
    with pytest.raises(ValueError, match="materialization_deferred"):
        intent.materialize()
    frontier = _frontier(question="When did it happen?")
    reason, type_rows = schema_operator_requirements(intent.schema_action(), frontier)
    assert not reason and type_rows and all(row["resolved"] for row in type_rows)
    denied = authorize(intent.schema_action(), frontier)
    assert not denied.allowed and denied.canonical_action is None
    plan = grounding_planner.plan(None, frontier, semantic_intent=intent)
    assert plan.next_action == {"name": "NodeFeature", "args": {"from_set": "S1", "attr": "reference"}}
    assert authorize(plan.next_action, frontier).allowed
    assert plan.transition_kind == "value_disclosure" and plan.intended_action == {}


@pytest.mark.parametrize("datatype,operator,reason", [
    ("entity_reference", ">", "datatype_operator_incompatible"),
    ("float", "contains", "datatype_operator_incompatible"),
    ("unknown_type", "==", "datatype_unknown"),
    ("float", "made_up", "operator_invalid"),
])
@pytest.mark.parametrize("reference_visible", [False, True])
def test_invalid_target_operator_type_stops_before_reference_disclosure(
    datatype, operator, reason, reference_visible,
):
    intent = FilterIntent(from_set="S0", attr="target", op=operator,
                          value_source=FeatureReference(from_set="S1", attr="reference"))
    frontier = _frontier(types=(datatype,),
                         reference_fields=("reference",) if reference_visible else (),
                         reference_categories=("category",))
    calls = []
    plan = grounding_planner.plan(None, frontier, semantic_intent=intent,
                                  catalog_navigator=lambda action: calls.append(action))
    assert plan.status == "unresolved" and plan.reason == reason
    assert not plan.prerequisites and plan.next_action is None and not calls
    assert plan.authorization.reason == reason
    assert any(row["kind"] == "operator_type" and not row["resolved"]
               for row in plan.authorization.requirements)


@pytest.mark.parametrize("datatype,reason", [
    ("entity_reference", "datatype_operator_incompatible"),
    ("unknown_type", "datatype_unknown"),
])
def test_deferred_matchfact_type_gate_is_not_mistaken_for_projection(datatype, reason):
    intent = SemanticActionIntent(
        "MatchFact", {"from_set": "S0", "scope": "attribute", "key": "target", "op": ">"},
        {"args.value": FeatureReference(from_set="S1", attr="reference")},
    )
    plan = grounding_planner.plan(None, _frontier(types=(datatype,)), semantic_intent=intent)
    assert plan.reason == reason and not plan.prerequisites
    assert not plan.authorization.allowed and plan.authorization.canonical_action is None


def test_unread_hidden_reference_field_uses_same_navigator_before_nodefeature():
    calls = []
    def navigate(action):
        calls.append(deepcopy(action))
        return _probe(action, reference=True)
    plan = grounding_planner.plan(None, _frontier(reference_fields=(), reference_categories=("category",)),
                                  semantic_intent=_dynamic(), catalog_navigator=navigate)
    assert calls == [{"name": "NodeFeature", "args": {"attr": "reference", "from_set": "S1"}}]
    assert plan.next_action == {"name": "Expand", "args": {"from_set": "S1", "category_ids": ["category"]}}


def test_complete_receipt_materializes_filter_with_same_normal_authorization():
    frontier = _frontier(reads=_read(["2000"]), question="After the reference event?")
    plan = grounding_planner.plan(None, frontier, semantic_intent=_dynamic())
    assert plan.ready, plan
    assert plan.next_action == {"name": "Filter", "args": {"from_set": "S0", "attr": "target", "op": ">",
                                                         "value": "2000", "value_type": "float"}}
    assert plan.authorization == authorize(plan.next_action, frontier)
    assert not plan.prerequisites


def test_consumed_reference_schema_does_not_reexpand_after_complete_read():
    calls = []
    frontier = _frontier(reference_fields=(), reads=_read(["2000"]), question="After the reference event?")
    plan = grounding_planner.plan(None, frontier, semantic_intent=_dynamic(),
                                  catalog_navigator=lambda action: calls.append(action))
    assert plan.ready and not calls


@pytest.mark.parametrize("read,reason", [
    (_read([]), "missing"), (_read(["2000", "2001"]), "ambiguous"),
    (_read(["2000"], status="incomplete"), "incomplete"),
    (_read([], status="failed"), "failed"),
])
def test_terminal_read_outcomes_do_not_repeat_nodefeature(read, reason):
    frontier = _frontier(reads=read)
    plan = grounding_planner.plan(None, frontier, semantic_intent=_dynamic())
    assert plan.status == "unresolved"
    assert plan.reason == "feature_reference_value_" + reason
    assert plan.next_action is None


def test_invalid_read_is_rejected_at_observation_boundary():
    with pytest.raises(ValueError, match="feature_read_completeness_invalid"):
        _frontier(reads={"status": "complete", "complete": False, "values": []})


def test_values_without_complete_receipt_are_not_unique_value_proof():
    plan = grounding_planner.plan(None, _frontier(reference_values=["2000"]), semantic_intent=_dynamic())
    assert plan.reason == "feature_reference_value_incomplete" and not plan.prerequisites


def test_feature_reference_typed_equivalents_are_deduplicated_stably():
    plans = [grounding_planner.plan(None, _frontier(reads=_read(values)), semantic_intent=_dynamic())
             for values in (["2000", "2000.0"], ["2000.0", "2000"])]
    assert all(plan.ready for plan in plans)
    assert plans[0].next_action == plans[1].next_action


def test_feature_reference_wrong_type_and_expected_value_fail_closed():
    typed = grounding_planner.plan(None, _frontier(reads=_read(["2000"], datatype="string")),
                                   semantic_intent=_dynamic(value_type="float"))
    assert typed.reason == "feature_reference_value_type_mismatch"
    mismatch = grounding_planner.plan(_filter("1999"), _frontier(reads=_read(["2000"])),
                                      semantic_intent=_dynamic(value="1999"))
    assert mismatch.reason == "feature_reference_value_mismatch"


def test_feature_reference_must_be_read_even_when_value_also_occurs_in_question():
    plan = grounding_planner.plan(_filter(), _frontier(), semantic_intent=_dynamic(value="2000"))
    assert plan.next_action["name"] == "NodeFeature"


def test_missing_reference_scope_fails_without_executing_a_probe():
    frontier = _frontier()
    frontier.sets.pop("S1")
    plan = grounding_planner.plan(None, frontier, semantic_intent=_dynamic())
    assert plan.reason == "feature_reference_scope_missing" and not plan.prerequisites


def test_question_source_cannot_borrow_an_observation_or_disagree_with_literal():
    action = _filter()
    intent = FilterIntent.from_action(action, value_source=QuestionLiteral("2000"))
    frontier = _frontier(reads=_read(["2000"]), question="After the reference event?")
    assert authorize(action, frontier).allowed
    assert grounding_planner.plan(action, frontier, semantic_intent=intent).reason == "question_literal_not_visible"
    mismatch = FilterIntent.from_action(action, value_source=QuestionLiteral("1999"))
    assert grounding_planner.plan(action, _frontier(), semantic_intent=mismatch).reason == "question_literal_value_mismatch"


def test_observation_literal_checks_exact_declared_scope_and_field():
    action = _filter()
    frontier = _frontier(reads=_read(["2000"]))
    source = ObservationLiteral("2000", scope_kind="set", scope_id="S1", field="reference")
    intent = FilterIntent.from_action(action, value_source=source)
    assert grounding_planner.plan(action, frontier, semantic_intent=intent).ready
    for scope_id, field in (("S99", "reference"), ("S1", "nonexistent")):
        wrong = FilterIntent.from_action(action, value_source=ObservationLiteral("2000", scope_kind="set", scope_id=scope_id, field=field))
        assert grounding_planner.plan(action, frontier, semantic_intent=wrong).reason == "observation_literal_source_not_visible"


def test_observation_literal_must_declare_a_public_source():
    with pytest.raises(ValueError, match="observation_literal_source_missing"):
        ObservationLiteral("2000")


def test_protocol_constant_uses_public_fixed_mapping_and_normal_authorization():
    frontier = _frontier(question="After the protocol cutoff?")
    frontier.protocol_constants["cutoff"] = {"kind": "protocol", "value": "2000"}
    action = _filter()
    intent = FilterIntent.from_action(action, value_source=ProtocolConstant("cutoff", "2000"))
    plan = grounding_planner.plan(action, frontier, semantic_intent=intent)
    assert plan.ready and plan.authorization == authorize(action, frontier)
    wrong = FilterIntent.from_action(action, value_source=ProtocolConstant("unknown", "2000"))
    assert grounding_planner.plan(action, frontier, semantic_intent=wrong).reason == "protocol_constant_not_visible"


def test_gold_only_source_is_never_executable_even_if_wire_would_be_authorized():
    intent = FilterIntent.from_action(_filter(), value_source=UnsupportedGoldOnly("2000"))
    plan = grounding_planner.plan(_filter(), _frontier(), semantic_intent=intent)
    assert plan.reason == "unsupported_gold_only_value" and not plan.next_action


def test_navigation_cannot_return_hidden_or_unrelated_category():
    action = {"name": "ForwardHop", "args": {"from_set": "S0", "rel": "target_relation"}}
    frontier = _frontier(fields=(), categories=("visible",))
    bad = _probe(action)
    plan = grounding_planner.plan(action, frontier, visibility_probe=bad)
    assert not plan.prerequisites and plan.reason == "catalog_prerequisite_not_authorized"
    bad["grounding_action"]["args"]["rel"] = "unrelated"
    assert grounding_planner.catalog_prerequisite(bad, intended_action=action) is None


def test_navigation_returns_one_public_expand_not_a_hidden_multilayer_sequence():
    action = _filter()
    frontier = _frontier(fields=(), categories=("category",))
    probe = _probe(action)
    probe["next_expand_action"] = {"name": "ExpandSeq", "args": {"steps": [
        {"from_set": "S0", "category_ids": ["category"]},
        {"from_set": "S0", "category_ids": ["hidden_child"]},
    ]}}
    plan = grounding_planner.plan(action, frontier, visibility_probe=probe)
    assert plan.next_action == {"name": "Expand", "args": {"from_set": "S0", "category_ids": ["category"]}}


def test_dynamic_interval_stays_correlated_and_never_becomes_scalar_reference():
    action = {"name": "Filter", "args": {"from_set": "S0", "attr": "overlap", "op": "",
        "value": ["start", "end", "reference_interval", "reference_interval"],
        "dynamic_bounds": {"reference_set": "S1", "start_attr": "ref_start", "end_attr": "ref_end"},
        "overlap_ops": ["<=", ">="], "missing_policy": "exclude"}}
    frontier = _frontier(fields=("start", "end"), reference_fields=("ref_start", "ref_end"), types=("datetime",))
    plan = grounding_planner.plan(action, frontier)
    assert plan.ready and plan.next_action == action and not plan.prerequisites
    with pytest.raises(ValueError, match="cannot_scalarize_interval"):
        FilterIntent.from_action(action, value_source=FeatureReference(from_set="S1", attr="ref_start"))
    with pytest.raises(ValueError, match="cannot_scalarize_interval"):
        SemanticActionIntent(action["name"], action["args"], {
            "args.value": FeatureReference(from_set="S1", attr="ref_start"),
        })


@pytest.mark.parametrize("question,start,end", [
    ("Which terms overlap 1992?", "1992-01-01", "1992-12-31"),
    ("Which terms overlap 10-1992?", "1992-10-01", "1992-10-31"),
])
def test_calendar_interval_rules_do_not_grant_scalar_date_authority(question, start, end):
    frontier = _frontier(question=question, fields=("start", "end"), types=("datetime",))
    frontier.question_temporal_values = (start, end)
    action = {"name": "Filter", "args": {"from_set": "S0", "attr": "overlap", "op": "",
              "value": ["start", "end", start, end]}}
    authorization = authorize(action, frontier)
    assert authorization.allowed
    bound_rules = {r["id"]: r.get("rule") for r in authorization.requirements}
    assert bound_rules["args.value[2]"] == "question_interval_start"
    assert bound_rules["args.value[3]"] == "question_interval_end"
    assert grounding_planner.plan(action, frontier).ready
    scalar = {"name": "Filter", "args": {"from_set": "S0", "attr": "start", "op": "==", "value": start}}
    intent = FilterIntent.from_action(scalar, value_source=QuestionLiteral(start))
    assert not authorize(scalar, frontier).allowed
    assert not grounding_planner.plan(scalar, frontier, semantic_intent=intent).ready
    assert not authorize({"name": "Filter", "args": {**scalar["args"], "rule": "question_interval_start"}}, frontier).allowed


def test_complete_quantity_reference_keeps_unit_in_public_materialized_literal():
    frontier = _frontier(types=("quantity",), reads={
        "status": "complete", "complete": True,
        "values": [{"value": 2, "datatype": "quantity", "unit": "metre"}],
    }, question="Which object exceeds the reference height?")
    plan = grounding_planner.plan(None, frontier, semantic_intent=_dynamic())
    assert plan.ready and plan.next_action["args"]["value"] == "2 metre"
    assert plan.next_action["args"]["value_type"] == "quantity"


@pytest.mark.parametrize("scope,key,kind", [("attribute", "target", "entity_set"), ("qualifier", "qual:date", "fact_set")])
def test_kqa_matchfact_uses_generic_intent_and_shared_schema_planner(scope, key, kind):
    action = {"name": "MatchFact", "args": {"from_set": "S0", "scope": scope, "key": key, "value": "2000", "value_type": "float"}}
    intent = SemanticActionIntent(action["name"], action["args"], {"args.value": QuestionLiteral("2000")})
    if kind == "entity_set":
        frontier = _frontier()
    else:
        public = schema_frontier_observation(surface("fact_set", field=key, capabilities=("filter", "qualify"), value_types=("float",)))
        frontier = EvidenceFrontierBuilder.from_observation_records(
            entries=[{"shown_sets": {"S0": public}}], question="Which fact equals 2000?")
    plan = grounding_planner.plan(None, frontier, semantic_intent=intent)
    assert plan.ready and plan.next_action == action


def test_intents_roundtrip_and_planner_records_transition_without_advancing_a_plan():
    for intent in (_dynamic(), FilterIntent.from_action(_filter(), value_source=QuestionLiteral("2000")),
                   SemanticActionIntent("OrderBy", {"from_set": "S0", "attr": "target", "dir": "DESC"})):
        assert coerce_semantic_intent(intent.to_dict()).to_dict() == intent.to_dict()
    plan = grounding_planner.plan(None, _frontier(), semantic_intent=_dynamic())
    data = plan.to_dict()
    assert data["contract_version"] == GROUNDING_PLAN_VERSION
    assert data["transition_kind"] == "value_disclosure"
    assert data["intended_action"] == {}
    assert data["next_action"]["name"] == "NodeFeature"


def test_deferred_attribute_matchfact_has_filter_schema_before_reference_read():
    intent = SemanticActionIntent("MatchFact", {"from_set": "S0", "scope": "attribute", "key": "target", "op": ">"},
                                  {"args.value": FeatureReference(from_set="S1", attr="reference")})
    descriptor = intent.schema_action()
    assert descriptor["deferred_value_paths"] == ["args.value"]
    assert "value" not in descriptor["args"]
    assert action_registry.schema_requirements_for(descriptor)[0].capability == "filter"
    assert not authorize(descriptor, _frontier()).allowed

    frontier = _frontier(categories=("category",))
    frontier.schema_frontiers["entity_set:S0"]["bindings"][0]["capabilities"] = ["project"]
    calls = []
    def navigate(action):
        calls.append(action_registry.schema_requirements_for(action)[0].capability)
        return _probe(action)
    first = grounding_planner.plan(None, frontier, semantic_intent=intent, catalog_navigator=navigate)
    assert first.next_action["name"] == "Expand" and calls == ["filter"]

    second = grounding_planner.plan(None, _frontier(), semantic_intent=intent)
    assert second.next_action == {"name": "NodeFeature", "args": {"from_set": "S1", "attr": "reference"}}
    third = grounding_planner.plan(None, _frontier(reference_fields=(), reads=_read(["2000"])), semantic_intent=intent)
    assert third.ready and third.next_action["name"] == "MatchFact"
    assert third.next_action["args"]["value"] == "2000"
    assert "deferred_value_paths" not in third.next_action
    assert third.authorization == authorize(third.next_action, _frontier(reference_fields=(), reads=_read(["2000"])))


def test_probe_cannot_attest_project_semantics_for_deferred_attribute_filter():
    intent = SemanticActionIntent("MatchFact", {"from_set": "S0", "scope": "attribute", "key": "target"},
                                  {"args.value": FeatureReference(from_set="S1", attr="reference")})
    descriptor = intent.schema_action()
    probe = _probe(descriptor)
    probe["grounding_action"].pop("deferred_value_paths")
    assert grounding_planner.catalog_prerequisite(probe, intended_action=descriptor) is None


@pytest.mark.parametrize("values", [[], ["2000", "2001"]])
def test_deferred_attribute_matchfact_cardinality_never_falls_back_to_projection(values):
    intent = SemanticActionIntent("MatchFact", {"from_set": "S0", "scope": "attribute", "key": "target"},
                                  {"args.value": FeatureReference(from_set="S1", attr="reference")})
    plan = grounding_planner.plan(None, _frontier(reads=_read(values)), semantic_intent=intent)
    assert not plan.ready and plan.next_action is None and plan.intended_action == {}


def test_invalid_dependency_descriptor_fails_closed_without_a_planner_exception():
    descriptor = {"name": "MatchFact", "args": {"from_set": "S0", "scope": "attribute", "key": "target"},
                  "deferred_value_paths": ["args.key"]}
    plan = grounding_planner.plan(descriptor, _frontier())
    assert plan.reason == "deferred_value_path_not_declared" and plan.next_action is None


@pytest.mark.parametrize("status,expected", [("complete", "incomplete"), ("failed", "failed"), ("incomplete", "incomplete")])
@pytest.mark.parametrize("ids", [("m.unread", "m.read"), ("m.read", "m.unread")])
def test_partially_observed_entity_batch_does_not_repeat_nodefeature(status, expected, ids):
    frontier = _frontier()
    frontier.entities.update({entity_id: {"kind": "observation"} for entity_id in ids})
    frontier.feature_reads["entity:m.read"] = {"reference": _read(["2000"], status=status)}
    intent = FilterIntent(from_set="S0", attr="target", op=">", value_source=FeatureReference(ids=ids, attr="reference"))
    plan = grounding_planner.plan(None, frontier, semantic_intent=intent)
    assert plan.reason == "feature_reference_value_" + expected and plan.next_action is None


def test_generic_literal_uses_same_public_protocol_constant_authority():
    frontier = _frontier(question="After the protocol cutoff?")
    frontier.protocol_constants["cutoff"] = {"kind": "protocol", "value": "2000"}
    intent = SemanticActionIntent("MatchFact", {"from_set": "S0", "scope": "attribute", "key": "target", "value": "2000"},
                                  {"args.value": ProtocolConstant("cutoff", "2000")})
    plan = grounding_planner.plan(None, frontier, semantic_intent=intent)
    assert plan.ready and plan.authorization == authorize(plan.next_action, frontier)


def test_grounding_navigates_class_requirement_introduced_by_public_field_alias():
    field = _alias_surface(entry_id="pred:instance_of", alias="type", capabilities=("filter",), value_types=("entity",))
    catalog = surface("catalog", "classes", capabilities=("class_select",), entries=False, categories=("category",))
    frontier = evidence(field, catalog, question="Which city?")
    action = {"name": "Filter", "args": {"from_set": "S0", "attr": "type", "value": "city"}}
    calls = []
    def navigate(descriptor):
        calls.append(descriptor)
        return {"checked": True, "required": True, "ok": True, "grounding_action": descriptor,
                "next_expand_action": {"name": "Expand", "args": {"catalog_scope": "classes", "category_ids": ["category"]}}}
    plan = grounding_planner.plan(action, frontier, semantic_intent=FilterIntent.from_action(action, value_source=ClassReference("city")),
                                  catalog_navigator=navigate)
    assert plan.next_action["args"]["catalog_scope"] == "classes"
    assert calls[0]["args"]["attr"] == "pred:instance_of" and calls[0]["args"]["value"] == "city"


def _consumed_name_reference(reads):
    target = schema_frontier_observation(surface(field="target", value_types=("string",)))
    frontier = EvidenceFrontierBuilder.from_observation_records(entries=[{
        "shown_sets": {"S0": target, "S1": {"feature_reads": reads}},
    }], question="Which item matches the reference name?")
    intent = FilterIntent(from_set="S0", attr="target", op="==",
                          value_source=FeatureReference(from_set="S1", attr="name"))
    assert "entity_set:S1" not in frontier.schema_frontiers
    return frontier, intent


def test_complete_alias_receipt_remains_usable_after_reference_schema_consumption():
    read = {**_read(["Alice"], datatype="string"), "requested_field": "name"}
    frontier, intent = _consumed_name_reference({"type.object.name": read})
    calls = []
    plan = grounding_planner.plan(None, frontier, semantic_intent=intent, catalog_navigator=lambda action: calls.append(action))
    assert plan.ready and plan.next_action["args"]["value"] == "Alice"
    assert calls == []
    assert tuple(frontier.feature_reads["set:S1"]) == ("type.object.name",)


@pytest.mark.parametrize("status,reason", [("complete", "missing"), ("incomplete", "incomplete"), ("failed", "failed")])
def test_empty_or_failed_alias_receipt_never_reissues_nodefeature_after_consume(status, reason):
    read = {**_read([], status=status, datatype="string"), "requested_field": "name"}
    frontier, intent = _consumed_name_reference({"type.object.name": read})
    calls = []
    plan = grounding_planner.plan(None, frontier, semantic_intent=intent, catalog_navigator=lambda action: calls.append(action))
    assert plan.reason == "feature_reference_value_" + reason
    assert plan.next_action is None and calls == []


def test_ambiguous_receipt_alias_is_a_terminal_result_not_an_unobserved_feature():
    read = {**_read(["Alice"], datatype="string"), "requested_field": "name"}
    frontier, intent = _consumed_name_reference({"type.object.name": read, "person.legal_name": read})
    plan = grounding_planner.plan(None, frontier, semantic_intent=intent)
    assert plan.reason == "feature_reference_value_ambiguous" and plan.next_action is None


def _public_object_filter():
    from tot.protocol.intents import IdentityReference
    action = {"name": "Filter", "args": {"from_set": "S0", "attr": "title", "op": "==",
              "value": "m.private", "value_type": "entity_reference"}}
    intent = FilterIntent.from_action(action, value_source=IdentityReference("m.private"))
    frontier = evidence(surface(field="title", capabilities=("filter", "hop"),
                                direction="forward", value_types=("entity_reference",)))
    return action, intent, frontier


def test_object_reference_reads_only_the_public_field_and_never_its_hidden_target():
    action, intent, frontier = _public_object_filter()
    reads = []
    plan = grounding_planner.plan(action, frontier, semantic_intent=intent,
                                  prerequisite_executed=lambda wire: reads.append(wire) or False)
    assert plan.transition_kind == "value_disclosure" and not plan.ready
    assert plan.next_action == {"name": "ForwardHop", "args": {"from_set": "S0", "rel": "title", "k": 1}}
    assert "m.private" not in str(plan.next_action)
    assert reads == [authorize(plan.next_action, frontier).canonical_action]
    assert not authorize(action, frontier).allowed
    # A changed frontier is not a reason to re-read an exhausted source.
    exhausted = grounding_planner.plan(action, replace(frontier, question="A new visible observation"),
        semantic_intent=intent, prerequisite_executed=lambda _: True)
    assert exhausted.next_action is None and exhausted.reason == "identity_not_visible"


def test_disclosed_object_identity_is_ready_without_another_read():
    action, intent, frontier = _public_object_filter()
    # An individually public ID is sufficient even when its producing set was partial.
    public = replace(frontier, entities={"m.private": {"kind": "observation", "observation_id": "O2",
                     "source_scope_complete": False}})
    def forbidden(_):
        pytest.fail("A public identity must not request another projection")
    plan = grounding_planner.plan(action, public, semantic_intent=intent, prerequisite_executed=forbidden)
    assert plan.ready and plan.next_action == action


@pytest.mark.parametrize("invalid", ["source", "field", "datatype", "no_hop"])
def test_public_object_read_does_not_bypass_source_schema_or_type_validation(invalid):
    from tot.protocol.intents import IdentityReference
    action, intent, frontier = _public_object_filter()
    if invalid == "source":
        intent = replace(intent, value_source=IdentityReference("m.other"))
    elif invalid == "field":
        frontier = evidence(surface(field="unrelated", capabilities=("filter", "hop"),
                                    direction="forward", value_types=("entity_reference",)))
    elif invalid == "datatype":
        action["args"]["value_type"] = "type.int"
        intent = replace(intent, value_type="type.int")
    else:
        frontier = evidence(surface(field="title", capabilities=("filter",), value_types=("entity_reference",)))
    calls = []
    plan = grounding_planner.plan(action, frontier, semantic_intent=intent,
                                  prerequisite_executed=lambda wire: calls.append(wire) or False)
    assert not plan.ready and plan.next_action is None and calls == []
    if invalid == "source":
        assert plan.reason == "identity_reference_value_mismatch"


def test_object_read_execution_history_uses_the_authorized_schema_alias():
    action, intent, frontier = _public_object_filter()
    schema = surface(field="actual.title", capabilities=("filter", "hop"),
                     direction="forward", value_types=("entity_reference",))
    entry = replace(schema.entries[0], aliases=("title",))
    frontier = evidence(replace(schema, entries=(entry,)))
    seen = []
    plan = grounding_planner.plan(action, frontier, semantic_intent=intent,
                                  prerequisite_executed=lambda wire: seen.append(wire) or True)
    assert plan.next_action is None
    assert seen == [{"name": "Hop", "args": {"from_set": "S0", "rel": "actual.title", "k": 1, "reverse": False}}]


def _object_filter_catalog_route():
    action, intent, _ = _public_object_filter()
    frontier = evidence(
        surface(field="title", capabilities=("filter", "hop"), direction="forward", value_types=("entity_reference",)),
        surface(kind="catalog", scope_id="identities", capabilities=("identity_select",),
                categories=("identities.roles",), entries=False),
    )
    expand = {"name": "Expand", "args": {"catalog_scope": "identities", "category_ids": ["identities.roles"]}}
    probe = {"checked": True, "required": True, "ok": True,
             "grounding_action": action, "next_expand_action": expand}
    assert authorize(expand, frontier).allowed
    return action, intent, frontier, expand, probe


@pytest.mark.parametrize("object_read_already_executed", [False, True])
def test_existing_public_catalog_route_precedes_optional_object_read(object_read_already_executed):
    action, intent, frontier, expand, probe = _object_filter_catalog_route()
    history_calls = []
    plan = grounding_planner.plan(action, frontier, semantic_intent=intent, visibility_probe=probe,
        prerequisite_executed=lambda wire: history_calls.append(wire) or object_read_already_executed)
    assert plan.next_action == expand and plan.transition_kind == "schema_disclosure"
    assert plan.source == "schema_navigator" and not history_calls


def test_optional_object_read_is_used_once_only_when_catalog_has_no_legal_route():
    action, intent, frontier = _public_object_filter()
    calls = []
    def unavailable(wire):
        calls.append(deepcopy(wire))
        return {"checked": True, "required": True, "ok": False, "reason": "schema_entry_unreachable"}
    first = grounding_planner.plan(action, frontier, semantic_intent=intent,
                                  catalog_navigator=unavailable, prerequisite_executed=lambda _: False)
    assert first.transition_kind == "value_disclosure" and first.source == "public_object_disclosure"
    assert len(calls) == 1
    after = grounding_planner.plan(action, replace(frontier, question="New observation"), semantic_intent=intent,
                                  catalog_navigator=unavailable, prerequisite_executed=lambda _: True)
    assert after.next_action is None and after.reason == "schema_entry_unreachable" and len(calls) == 2


def test_equivalent_existing_prerequisite_precedes_new_object_fallback_without_losing_proof():
    action, intent, frontier, expand, probe = _object_filter_catalog_route()
    fallback = grounding_planner.plan(action, frontier, semantic_intent=intent, prerequisite_executed=lambda _: False)
    catalog = grounding_planner.plan(action, frontier, semantic_intent=intent, visibility_probe=probe,
                                    prerequisite_executed=lambda _: False)
    assert fallback.source == "public_object_disclosure" and catalog.next_action == expand
    proof = {"kind": "declared_equivalent_public_representation", "reference_action": catalog.intended_action}
    selected = grounding_planner.choose_equivalent([(fallback, {}), (catalog, proof)])
    assert selected.next_action == expand and selected.source_equivalence == proof
    unresolved = grounding_planner.plan(action, frontier, semantic_intent=intent)
    assert not unresolved.ready and not unresolved.prerequisites
    assert grounding_planner.choose_equivalent([(unresolved, {}), (fallback, {})]).source == "public_object_disclosure"



def test_optional_prerequisite_ranking_keeps_ready_declaration_order():
    action, intent, frontier = _public_object_filter()
    public = replace(frontier, entities={"m.private": {"kind": "observation", "observation_id": "O2"}})
    ready = grounding_planner.plan(action, public, semantic_intent=intent)
    first = replace(ready, source="public_object_disclosure")
    selected = grounding_planner.choose_equivalent([(first, {}), (ready, {})])
    assert selected is first
