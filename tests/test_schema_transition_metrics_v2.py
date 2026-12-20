"""Receipt-only provenance and preflight: no backend, LLM, or generation."""
import copy
import json
from dataclasses import replace

import pytest

from tests.test_protocol_grounding import _dynamic, _filter, _frontier, _read
from tests.test_schema_graphagent_v2 import ExplicitSchemaBackend
from tot.protocol.authorization import authorize
from tot.protocol.catalog import SchemaNavigator, SchemaScope
from tot.protocol.evidence import EvidenceFrontier, EvidenceFrontierBuilder, schema_frontier_observation, attest_evidence_frontier
from tot.protocol.grounding import GroundingPlan, grounding_planner
from tot.protocol.intents import FilterIntent, UnsupportedGoldOnly
from tot.protocol.schema_metrics import METRIC_DEFINITIONS, SchemaMetricsCollector, collect_artifacts
from tot.protocol.schema_transitions import (
    build_schema_transition, complete_schema_transition, metadata_digest, semantic_step_key,
)


def _ready(action=None):
    frontier = _frontier()
    action = action or _filter()
    plan = grounding_planner.plan(action, frontier)
    return frontier, plan


def _record(envelope, index=1, qid="episode"):
    return {"qid": qid, "phase": "action", "step_index": index, "meta": {"schema_transition": envelope}}


def test_grounding_plan_carries_stable_real_deferred_intent_and_registry_scopes():
    before = _frontier()
    first = grounding_planner.plan(None, before, semantic_intent=_dynamic())
    after = _frontier(reads=_read([125]))
    second = grounding_planner.plan(None, after, semantic_intent=_dynamic())
    assert first.transition_kind == "value_disclosure" and second.ready
    assert first.to_dict()["semantic_intent_digest"] == second.to_dict()["semantic_intent_digest"]
    assert first.to_dict()["frontier_before_digest"] == before.digest
    assert first.to_dict()["schema_key"] == "reference"
    assert first.to_dict()["source_scope"] == {"kind": "entity_set", "id": "S1"}
    assert [(row["scope_id"], row["entry_id"]) for row in first.to_dict()["schema_requirements"]] == [
        ("S0", "target"), ("S1", "reference"),
    ]
    envelope = build_schema_transition(first, semantic_step_id="compare", frontier_before=attest_evidence_frontier(before))
    assert envelope["semantic_intent"]["value_source"]["kind"] == "feature_reference"
    assert envelope["prerequisite_for"] == "compare"
    assert set(envelope["scoped_schema_digests"]) == {"entity_set:S0", "entity_set:S1"}
    assert envelope["authorization"] is None  # provenance cannot manufacture permission
    finished = complete_schema_transition(envelope, frontier_after=after, success=True,
                                          authorization=authorize(first.next_action, before).to_dict())
    assert finished["frontier_after_digest"] == after.digest
    assert envelope["frontier_after_digest"] is None
    assert "125" not in json.dumps(finished["schema_after"])


def test_envelope_compactness_and_context_identity_are_not_optional():
    frontier, plan = _ready()
    envelope = build_schema_transition(plan, semantic_step_id="filter", frontier_before=frontier)
    assert set(envelope["schema_before"]) == {"entity_set:S0"}
    surface = envelope["schema_before"]["entity_set:S0"]
    assert "bindings" not in surface and "entries" not in surface and "values" not in surface
    assert surface["field_entry_count"] == 1
    assert "entity_set:S1" in envelope["schema_scope_digests_before"]  # digest only
    with pytest.raises(ValueError, match="frontier_mismatch"):
        build_schema_transition(plan, semantic_step_id="filter", frontier_before=_frontier(fields=()))
    tampered = copy.deepcopy(envelope)
    tampered["semantic_step_id"] = "other"
    with pytest.raises(ValueError, match="digest_mismatch"):
        complete_schema_transition(tampered, success=True)


def test_rejected_historical_category_is_recorded_without_weakening_identity():
    frontier, plan = _ready()
    action = {"name": "Expand", "args": {"from_set": "S0", "category_labels": ["missing"]}}
    with pytest.raises(ValueError, match="expand_category_label_not_visible"):
        build_schema_transition(plan, semantic_step_id="step", frontier_before=frontier, action=action)
    envelope = build_schema_transition(plan, semantic_step_id="step", frontier_before=frontier,
                                       action=action, record_rejected_action=True)
    assert envelope["action"] == action and envelope["selected_categories"] == []
    assert envelope["action_resolution"] == {"status": "rejected", "reason": "expand_category_label_not_visible"}
    assert envelope["authorization"] is None and not envelope["matches_planned_action"]
    complete = complete_schema_transition(envelope, success=False, error_code="expand_category_label_not_visible")
    assert complete["success"] is False
    with pytest.raises(ValueError, match="frontier_mismatch"):
        build_schema_transition(plan, semantic_step_id="step", frontier_before=_frontier(fields=()),
                                action=action, record_rejected_action=True)


@pytest.mark.parametrize("action", [
    {"name": "not_an_action", "args": {"from_set": "S0"}},
    {"name": "Compare", "args": {"from_set": "S0", "mode": "same_path", "op": "!=",
        "left_path": ["S0"], "right_path": ["S0", "S0"]}},
])
def test_invalid_source_action_is_a_rejection_receipt_without_executable_authority(action):
    frontier, plan = _ready()
    with pytest.raises(ValueError):
        build_schema_transition(plan, semantic_step_id="step", frontier_before=frontier, action=action)
    envelope = build_schema_transition(plan, semantic_step_id="step", frontier_before=frontier,
        action=action, record_rejected_action=True)
    assert envelope['action'] is None and envelope['rejected_action'] == action
    assert envelope['action_resolution']['status'] == 'rejected'
    assert envelope['authorization'] is None and not envelope['matches_planned_action']
    result = complete_schema_transition(envelope, success=False,
        error_code=envelope['action_resolution']['reason'])
    assert result['success'] is False


@pytest.mark.parametrize("with_unrelated_surface", [False, True])
def test_schema_free_transition_keeps_runtime_identity_without_inventing_schema(with_unrelated_surface):
    taxonomy = ExplicitSchemaBackend().taxonomy
    frontier = _frontier() if with_unrelated_surface else EvidenceFrontier(sets={"S0": {"kind": "observation"}})
    before = frontier.to_dict()
    action = {"name": "Count", "args": {"from_set": "S0"}}
    plan = grounding_planner.plan(action, frontier)
    assert plan.ready
    envelope = build_schema_transition(plan, semantic_step_id="count", frontier_before=frontier, taxonomy=taxonomy)
    assert envelope["taxonomy_digest"] == taxonomy.digest
    assert envelope["taxonomy_digests"] == [taxonomy.digest]
    assert envelope["schema_before"] == envelope["scoped_schema_digests"] == {}
    assert envelope["scoped_schema_digest"] is None
    assert envelope["action"] == action and envelope["authorization"] is None
    assert frontier.to_dict() == before
    completed = complete_schema_transition(envelope, success=True, taxonomy=taxonomy)
    assert completed["taxonomy_digest"] == taxonomy.digest
    changed = replace(taxonomy, provider_id="changed-runtime")
    with pytest.raises(ValueError, match="taxonomy_digest_mismatch"):
        complete_schema_transition(envelope, success=True, taxonomy=changed)


def test_missing_runtime_identity_stays_missing_and_cannot_be_borrowed_from_plan():
    frontier = EvidenceFrontier(sets={"S0": {"kind": "observation"}})
    action = {"name": "Count", "args": {"from_set": "S0"}}
    plan = grounding_planner.plan(action, frontier).to_dict()
    plan["taxonomy_digest"] = "untrusted-plan-digest"
    envelope = build_schema_transition(plan, semantic_step_id="count", frontier_before=frontier)
    assert envelope["taxonomy_digest"] is None and envelope["taxonomy_digests"] == []
    completed = complete_schema_transition(envelope, success=True, taxonomy=ExplicitSchemaBackend().taxonomy)
    assert completed["taxonomy_digest"] is None  # Never rewrite a historical receipt.


def test_runtime_identity_does_not_override_conflicting_required_schema():
    frontier, plan = _ready()
    with pytest.raises(ValueError, match="taxonomy_digest_mismatch"):
        build_schema_transition(plan, semantic_step_id="filter", frontier_before=frontier,
                                taxonomy=ExplicitSchemaBackend().taxonomy)


@pytest.mark.parametrize("uid,expected", [(0, "0"), ("", "step:3"), (None, "step:3"), ("named", "named")])
def test_semantic_step_key_is_shared_and_preserves_zero(uid, expected):
    assert semantic_step_key({"uid": uid}, 3) == expected


def _navigation_records():
    backend = ExplicitSchemaBackend()
    taxonomy = backend.taxonomy
    navigator = SchemaNavigator(taxonomy)
    view = backend.schema_inventory(scope=SchemaScope("entity_set", "S0")).schema_view(taxonomy.digest)
    state = navigator.initial_state(view)
    action = {"name": "Filter", "args": {"from_set": "S0", "attr": "field.f2", "op": ">", "value": 120}}

    def evidence(current):
        observation = schema_frontier_observation(navigator.frontier(view, current))
        return EvidenceFrontierBuilder.from_observation_records(
            entries=[{"observation_id": "O1", "shown_sets": {"S0": observation}}], question="Which exceed 120?")

    rows = []
    for index, category in enumerate(("field.metrics", "field.metrics.p02", "field.metrics.p03"), 1):
        before = evidence(state)
        expand = {"name": "Expand", "args": {"from_set": "S0", "category_ids": [category]}}
        plan = GroundingPlan("prerequisites", "visibility_expand_required", action, authorize(action, before),
                             (expand,), frontier_before_digest=before.digest, schema_frontiers=before.schema_frontiers)
        envelope = build_schema_transition(plan, semantic_step_id="filter", frontier_before=before, taxonomy=taxonomy)
        transition = navigator.apply_expand(view, state, category)
        assert transition.ok
        state = transition.state
        envelope = complete_schema_transition(envelope, frontier_after=evidence(state), success=True, taxonomy=taxonomy)
        rows.append(_record(envelope, index))
    return rows


def test_navigation_metrics_use_actual_category_depth_and_projected_page_session():
    collector = SchemaMetricsCollector()
    for row in _navigation_records():
        collector.add_record(row)
    summary = collector.summary()
    metrics = summary["metrics"]
    assert set(metrics) == set(METRIC_DEFINITIONS) and len(metrics) == 15
    assert metrics["semantic_field_navigation_rate"]["value"] == 1
    assert metrics["direct_field_surface_rate"]["value"] == 0
    assert metrics["average_field_expand_depth"]["value"] == 1
    assert metrics["max_field_expand_depth"]["value"] == 1
    assert metrics["page_browse_rate"]["value"] == 1
    assert metrics["average_pages_browsed"]["value"] == 3
    assert metrics["max_page_chain"]["value"] == 3
    assert metrics["target_set_nodefeature_rate"]["value"] == 0


def test_nf_metrics_do_not_confuse_terminal_projection_and_prerequisites():
    collector = SchemaMetricsCollector()
    frontier, _ = _ready()
    actions = [_filter(), {"name": "OrderBy", "args": {"from_set": "S0", "attr": "target", "dir": "DESC"}}]
    for index, action in enumerate(actions):
        nf = {"name": "NodeFeature", "args": {"from_set": "S0", "attr": "target"}}
        # A deliberately bad emitted prerequisite must be counted, not repaired.
        plan = GroundingPlan("prerequisites", "bad_record", action, authorize(action, frontier), (nf,))
        envelope = build_schema_transition(plan, semantic_step_id=str(index), frontier_before=frontier)
        collector.add_record(_record(complete_schema_transition(envelope, success=True), index))
    plan = grounding_planner.plan({"name": "NodeFeature", "args": {"from_set": "S0", "attr": "target"}}, frontier)
    envelope = build_schema_transition(plan, semantic_step_id="answer", frontier_before=frontier)
    collector.add_record(_record(complete_schema_transition(envelope, success=True), 3))
    summary = collector.summary()["metrics"]
    assert summary["target_set_nodefeature_rate"]["value"] == 1
    assert summary["orderby_nodefeature_rate"]["value"] == 1
    assert summary["feature_reference_rate"]["denominator"] == 3


def test_empty_samples_and_uninstrumented_old_rows_are_not_zero_measurements():
    collector = SchemaMetricsCollector()
    assert all(item["value"] is None for item in collector.summary()["metrics"].values())
    collector.add_record({"qid": "old", "phase": "action", "action_json": _filter()})
    result = collector.summary()
    assert result["coverage"]["action_rows_without_transition"] == 1
    assert result["metrics"]["target_set_nodefeature_rate"]["value"] is None


def test_missing_transition_coverage_separates_terminal_actions_and_diagnostics():
    collector = SchemaMetricsCollector()
    records = [
        {"action_json": {"name": "Finish", "args": {"final answer": "x"}}},
        {"action_json": _filter()},
        {"err_code": "literal_comparison_value_unsupported"},
        {},
        # Old serialized actions are not decoded from prompt-shaped text.
        {"action": '{"name":"Filter"}', "err_code": "unsupported"},
    ]
    for index, record in enumerate(records):
        collector.add_record({"qid": "coverage", "phase": "action", "step_index": index, **record})
    coverage = collector.summary()["coverage"]
    assert coverage["action_rows_without_transition"] == 5
    assert coverage["terminal_action_rows_without_transition"] == 1
    assert coverage["nonterminal_action_rows_without_transition"] == 1
    assert coverage["diagnostic_rows_without_transition"] == 1
    assert coverage["unclassified_action_rows_without_transition"] == 2


def test_nested_warning_without_transition_is_diagnostic_not_executed_action():
    collector = SchemaMetricsCollector()
    collector.add_record({"qid": "warning", "warning_steps": [
        {"phase": "action", "step_kind": "finish", "err_code": "freebase_final_parity_dataset_drift"},
    ]})
    coverage = collector.summary()["coverage"]
    assert coverage["action_rows_without_transition"] == 1
    assert coverage["diagnostic_rows_without_transition"] == 1
    assert coverage.get("terminal_action_rows_without_transition", 0) == 0


def test_invalid_intent_does_not_receive_a_fictional_empty_semantic_digest():
    frontier = _frontier()
    plan = grounding_planner.plan({"name": "MissingAction", "args": {}}, frontier)
    envelope = build_schema_transition(plan, semantic_step_id="invalid", frontier_before=frontier)
    assert envelope["semantic_intent"] is None and envelope["semantic_intent_digest"] is None
    collector = SchemaMetricsCollector()
    collector.add_record(_record(complete_schema_transition(envelope, success=False, error_code=plan.reason)))
    assert collector.summary()["metrics"]["feature_reference_rate"]["denominator"] == 0


def test_failed_inventory_before_transition_still_contributes_measured_latency():
    collector = SchemaMetricsCollector()
    collector.add_record({"qid": "reset_failure", "err_code": "schema_inventory_backend_failed", "schema_inventory_events": [
        {"event_id": "failed1", "elapsed_ms": 5.0, "status": "failed"},
    ]})
    metrics = collector.summary()["metrics"]
    assert metrics["schema_inventory_latency"]["value"] == 5
    assert metrics["schema_inventory_backend_error_rate"]["value"] == 1


def test_artifact_collector_merges_warning_and_filter_stats_shards_once(tmp_path):
    frontier, plan = _ready()
    envelope = build_schema_transition(plan, semantic_step_id="filter", frontier_before=frontier)
    result = complete_schema_transition(envelope, success=True, schema_inventory_events=[
        {"event_id": "read1", "status": "ok", "elapsed_ms": 2.0},
        {"event_id": "read2", "status": "failed", "elapsed_ms": 6.0, "query_digests": ["q"]},
    ])
    row = _record(result)
    (tmp_path / "cwq.jsonl").write_text(json.dumps(row) + "\n")
    (tmp_path / "cwq.shard0.jsonl").write_text(json.dumps(row) + "\n")
    (tmp_path / "warnings.shard0.jsonl").write_text(json.dumps({"qid": "failed", "err_code": "grounding_transition_unresolved:schema_entry_unreachable"}) + "\n")
    (tmp_path / "filter_stats.shard0.jsonl").write_text(json.dumps({"qid": "failed", "exclude_err_codes": ["grounding_transition_unresolved:schema_entry_unreachable"]}) + "\n")
    (tmp_path / "warnings.shard1.jsonl").write_text(json.dumps({"qid": "gold", "err_code": "unsupported_gold_only_value"}) + "\n")
    (tmp_path / "huge.trace.jsonl").write_text("not parsed\n")
    summary = collect_artifacts([tmp_path])
    metrics = summary["metrics"]
    assert summary["coverage"]["episodes"] == 3
    assert summary["coverage"]["transition_rows"] == 1
    assert metrics["schema_entry_unreachable_rate"]["value"] == 1 / 3
    assert metrics["unsupported_gold_only_value_rate"]["value"] == 1 / 3
    assert metrics["schema_inventory_latency"]["value"] == 4
    assert metrics["schema_inventory_backend_error_rate"]["value"] == 0.5


def test_custom_gold_only_reason_keeps_planner_source_through_production_warning_shape():
    from tot.sft.generate_freebase_plan_sft import _build_warning_entry

    frontier = _frontier()
    intent = FilterIntent(from_set="S0", attr="target", op="==", value="1999",
                          value_source=UnsupportedGoldOnly("1999", reason="question_literal_not_visible"))
    plan = grounding_planner.plan(None, frontier, semantic_intent=intent)
    assert plan.reason == "question_literal_not_visible" and plan.source == "unsupported_gold_only_value"
    envelope = build_schema_transition(plan, semantic_step_id="filter", frontier_before=frontier)
    finished = complete_schema_transition(envelope, success=False, error_code=plan.reason)
    assert finished["source"] == "unsupported_gold_only_value"
    assert finished["reason"] == "question_literal_not_visible"
    warning = _build_warning_entry(qid="gold", question="test", warning_events=[{
        "phase": "action", "step_index": 3,
        "err_code": "grounding_transition_unresolved:" + plan.reason,
        "schema_transition": finished,
    }])
    collector = SchemaMetricsCollector()
    collector.add_record(warning)
    metric = collector.summary()["metrics"]["unsupported_gold_only_value_rate"]
    assert metric["numerator"] == metric["denominator"] == 1
    # An ordinary source failure with the same human-facing reason is not gold-only.
    ordinary = {"qid": "ordinary", "err_code": "question_literal_not_visible"}
    collector.add_record(ordinary)
    assert collector.summary()["metrics"]["unsupported_gold_only_value_rate"]["value"] == 0.5
