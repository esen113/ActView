from types import SimpleNamespace

import pytest

from tot.planner.plan_adapters import (
    PlanSourceError,
    compile_plan,
    compile_profile_plan,
    plan_adapter_registry,
)
from tot.planner.plan_actions import (
    PlanExecutionView,
    plan_action_adapter,
    plan_bucket_ids_for_large_set,
    plan_set_view_mode,
    plan_step_set_references,
)
from tot.env.graph_agent_env import GraphAgentEnv
from tot.protocol.planning import plan_bundle_from_pipeline
from tot.protocol.profiles import profile_registry
from tot.protocol.intents import FeatureReference


def test_plan_bundle_fails_closed_on_incomplete_coverage():
    output = SimpleNamespace(
        status="executable",
        stage_linear_steps=[{"uid": "p0"}],
        validation_issues=[],
        constraint_records=[{"id": "f0"}],
        constraint_coverage=0.5,
        source_clause_records=[],
        source_coverage=1.0,
    )

    bundle = plan_bundle_from_pipeline(output, planner_source="freebase_sql2linear")

    assert bundle.linear == ()
    assert bundle.runtime_plan_status == "invalid_plan"
    assert bundle.plan_validation_issues == (
        {"kind": "incomplete_constraint_coverage", "constraint_coverage": 0.5},
    )


def test_plan_bundle_digest_is_stable_and_serialisable():
    output = SimpleNamespace(
        status="executable",
        stage_linear_steps=[{"uid": "p0"}],
        validation_issues=[],
        constraint_records=[],
        constraint_coverage=1.0,
        source_clause_records=[],
        source_coverage=1.0,
        plan_text="plan",
        L2_native_plan_text="native",
    )
    left = plan_bundle_from_pipeline(output, planner_source="kqapro_kopl")
    right = plan_bundle_from_pipeline(output, planner_source="kqapro_kopl")

    assert left.executable is True
    assert left.digest() == right.digest()
    assert left.to_dict()["linear"] == [{"uid": "p0"}]


def test_production_plan_adapter_registry_is_explicit():
    assert plan_adapter_registry.keys() == (
        "freebase_sql2linear",
        "grailqa_graph_query",
        "kqapro_kopl",
        "wikidata_sql2linear",
    )


def test_grail_adapter_preserves_public_bundle_extensions():
    pipeline = SimpleNamespace(
        status="executable",
        stage_linear_steps=[{"uid": "g0", "kind": "classset"}],
        validation_issues=[],
        constraint_records=[],
        constraint_coverage=1.0,
        source_clause_records=[],
        source_coverage=1.0,
        plan_text="S0 = ClassSet(type.test)",
        L2_native_plan_text="(JOIN ...)",
    )
    raw_bundle = {
        "linear": pipeline.stage_linear_steps,
        "resolved_entities": {"Test": "m.test"},
        "subgraph": {"classes": [{"type": "type.test"}]},
        "planner_source": "grailqa_graph_query",
    }

    bundle, returned_pipeline = compile_plan(
        "grailqa_graph_query",
        compiler=lambda **_kwargs: (raw_bundle, pipeline),
        raw={},
        question="q",
        qid="qid",
    )

    assert returned_pipeline is pipeline
    assert bundle.resolved_entities == {"Test": "m.test"}
    assert bundle.to_dict()["subgraph"] == raw_bundle["subgraph"]
    assert bundle.linear == ({"uid": "g0", "kind": "classset"},)


def test_plan_adapter_never_falls_back_after_compiler_failure():
    def fail(**_kwargs):
        raise RuntimeError("declared compiler failed")

    with pytest.raises(RuntimeError, match="declared compiler failed"):
        compile_plan(
            "grailqa_graph_query",
            compiler=fail,
            raw={},
            question="q",
            qid="qid",
        )


def test_profile_plan_adapter_does_not_fallback_to_another_source():
    profile = profile_registry.resolve("GrailQA", backend="freebase_sparql")
    calls = []

    def fail(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("graph query failed")

    with pytest.raises(RuntimeError, match="graph query failed"):
        compile_profile_plan(
            profile,
            raw={
                "graph_query": {"nodes": [], "edges": []},
                "sparql": "SELECT ?x WHERE { ?x ?p ?o }",
            },
            question="q",
            qid="qid",
            compiler=fail,
        )
    assert len(calls) == 1
    assert "raw" in calls[0]
    assert "sparql" not in calls[0]


def test_profile_plan_adapter_fails_closed_when_declared_source_is_missing():
    profile = profile_registry.resolve("KQAPro", backend="kqapro")
    with pytest.raises(PlanSourceError, match="missing_planner_source:program"):
        compile_profile_plan(
            profile,
            raw={"sparql": "SELECT ?x WHERE { ?x ?p ?o }"},
            question="q",
            qid="qid",
        )


def test_kqapro_profile_adapter_preserves_complete_compiler_plan():
    raw = {
        "question": "Which cities are named Paris?",
        "program": [
            {"function": "FindAll", "inputs": [], "dependencies": []},
            {
                "function": "FilterStr",
                "inputs": ["name", "Paris"],
                "dependencies": [0],
            },
            {"function": "What", "inputs": [], "dependencies": [1]},
        ],
    }
    profile = profile_registry.resolve("KQAPro", backend="kqapro")

    bundle, output = compile_profile_plan(
        profile,
        raw=raw,
        question=raw["question"],
        qid="kqapro-contract",
    )

    assert output.status == "executable"
    assert bundle.executable is True
    assert bundle.constraint_coverage == 1.0
    assert bundle.source_coverage == 1.0
    assert bundle.linear


def test_webqsp_topic_anchor_fallback_is_explicit_and_provenanced():
    profile = profile_registry.resolve("WebQSP", backend="freebase_sparql")
    pipeline = SimpleNamespace(
        status="unsupported",
        stage_linear_steps=[],
        validation_issues=[{"kind": "unsupported_filter"}],
        constraint_records=[],
        constraint_coverage=0.0,
        source_clause_records=[],
        source_coverage=1.0,
    )
    bundle, _ = compile_profile_plan(
        profile,
        raw={
            "sparql": "SELECT ?x WHERE { ?x ?p ?o }",
            "topic_entity_mid": "m.topic",
            "topic_entity_name": "Topic",
            "parse_provenance": {"parse_index": 2},
        },
        question="q",
        qid="qid",
        compiler=lambda **_kwargs: pipeline,
    )

    payload = bundle.to_dict()
    assert bundle.runtime_plan_status == "topic_anchor_fallback"
    assert payload["linear"][0]["retrieve"]["anchor_id"] == "m.topic"
    assert payload["fallback_provenance"]["source"] == "official_webqsp_topic_entity"


def test_graph_agent_env_enables_declared_grailqa_adapter():
    agent = SimpleNamespace(
        args=SimpleNamespace(kg_backend="freebase_sparql", dataset="GrailQA"),
        protocol_profile=None,
        retriever=None,
    )

    env = GraphAgentEnv(agent, dataset=[], dataset_name="GrailQA")

    assert env.protocol_profile.key == "grailqa"
    assert env._planner_enabled is True
    assert env.protocol_profile.plan_adapter in plan_adapter_registry.keys()
    assert env._plan_compiler_override is None


def test_plan_action_adapter_keeps_wire_action_free_of_presentation_metadata():
    materialized = plan_action_adapter.materialize(
        {
            "kind": "retrieve",
            "produces": "P0",
            "retrieve": {"anchor_id": "m.anchor"},
        },
        PlanExecutionView(label_for=lambda _value: "Readable Anchor"),
    )

    assert materialized is not None
    assert materialized.planner_action["_display_keyword"] == "Readable Anchor"
    assert materialized.wire_action == {
        "name": "RetrieveNode",
        "args": {"keyword": "m.anchor"},
    }


def test_plan_action_adapter_defers_feature_reference_to_shared_grounding():
    materialized = plan_action_adapter.materialize(
        {
            "kind": "filter",
            "produces": "P2",
            "requires": ["P1", "P0"],
            "filter": {
                "from_set": "P1",
                "attr": "test.start",
                "op": "<",
                "value_source": FeatureReference(from_set="P0", attr="test.start").to_dict(),
            },
        },
        PlanExecutionView(
            resolve_ref=lambda value: {"P0": "S0", "P1": "S1"}.get(value, value),
            resolve_member_ref=lambda value: {"P0": "S0", "P1": "S1"}.get(value, value),
            display_set=lambda value: value,
        ),
    )

    assert materialized is not None
    assert materialized.planner_action is None
    assert materialized.semantic_intent.deferred
    assert materialized.semantic_intent.value_source.from_set == "S0"
    with pytest.raises(ValueError, match="materialization_deferred"):
        materialized.wire_action
    assert materialized.semantic_intent.materialize("1939-09-01-08:00") == {
        "name": "Filter",
        "args": {
            "from_set": "S1",
            "attr": "test.start",
            "op": "<",
            "value": "1939-09-01-08:00",
        },
    }


def test_plan_step_reference_extraction_covers_count_and_typed_actions():
    assert plan_step_set_references(
        {"kind": "count", "count": {"from_set": "S4"}}
    ) == ("count", ["S4"])
    kind, refs = plan_step_set_references(
        {
            "kind": "compare",
            "compare": {"left_set": "S1", "right_set": "S2", "op": ">"},
        }
    )
    assert kind == "compare"
    assert refs == ["S1", "S2"]


def test_plan_large_set_decision_has_one_shared_owner():
    steps = [
        {"kind": "hop", "produces": "S1", "hop": {"bind_from": "S0", "rel": "r"}},
        {"kind": "count", "count": {"from_set": "S1"}},
    ]
    buckets = [{"bucket_id": "b0"}, {"bucket_id": "b1"}]

    assert plan_set_view_mode(steps, 0, "S1") == "compress"
    assert plan_bucket_ids_for_large_set(steps, 0, "S1", buckets) == []
