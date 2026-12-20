from types import SimpleNamespace

import pytest

from tot.agent.GraphAgent import GraphAgent
from tot.agent.analytics import StageAnalytics
from tot.protocol.trace_contract import (
    ORACLE_ANNOTATION_SCHEMA_VERSION,
    RUNTIME_DECISION_SCHEMA_VERSION,
    RUNTIME_TRACE_SCHEMA_VERSION,
    OracleAnnotation,
    RuntimeDecisionSnapshot,
    assert_runtime_payload_oracle_free,
    oracle_leak_paths,
)


def test_runtime_decision_snapshot_contains_only_runtime_authority() -> None:
    snapshot = RuntimeDecisionSnapshot(
        phase="action",
        state_refs={"last_set_id": "S1"},
        frontier={"set_handles": ["S0", "S1"]},
        frontier_digest="abc",
        stage_timeline_idx=3,
        action_counter_before=4,
    ).to_dict()

    assert snapshot["schema_version"] == RUNTIME_DECISION_SCHEMA_VERSION
    assert snapshot["executable_frontier_digest"] == "abc"
    assert oracle_leak_paths(snapshot) == ()


def test_oracle_annotation_has_a_separate_schema() -> None:
    payload = OracleAnnotation(
        qid="q1",
        question="question",
        planner_source="freebase_sql2linear",
        compiler_status="executable",
        runtime_plan_status="executable",
        plan_linear=({"kind": "hop"},),
    ).to_dict()

    assert payload["schema_version"] == ORACLE_ANNOTATION_SCHEMA_VERSION
    assert payload["plan_linear"] == [{"kind": "hop"}]
    assert oracle_leak_paths(payload)


def test_runtime_contract_rejects_nested_oracle_fields() -> None:
    payload = {
        "llm_events": [
            {
                "decision_snapshot": {
                    "plan_action": {"action": {"name": "Finish"}}
                }
            }
        ]
    }

    with pytest.raises(ValueError, match="runtime_trace_contains_oracle_annotation"):
        assert_runtime_payload_oracle_free(payload)


def test_online_trace_meta_never_calls_oracle_cursor() -> None:
    agent = GraphAgent.__new__(GraphAgent)
    agent.oracle_plan_runtime = False
    agent._step_no = 2
    agent.analytics = SimpleNamespace(action_counter=1)
    agent._trace_flag_enabled = lambda *_args, **_kwargs: True
    agent._build_runtime_decision_snapshot = lambda **_kwargs: {
        "schema_version": RUNTIME_DECISION_SCHEMA_VERSION,
    }
    agent._oracle_step_and_index = lambda _state: (_ for _ in ()).throw(
        AssertionError("online path touched oracle cursor")
    )

    meta = agent._build_llm_trace_meta_for_action(
        phase="action",
        state={},
        stage_before=None,
    )

    assert meta["decision_snapshot"]["schema_version"] == RUNTIME_DECISION_SCHEMA_VERSION
    assert oracle_leak_paths(meta) == ()


def test_finish_probe_never_falls_back_to_dataset_answer() -> None:
    agent = GraphAgent.__new__(GraphAgent)
    agent.answer = ""
    agent.key = ["secret gold answer"]

    probe = agent._trace_finish_probe(plan_complete=True)

    assert probe["source"] == "empty"
    assert probe["answer_candidates"] == []


def _analytics_agent() -> SimpleNamespace:
    return SimpleNamespace(
        oracle_plan_runtime=False,
        _qid="q1",
        question="question",
        finished=False,
        stopped=False,
        terminal_outcome=None,
        _obs_entries=[],
        _pinned_steps={},
        _pinned_order=[],
        _compressed_map={},
    )


def test_online_trace_export_is_versioned_and_oracle_free() -> None:
    analytics = StageAnalytics(_analytics_agent())
    analytics.llm_events = [
        {
            "phase": "action",
            "decision_snapshot": {
                "schema_version": RUNTIME_DECISION_SCHEMA_VERSION,
                "state_refs": {},
            },
        }
    ]

    trace = analytics.export_trace(retention_summary={})

    assert trace["schema_version"] == RUNTIME_TRACE_SCHEMA_VERSION
    assert oracle_leak_paths(trace) == ()
    assert "compiler_status" not in trace["summary"]


def test_online_trace_export_fails_closed_on_oracle_metadata() -> None:
    analytics = StageAnalytics(_analytics_agent())
    analytics.llm_events = [
        {
            "phase": "action",
            "oracle_expected_action": {"name": "Finish", "args": {}},
        }
    ]

    with pytest.raises(ValueError, match="runtime_trace_contains_oracle_annotation"):
        analytics.export_trace(retention_summary={})
