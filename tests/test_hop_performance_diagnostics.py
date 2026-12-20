"""Hop diagnostics exercise the real action handler with fake graph IO.

No SPARQL endpoint or model is started. Calls/results/state must be identical
with diagnostics on and off, including the intentionally unoptimized fallback.
Authorization and optional presentation are isolated from these measurements.
"""
from __future__ import annotations

import copy
from contextlib import nullcontext

import pytest

from tot.agent.GraphAgent import GraphAgent
from tot.agent.backend_query_observer import BackendQueryObserver
from tot.utils.profile_trace import NullProfileWriter


REL = "test.node.link"


class Writer:
    def __init__(self):
        self.events = []

    def enabled(self, level="basic"):
        return True

    def emit(self, event, *, level="basic", **payload):
        self.events.append({"event": event, **copy.deepcopy(payload)})


class Graph:
    def __init__(self, *, batch_status="ok", reason="", fail_hydration=False):
        self.calls = []
        self.batch_status = batch_status
        self.reason = reason
        self.fail_hydration = fail_hydration
        self.graph_index = self

    def _read(self, operation, value):
        self.calls.append((operation, copy.deepcopy(value)))
        observer = getattr(self, "_query_observer", None)
        with observer.query("SELECT ?x WHERE { ?x ?p ?o }", "fake") if observer else nullcontext():
            if operation == "node" and self.fail_hydration:
                raise RuntimeError("private SQL must not enter the summary")

    def materialize_backend_expr(self, expr, sample_limit):
        self._read("materialize", (expr, sample_limit))
        return {"status": self.batch_status, "reason": self.reason,
                "members": ["m.b", "m.a", "m.b"] if self.batch_status == "ok" else [],
                "members_limited": False}

    def hop_k(self, ids, rel, k=1, reverse=False):
        self._read("hop", (ids, rel, k, reverse))
        return {"m.a", "m.shared"} if ids == ["m.src1"] else {"m.b", "m.shared"}

    def get(self, node, default=None):
        self._read("node", node)
        return {"features": {"name": node}}

    def get_type(self, node):
        self._read("type", node)
        return ["test.node"]

    def list_relations(self, node):
        self._read("relations", node)
        return [REL]

    def list_features(self, node):
        self._read("features", node)
        return ["name"]


def _fixture(*, enabled=True, batch_status="ok", reason="", complete=True,
             fail_hydration=False, strict=False):
    graph = Graph(batch_status=batch_status, reason=reason, fail_hydration=fail_hydration)
    agent = GraphAgent.__new__(GraphAgent)
    agent.gfunc = graph
    agent.oracle_plan_runtime = False
    agent.union_window = 3
    agent.root_state_tpl = {"retrieved": {}, "last_relations": [], "last_features": [],
                            "allow_multi_src": False, "retrieved_nodes": [],
                            "retr_phase": "INIT", "retr_after_hop": False,
                            "last_valid_obs": ""}
    agent.allowed_relations = {REL}
    agent.reverse_map = {}
    agent.type_constraints = {}
    agent.undirected_relations = set()
    agent.auto_reverse_enabled = False
    agent._nodetype_keywords = set()
    GraphAgent._init_state(agent)
    agent.oracle_plan_runtime = False
    agent.enforce_finish_only = False
    agent._qid = "diagnostic-fixture"
    agent._profile_writer = Writer() if enabled else NullProfileWriter()
    agent.set_id_hybrid = True
    agent.set_id_remap = False
    agent.set_op_detail_limit = 1
    agent.g_evidence = {}
    agent.detector = None
    agent.stage_mgr = None
    agent.relation_filter = None
    agent._check_relation_filter_miss = lambda *a, **kw: None
    agent._strict_hop_direction_enabled = lambda: strict
    agent._should_estimate_set_detail_gate = lambda *a: False
    agent._last_large_set_gate = lambda state: (state.get("last_set_id"), {}, "pending_decision")
    agent._compose_observation = lambda state, **kw: repr(state["sets_meta"][state["last_set_id"]]["members"])
    agent._validate = lambda name, args, state: (True, "", {"ok_ids": ["m.src1", "m.src2"], "bad_ids": []})
    agent._last_action_grounding = {}
    agent.check_action_grounding = lambda *a, **kw: (True, "")

    def persist(state, patch):
        state["sets_meta"]["Sresult"] = copy.deepcopy(patch)
        state["last_set_id"] = "Sresult"

    agent._persist_auto_set_meta = persist
    state = copy.deepcopy(agent.root_state_tpl)
    state["sets_meta"] = {"Ssource": {"members": ["m.src1", "m.src2"], "size": 2,
                           "exact_size": 2 if complete else None,
                           "members_limited": not complete,
                           "backend_expr": {"op": "class", "type": "test.node"}}}
    events = []
    if enabled:
        graph._query_observer = BackendQueryObserver(lambda item: events.append(copy.deepcopy(item)))
    return agent, state, graph, events


def _run(agent, state):
    return agent._exec_single({"name": "ReverseHop", "args": {
        "from_set": "Ssource", "rel": REL, "k": 1}}, state)


def _summary(agent):
    summaries = [event for event in agent._profile_writer.events if event["event"] == "hop.summary"]
    assert len(summaries) == 1
    return summaries[0]


@pytest.mark.parametrize("batch_status", ["ok", "unsupported", "failed", "empty"])
def test_diagnostics_preserve_hop_calls_results_and_state(batch_status):
    on, state_on, graph_on, _ = _fixture(batch_status=batch_status, reason="backend_unavailable")
    off, state_off, graph_off, _ = _fixture(enabled=False, batch_status=batch_status, reason="backend_unavailable")
    assert _run(on, state_on) == _run(off, state_off)
    assert graph_on.calls == graph_off.calls
    assert state_on == state_off
    assert on.g_evidence == off.g_evidence
    assert {event["event"] for event in on._profile_writer.events} == {"hop.summary", "runtime.aggregate"}
    assert len(on._profile_writer.events) == 2


def test_success_counts_bounded_hydration_and_query_phase():
    agent, state, graph, events = _fixture()
    _run(agent, state)
    summary = _summary(agent)
    assert summary["batch_status"] == "ok"
    assert summary["fallback_sources_attempted"] == 0
    assert summary["raw_result_count"] == 3
    assert summary["result_count"] == summary["unique_count"] == 2
    assert summary["hydration_candidates"] == 2
    assert summary["hydration_attempted"] == summary["hydration_completed"] == 1
    assert summary["hydration_repeated"] == 0
    assert summary["logical_query_calls"] == len(graph.calls)
    assert summary["phases"]["batch_materialize"]["logical_query_calls"] == 1
    assert any(event.get("performance_phase") == "hop.batch_materialize" and
               event.get("query_state") == "running" for event in events)
    assert any(event.get("performance_phase") == "hop.batch_hydration" and
               event.get("performance_counters", {}).get("hydration_attempted") == 1 for event in events)


def test_fallback_keeps_duplicate_hydration_but_measures_it_without_per_node_phase_writes():
    agent, state, graph, events = _fixture(batch_status="unsupported", reason="unsupported_expression")
    _run(agent, state)
    summary = _summary(agent)
    assert summary["batch_reason_code"] == "unsupported_expression"
    assert summary["source_count"] == summary["fallback_source_count"] == 2
    assert summary["fallback_sources_attempted"] == 2
    assert summary["result_count"] == 4 and summary["unique_count"] == 3
    assert summary["duplicate_result_count"] == 1
    assert summary["hydration_attempted"] == summary["hydration_completed"] == 4
    assert summary["hydration_repeated"] == 1
    assert graph.calls.count(("node", "m.shared")) == 2
    assert not any(event.get("performance_phase") == "hop.hydration" for event in events)
    assert any(event.get("performance_phase") == "hop.fallback" and
               event.get("performance_counters", {}).get("hydration_active") == 1 and
               event.get("query_state") == "running" for event in events)


def test_failed_partial_source_retains_error_and_emits_summary_without_sql():
    agent, state, _, _ = _fixture(batch_status="failed", complete=False,
                                  reason="SELECT private_value WHERE { secret }")
    result = _run(agent, state)
    assert "hop_backend_failed" in result[0]
    summary = _summary(agent)
    assert summary["status"] == "failed"
    assert summary["batch_reason_code"] == "backend_error"
    assert "private_value" not in repr(summary)
    assert "secret" not in repr(summary)


def test_incomplete_bounded_hop_rejects_partial_fallback_without_crashing():
    agent, state, _, _ = _fixture(batch_status="incomplete", complete=False,
                                  reason="candidate_materialization_budget_exceeded")
    result = _run(agent, state)
    assert "hop_backend_failed" in result[0]
    assert "candidate_materialization_budget_exceeded" in result[0]
    assert "Sresult" not in state["sets_meta"]
    assert _summary(agent)["status"] == "failed"


def test_hydration_exception_is_not_swallowed_and_reports_partial_counts():
    agent, state, _, events = _fixture(fail_hydration=True)
    with pytest.raises(RuntimeError, match="private SQL"):
        _run(agent, state)
    summary = _summary(agent)
    assert summary["status"] == "exception"
    assert summary["exception_type"] == "RuntimeError"
    assert summary["hydration_attempted"] == 1 and summary["hydration_completed"] == 0
    assert summary["phases"]["hydration"]["failures"] == 1
    assert "private SQL" not in repr(summary)
    assert any(event.get("performance_counters", {}).get("hydration_active") == 1 and
               event.get("query_state") == "failed" for event in events)


def test_strict_batch_keeps_zero_hydration():
    agent, state, graph, _ = _fixture(strict=True)
    _run(agent, state)
    assert _summary(agent)["hydration_attempted"] == 0
    assert [operation for operation, _ in graph.calls] == ["materialize"]


@pytest.mark.parametrize("failure", ["enabled", "emit"])
def test_profile_writer_failures_do_not_change_calls_or_results(failure):
    agent, state, graph, _ = _fixture(enabled=False)
    baseline, baseline_state, baseline_graph, _ = _fixture(enabled=False)

    class BrokenWriter(Writer):
        def enabled(self, level="basic"):
            if failure == "enabled":
                raise RuntimeError("writer unavailable")
            return True

        def emit(self, *args, **kwargs):
            raise RuntimeError("writer unavailable")

    agent._profile_writer = BrokenWriter()
    assert _run(agent, state) == _run(baseline, baseline_state)
    assert graph.calls == baseline_graph.calls
    assert state == baseline_state


def test_action_query_counts_are_deltas_not_prior_worker_queries():
    agent, state, graph, _ = _fixture()
    with graph._query_observer.query("SELECT ?old WHERE { ?old ?p ?o }", "fake"):
        pass
    _run(agent, state)
    summary = _summary(agent)
    assert summary["logical_query_calls"] == len(graph.calls)
    assert summary["observed_query_calls"] == len(graph.calls)
    assert graph._query_observer.performance_snapshot()["logical_query_calls"] == len(graph.calls) + 1


@pytest.mark.parametrize("status,reason,status_code,reason_kind,fallback_code", [
    ("failed", "HYT00 query timed out: SELECT private_value", 3, 1, 1),
    ("unsupported", "unsupported_expression", 4, 2, 2),
    ("failed", "SELECT private_value WHERE { secret }", 3, 3, 1),
])
def test_fallback_heartbeat_retains_completed_batch_without_final_summary(
        status, reason, status_code, reason_kind, fallback_code):
    agent, state, graph, events = _fixture(batch_status=status, reason=reason)
    observed_before_return = []

    def read_and_interrupt(ids, rel, k=1, reverse=False):
        graph._read("hop", (ids, rel, k, reverse))
        observed_before_return.extend(copy.deepcopy(events))
        # At this point no final Hop summary exists; the saved heartbeat must
        # suffice even if the worker is killed instead of returning normally.
        assert not any(event["event"] == "hop.summary" for event in agent._profile_writer.events)
        raise RuntimeError("interrupt fallback after first source")

    graph.hop_k = read_and_interrupt
    with pytest.raises(RuntimeError, match="interrupt fallback"):
        _run(agent, state)
    running = [event for event in observed_before_return
               if event.get("performance_phase") == "hop.fallback" and event.get("query_state") == "running"]
    assert running
    counters = running[-1]["performance_counters"]
    assert len(counters) <= 32
    assert all(type(value) in (int, float) for value in counters.values())
    assert counters["batch_materialize_duration_ms"] > 0
    assert counters["batch_materialize_observed_query_calls"] == 1
    assert counters["batch_materialize_logical_query_calls"] == 1
    assert counters["batch_materialize_query_elapsed_ms"] >= 0
    assert counters["batch_materialize_audit_write_ms"] >= 0
    assert counters["batch_status_code"] == status_code
    assert counters["batch_reason_kind"] == reason_kind
    assert counters["fallback_reason_code"] == fallback_code
    assert "private_value" not in repr(counters) and "secret" not in repr(counters)


def _object_disclosure_agent(*, outcome="visible", remap=False):
    from tot.agent.stage_detector import StageDetectorSteps
    from tot.protocol.intents import IdentityReference
    from tot.protocol.evidence import ObservationRecord, schema_frontier_observation
    from tot.protocol.prompt_contract import ObservationPresentationPolicy
    from tot.runtime_starting_points import StartingPointPolicy
    from tests.test_schema_evidence_v2 import surface

    agent, state, graph, _ = _fixture(enabled=False)
    source = "I0" if remap else "S0"
    state["sets_meta"] = {source: {"members": ["m.src1", "m.src2"], "exact_size": 2,
        "size": 2, "members_limited": False, "handle_kind": "entity_set",
        "backend_expr": {"op": "ids", "ids": ["m.src1", "m.src2"]}}}
    if remap:
        state.update(set_display_to_internal={"S0": source}, set_internal_to_display={source: "S0"})
    agent.set_id_remap = remap
    schema = surface(scope_id="S0", field=REL, capabilities=("filter", "hop"),
                     direction="forward", value_types=("entity_reference",))
    entry = ObservationRecord(1, "O1", "{}", "Public object field", shown_sets={
        "S0": schema_frontier_observation(schema)}).to_dict()
    agent._obs_entries = [entry]; agent._obs_by_step = {1: entry["text"]}
    agent.question = "Which source has the requested role?"
    agent.resource_reference_mode = "id"
    agent.starting_point_policy = StartingPointPolicy(name="retrieve_tree")
    agent._current_state_for_evidence = lambda: state
    agent._last_large_set_gate = lambda _: (None, None, None)
    agent._persist_auto_set_meta = GraphAgent._persist_auto_set_meta.__get__(agent)
    agent._compose_observation = GraphAgent._compose_observation.__get__(agent)
    agent._schema_surfaces_for_set = lambda *args: []
    agent.observation_presentation = ObservationPresentationPolicy(
        requested="compact_v1", effective="compact_v1", member_max_chars=1 if outcome == "hidden" else 12000)
    agent.set_op_detail_limit = 40
    step = {"uid": "original_filter", "kind": "filter", "produces": "PlanResult", "requires": ["S0"],
            "filter": {"from_set": "S0", "attr": REL, "op": "==", "value": "m.a", "value_type": "entity_reference",
                       "value_source": IdentityReference("m.a").to_dict()}}
    agent.plan_linear = [step]; agent.detector = StageDetectorSteps(agent.plan_linear); agent.detector.agent = agent
    agent._plan_step_idx_runtime = 0; agent._plan_step_to_exec_step = {}; agent.oracle_plan_runtime = True
    if outcome == "failed":
        state["sets_meta"][source].update(members_limited=True, exact_size=3, size=3,
            backend_expr={"op": "class", "type": "test.node"})
    if outcome != "visible":
        def materialize(expr, sample_limit):
            graph._read("materialize", (expr, sample_limit))
            return {"status": "failed" if outcome == "failed" else "ok", "reason": "test_failure" if outcome == "failed" else "",
                    "members": [] if outcome in {"empty", "failed"} else ["m.b"],
                    "members_limited": outcome == "partial"}
        graph.materialize_backend_expr = materialize
        if outcome == "failed":
            graph.hop_k = lambda *args, **kwargs: set()
    return agent, state, graph, step, source


@pytest.mark.parametrize("remap", [False, True])
@pytest.mark.parametrize("outcome", ["visible", "empty", "hidden", "partial", "not_found", "failed"])
def test_object_disclosure_uses_actual_hop_publication_and_dedupe_without_binding_filter(remap, outcome):
    from tot.protocol.authorization import authorize
    from tests.test_schema_graphagent_v2 import _commit_observation

    agent, state, graph, step, source = _object_disclosure_agent(outcome=outcome, remap=remap)
    original = copy.deepcopy(state["sets_meta"][source]); original_step = copy.deepcopy(step)
    plan = agent.plan_next_transition(step, state)
    assert plan.transition_kind == "value_disclosure"
    assert plan.next_action == {"name": "ForwardHop", "args": {"from_set": "S0", "rel": REL, "k": 1}}
    text = agent._exec_single(plan.next_action, state)[0]
    _commit_observation(agent, state, text, plan.next_action)
    assert state["sets_meta"][source] == original and step == original_step
    assert not agent.detector._is_step_done(step, state)
    assert step["uid"] not in agent.detector._done_uids and step["produces"] not in state["sets_meta"]
    assert all(meta.get("by_step") != step["uid"] for meta in state["sets_meta"].values())
    calls_before = len(graph.calls)
    if outcome == "failed":
        assert state["last_err_code"]  # Existing SFT error gate terminates; no failed-action ledger is added.
        return
    after = agent.plan_next_transition(step, state)
    assert len(graph.calls) == calls_before
    if outcome == "visible":
        assert after.ready and after.next_action["args"]["value"] == "m.a"
        assert authorize(after.next_action, agent._build_evidence_frontier(phase="action", st=state)).allowed
    else:
        assert "m.a" not in agent._build_evidence_frontier(phase="action", st=state).entities
        assert after.next_action is None and after.reason == "schema_backend_unsupported:Graph"
