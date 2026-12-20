import hashlib
import json
import os
import subprocess
import sys

import pytest

from tot.agent.backend_query_observer import (
    BackendQueryObserver, observe_backend_expression, observe_backend_query,
)
from tot.sft import generate_freebase_plan_sft as generator


def _observer(tmp_path):
    path = tmp_path / "worker.heartbeat.json"
    generator._atomic_write_json(path, {"status": "running", "qid": "test-qid", "pid": os.getpid()})
    return path, BackendQueryObserver(lambda event: generator._persist_backend_query_heartbeat(path, event))


def test_query_receipt_is_persisted_before_transport_and_keeps_no_sql(tmp_path):
    path, observer = _observer(tmp_path)
    action = {"name": "Filter", "args": {"from_set": "S0", "attr": "mass", "op": ">", "value": 10}}
    expression = {"op": "class", "type": "body"}
    observer.begin_action(action, index=3, source_expressions={"S0": expression})
    query = "PREFIX fb: <http://rdf.freebase.com/ns/>\nSELECT ?x WHERE {?x fb:mass ?v}"
    with observer.expression(expression, "materialize"), observer.query(query, "odbc"):
        receipt = json.loads(path.read_text())
        assert receipt["query_state"] == "running"
        assert receipt["current_action"] == action
        assert receipt["query_type"] == "select"
        assert receipt["query_digest"] == hashlib.sha256(query.encode()).hexdigest()
        assert receipt["backend_expression_digest"]
        assert "SELECT" not in path.read_text()
    assert json.loads(path.read_text())["query_state"] == "completed"
    observer.begin_action({"name": "Finish", "args": {"final answer": "test"}}, index=4)
    receipt = json.loads(path.read_text())
    assert receipt["query_digest"] is None
    assert "query_elapsed_ms" not in receipt


def test_transport_decorators_do_not_change_results_and_inventory_has_one_receipt(tmp_path):
    path, observer = _observer(tmp_path)

    class Backend:
        _query_observer = observer

        @observe_backend_query("test")
        def query(self, text):
            assert json.loads(path.read_text())["query_state"] == "running"
            return [("field",)]

        @observe_backend_expression("schema_inventory")
        def inventory(self, expr):
            rows = self.query("SELECT ?p WHERE { ?x ?p ?o }")
            return {"status": "ok", "rows": rows, "query_digests": ["test-digest"]}

    result = Backend().inventory({"op": "ids", "ids": ["m.test"]})
    assert result["rows"] == [("field",)]
    assert len(observer.inventory_events) == 1
    assert observer.inventory_events[0]["status"] == "ok"
    assert observer.inventory_events[0]["elapsed_ms"] >= 0
    assert json.loads(path.read_text())["query_operation"] == "schema_inventory"


def test_audit_write_failure_prevents_query_and_is_not_silenced():
    called = []

    def fail(_event):
        raise OSError("no audit storage")

    class Backend:
        _query_observer = BackendQueryObserver(fail)

        @observe_backend_query("test")
        def query(self, text):
            called.append(text)

    with pytest.raises(OSError, match="audit storage"):
        Backend().query("ASK {}")
    assert called == []


def test_worker_exit_inside_query_keeps_pre_transport_receipt(tmp_path):
    path = tmp_path / "died.heartbeat.json"
    # Kill only this disposable child, never Virtuoso or a live benchmark worker.
    code = '''
import os, sys
from pathlib import Path
from tot.agent.backend_query_observer import BackendQueryObserver
from tot.sft.generate_freebase_plan_sft import _atomic_write_json, _persist_backend_query_heartbeat
path=Path(sys.argv[1])
_atomic_write_json(path, {"qid":"crash-test", "pid":os.getpid(), "status":"running"})
observer=BackendQueryObserver(lambda event: _persist_backend_query_heartbeat(path,event))
observer.begin_action({"name":"Filter","args":{"from_set":"S0"}})
with observer.performance_phase("hop.batch_materialize", {"sources_attempted": 0}), observer.expression({"op":"class","type":"body"}, "materialize"), observer.query("SELECT ?x WHERE {} ORDER BY STR(?x)", "test"):
    os._exit(17)
'''
    child = subprocess.run([sys.executable, "-c", code, str(path)], timeout=30)
    assert child.returncode == 17
    receipt = json.loads(path.read_text())
    assert receipt["query_state"] == "running"
    assert receipt["current_action"]["name"] == "Filter"
    assert receipt["query_digest"] and receipt["backend_expression_digest"]
    assert receipt["performance_phase"] == "hop.batch_materialize"
    assert receipt["query_shape"]["str_sort"] is True


def test_backend_death_exclusion_copies_exact_inflight_query(tmp_path):
    path, observer = _observer(tmp_path)
    observer.begin_action({"name": "Filter", "args": {"from_set": "S0"}})
    with observer.expression({"op": "class", "type": "body"}, "materialize"), observer.query("ASK {}", "test"):
        receipt = json.loads(path.read_text())
        warning = tmp_path / "warnings.shard0.jsonl"
        generator._append_backend_process_died_artifacts(
            warn_path=warning, filter_stats_path=None, heartbeat=receipt,
            shard_id=0, incident_id="incident", health={"backend_pid": 1, "sql_alive": False, "http_alive": False},
        )
        raw = warning.read_text()
        assert receipt["query_digest"] in raw
        assert receipt["backend_expression_digest"] in raw
        assert '"current_action"' in raw


def test_real_fb_transport_and_graphagent_action_use_the_shared_observer(tmp_path):
    from tot.agent.fb_graph_funcs import FBGraphFuncs
    from tot.agent.GraphAgent import GraphAgent

    path, observer = _observer(tmp_path)
    backend = FBGraphFuncs.__new__(FBGraphFuncs)
    backend._query_observer = observer

    class Cursor:
        def execute(self, query):
            receipt = json.loads(path.read_text())
            assert receipt["query_state"] == "running"
            assert receipt["current_action"]["name"] == "Filter"
            assert query.startswith("SPARQL SELECT")

        def fetchall(self):
            return [("m.answer",)]

    backend._cur = Cursor()
    agent = GraphAgent.__new__(GraphAgent)
    agent.gfunc = backend
    agent._step_no = 0
    agent.set_id_remap = False
    agent._evidence_reset_for_step = lambda *_args: None
    agent._log = lambda *_args: None

    def reject_after_read(action, **kwargs):
        # Even a schema query during authorization must name this action,
        # rather than incorrectly retaining the preceding action's receipt.
        assert backend._sparql_rows("SELECT ?x WHERE {}") == [("m.answer",)]
        return False, "test_rejection"

    agent.check_action_grounding = reject_after_read
    agent._exec_single({"name": "Filter", "args": {"from_set": "S0", "attr": "mass", "value": 1}}, {})
    assert json.loads(path.read_text())["action_index"] == 1


@pytest.mark.parametrize("failure", [RuntimeError, TimeoutError])
def test_reset_inventory_capture_survives_action_resets_and_exception(failure):
    observer = BackendQueryObserver(lambda _event: None)

    class Backend:
        _query_observer = observer

        @observe_backend_expression("schema_inventory")
        def inventory(self, expr):
            if expr.get("fail"):
                raise failure("reset read failed")
            return {"status": "ok", "complete": True, "query_digests": ["cached-digest"]}

    backend = Backend()
    with pytest.raises(failure, match="reset read failed"):
        with observer.capture_inventory("reset") as reset_events:
            backend.inventory({"op": "ids", "ids": ["m.first"]})
            observer.begin_action({"name": "RetrieveNode", "args": {"keyword": "anchor"}})
            backend.inventory({"op": "ids", "ids": ["m.second"]})
            observer.reset()
            backend.inventory({"op": "ids", "ids": ["m.failed"], "fail": True})
    assert [event["status"] for event in reset_events] == ["ok", "ok", "failed"]
    assert all(event["phase"] == "reset" for event in reset_events)
    assert len({event["event_id"] for event in reset_events}) == 3
    assert all(event["query_count"] == 0 and event["query_digests"] == [] for event in reset_events)
    assert reset_events[-1]["error_code"] == "backend_schema_inventory_failed"
    observer.begin_action({"name": "Finish", "args": {"final answer": "done"}})
    backend.inventory({"op": "ids", "ids": ["m.later"]})
    assert len(reset_events) == 3  # Ended captures do not become episode logs.
    assert observer.inventory_events[0]["phase"] == "action"


def test_successful_reset_receipts_survive_rollout_heartbeat_and_first_action():
    observer = BackendQueryObserver(lambda _event: None)
    with observer.capture_inventory("reset") as reset_events:
        observer.record_inventory({"status": "ok", "elapsed_ms": 2.5, "query_count": 1})
    # These are the two actual production lifecycle boundaries after reset.
    observer.reset()
    observer.begin_action({"name": "RetrieveNode", "args": {"keyword": "anchor"}})
    assert observer.inventory_events == []
    assert len(reset_events) == 1 and reset_events[0]["elapsed_ms"] == 2.5


def test_performance_phase_uses_live_bounded_counters_and_no_query_text(tmp_path):
    path, observer = _observer(tmp_path)
    counters = {"sources_attempted": 1, "metadata_reads": 0, "node": "private-node"}
    observer.begin_action({"name": "Hop", "args": {"from_set": "S0"}})
    baseline = observer.performance_snapshot()
    with observer.performance_phase("hop.fallback", counters):
        assert json.loads(path.read_text())["performance_phase"] == "hop.fallback"
        counters["metadata_reads"] = 3
        with observer.query("SELECT DISTINCT ?x WHERE {} ORDER BY ASC(STR(?x)) LIMIT 2001", "test"):
            receipt = json.loads(path.read_text())
            assert receipt["performance_counters"] == {"sources_attempted": 1, "metadata_reads": 3}
            assert receipt["query_shape"] == dict(order_by=True, str_sort=True, distinct=True, limit=True)
            assert "private-node" not in path.read_text()
        assert observer.performance_snapshot()["logical_query_calls"] - baseline["logical_query_calls"] == 1
    assert "performance_phase" not in json.loads(path.read_text())


def test_nested_transport_counts_are_not_misreported_as_logical_queries():
    observer = BackendQueryObserver(lambda _event: None)
    with observer.query("ASK {}", "odbc"):
        with observer.query("ASK {}", "http-fallback"):
            pass
    snapshot = observer.performance_snapshot()
    assert snapshot["observed_query_calls"] == 2
    assert snapshot["logical_query_calls"] == 1
    assert snapshot["query_elapsed_ms"] >= 0
    assert snapshot["audit_write_ms"] >= 0
    with pytest.raises(ValueError, match="unchanged"):
        with observer.query("ASK {}", "odbc"):
            raise ValueError("unchanged")
    with observer.query("ASK {}", "odbc"):
        pass
    assert observer.performance_snapshot()["logical_query_calls"] == 3


def test_optional_phase_write_failure_does_not_mask_action_error():
    def fail(_event):
        raise OSError("diagnostic storage unavailable")

    observer = BackendQueryObserver(fail)
    with pytest.raises(ValueError, match="original error"):
        with observer.performance_phase("hop.surface"):
            raise ValueError("original error")
    with observer.performance_phase("hop.surface"):
        assert observer._performance_phase.get()[0] == "hop.surface"
    assert observer._performance_phase.get() is None
    # Real query transport still cannot start without its mandatory audit.
    with pytest.raises(OSError, match="diagnostic storage unavailable"):
        with observer.query("ASK {}", "test"):
            pytest.fail("unaudited transport entered")


def test_reset_warning_and_stats_share_receipt_identity_in_preflight(tmp_path):
    from tot.protocol.schema_metrics import collect_artifacts

    observer = BackendQueryObserver(lambda _event: None)
    with observer.capture_inventory("reset") as reset_events:
        observer.record_inventory({"status": "ok", "elapsed_ms": 2.0, "query_count": 0})
        observer.record_inventory({"status": "failed", "elapsed_ms": 6.0, "query_count": 1,
                                   "error_code": "backend_schema_inventory_failed"})
    warning = generator._build_warning_entry(
        qid="reset_failure", question="test", warning_events=[{
            "err_code": "reset_failed", "phase": "environment", "step_kind": "reset",
            "schema_inventory_events": reset_events,
        }],
    )
    stats = {"qid": "reset_failure", "status": "excluded", "exclude_reason": "reset_failed",
             "schema_inventory_events": reset_events}
    (tmp_path / "warnings.shard0.jsonl").write_text(json.dumps(warning) + "\n")
    (tmp_path / "filter_stats.shard0.jsonl").write_text(json.dumps(stats) + "\n")
    report = collect_artifacts([tmp_path])
    assert report["coverage"]["inventory_receipts"] == 2
    assert report["metrics"]["schema_inventory_latency"]["value"] == 4
    assert report["metrics"]["schema_inventory_backend_error_rate"]["value"] == 0.5
    # The warning shard alone must retain the same measurements.
    warning_report = collect_artifacts([tmp_path / "warnings.shard0.jsonl"])
    assert warning_report["coverage"]["inventory_receipts"] == 2
