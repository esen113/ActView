from pathlib import Path


GRAPH_AGENT_SOURCE = (
    Path(__file__).resolve().parents[1] / "tot" / "agent" / "GraphAgent.py"
)


def _load_method_namespace():
    source = GRAPH_AGENT_SOURCE.read_text(encoding="utf-8")
    start = source.index("    def _trace_state_refs_snapshot(")
    end = source.index("\n    def _trace_dynamic_gt_candidate(", start)
    method_source = source[start:end]
    class_source = "class SnapshotHarness:\n" + method_source
    namespace = {}
    exec(
        "import copy\nfrom typing import Any, Dict\n" + class_source,
        namespace,
    )
    return namespace["SnapshotHarness"]


class HarnessBase:
    def __init__(self, flags):
        self.flags = dict(flags)
        self._compressed_map = {"C1": {"raw": "very large archived prompt"}}
        self._plan_step_to_exec_step = {1: 2}

    def _trace_flag_enabled(self, name, default="0"):
        return bool(self.flags.get(name, default in {"1", "true"}))

    def _trace_compact_sets_meta(self, _state):
        return {"S0": {"size": 1}}

    def _trace_compact_obs_entries(self):
        return [{"step": 1, "shown_nodes": {}}]


def _harness(flags):
    method_class = _load_method_namespace()

    class Harness(HarnessBase, method_class):
        pass

    return Harness(flags)


def test_decision_snapshot_omits_compressed_map_by_default():
    snapshot = _harness({})._trace_state_refs_snapshot({})

    assert "compressed_map" not in snapshot
    assert snapshot["sets_meta_compact"] == {"S0": {"size": 1}}
    assert snapshot["obs_entries_compact"]


def test_decision_snapshot_includes_compressed_map_for_explicit_debug_flag():
    by_flag = _harness(
        {"TOT_TRACE_DECISION_COMPRESSED_MAP": True}
    )._trace_state_refs_snapshot({})
    by_full_state = _harness(
        {"TOT_TRACE_FULL_STATE": True}
    )._trace_state_refs_snapshot({"private": "state"})

    assert by_flag["compressed_map"]["C1"]["raw"].startswith("very large")
    assert by_full_state["compressed_map"]
    assert by_full_state["state_full_debug"] == {"private": "state"}
