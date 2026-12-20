"""Each original root uses its frozen query and its own complete public S."""
from __future__ import annotations

import copy
import json

import pytest

from tests.test_retrieve_tree_runtime import runtime_factory
from tot.env.graph_agent_env import _coerce_sample
from tot.scripts.validate_retrieve_tree import failure_category, summarize, validate_sample
from tot.sft.retrieval_query_alignment import freeze_alignment


def _sample(question, program, answer="Nimbus Republic"):
    return _coerce_sample({"qid": "local-replacement", "question": question,
                          "answer": answer, "program": program}, backend="kqapro")


def _alignment(env, sample, queries):
    env.reset(sample_obj=sample)
    plan = copy.deepcopy(env._last_plan_bundle["linear"])
    roots = [{"step_uid": uid, "status": "aligned", "query": query,
              "reason": "Offline model alignment fixture."} for uid, query in queries.items()]
    return freeze_alignment(sample.qid, sample.question, plan, {"roots": roots},
                            provenance={"model": "test-annotator"})


def test_two_roots_keep_separate_sets_and_original_hop_intersection(runtime_factory, monkeypatch, tmp_path):
    monkeypatch.setenv("TOT_THOUGHT_MODE", "neutral")
    env = runtime_factory()
    sample = _sample("Which Nimbus Republic is linked from Jordan?", [
        {"function": "Find", "inputs": ["Alex Jordan"], "dependencies": []},
        {"function": "Relate", "inputs": ["country", "forward"], "dependencies": [0]},
        {"function": "Find", "inputs": ["Nimbus Republic"], "dependencies": []},
        {"function": "And", "inputs": [], "dependencies": [1, 2]},
        {"function": "Count", "inputs": [], "dependencies": [3]},
    ], answer="1")
    record = _alignment(env, sample, {"s0": "Jordan", "s2": "Nimbus Republic"})
    original = copy.deepcopy(env._last_plan_bundle["linear"])
    trace = tmp_path / "continuation.jsonl"
    row = validate_sample(env, sample, alignment_record=record, require_alignment=True,
                          timeout_seconds=30, trace_path=trace)
    assert row.get("error") is None, row
    assert not row["warnings"], row["warnings"]
    assert row["status"] == "passed", row
    assert row["all_gt_roots_covered"] is True
    assert [root["action"]["args"]["query"] for root in row["roots"]] == ["Jordan", "Nimbus Republic"]
    assert [root["candidate_count"] for root in row["roots"]] == [12, 1]
    bindings = row["continuation_root_bindings"]
    assert bindings[0]["set_id"] != bindings[1]["set_id"]
    assert [binding["retrieval_receipt"]["candidate_count"] for binding in bindings] == [12, 1]
    assert [binding["retrieval_receipt"]["candidate_digest"] for binding in bindings] == [
        root["retrieval_receipt"]["candidate_digest"] for root in row["roots"]]
    assert env._last_plan_bundle["linear"] == original
    actions = [record["action_json"] for record in map(json.loads, trace.read_text().splitlines())
               if record.get("phase") == "action"]
    assert [action["args"]["query"] for action in actions if action["name"] == "RetrieveNode"] == ["Jordan", "Nimbus Republic"]
    assert not any(action["name"] == "Union" for action in actions)
    assert any(action["name"] == "Expand" for action in actions)
    assert any(action["name"] == "Intersect" for action in actions)


def test_complete_candidates_are_not_clipped_to_make_count_match(runtime_factory, monkeypatch, tmp_path):
    monkeypatch.setenv("TOT_THOUGHT_MODE", "neutral")
    env = runtime_factory()
    sample = _sample("How many Jordan items are selected?", [
        {"function": "Find", "inputs": ["Alex Jordan"], "dependencies": []},
        {"function": "Count", "inputs": [], "dependencies": [0]},
    ], answer="1")
    record = _alignment(env, sample, {"s0": "Jordan"})
    row = validate_sample(env, sample, alignment_record=record, require_alignment=True,
                          timeout_seconds=30, trace_path=tmp_path / "count.jsonl")
    assert row.get("error") is None, row
    assert row["roots"][0]["covered"] and row["roots"][0]["candidate_count"] == 12
    assert row["final_parity"]["passed"] is False
    assert row["status"] == "final_answer_mismatch"
    records = [json.loads(line) for line in (tmp_path / "count.jsonl").read_text().splitlines()]
    assert any(record.get("phase") == "action" and "12" in str(record.get("observation")) for record in records)


def test_alternative_correct_answer_is_recorded_separately_from_gt_hit(runtime_factory, monkeypatch, tmp_path):
    # Deliberately incorrect annotation fixture: provenance validation cannot
    # prove semantic alignment. Count=1 can pass via a different actual S.
    monkeypatch.setenv("TOT_THOUGHT_MODE", "neutral")
    env = runtime_factory()
    sample = _sample("How many Nimbus Republic items are selected?", [
        {"function": "Find", "inputs": ["Quasar Award"], "dependencies": []},
        {"function": "Count", "inputs": [], "dependencies": [0]},
    ], answer="1")
    record = _alignment(env, sample, {"s0": "Nimbus Republic"})
    row = validate_sample(env, sample, alignment_record=record, require_alignment=True,
                          timeout_seconds=30, trace_path=tmp_path / "alternative.jsonl")
    assert row.get("error") is None, row
    assert row["roots"][0]["missing_ids"] == ["Q201"]
    assert row["final_parity"]["passed"] and row["continuation_passed"]
    assert row["status"] == "answer_correct_without_all_gt_roots"
    report = summarize([row], "retrieve_tree")
    assert report["root_coverage"] == 0 and report["full_answer_pass_rate"] == 1


def test_unmatched_annotation_does_not_execute_canonical_query(runtime_factory, monkeypatch, tmp_path):
    monkeypatch.setenv("TOT_THOUGHT_MODE", "neutral")
    env = runtime_factory()
    sample = _sample("How many unnamed items?", [
        {"function": "Find", "inputs": ["Quasar Award"], "dependencies": []},
        {"function": "Count", "inputs": [], "dependencies": [0]},
    ], answer="1")
    env.reset(sample_obj=sample)
    record = freeze_alignment(sample.qid, sample.question, env._last_plan_bundle["linear"], {"roots": [
        {"step_uid": "s0", "status": "unmatched", "query": None, "reason": "No target wording."}
    ]}, provenance={"model": "test-annotator"})
    calls = []
    original = env.step
    def step(action):
        calls.append(action)
        return original(action)
    monkeypatch.setattr(env, "step", step)
    row = validate_sample(env, sample, alignment_record=record, require_alignment=True,
                          timeout_seconds=30, trace_path=tmp_path / "unmatched.jsonl")
    assert row["status"] == "query_unaligned", row
    assert not calls
    assert row["source_root_count"] == 1 and row["roots"] == []
    assert summarize([row], "retrieve_tree")["question_root_denominator"] == 1


def test_warning_and_full_answer_dimensions_remain_independent():
    row = {"mode": "retrieve_tree", "source_root_count": 1,
           "roots": [{"status": "passed"}], "final_parity": {"passed": True},
           "warnings": [{"err_code": "public_evidence_missing"}], "continuation_passed": False}
    row["status"] = failure_category(row)
    assert row["status"] == "structure_or_action_failed"
    summary = summarize([row], "retrieve_tree")
    assert summary["full_answer_passed"] == 1 and summary["rollout_passed"] == 0


@pytest.mark.parametrize("complete,omitted", [(False, 1), (None, None), (True, 1)])
def test_answer_match_cannot_hide_incomplete_or_unavailable_tree(complete, omitted):
    row = {"final_parity": {"passed": True}, "roots": [{"status": "passed", "complete": True,
           "tree_inventory_complete": complete, "tree_inventory_omitted_count": omitted}]}
    assert failure_category(row) == "tree_inventory_incomplete"


@pytest.mark.parametrize("frontier_kind,expected", [("partial", False), ("complete", True),
                                                   ("absent", None), ("unknown", None), ("invalid_scope", None)])
def test_root_checker_distinguishes_omitted_false_from_unknown_frontier(frontier_kind, expected):
    from types import SimpleNamespace
    from tot.protocol.catalog import SchemaFrontier
    from tot.scripts.validate_retrieve_tree import _root_result

    if frontier_kind in {"partial", "complete"}:
        frontier = SchemaFrontier(
            taxonomy_digest="taxonomy", view_digest="view", state_digest="state",
            visible_category_ids=(), visible_entry_ids=(), direct_entry_ids=(), categories=(), entries=(),
            scope_kind="entity_set", scope_id="ActualSet", inventory_complete=frontier_kind == "complete",
        ).to_runtime_dict()
        if frontier_kind == "partial":
            assert "inventory_complete" not in frontier
    else:
        frontier = {} if frontier_kind == "absent" else {"view_digest": "unrecognized-payload"}
        if frontier_kind == "invalid_scope":
            from tot.protocol.catalog import SCHEMA_DISCLOSURE_VERSION
            frontier = {"schema_version": SCHEMA_DISCLOSURE_VERSION, "scope": {}}
    expression = {"op": "ids", "ids": ["Q1"]}
    agent = SimpleNamespace(
        gfunc=SimpleNamespace(materialize_backend_expr=lambda *_args, **_kwargs: {
            "status": "ok", "members": ["Q1"], "members_limited": False, "exact_size": 1}),
        _current=SimpleNamespace(state={"last_set_id": "ActualSet", "sets_meta": {"ActualSet": {
            "backend_expr": expression, "exact_size": 1,
            "set_relation_surface": {"schema_frontier": frontier}}}}),
    )
    result = _root_result(agent, ["Q1"])
    assert result["covered"] is True
    assert result["tree_inventory_complete"] is expected


def test_loop_exception_preserves_completed_qid_and_denominator(monkeypatch, tmp_path):
    import tot.scripts.validate_retrieve_tree as validator
    import tot.sft.generate_freebase_plan_sft as generator
    from types import SimpleNamespace

    source = tmp_path / "samples.json"
    source.write_text(json.dumps([{"qid": str(index), "question": f"Question {index}?", "answer": "x"}
                                 for index in range(3)]))
    monkeypatch.setattr(generator, "build_agent", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(validator, "GraphAgentEnv", lambda agent, **_kwargs: SimpleNamespace(agent=agent))
    monkeypatch.setattr(validator, "capture_runtime_configuration", lambda _agent: {"version": "test"})
    attempts = []
    def validate(_env, sample, **_kwargs):
        attempts.append(sample.qid)
        if len(attempts) > 1:
            raise RuntimeError("escaped sample failure")
        return {"qid": sample.qid, "mode": "retrieve_tree", "status": "passed",
                "source_root_count": 0, "roots": [], "final_parity": {"passed": True}}
    monkeypatch.setattr(validator, "validate_sample", validate)
    out = tmp_path / "out"
    validator.main(["--samples", str(source), "--dataset-name", "KQAPro", "--kg-backend", "kqapro",
                    "--index-dir", str(tmp_path / "index"), "--output-dir", str(out), "--limit", "0"],
                   modes=("retrieve_tree",))
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert len(rows) == len({row["qid"] for row in rows}) == 3
    assert rows[0]["status"] == "passed"
    report = json.loads((out / "report.json").read_text())
    assert report["modes"]["retrieve_tree"]["questions"] == 3


def _export_cli_fixture(monkeypatch, tmp_path, *, middle=None, middle_label="Native 1", initialization_error=False):
    from types import SimpleNamespace
    import tot.scripts.validate_retrieve_tree as validator
    import tot.sft.generate_freebase_plan_sft as generator
    from tot.planner.plan_actions import PlanExecutionView

    source = tmp_path / "samples.json"
    source.write_text(json.dumps([{"qid": str(index), "question": f"Native {index}?", "answer": "x"}
                                 for index in range(3)]))
    bundles = {str(index): {"runtime_plan_status": "executable", "compiler_status": "executable",
               "linear": [{"uid": "s0", "kind": "retrieve", "produces": "S0",
                           "retrieve": {"anchor_id": f"m.root{index}"}}]} for index in range(3)}
    if middle == "gated":
        bundles["1"] = {"linear": [], "compiler_status": "unsupported", "runtime_plan_status": "unsupported",
                        "gated_reasons": ["unlowered_source_constraint"]}
    labels = {f"m.root{index}": f"Native {index}" for index in range(3)}
    labels["m.root1"] = middle_label
    agent = SimpleNamespace(_current=SimpleNamespace(state={}),
                            _plan_action_execution_view=lambda _state: PlanExecutionView(label_for=labels.get))
    attempts = []
    env = SimpleNamespace(agent=agent)
    def reset(*, sample_obj):
        attempts.append(sample_obj.qid)
        if sample_obj.qid == "1" and middle in {"compile_failed", "timeout"}:
            raise (TimeoutError("per-question compile timeout") if middle == "timeout" else RuntimeError("compile failed"))
        env._last_plan_bundle = bundles[sample_obj.qid]
    env.reset = reset
    def build(*_args, **_kwargs):
        if initialization_error:
            raise RuntimeError("backend initialization failed")
        return agent
    monkeypatch.setattr(generator, "build_agent", build)
    monkeypatch.setattr(validator, "GraphAgentEnv", lambda *_args, **_kwargs: env)
    monkeypatch.setattr(validator, "capture_runtime_configuration", lambda _agent: {"version": "test"})
    out, inputs = tmp_path / "export", tmp_path / "inputs.jsonl"
    argv = ["--samples", str(source), "--dataset-name", "CWQ", "--kg-backend", "freebase_sparql",
            "--index-dir", str(tmp_path / "unused-index"), "--output-dir", str(out),
            "--export-alignment-inputs", str(inputs), "--limit", "0"]
    return validator, argv, out, inputs, attempts, bundles


@pytest.mark.parametrize("middle,reason", [("gated", "source_plan_unavailable"),
                                          ("compile_failed", "source_plan_export_failed"),
                                          ("timeout", "question_timeout")])
def test_alignment_export_rejects_one_source_without_losing_later_qids(monkeypatch, tmp_path, middle, reason):
    validator, argv, out, inputs, attempts, bundles = _export_cli_fixture(monkeypatch, tmp_path, middle=middle)
    original = copy.deepcopy(bundles)
    validator.main(argv)
    records = [json.loads(line) for line in inputs.read_text().splitlines()]
    assert [row["qid"] for row in records] == ["0", "2"]
    assert all(set(row) == {"qid", "question", "plan", "labels"} for row in records)
    assert records[-1]["labels"] == {"m.root2": "Native 2"}
    assert attempts == ["0", "1", "2"] and bundles == original
    rejected = [json.loads(line) for line in (out / "alignment_export_rejections.jsonl").read_text().splitlines()]
    assert len(rejected) == 1 and rejected[0]["qid"] == "1" and rejected[0]["reason"] == reason
    assert (out / "cohort.qids.txt").read_text().splitlines() == ["0", "1", "2"]
    metadata = json.loads((out / "export_metadata.json").read_text())
    assert (metadata["questions"], metadata["exported"], metadata["rejected"]) == (3, 2, 1)
    assert metadata["status"] == "completed" and metadata["rejection_counts"] == {reason: 1}


@pytest.mark.parametrize("label", [None, "", "m.root1"])
def test_alignment_export_never_substitutes_a_mid_for_a_missing_public_label(monkeypatch, tmp_path, label):
    validator, argv, out, inputs, attempts, _bundles = _export_cli_fixture(monkeypatch, tmp_path, middle_label=label)
    validator.main(argv)
    records = [json.loads(line) for line in inputs.read_text().splitlines()]
    assert [row["qid"] for row in records] == ["0", "2"] and attempts == ["0", "1", "2"]
    rejected = json.loads((out / "alignment_export_rejections.jsonl").read_text())
    assert rejected["status"] == "public_label_missing"
    assert rejected["reason"] == "root_public_name_missing" and rejected["root_uids"] == ["s0"]


def test_alignment_export_initialization_failure_still_fails_the_run(monkeypatch, tmp_path):
    validator, argv, out, inputs, attempts, _bundles = _export_cli_fixture(monkeypatch, tmp_path, initialization_error=True)
    with pytest.raises(ValueError, match="alignment_input_export_failed"):
        validator.main(argv)
    assert not attempts and inputs.read_text() == ""
    metadata = json.loads((out / "export_metadata.json").read_text())
    assert metadata["status"] == "initialization_failed"
    assert (metadata["questions"], metadata["exported"], metadata["rejected"]) == (3, 0, 3)
    assert (out / "cohort.qids.txt").read_text().splitlines() == ["0", "1", "2"]
