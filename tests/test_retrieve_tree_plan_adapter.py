import copy
import hashlib
import json
from types import SimpleNamespace

import pytest

from tot.planner.plan_actions import PlanExecutionView, plan_action_adapter, retrieval_root_steps
from tot.protocol.evidence import EvidenceFrontier
from tot.protocol.grounding import grounding_planner
from tot.scripts.validate_retrieve_tree import _complete_members, _root_result, failure_category, summarize
from tests.test_retrieve_tree_runtime import runtime_factory


def test_query_mode_lowers_both_root_kinds_and_keeps_findall():
    view = PlanExecutionView(starting_point_policy="retrieve_tree",
                             retrieval_queries={"fb": "Public native name", "kqa": "Original Find text"})
    freebase = {"uid": "fb", "kind": "retrieve", "retrieve": {"anchor_id": "m.teacher"}}
    kqa = {"uid": "kqa", "kind": "project", "project": {"source": "named_entities", "name": "Original Find text"}}
    assert plan_action_adapter.materialize(freebase, view).wire_action == {
        "name": "RetrieveNode", "args": {"query": "Public native name"}}
    assert plan_action_adapter.materialize(kqa, view).wire_action == {
        "name": "RetrieveNode", "args": {"query": "Original Find text"}}
    assert plan_action_adapter.materialize({"kind": "project", "project": {"source": "all_entities"}}, view).wire_action == {
        "name": "Project", "args": {"source": "all_entities"}}


def test_query_mode_never_falls_back_to_teacher_id_or_future_constraints():
    view = PlanExecutionView(starting_point_policy="retrieve_tree", retrieve_use_mid=True)
    result = plan_action_adapter.materialize({"kind": "retrieve", "retrieve": {"anchor_id": "m.hidden"}}, view)
    assert result.planner_action is None
    wire, intent, _ = next(result.action_options(view))
    plan = grounding_planner.plan(wire, EvidenceFrontier(), semantic_intent=intent)
    assert plan.next_action is None
    assert plan.reason == "retrieval_query_alignment_missing_root"
    assert "m.hidden" not in str(plan.to_dict())


def test_per_root_alignment_uses_original_uid_and_keeps_plan_dependencies():
    def forbidden(_identifier):
        pytest.fail("An explicit alignment cannot fall back to the canonical label")
    steps = [
        {"uid": 0, "kind": "retrieve", "produces": "RootA", "retrieve": {"anchor_id": "m.hidden"}},
        {"uid": "s2", "kind": "project", "produces": "RootB", "project": {
            "source": "named_entities", "name": "Canonical name absent from question"}},
        {"uid": "all", "kind": "project", "produces": "All", "project": {"source": "all_entities"}},
        {"uid": "hop", "kind": "hop", "requires": ["RootA"], "produces": "Next", "hop": {
            "bind_from": "RootA", "rel": "people.person.education", "reverse": False, "k": 1}},
    ]
    original = copy.deepcopy(steps)
    view = PlanExecutionView(starting_point_policy="retrieve_tree", label_for=forbidden,
                             retrieval_queries={"0": "romney", "s2": "U.K."},
                             has_backend_expr=lambda ref: ref == "RootA")
    assert [(position, step["uid"]) for position, step in retrieval_root_steps(steps)] == [(0, 0), (1, "s2")]
    assert [plan_action_adapter.materialize(step, view).wire_action for step in steps[:2]] == [
        {"name": "RetrieveNode", "args": {"query": "romney"}},
        {"name": "RetrieveNode", "args": {"query": "U.K."}},
    ]
    assert plan_action_adapter.materialize(steps[2], view).wire_action["args"] == {"source": "all_entities"}
    assert plan_action_adapter.materialize(steps[3], view).wire_action["args"]["from_set"] == "RootA"
    assert steps == original


@pytest.mark.parametrize("queries,reason", [
    (None, "retrieval_query_alignment_missing_root"),
    ({}, "retrieval_query_alignment_missing_root"),
    ({"s0": ""}, "retrieval_query_alignment_invalid_query"),
    ({"s0": 123}, "retrieval_query_alignment_invalid_query"),
])
@pytest.mark.parametrize("root_step", [
    {"uid": "s0", "kind": "retrieve", "retrieve": {"anchor_id": "m.secret"}},
    {"uid": "s0", "kind": "project", "project": {"source": "named_entities", "name": "Canonical name"}},
])
def test_explicit_incomplete_alignment_never_uses_canonical_fallback(queries, reason, root_step):
    view = PlanExecutionView(starting_point_policy="retrieve_tree", retrieval_queries=queries,
                             typed_action_names=("Project",),
                             label_for=lambda _identifier: pytest.fail("canonical fallback"))
    materialized = plan_action_adapter.materialize(root_step, view)
    wire, intent, _ = next(materialized.action_options(view))
    plan = grounding_planner.plan(wire, EvidenceFrontier(), semantic_intent=intent)
    assert plan.next_action is None and plan.reason == reason
    assert "m.secret" not in str(plan.to_dict())


def test_real_aligned_roots_keep_distinct_sets_and_original_downstream(runtime_factory, monkeypatch):
    from tot.sft.generate_freebase_plan_sft import PlanRollout
    monkeypatch.setenv("TOT_THOUGHT_MODE", "neutral")
    env = runtime_factory()
    env.reset(question="How many Alex candidates are there, compared with Nimbus?", qid="aligned")
    steps = [
        {"uid": 0, "kind": "project", "produces": "A", "project": {
            "source": "named_entities", "name": "Alex Jordan"}},
        {"uid": "s2", "kind": "project", "produces": "B", "project": {
            "source": "named_entities", "name": "Nimbus Republic"}},
        {"uid": "count", "kind": "aggregate", "requires": ["A"], "produces": "Count", "aggregate": {
            "from_set": "A", "op": "count"}},
    ]
    original = copy.deepcopy(steps)
    rollout = PlanRollout(env, env.cur_question, "aligned", "12", retrieval_queries={"0": "Alex", "s2": "Nimbus"})
    rollout.run(steps)
    assert not rollout.warning_events, rollout.warning_events
    actions = [record["action_json"] for record in rollout.records if record["phase"] == "action"]
    assert [action["args"]["query"] for action in actions if action["name"] == "RetrieveNode"] == ["Alex", "Nimbus"]
    assert not any(action["name"] == "Union" for action in actions)
    assert rollout._resolve_ref("A") != rollout._resolve_ref("B")
    assert rollout.uid_to_set["0"] == "A"
    assert rollout._typed_final_values("Count") == ["12"]
    assert steps == original


def test_alignment_content_digest_is_bound_for_workers_and_resume():
    from tot.sft.generate_freebase_plan_sft import _assert_retrieval_alignment_manifest_identity
    _assert_retrieval_alignment_manifest_identity({"generation_args": {"retrieval_query_alignment_sha256": "frozen"}}, "frozen")
    _assert_retrieval_alignment_manifest_identity({}, None)
    with pytest.raises(ValueError, match="manifest_identity_changed"):
        _assert_retrieval_alignment_manifest_identity({"generation_args": {"retrieval_query_alignment_sha256": "old"}}, "new")


def test_retrieve_tree_formal_cli_rejects_missing_alignment_before_build(monkeypatch, capsys):
    import tot.sft.generate_freebase_plan_sft as generator
    monkeypatch.setenv("TOT_STARTING_POINT_POLICY", "retrieve_tree")
    monkeypatch.setattr("sys.argv", ["generate", "--dataset-name", "KQAPro", "--kg-backend", "kqapro"])
    monkeypatch.setattr(generator, "build_agent", lambda *_args, **_kwargs: pytest.fail("must reject before agent creation"))
    with pytest.raises(SystemExit) as exc:
        generator.main()
    assert exc.value.code == 2
    assert "requires --retrieval-query-alignment" in capsys.readouterr().err


def test_formal_cli_consumes_frozen_alignment_and_rejects_missing_or_stale_records(
        runtime_factory, monkeypatch, tmp_path):
    import tot.sft.generate_freebase_plan_sft as generator
    from tot.env.graph_agent_env import _coerce_sample
    from tot.sft.retrieval_query_alignment import freeze_alignment

    monkeypatch.setenv("TOT_THOUGHT_MODE", "neutral")
    monkeypatch.setenv("PLAN_THOUGHT_MODE", "runtime_neutral")
    env = runtime_factory()
    def source(qid, question, name, answer):
        return {"qid": qid, "question": question, "answer": answer, "program": [
            {"function": "Find", "inputs": [name], "dependencies": []},
            {"function": "Count", "inputs": [], "dependencies": [0]},
        ]}
    good = source("aligned", "How many Alex candidates are there?", "Alex Jordan", "12")
    missing = source("missing", good["question"], "Alex Jordan", "12")
    stale = source("stale", "How many Nimbus candidates are there?", "Nimbus Republic", "1")
    env.reset(sample_obj=_coerce_sample(good, backend="kqapro"))
    plan = env._last_plan_bundle["linear"]
    record = freeze_alignment("aligned", good["question"], plan,
        {"roots": [{"step_uid": str(step["uid"]), "status": "aligned", "query": "Alex",
                    "reason": "Original question uses the short name."} for _, step in retrieval_root_steps(plan)]},
        provenance={"generator": "offline test annotation"})
    stale_record = {**copy.deepcopy(record), "qid": "stale", "question": stale["question"],
                    "question_sha256": hashlib.sha256(stale["question"].encode()).hexdigest()}
    alignment = tmp_path / "alignment.json"
    alignment.write_text(json.dumps([record, stale_record]))
    data = tmp_path / "data"
    data.mkdir()
    (data / "train.json").write_text(json.dumps([good, missing, stale]))
    out = tmp_path / "formal"
    monkeypatch.setattr("sys.argv", ["generate", "--dataset-name", "KQAPro", "--kg-backend", "kqapro",
        "--data-dir", str(data), "--kqapro-kb-path", str(tmp_path / "kb.json"),
        "--index-dir", str(tmp_path / "index"), "--retrieval-query-alignment", str(alignment),
        "--llm_backend", "constant", "--hide-plan-in-prompt", "--stage-budget", "64",
        "--output", str(out / "sft.jsonl"), "--filter-stats-output", str(out / "stats.jsonl"),
        "--warn-qids-output", str(out / "warnings.jsonl"), "--validation-manifest-output", str(out / "manifest.json")])
    generator.main()
    stats = {row["qid"]: row for row in map(json.loads, (out / "stats.jsonl").read_text().splitlines())}
    assert stats["aligned"]["status"] == "kept"
    assert stats["aligned"]["validation_certificate"]["passed"]
    assert stats["missing"]["exclude_reason"] == "retrieval_query_alignment:record_missing"
    assert stats["stale"]["exclude_reason"] == "retrieval_query_alignment:plan_mismatch"
    rows = [json.loads(line) for line in (out / "sft.jsonl").read_text().splitlines()]
    assert {row["qid"] for row in rows} == {"aligned"}
    assert [row["action_json"]["args"] for row in rows if (row.get("action_json") or {}).get("name") == "RetrieveNode"] == [{"query": "Alex"}]
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["generation_args"]["retrieval_query_alignment_sha256"] == hashlib.sha256(alignment.read_bytes()).hexdigest()


@pytest.mark.parametrize("unexpected_value_error", [False, True])
def test_formal_cli_excludes_only_unsupported_retrieval_guard_and_continues_next_question(
        runtime_factory, monkeypatch, tmp_path, unexpected_value_error):
    import tot.sft.generate_freebase_plan_sft as generator
    from tot.env.graph_agent_env import _coerce_sample
    from tot.sft.retrieval_query_alignment import freeze_alignment

    monkeypatch.setenv("TOT_THOUGHT_MODE", "neutral")
    monkeypatch.setenv("PLAN_THOUGHT_MODE", "runtime_neutral")
    env = runtime_factory()
    question = "How many Alex candidates are there?"
    samples = [{"qid": qid, "question": question, "answer": "12", "program": [
        {"function": "Find", "inputs": ["Alex Jordan"], "dependencies": []},
        {"function": "Count", "inputs": [], "dependencies": [0]},
    ]} for qid in ("unsupported", "following")]
    env.reset(sample_obj=_coerce_sample(samples[0], backend="kqapro"))
    plan = env._last_plan_bundle["linear"]
    records = [freeze_alignment(sample["qid"], question, plan,
        {"roots": [{"step_uid": str(step["uid"]), "status": "aligned", "query": "Alex",
                    "reason": "Question uses the short name."} for _, step in retrieval_root_steps(plan)]},
        provenance={"generator": "offline test annotation"}) for sample in samples]
    alignment = tmp_path / "alignment.json"
    alignment.write_text(json.dumps(records))
    data = tmp_path / "data"
    data.mkdir()
    (data / "train.json").write_text(json.dumps(samples))
    original_init = generator.PlanRollout.__init__

    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if self.qid == "unsupported":
            # A source guard whose step cannot be migrated must stop only this
            # question. Exercise the actual adapter's dedicated error branch.
            self._teacher_constraint_records = [{"lowering_kind": "answer_anchor_inequality",
                "status": "lowered", "lowered_plan_step": str(plan[-1]["uid"])}]

    monkeypatch.setattr(generator.PlanRollout, "__init__", initialize)
    if unexpected_value_error:
        original_adapt = generator.adapt_plan_for_retrieval

        def adapt(steps, constraints, **kwargs):
            if constraints:
                raise ValueError("unexpected_adapter_bug")
            return original_adapt(steps, constraints, **kwargs)

        monkeypatch.setattr(generator, "adapt_plan_for_retrieval", adapt)
    out = tmp_path / "formal"
    monkeypatch.setattr("sys.argv", ["generate", "--dataset-name", "KQAPro", "--kg-backend", "kqapro",
        "--data-dir", str(data), "--kqapro-kb-path", str(tmp_path / "kb.json"),
        "--index-dir", str(tmp_path / "index"), "--retrieval-query-alignment", str(alignment),
        "--llm_backend", "constant", "--hide-plan-in-prompt", "--stage-budget", "64",
        "--output", str(out / "sft.jsonl"), "--filter-stats-output", str(out / "stats.jsonl"),
        "--warn-qids-output", str(out / "warnings.jsonl"), "--validation-manifest-output", str(out / "manifest.json")])
    if unexpected_value_error:
        with pytest.raises(ValueError, match="unexpected_adapter_bug"):
            generator.main()
        return
    generator.main()
    stats = {row["qid"]: row for row in map(json.loads, (out / "stats.jsonl").read_text().splitlines())}
    assert set(stats) == {"unsupported", "following"}
    assert stats["unsupported"]["status"] == "excluded"
    assert stats["unsupported"]["exclude_reason"] == "retrieval_anchor_guard_source_step_mismatch"
    assert stats["following"]["status"] == "kept"
    rows = [json.loads(line) for line in (out / "sft.jsonl").read_text().splitlines()]
    assert {row["qid"] for row in rows} == {"following"}
    warnings = [json.loads(line) for line in (out / "warnings.jsonl").read_text().splitlines()]
    assert {row["qid"] for row in warnings} == {"unsupported"}


def test_old_root_actions_are_unchanged():
    view = PlanExecutionView(label_for=lambda _: "Public native name")
    assert plan_action_adapter.materialize({"kind": "retrieve", "retrieve": {"anchor_id": "m.original"}}, view).wire_action == {
        "name": "RetrieveNode", "args": {"keyword": "m.original"}}
    assert plan_action_adapter.materialize({"kind": "project", "project": {
        "source": "named_entities", "name": "Original"}}, view).wire_action == {
        "name": "Project", "args": {"source": "named_entities", "name": "Original"}}


def test_query_thought_uses_public_query_without_reading_teacher_identity():
    from tot.sft.generate_freebase_plan_sft import PlanRollout

    rollout = object.__new__(PlanRollout)
    def forbidden(*_args):
        pytest.fail("Query retrieval text cannot read the teacher identity")
    rollout._value_label = forbidden
    action = {"name": "RetrieveNode", "args": {"query": "public description"}}
    text = rollout._describe_retrieve(action, {"retrieve": {"anchor_id": "m.hidden"}})
    assert "public description" in text and "candidate" in text and "m.hidden" not in text
    assert "candidate set" in rollout._build_expectation("RetrieveNode", action, None)
    assert "anchor entities" in rollout._build_expectation("RetrieveNode", {
        "name": "RetrieveNode", "args": {"keyword": "old name"}}, None)


@pytest.mark.parametrize("result,reason", [
    ({"status": "ok", "members": ["Q1"], "members_limited": True}, "incomplete"),
    ({"status": "ok", "members": ["Q1"], "members_limited": False}, "count_mismatch"),
    ({"status": "failed", "members": [], "members_limited": False}, "failed"),
])
def test_complete_checker_refuses_truncated_or_failed_results(result, reason):
    backend = SimpleNamespace(materialize_backend_expr=lambda *args, **kwargs: result)
    with pytest.raises(ValueError, match=reason):
        _complete_members(backend, {"op": "ids", "ids": ["Q1", "Q2"]}, 2)


def test_root_coverage_checks_full_expression_not_preview():
    calls = []
    expression = {"op": "snapshot", "kind": "entity_set", "items": ["Q1", "Q2"]}
    def materialize(expr, *, sample_limit):
        calls.append((expr, sample_limit))
        return {"status": "ok", "members": ["Q1", "Q2"], "exact_size": 2, "members_limited": False}
    agent = SimpleNamespace(gfunc=SimpleNamespace(materialize_backend_expr=materialize),
        _current=SimpleNamespace(state={"last_set_id": "ActualSet", "sets_meta": {"ActualSet": {
            "members": ["Q1"], "members_limited": True, "exact_size": 2, "backend_expr": expression,
            "set_relation_surface": {"schema_frontier": {"inventory_complete": False},
                                     "debug": {"inventory_omitted_count": 2}}}}}))
    result = _root_result(agent, ["Q2"])
    assert result["covered"] and result["candidate_count"] == 2
    assert result["tree_inventory_complete"] is False and result["tree_inventory_omitted_count"] == 2
    tree_report = summarize([{"mode": "retrieve_tree", "status": "passed", "roots": [
        {**result, "status": "passed"}]}], "retrieve_tree")
    assert tree_report["root_coverage"] == 1 and tree_report["tree_inventory_incomplete_roots"] == 1
    assert calls == [(expression, 3)]
    assert "Q2" not in str(calls[0][0].get("expected_ids", []))
    agent.starting_point_policy = SimpleNamespace(name="retrieve_tree")
    with pytest.raises(ValueError, match="retrieval_receipt_missing"):
        _root_result(agent, ["Q2"])
    agent._current.state["sets_meta"]["ActualSet"]["retrieval_receipt"] = {
        "complete": False, "candidate_count": 2, "candidate_digest": "tampered"}
    with pytest.raises(ValueError, match="retrieval_receipt_incomplete"):
        _root_result(agent, ["Q2"])
    agent._current.state["sets_meta"]["ActualSet"]["retrieval_receipt"]["complete"] = True
    with pytest.raises(ValueError, match="retrieval_receipt_mismatch"):
        _root_result(agent, ["Q2"])


def test_summary_retains_failed_questions_and_requires_complete_parity():
    rows = [
        {"mode": "retrieve_tree", "status": "passed", "final_parity": {"passed": True},
         "continuation_passed": True,
         "source_root_count": 1,
         "roots": [{"status": "passed", "tool_wall_seconds": .1}],
         "synthesis_wall_seconds": .2},
        {"mode": "retrieve_tree", "status": "root_not_recalled", "source_root_count": 1,
         "roots": [{"status": "root_not_recalled", "tool_wall_seconds": .3}],
         "synthesis_wall_seconds": .4},
        {"mode": "retrieve_tree", "status": "initialization_failed", "roots": []},
    ]
    report = summarize(rows, "retrieve_tree")
    assert report["questions"] == 3 and report["full_answer_pass_rate"] == 1 / 3
    assert report["root_coverage"] == .5
    assert report["question_root_coverage"] == 1 / 3
    assert report["root_check_unavailable_questions"] == 1
    assert report["rollout_pass_rate"] == 1 / 3
    assert report["tool_wall"]["p95_seconds"] == .3
    assert failure_category({"roots": [{"status": "passed"}], "env_score": 1,
                             "final_parity": {"passed": False}}) == "final_answer_mismatch"
    class_only = {"mode": "retrieve_tree", "status": "passed", "source_root_count": 0,
                  "roots": [], "final_parity": {"passed": True}}
    augmented = summarize(rows + [class_only], "retrieve_tree")
    assert augmented["question_root_denominator"] == 3
    assert augmented["question_root_coverage"] == 1 / 3
    assert augmented["questions_without_entity_roots"] == 1
    assert augmented["full_answer_pass_rate"] == .5


def test_large_reference_checker_checks_full_membership_without_enumeration():
    calls = []
    def forbidden(*args, **kwargs):
        pytest.fail("Large reference verification must not enumerate its complete denotation")
    def membership(expression, expected_ids):
        calls.append((expression, expected_ids))
        return {"status": "ok", "complete": True, "matched_ids": ["m.expected"]}
    expression = {"op": "retrieval_ref", "ref": "opaque_immutable_ref", "size": 1_000_000}
    agent = SimpleNamespace(gfunc=SimpleNamespace(materialize_backend_expr=forbidden,
        count_backend_expr=lambda expression: {"status": "ok", "value": 1_000_000},
        backend_expr_membership=membership), starting_point_policy=SimpleNamespace(name="retrieve_tree"),
        _current=SimpleNamespace(state={"last_set_id": "ActualSet", "sets_meta": {"ActualSet": {
            "members": ["m.preview"], "exact_size": 1_000_000, "backend_expr": expression,
            "retrieval_receipt": {"complete": True, "candidate_count": 1_000_000, "candidate_digest": "from_frozen_owner"}}}}))
    result = _root_result(agent, ["m.expected"])
    assert result["covered"] and result["members_sha256"] is None
    assert result["membership_verification"] == "backend_expression_membership_and_count"
    assert calls == [(expression, ("m.expected",))]
