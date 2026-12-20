from pathlib import Path
import subprocess
from types import SimpleNamespace

from tot.protocol.authorization import authorize
from tot.protocol.catalog import SchemaEntry
from tot.protocol.evidence import EvidenceFrontier, attest_evidence_frontier
from tot.sft.validation_certificate import (
    _source_worktree_hash,
    build_run_manifest,
    build_validation_certificate,
    certificate_failure_fields,
    sampled_snapshot_hash,
)


def _manifest():
    return {
        "manifest_id": "manifest",
        "git_commit": "commit",
        "git_dirty": True,
        "source_worktree_hash": "source",
        "protocol_version": "protocol",
        "ontology": {"hash": "ontology"},
        "freebase_snapshot": {"hash": "snapshot", "method": "sampled"},
        "environment_hash": "environment",
        "generation_command_hash": "command",
        "generation_args_hash": "args",
    }


def _pipeline(
    *,
    coverage=1.0,
    source_coverage=1.0,
    issues=None,
    status="executable",
):
    return SimpleNamespace(
        status=status,
        constraint_coverage=coverage,
        source_coverage=source_coverage,
        validation_issues=list(issues or []),
        constraint_records=[
            {
                "source_filter_id": "F0",
                "status": "lowered",
                "lowered_plan_step": "P2",
            }
        ],
    )


def _frontier(*, question="Which item is named Alice?", fields=("name",)):
    source = {"kind": "observation", "observation_id": "O0"}
    return EvidenceFrontier(
        question=question,
        sets={"S0": source},
        fields={"set:S0": {field: source for field in fields}},
        values={"set:S0": {"name": {"Alice": source}}},
        surfaces_by_set={"S0": {"feature_keys": tuple(fields)}},
        schema_frontiers={"entity_set:S0": {
            "entries": [SchemaEntry(field, ("filter", "project"), value_types=("string",)).to_dict() for field in fields],
            "bindings": [{"entry_id": field, "capabilities": ["filter", "project"], "value_types": ["string"]} for field in fields],
            "source": source,
        }},
    )


def _grounding_meta(action, frontier, *, grounding=True):
    result = authorize(action, frontier)
    provenance = result.to_dict()
    provenance.update(
        {
            "valid": bool(grounding and result.allowed),
            "allowed": bool(grounding and result.allowed),
            "requirements_complete": bool(grounding and result.allowed),
            "grounding_action": action,
            "frontier": frontier.to_dict(include_sources=False),
            "frontier_digest": frontier.digest,
            "uses_backend_probe": False,
            "uses_gold_plan": False,
        }
    )
    return {
        "authorization": {"valid": bool(grounding and result.allowed)},
        "grounding_provenance": provenance,
        "evidence_attestation": attest_evidence_frontier(frontier),
    }


def _records(*, helper=False, grounding=True, contract="online", state="public prompt"):
    frontier = _frontier()
    filter_action = {
        "name": "Filter",
        "args": {"from_set": "S0", "attr": "name", "value": "Alice"},
    }
    meta = _grounding_meta(filter_action, frontier, grounding=grounding)
    if helper:
        meta["backend_expr_exec"] = {
            "reason": "helper_relation_filter_legacy_attested"
        }
    finish_action = {"name": "Finish", "args": {"final answer": "Alice"}}
    return [
        {
            "step_index": 0,
            "phase": "action",
            "question": frontier.question,
            "state": state,
            "state_linear": state,
            "action_json": filter_action,
            "execution_contract": contract,
            "meta": meta,
        },
        {
            "step_index": 1,
            "phase": "action",
            "question": frontier.question,
            "state": state,
            "state_linear": state,
            "action_json": finish_action,
            "execution_contract": contract,
            "meta": _grounding_meta(finish_action, frontier),
        },
    ]


def test_certificate_independently_authorizes_public_boolean_finish():
    source = {
        "kind": "observation",
        "observation_id": "O1",
        "surface": "typed_result",
        "result_kind": "boolean",
    }
    frontier = EvidenceFrontier(
        question="Is it true?",
        sets={"S0": source},
        fields={"set:S0": {"value": source}},
        values={"set:S0": {"value": {"True": source}}},
    )
    action = {"name": "Finish", "args": {"final answer": "yes"}}
    record = {
        "step_index": 0,
        "phase": "action",
        "question": frontier.question,
        "state": "Value: true",
        "state_linear": "Value: true",
        "action_json": action,
        "execution_contract": "online",
        "meta": _grounding_meta(action, frontier),
    }

    certificate = _certificate(qid="bool", records=[record])

    assert certificate["pre_action_grounding_valid"] is True
    assert certificate["audit"]["independent_authorization_failure_steps"] == []


def test_certificate_independently_authorizes_complete_empty_projection():
    frontier = _frontier()
    frontier.values = {}
    frontier.feature_reads = {"set:S0": {"name": {
        "requested_field": "name", "complete": True, "status": "complete", "values": [],
        "source": {"kind": "observation", "observation_id": "O2"},
    }}}
    action = {"name": "Finish", "args": {"final answer": []}}
    record = {
        "step_index": 0, "phase": "action", "question": frontier.question,
        "state": "NodeFeature: [] (complete)", "state_linear": "NodeFeature: [] (complete)",
        "action_json": action, "execution_contract": "online",
        "meta": _grounding_meta(action, frontier),
    }
    certificate = _certificate(records=[record])
    assert certificate["pre_action_grounding_valid"] is True
    assert certificate["audit"]["independent_authorization_failure_steps"] == []
    assert certificate["audit"]["authorization_mismatch_steps"] == []


def _certificate(**overrides):
    args = {
        "qid": "q1",
        "records": _records(),
        "pipeline_output": _pipeline(),
        "final_parity": {
            "status": "passed",
            "plan_gold_match": True,
            "gold_official_match": True,
            "plan_official_match": True,
        },
        "agent": SimpleNamespace(
            public_sft_execution_only=True,
            oracle_plan_runtime=False,
            show_plan_hints=False,
        ),
        "run_manifest": _manifest(),
        "raw_sample": {},
    }
    args.update(overrides)
    return build_validation_certificate(**args)


def test_certificate_passes_only_complete_public_trajectory():
    certificate = _certificate()

    assert certificate["passed"] is True
    assert certificate["constraint_coverage"] == 1.0
    assert certificate["source_coverage"] == 1.0
    assert certificate_failure_fields(certificate) == []


def test_certificate_rejects_missing_public_grounding():
    certificate = _certificate(records=_records(grounding=False))

    assert certificate["passed"] is False
    assert certificate_failure_fields(certificate) == ["pre_action_grounding_valid"]


def test_certificate_rejects_grounding_from_a_different_action():
    records = _records()
    records[0]["meta"]["grounding_provenance"]["grounding_action"] = {
        "name": "Filter",
        "args": {"from_set": "S9"},
    }

    certificate = _certificate(records=records)

    assert certificate["passed"] is False
    assert certificate_failure_fields(certificate) == ["pre_action_grounding_valid"]


def test_certificate_rejects_frontier_tampering_even_with_matching_runtime_claim():
    records = _records()
    attestation = records[0]["meta"]["evidence_attestation"]
    attestation["frontier"]["sets"].append("S9")

    certificate = _certificate(records=records)

    assert certificate["passed"] is False
    assert certificate["audit"]["frontier_failure_steps"] == [0]


def test_certificate_rejects_action_reference_tampering():
    records = _records()
    records[0]["action_json"]["args"]["attr"] = "hidden_field"

    certificate = _certificate(records=records)

    assert certificate["passed"] is False
    assert certificate["audit"]["independent_authorization_failure_steps"] == [0]


def test_certificate_rejects_finish_answer_tampering():
    records = _records()
    records[1]["action_json"]["args"]["final answer"] = "Hidden Answer"

    certificate = _certificate(records=records)

    assert certificate["passed"] is False
    assert certificate["audit"]["independent_authorization_failure_steps"] == [1]


def test_certificate_accepts_tuple_list_wire_equivalence():
    records = _records()
    frontier = _frontier(question="Which item is named Alice or Bob?")
    action = {
        "name": "Filter",
        "args": {
            "from_set": "S0",
            "attr": "name",
            "value": ["Alice", "Bob"],
        },
    }
    records[0]["action_json"] = action
    records[0]["question"] = frontier.question
    records[0]["meta"] = _grounding_meta(action, frontier)
    records[0]["meta"]["grounding_provenance"]["grounding_action"]["args"][
        "value"
    ] = ("Alice", "Bob")

    certificate = _certificate(records=records)

    assert certificate["passed"] is True


def test_certificate_rejects_legacy_helper_even_when_action_succeeded():
    certificate = _certificate(records=_records(helper=True))

    assert certificate["public_execution_only"] is False
    assert "public_execution_only" in certificate_failure_fields(certificate)


def test_certificate_rejects_incomplete_constraint_coverage():
    certificate = _certificate(pipeline_output=_pipeline(coverage=0.5))

    assert certificate["constraint_coverage"] == 0.5
    assert certificate["variable_binding_valid"] is True
    assert certificate_failure_fields(certificate) == ["constraint_coverage"]


def test_certificate_rejects_incomplete_source_coverage():
    certificate = _certificate(
        pipeline_output=_pipeline(source_coverage=0.5),
    )

    assert certificate["source_coverage"] == 0.5
    assert certificate["variable_binding_valid"] is False
    assert certificate_failure_fields(certificate) == [
        "source_coverage",
        "variable_binding_valid",
    ]


def test_certificate_accepts_generic_exact_parity():
    certificate = _certificate(
        final_parity={"status": "passed", "passed": True},
    )

    assert certificate["gold_denotation_parity"] is True
    assert certificate["official_answer_parity"] is True
    assert certificate["passed"] is True


def test_any_hit_certificate_states_weaker_criterion_without_claiming_exact():
    certificate = _certificate(final_parity={
        "status": "passed", "passed": True, "answer_criterion": "any_hit",
        "answer_basis": "official_answers", "criterion_passed": True,
        "plan_official_any_hit": True, "plan_gold_match": False,
        "plan_official_match": False, "gold_official_match": True,
        "exact_evaluation_status": "compiler_runtime_failure",
        "any_hit_evidence": "full_expression_intersection",
        "any_hit_witness": {"count": 1, "sample": ["m.a"]},
    })
    assert certificate["passed"] is True
    assert certificate["schema_version"] == "trajectory_validation_certificate_v2"
    assert certificate["answer_criterion"] == "any_hit"
    assert certificate["answer_criterion_passed"] is True
    assert certificate["gold_denotation_parity"] is False
    assert certificate["official_answer_parity"] is False
    assert certificate_failure_fields(certificate) == []
    assert "answer_criterion_mismatch" in certificate_failure_fields(certificate, answer_criterion="exact")


def test_any_hit_certificate_preserves_unrequested_exact_diagnostics_as_unknown():
    certificate = _certificate(final_parity={
        "status": "passed", "passed": True, "answer_criterion": "any_hit",
        "answer_basis": "official_answers", "criterion_passed": True,
        "plan_official_any_hit": True, "plan_gold_match": None,
        "plan_official_match": None, "gold_official_match": None,
        "exact_evaluation_status": "not_requested", "gold_sparql_status": "not_requested",
        "any_hit_evidence": "full_expression_intersection",
        "any_hit_witness": {"count": 1, "sample": ["m.a"]},
    })
    assert certificate["passed"] is True
    assert certificate["gold_denotation_parity"] is None
    assert certificate["official_answer_parity"] is None
    assert certificate["audit"]["exact_evaluation_status"] == "not_requested"
    assert certificate["audit"]["gold_sparql_status"] == "not_requested"
    assert certificate_failure_fields(certificate) == []


def test_any_hit_certificate_keeps_other_execution_gates():
    certificate = _certificate(records=_records(helper=True), final_parity={
        "status": "passed", "passed": True, "answer_criterion": "any_hit",
        "answer_basis": "official_answers", "criterion_passed": True,
        "plan_official_any_hit": True, "plan_gold_match": False,
        "plan_official_match": False, "gold_official_match": True,
    })
    assert certificate["answer_criterion_passed"] is True
    assert certificate["passed"] is False
    assert certificate_failure_fields(certificate) == ["public_execution_only"]


def test_any_hit_certificate_rejects_unknown_or_nonofficial_hit():
    for hit, basis in ((None, "official_answers"), (True, "teacher_finish")):
        certificate = _certificate(final_parity={
            "status": "passed", "passed": True, "answer_criterion": "any_hit",
            "answer_basis": basis, "criterion_passed": True, "plan_official_any_hit": hit,
            "plan_gold_match": False, "plan_official_match": False, "gold_official_match": True})
        assert certificate["passed"] is False
        assert "answer_criterion_passed" in certificate_failure_fields(certificate)


def test_certificate_uses_cross_benchmark_plan_bundle_without_sql_pipeline():
    plan_bundle = {
        "compiler_status": "executable",
        "runtime_plan_status": "executable",
        "plan_validation_issues": [],
        "constraint_records": [],
        "constraint_coverage": 1.0,
        "source_clause_records": [],
        "source_coverage": 1.0,
        "planner_source": "grailqa_graph_query",
    }

    certificate = _certificate(
        pipeline_output=None,
        plan_bundle=plan_bundle,
    )

    assert certificate["passed"] is True
    assert certificate["variable_binding_valid"] is True
    assert certificate["audit"]["plan_contract_source"] == "plan_bundle"


def test_certificate_fails_closed_on_invalid_cross_benchmark_plan_bundle():
    plan_bundle = {
        "compiler_status": "executable",
        "runtime_plan_status": "invalid_plan",
        "plan_validation_issues": [{"kind": "unbound_variable"}],
        "constraint_records": [],
        "constraint_coverage": 1.0,
        "source_clause_records": [],
        "source_coverage": 1.0,
    }

    certificate = _certificate(
        pipeline_output=_pipeline(),
        plan_bundle=plan_bundle,
    )

    assert certificate["passed"] is False
    assert certificate["variable_binding_valid"] is False
    assert certificate["audit"]["compiler_status"] == "invalid_plan"


def test_certificate_rejects_gold_graph_query_and_program_in_prompt():
    graph_query = {
        "nodes": [{"nid": 0, "id": "people.person", "node_type": "class"}],
        "edges": [{"start": 0, "end": 1, "relation": "people.person.spouse_s"}],
    }
    program = [
        {"function": "Find", "inputs": ["Alice"], "dependencies": []},
        {"function": "Relate", "inputs": ["spouse"], "dependencies": [0]},
    ]
    graph_query_text = __import__("json").dumps(
        graph_query,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    program_text = __import__("json").dumps(
        program,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    certificate = _certificate(
        records=_records(state=f"{graph_query_text}\n{program_text}"),
        raw_sample={"graph_query": graph_query, "program": program},
    )

    assert certificate["gold_leak_check"] is False
    assert {hit["source"] for hit in certificate["audit"]["gold_leak_hits"]} == {
        "graph_query",
        "program",
    }


def test_certificate_rejects_gold_sparql_in_prompt():
    sparql = "SELECT DISTINCT ?x WHERE { ns:m.abc ns:people.person.spouse_s ?x . }"
    certificate = _certificate(
        records=_records(state=f"public prompt\n{sparql}"),
        raw_sample={"Parses": [{"Sparql": sparql}]},
    )

    assert certificate["gold_leak_check"] is False
    assert certificate["audit"]["gold_leak_hits"]


def test_certificate_rejects_gold_sparql_in_observation():
    sparql = "SELECT DISTINCT ?x WHERE { ns:m.abc ns:people.person.spouse_s ?x . }"
    records = _records()
    records[0]["observation"] = f"backend output\n{sparql}"

    certificate = _certificate(
        records=records,
        raw_sample={"sparql": sparql},
    )

    assert certificate["gold_leak_check"] is False
    assert certificate["audit"]["gold_leak_hits"] == [
        {"step_index": 0, "field": "observation", "source": "sparql"}
    ]


def test_sampled_snapshot_hash_is_stable_and_content_sensitive(tmp_path):
    path = tmp_path / "virtuoso.db"
    path.write_bytes(bytes(range(256)) * 100)
    first = sampled_snapshot_hash(path, chunk_size=1024)
    second = sampled_snapshot_hash(path, chunk_size=1024)
    assert first["hash"] == second["hash"]

    payload = bytearray(path.read_bytes())
    payload[len(payload) // 2] ^= 0xFF
    path.write_bytes(payload)
    changed = sampled_snapshot_hash(path, chunk_size=1024)
    assert changed["hash"] != first["hash"]


def test_run_manifest_redacts_secrets_and_fingerprints_snapshot(tmp_path):
    repo = tmp_path / "repo"
    (repo / "freebase_fresh_stage").mkdir(parents=True)
    snapshot = repo / "freebase_fresh_stage" / "virtuoso.db"
    snapshot.write_bytes(b"freebase-snapshot")

    manifest = build_run_manifest(
        repo_root=repo,
        kg_backend="freebase_sparql",
        args={"output": Path("out.jsonl")},
        argv=["python", "generate"],
        environ={
            "TOT_ENABLE_REL_FILTER": "0",
            "FREEBASE_DBA_PASSWORD": "do-not-store",
        },
    )

    assert manifest["environment"]["FREEBASE_DBA_PASSWORD"] == "<redacted>"
    assert manifest["environment"]["TOT_ENABLE_REL_FILTER"] == "0"
    assert manifest["freebase_snapshot"]["hash"]
    assert manifest["manifest_id"]
    assert manifest["source_worktree_hash_method"] == "git-diff-and-runtime-python-v3"


def test_source_hash_covers_new_runtime_modules_without_git(tmp_path):
    source = tmp_path / "tot" / "protocol"
    source.mkdir(parents=True)
    (source / "evidence.py").write_text("value = 1\n")
    before = _source_worktree_hash(tmp_path)
    assert before
    new_module = source / "literals.py"
    new_module.write_text("value = 2\n")
    added = _source_worktree_hash(tmp_path)
    assert added != before
    new_module.write_text("value = 3\n")
    assert _source_worktree_hash(tmp_path) != added


def test_source_hash_is_order_independent_and_ignores_generated_data(tmp_path):
    roots = [tmp_path / "one", tmp_path / "two"]
    for root, names in zip(roots, (("a.py", "b.py"), ("b.py", "a.py"))):
        source = root / "tot"
        source.mkdir(parents=True)
        for name in names:
            (source / name).write_text(name)
    expected = _source_worktree_hash(roots[0])
    assert _source_worktree_hash(roots[1]) == expected
    (roots[0] / "tot" / "trajectories.jsonl").write_text('{"qid": "new"}\n')
    assert _source_worktree_hash(roots[0]) == expected


def test_source_hash_uses_git_inventory_with_untracked_modules(tmp_path, monkeypatch):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    source = tmp_path / "tot" / "protocol"
    source.mkdir(parents=True)
    tracked = source / "evidence.py"
    tracked.write_text("value = 1\n")
    subprocess.run(["git", "add", "tot/protocol/evidence.py"], cwd=tmp_path, check=True)
    # Git's inventory, not a recursive scan, owns which source files belong to
    # this checkout. No commit is needed to include a newly staged module.
    (tmp_path / ".gitignore").write_text("tot/archive/\ntot/protocol/evidence.py\n")
    archive = tmp_path / "tot" / "archive"
    archive.mkdir()
    (archive / "old.py").write_text("old = 1\n")

    def no_walk(*args, **kwargs):
        raise AssertionError("Git checkout must not walk generated directories")

    monkeypatch.setattr(Path, "rglob", no_walk)
    before = _source_worktree_hash(tmp_path)
    assert before
    added = source / "literals.py"
    added.write_text("value = 2\n")
    after_add = _source_worktree_hash(tmp_path)
    assert after_add != before
    added.write_text("value = 3\n")
    after_edit = _source_worktree_hash(tmp_path)
    assert after_edit != after_add
    (archive / "old.py").write_text("old = 2\n")
    assert _source_worktree_hash(tmp_path) == after_edit
    tracked.write_text("value = 4\n")
    assert _source_worktree_hash(tmp_path) != after_edit
