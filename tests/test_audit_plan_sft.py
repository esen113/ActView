import json
from pathlib import Path

import pytest

from tot.scripts.audit_plan_sft import audit_plan_sft


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _valid_rows() -> list[dict]:
    return [
        {
            "qid": "q1",
            "phase": "thought",
            "step_index": 0,
            "step_kind": "retrieve",
            "state": "Question: alpha\nAnchor pool: m.alpha",
            "action": "I should retrieve the visible anchor.",
        },
        {
            "qid": "q1",
            "phase": "action",
            "step_index": 1,
            "step_kind": "retrieve",
            "state": "Question: alpha\nAnchor pool: m.alpha",
            "action": '{"name":"Retrieve","args":{"mid":"m.alpha"}}',
            "done": False,
        },
        {
            "qid": "q1",
            "phase": "thought",
            "step_index": 2,
            "step_kind": "finish",
            "state": "Registry: S0\nname: Alpha",
            "action": "I can finish from the visible name.",
        },
        {
            "qid": "q1",
            "phase": "action",
            "step_index": 3,
            "step_kind": "finish",
            "state": "Registry: S0\nname: Alpha",
            "action": '{"name":"Finish","args":{"final answer":"Alpha"}}',
            "done": True,
        },
    ]


def test_audit_plan_sft_accepts_partitioned_terminal_trajectory(tmp_path: Path):
    sft = tmp_path / "data.jsonl"
    warnings = tmp_path / "warnings.jsonl"
    qids = tmp_path / "qids.txt"
    _write_jsonl(sft, _valid_rows())
    warnings.write_text('{"qid":"q2","err_codes":["unsupported"]}\n', encoding="utf-8")
    qids.write_text("q1\nq2\n", encoding="utf-8")

    report = audit_plan_sft(
        sft_path=sft,
        warnings_path=warnings,
        selected_qids_path=qids,
        expected_selected_count=2,
        min_retention=0.5,
    )

    assert report["passed"] is True
    assert report["generated_qids"] == 1
    assert report["warning_qids"] == 1


def test_audit_plan_sft_rejects_hidden_argument_and_nonterminal_episode(tmp_path: Path):
    rows = _valid_rows()[:2]
    rows[1]["action"] = '{"name":"Retrieve","args":{"mid":"m.hidden"}}'
    sft = tmp_path / "data.jsonl"
    warnings = tmp_path / "warnings.jsonl"
    qids = tmp_path / "qids.txt"
    _write_jsonl(sft, rows)
    warnings.write_text("", encoding="utf-8")
    qids.write_text("q1\n", encoding="utf-8")

    report = audit_plan_sft(
        sft_path=sft,
        warnings_path=warnings,
        selected_qids_path=qids,
    )

    assert report["passed"] is False
    assert "action_arguments_not_visible" in report["failures"]
    assert "trajectory_without_terminal_finish" in report["failures"]


def _named_query_rows():
    from tot.protocol.evidence import EvidenceFrontier, attest_evidence_frontier

    rows = _valid_rows()
    action = {"name": "ClassSet", "args": {"type": "Play", "value_type": "class_name"}}
    frontier = EvidenceFrontier(question="alpha", protocol_constants={
        "named_resource_reference_v1": {"kind": "protocol"}})
    rows[1].update(resource_reference_mode="named_v2", question="alpha",
                   action=json.dumps(action), action_json=action,
                   meta={"evidence_attestation": attest_evidence_frontier(frontier)})
    assert "Play" not in rows[1]["state"]
    return rows


def _audit_rows(tmp_path, rows):
    sft, warnings, qids = (tmp_path / name for name in ("data.jsonl", "warnings.jsonl", "qids.txt"))
    _write_jsonl(sft, rows)
    warnings.write_text("")
    qids.write_text("q1\n")
    return audit_plan_sft(sft_path=sft, warnings_path=warnings, selected_qids_path=qids)


def test_audit_plan_sft_authorizes_named_query_without_literal_prompt_match(tmp_path):
    assert _audit_rows(tmp_path, _named_query_rows())["passed"] is True


@pytest.mark.parametrize("mutation", ["missing_proof", "tampered_proof", "hidden_set", "different_target"])
def test_audit_plan_sft_named_records_require_real_public_authorization(tmp_path, mutation):
    rows = _named_query_rows()
    if mutation == "missing_proof":
        rows[1]["meta"] = {}
    elif mutation == "tampered_proof":
        rows[1]["meta"]["evidence_attestation"]["frontier"]["question"] = "tampered"
    elif mutation == "hidden_set":
        action = {"name": "NodeFeature", "args": {"from_set": "S99", "attr": "name"}}
        rows[1].update(action=json.dumps(action), action_json=action)
    else:
        rows[1]["action"] = '{"name":"ClassSet","args":{"type":"Rocket","value_type":"class_name"}}'
    report = _audit_rows(tmp_path, rows)
    assert report["passed"] is False
    assert "action_arguments_not_visible" in report["failures"]
