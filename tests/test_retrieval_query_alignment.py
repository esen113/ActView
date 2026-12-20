"""Alignment provenance and fail-closed supervision, independent of the KG."""
import copy
import json
import hashlib
import sys
from types import SimpleNamespace

import pytest

from tot.sft.retrieval_query_alignment import (
    alignment_prompt, freeze_alignment, load_alignment_manifest, validate_plan_alignment,
)


PLAN = [
    {"uid": 0, "kind": "retrieve", "produces": "A", "retrieve": {"anchor_id": "m.person"}},
    {"uid": "award", "kind": "project", "produces": "B", "project": {
        "source": "named_entities", "name": "International Film Award"}},
    {"uid": "join", "kind": "intersect", "produces": "C", "intersect": {"sets": ["A", "B"]}},
]
QUESTION = "Did smith win the IFA?"
LABELS = {"m.person": "Jane Smith"}


def _reply():
    return {"roots": [
        {"step_uid": "0", "status": "aligned", "query": "smith", "reason": "The surname denotes the GT person."},
        {"step_uid": "award", "status": "aligned", "query": "IFA", "reason": "The acronym denotes the GT award."},
    ]}


def _freeze(reply=None, plan=None, question=QUESTION):
    return freeze_alignment("q", question, PLAN if plan is None else plan,
                            _reply() if reply is None else reply,
                            provenance={"model": "offline-test"}, label_for=LABELS.get)


def test_freezes_exact_question_spans_and_preserves_source_plan():
    before = copy.deepcopy(PLAN)
    record = _freeze()
    assert PLAN == before
    assert validate_plan_alignment(PLAN, QUESTION, record) == {"0": "smith", "award": "IFA"}
    assert record["roots"][0]["span"] == [4, 9]
    prompt = alignment_prompt(QUESTION, PLAN, LABELS.get)
    assert "Jane Smith" in prompt and "International Film Award" in prompt
    assert '"join"' not in prompt  # No downstream plan/answer needed by the annotator.


@pytest.mark.parametrize("mutation,error", [
    (lambda record: record.update(question="Another question"), "question_mismatch"),
    (lambda record: record.update(plan_sha256="stale"), "plan_mismatch"),
    (lambda record: record["roots"].pop(), "roots_missing"),
    (lambda record: record["roots"].append(copy.deepcopy(record["roots"][0])), "duplicate"),
    (lambda record: record["roots"][0].update(step_uid="absent"), "unknown"),
    (lambda record: record["roots"][0].update(query="Jane Smith"), "query_not_question_span"),
    (lambda record: record["roots"][0].update(span=[0, 5]), "span_mismatch"),
])
def test_rejects_missing_stale_or_fabricated_supervision(mutation, error):
    record = _freeze()
    mutation(record)
    with pytest.raises(ValueError, match=error):
        validate_plan_alignment(PLAN, QUESTION, record)


def test_unmatched_is_preserved_but_cannot_enter_training():
    reply = _reply()
    reply["roots"][0].update(status="unmatched", query=None, reason="No corresponding wording.")
    record = _freeze(reply)
    assert record["roots"][0]["span"] is None
    with pytest.raises(ValueError, match="unmatched_roots:0"):
        validate_plan_alignment(PLAN, QUESTION, record)
    assert PLAN[0]["retrieve"]["anchor_id"] == "m.person"


def test_no_roots_requires_an_explicit_empty_annotation():
    plan = [{"uid": "all", "kind": "project", "produces": "A", "project": {"source": "all_entities"}}]
    record = _freeze({"roots": []}, plan=plan)
    assert validate_plan_alignment(plan, QUESTION, record) == {}
    with pytest.raises(ValueError, match="record_missing"):
        validate_plan_alignment(plan, QUESTION, None)


def test_manifest_load_rejects_duplicate_qid_and_cli_imports_frozen_response(tmp_path):
    from tot.scripts.align_retrieval_queries import main

    inputs, responses, output = (tmp_path / name for name in ("inputs.jsonl", "responses.jsonl", "frozen.jsonl"))
    inputs.write_text(json.dumps({"qid": "q", "question": QUESTION, "plan": PLAN, "labels": LABELS}) + "\n")
    responses.write_text(json.dumps({"qid": "q", "response": _reply()}) + "\n")
    main(["--inputs", str(inputs), "--responses", str(responses), "--model", "offline-test", "--output", str(output)])
    record = load_alignment_manifest(output)["q"]
    assert validate_plan_alignment(PLAN, QUESTION, record) == {"0": "smith", "award": "IFA"}
    with output.open("a") as stream:
        stream.write(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="qid_duplicate"):
        load_alignment_manifest(output)


def test_invalid_later_response_cannot_publish_a_partial_frozen_manifest(tmp_path):
    from tot.scripts.align_retrieval_queries import main

    inputs, responses, output = (tmp_path / name for name in ("inputs.jsonl", "responses.jsonl", "frozen.jsonl"))
    inputs.write_text("".join(json.dumps({"qid": qid, "question": QUESTION, "plan": PLAN, "labels": LABELS}) + "\n"
                              for qid in ("first", "second")))
    invalid = _reply()
    invalid["roots"][0]["query"] = "Absent canonical name"
    responses.write_text("".join(json.dumps({"qid": qid, "response": reply}) + "\n"
                                 for qid, reply in (("first", _reply()), ("second", invalid))))
    with pytest.raises(ValueError, match="query_not_question_span"):
        main(["--inputs", str(inputs), "--responses", str(responses), "--model", "offline-test", "--output", str(output)])
    assert not output.exists()
    assert not list(tmp_path.glob(".retrieval-alignment-*"))


def _model_cli(tmp_path, monkeypatch, invoke, qids=("q",)):
    from tot.scripts.align_retrieval_queries import main
    monkeypatch.setitem(sys.modules, "tot.llm_factory", SimpleNamespace(
        get_llm=lambda *_args, **_kwargs: SimpleNamespace(invoke=invoke)))
    inputs, config = tmp_path / "inputs.jsonl", tmp_path / "model.json"
    inputs.write_text("".join(json.dumps({"qid": qid, "question": QUESTION, "plan": PLAN,
                                        "labels": LABELS}) + "\n" for qid in qids))
    config.write_text(json.dumps({"model_path": "local-test"}))
    return main, ["--inputs", str(inputs), "--output", str(tmp_path / "frozen.jsonl"),
                  "--llm-backend", "hf_chat", "--llm-config", str(config)]


def test_model_checkpoint_resumes_interruption_and_rejects_stale_source(tmp_path, monkeypatch):
    replies = iter([_reply(), RuntimeError("interrupted"), _reply()])
    calls = []
    def invoke(prompt, **_kwargs):
        calls.append(prompt)
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply
    main, argv = _model_cli(tmp_path, monkeypatch, invoke, qids=("first", "second"))
    argv += ["--checkpoint-dir", str(tmp_path / "checkpoints")]
    with pytest.raises(RuntimeError, match="interrupted"):
        main(argv)
    assert not (tmp_path / "frozen.jsonl").exists()
    assert len(list((tmp_path / "checkpoints").glob("*.jsonl"))) == 1
    main(argv)
    assert len(calls) == 3  # The first valid question was not regenerated.
    assert set(load_alignment_manifest(tmp_path / "frozen.jsonl")) == {"first", "second"}
    inputs = tmp_path / "inputs.jsonl"
    rows = [json.loads(line) for line in inputs.read_text().splitlines()]
    rows[0]["question"] += " Please."
    inputs.write_text("".join(json.dumps(row) + "\n" for row in rows))
    argv[argv.index("--output") + 1] = str(tmp_path / "another.jsonl")
    with pytest.raises(ValueError, match="checkpoint_source_mismatch"):
        main(argv)
    assert len(calls) == 3


def test_model_validation_retry_keeps_question_span_and_records_actual_prompt(tmp_path, monkeypatch):
    invalid = _reply()
    invalid["roots"][0]["query"] = "Jane Smith"
    replies, prompts = iter([invalid, _reply()]), []
    def invoke(prompt, **_kwargs):
        prompts.append(prompt)
        return next(replies)
    main, argv = _model_cli(tmp_path, monkeypatch, invoke)
    main(argv + ["--max-attempts", "2"])
    record = load_alignment_manifest(tmp_path / "frozen.jsonl")["q"]
    assert validate_plan_alignment(PLAN, QUESTION, record)["0"] == "smith"
    assert "query_not_question_span" in prompts[1]
    assert record["provenance"]["validation_retry_count"] == 1
    assert record["provenance"]["annotation_prompt_sha256"] == hashlib.sha256(prompts[1].encode()).hexdigest()


def test_invalid_annotation_rejects_whole_question_without_fabricating_a_root(tmp_path, monkeypatch):
    invalid = _reply()
    invalid["roots"][0]["query"] = "Jane Smith"
    main, argv = _model_cli(tmp_path, monkeypatch, lambda *_args, **_kwargs: invalid)
    rejects = tmp_path / "rejections.jsonl"
    main(argv + ["--max-attempts", "2", "--rejections-output", str(rejects)])
    assert load_alignment_manifest(tmp_path / "frozen.jsonl") == {}
    rejected = load_alignment_manifest(rejects)["q"]
    assert rejected["status"] == "annotation_invalid" and rejected["attempts"] == 2
    assert "query_not_question_span" in rejected["reason"]
