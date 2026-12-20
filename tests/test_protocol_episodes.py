from __future__ import annotations

from tot.protocol.episodes import (
    EPISODE_CONTRACT_VERSION,
    EpisodeOutcome,
    annotate_episode_record,
    canonical_source_qid,
    source_question,
)
from tot.sft.generate_freebase_plan_sft import _derive_rejected_output_path


def test_source_identity_prefers_explicit_qid() -> None:
    row = {"QuestionId": "WebQTrn-1", "question": "ignored"}

    assert source_question(row) == "ignored"
    assert canonical_source_qid(row) == "WebQTrn-1"


def test_source_identity_without_qid_is_stable_and_content_sensitive() -> None:
    row = {"question": "Who is this?", "answer": "A"}

    first = canonical_source_qid(row)
    second = canonical_source_qid(dict(row))
    changed = canonical_source_qid({**row, "answer": "B"})

    assert first == second
    assert first.startswith("q_who_is_this__")
    assert first != changed


def test_rejected_episode_annotation_is_explicit_and_non_mutating() -> None:
    record = {"qid": "q1", "phase": "action"}
    outcome = EpisodeOutcome.rejected(
        status="warning_filtered",
        error_codes=("value_not_visible",),
    )

    annotated = annotate_episode_record(record, outcome)

    assert "episode_outcome" not in record
    assert annotated["episode_outcome"] == {
        "contract_version": EPISODE_CONTRACT_VERSION,
        "partition": "rejected",
        "status": "warning_filtered",
        "reason": "warning_filtered",
        "error_codes": ["value_not_visible"],
    }


def test_rejected_partition_path_does_not_alias_training_output() -> None:
    assert str(_derive_rejected_output_path("run/train.jsonl")) == (
        "run/train.rejected.jsonl"
    )
