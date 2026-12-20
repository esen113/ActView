import json

from tot.source_outcome import (
    classify_prediction_outcome,
    is_system_failure,
    prediction_is_eligible_failure,
    trace_terminal_outcome,
    prediction_score, system_failure_code,
)


def test_context_overflow_is_not_an_eligible_model_failure() -> None:
    row = {
        "qid": "q1",
        "finished": False,
        "gpt4_score": 0.0,
        "error": "context_length_exceeded",
    }

    assert is_system_failure(classify_prediction_outcome(row))
    assert not prediction_is_eligible_failure(row)


def test_unsupported_compiler_status_is_a_system_failure() -> None:
    row = {
        "qid": "q2",
        "finished": False,
        "gpt4_score": 0.0,
        "compiler_status": "unsupported",
    }

    outcome = classify_prediction_outcome(row)

    assert outcome["category"] == "system_failure"
    assert outcome["code"] == "planner_unsupported"
    assert not prediction_is_eligible_failure(row)


def test_wrong_finished_answer_remains_an_eligible_task_failure() -> None:
    row = {"qid": "q3", "finished": True, "gpt4_score": 0.0}

    outcome = classify_prediction_outcome(row)

    assert outcome["category"] == "task_failure"
    assert prediction_is_eligible_failure(row)


def test_qid_only_row_remains_an_explicit_failure_cohort() -> None:
    assert prediction_is_eligible_failure({"qid": "q4"})


def test_selected_judge_does_not_fall_back_to_exact_or_stale_outcome():
    row = {"finished": True, "exact_score": 1, "gpt4_score": 0,
           "terminal_outcome": {"category": "task_success", "code": "score_pass"}}
    assert prediction_is_eligible_failure(row, score_field="gpt4_score")
    del row["gpt4_score"]
    assert prediction_score(row, score_field="gpt4_score") is None
    assert classify_prediction_outcome(row, score_field="gpt4_score")["category"] == "evaluation_unknown"
    assert classify_prediction_outcome({"finished": True})["category"] == "evaluation_unknown"
    row.update(gpt4_score=0, gpt4_score_error="judge unavailable")
    assert classify_prediction_outcome(row, score_field="gpt4_score")["category"] == "evaluation_unknown"


def test_transport_errors_share_the_infrastructure_classifier():
    error = "hop_backend_failed: HTTPConnectionPool(host='localhost'): Read timed out."
    assert system_failure_code(error) == "backend_timeout"
    assert classify_prediction_outcome({"finished": False, "error": error})["category"] == "system_failure"


def test_trace_summary_carries_explicit_system_outcome() -> None:
    trace = {
        "summary": {
            "terminal_outcome": {
                "category": "system_failure",
                "code": "snapshot_missing",
            }
        }
    }

    outcome = trace_terminal_outcome(trace)

    assert outcome == {
        "category": "system_failure",
        "code": "snapshot_missing",
    }
    assert is_system_failure(outcome)
