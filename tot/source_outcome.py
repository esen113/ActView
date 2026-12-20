from __future__ import annotations

import math
from typing import Any, Dict, Optional


SYSTEM_FAILURE_CODES = frozenset(
    {
        "anchor_pool_empty",
        "backend_connection_error",
        "backend_query_failed",
        "backend_timeout",
        "backend_unavailable",
        "context_length_exceeded",
        "evaluation_error",
        "evaluator_error",
        "http_error",
        "invalid_plan",
        "linear_compile_failed",
        "missing_planner_source",
        "odbc_error",
        "oom",
        "out_of_memory",
        "planner_unsupported",
        "snapshot_corrupt",
        "snapshot_missing",
    }
)
SYSTEM_COMPILER_STATUSES = frozenset({"unsupported", "invalid_plan"})


def system_failure_code(error: Any) -> Optional[str]:
    """Normalize infrastructure failures for both outcomes and local witnesses."""
    value = str(error or "").strip().lower()
    if value in SYSTEM_FAILURE_CODES:
        return value
    for marker, code in (
        ("backend_timeout", "backend_timeout"),
        ("read timed out", "backend_timeout"),
        ("readtimeout", "backend_timeout"),
        ("connecttimeout", "backend_timeout"),
        ("connection refused", "backend_connection_error"),
        ("connectionerror", "backend_connection_error"),
        ("context_length", "context_length_exceeded"),
        ("cuda_oom", "out_of_memory"),
        ("out_of_memory", "out_of_memory"),
        ("evaluator_failure", "evaluator_error"),
    ):
        if marker in value:
            return code
    return None


def prediction_score(row: Dict[str, Any], *, score_field: Optional[str] = None) -> Optional[float]:
    keys = (score_field,) if score_field else (
        "gpt4_score",
        "hit1",
        "eval_score",
        "exact_score",
        "exact_match",
        "score",
        "rouge_l",
    )
    for key in keys:
        if row.get(key) is None:
            continue
        if row.get(key + "_error") or row.get("score_error"):
            return None
        try:
            value = float(row[key])
            return value if math.isfinite(value) else None
        except (TypeError, ValueError):
            return None
    return None


def make_terminal_outcome(
    category: str,
    code: str,
    **details: Any,
) -> Dict[str, Any]:
    outcome = {
        "category": str(category or "").strip(),
        "code": str(code or "").strip(),
    }
    outcome.update({key: value for key, value in details.items() if value is not None})
    return outcome


def normalize_terminal_outcome(value: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(value, dict):
        return None
    category = str(value.get("category") or "").strip()
    code = str(value.get("code") or "").strip()
    if not category and not code:
        return None
    normalized = dict(value)
    normalized["category"] = category
    normalized["code"] = code
    return normalized


def classify_prediction_outcome(
    row: Dict[str, Any],
    *,
    score_threshold: float = 0.5,
    score_field: Optional[str] = None,
) -> Dict[str, Any]:
    explicit = normalize_terminal_outcome(row.get("terminal_outcome"))
    if explicit and explicit.get("category") == "system_failure":
        return explicit

    compiler_status = str(
        row.get("compiler_status")
        or row.get("source_compiler_status")
        or ""
    ).strip()
    if compiler_status in SYSTEM_COMPILER_STATUSES:
        return make_terminal_outcome(
            "system_failure",
            f"planner_{compiler_status}",
            compiler_status=compiler_status,
        )

    error_code = str(row.get("error") or "").strip()
    system_code = system_failure_code(error_code)
    if system_code:
        return make_terminal_outcome("system_failure", system_code)

    if explicit and score_field is None:
        return explicit

    score = prediction_score(row, score_field=score_field)
    if score is not None and score >= score_threshold:
        return make_terminal_outcome("task_success", "score_pass", score=score)
    if not bool(row.get("finished")):
        return make_terminal_outcome(
            "model_action_failure",
            error_code or "not_finished",
            score=score,
        )
    if score is None:
        return make_terminal_outcome("evaluation_unknown", "score_missing")
    return make_terminal_outcome("task_failure", "answer_mismatch", score=score)


def trace_terminal_outcome(trace: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    summary = trace.get("summary") if isinstance(trace, dict) else None
    if not isinstance(summary, dict):
        return None
    explicit = normalize_terminal_outcome(summary.get("terminal_outcome"))
    if explicit:
        return explicit
    compiler_status = str(summary.get("compiler_status") or "").strip()
    if compiler_status in SYSTEM_COMPILER_STATUSES:
        return make_terminal_outcome(
            "system_failure",
            f"planner_{compiler_status}",
            compiler_status=compiler_status,
        )
    return None


def is_system_failure(outcome: Optional[Dict[str, Any]]) -> bool:
    return bool(outcome and outcome.get("category") == "system_failure")


def prediction_is_eligible_failure(
    row: Dict[str, Any],
    *,
    score_threshold: float = 0.5,
    score_field: Optional[str] = None,
) -> bool:
    outcome = classify_prediction_outcome(row, score_threshold=score_threshold, score_field=score_field)
    return outcome.get("category") in {"task_failure", "model_action_failure"}
