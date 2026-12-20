"""Shared runtime-trace and offline-oracle data contracts.

The runtime trace is evidence produced by an online execution.  It must never
contain an oracle plan, an expected action, a gold answer, or a value derived
from any of those objects.  Oracle annotations are persisted separately and
may be joined to a runtime trace only by offline tooling.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple


RUNTIME_TRACE_SCHEMA_VERSION = "actview_runtime_trace_v1"
RUNTIME_DECISION_SCHEMA_VERSION = "actview_runtime_decision_v1"
ORACLE_ANNOTATION_SCHEMA_VERSION = "actview_oracle_annotation_v1"


# These fields are annotation-side concepts.  Keeping the list in the protocol
# package gives runtime, persistence, and audits one fail-closed definition.
_ORACLE_ONLY_KEYS = frozenset(
    {
        "dynamic_gt",
        "expand_suggestion",
        "finish_probe",
        "compiler_status",
        "oracle_expected_action",
        "oracle_expected_action_text",
        "oracle_result_fingerprint",
        "oracle_step",
        "oracle_step_index",
        "oracle_step_uid",
        "plan_action",
        "plan_linear",
        "plan_step_to_exec_step",
        "planner_source",
        "runtime_plan_status",
        "steps_compact",
    }
)

_ORACLE_ONLY_SOURCES = frozenset(
    {
        "dataset_answer",
        "offline_oracle_annotation_dag",
        "oracle_expected_action_from_step",
        "plan_action",
        "plan_action_visible_set_alias",
    }
)


def _copy_mapping(value: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    return copy.deepcopy(dict(value or {}))


@dataclass(frozen=True)
class RuntimeDecisionSnapshot:
    """Model-visible runtime state captured before one action decision."""

    phase: str
    state_refs: Mapping[str, Any]
    frontier: Mapping[str, Any]
    frontier_digest: str
    stage_timeline_idx: Optional[int] = None
    action_counter_before: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "schema_version": RUNTIME_DECISION_SCHEMA_VERSION,
            "phase": str(self.phase or ""),
            "state_refs": _copy_mapping(self.state_refs),
            "executable_frontier": _copy_mapping(self.frontier),
            "executable_frontier_digest": str(self.frontier_digest or ""),
        }
        if self.stage_timeline_idx is not None:
            payload["stage_timeline_idx"] = int(self.stage_timeline_idx)
        if self.action_counter_before is not None:
            payload["action_counter_before"] = int(self.action_counter_before)
        return payload


@dataclass(frozen=True)
class OracleAnnotation:
    """Gold-derived plan metadata stored outside the runtime trace tree."""

    qid: str
    question: str
    planner_source: str
    compiler_status: str
    runtime_plan_status: str
    plan_linear: Sequence[Mapping[str, Any]] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": ORACLE_ANNOTATION_SCHEMA_VERSION,
            "qid": str(self.qid or ""),
            "question": str(self.question or ""),
            "planner_source": str(self.planner_source or ""),
            "compiler_status": str(self.compiler_status or ""),
            "runtime_plan_status": str(self.runtime_plan_status or ""),
            "plan_linear": [copy.deepcopy(dict(step)) for step in self.plan_linear],
        }


def oracle_leak_paths(value: Any, *, path: str = "$") -> Tuple[str, ...]:
    """Return structured oracle-only fields found in a runtime payload."""

    leaks = []
    if isinstance(value, Mapping):
        for raw_key, child in value.items():
            key = str(raw_key)
            child_path = f"{path}.{key}"
            if key in _ORACLE_ONLY_KEYS:
                leaks.append(child_path)
            if key == "source" and str(child or "") in _ORACLE_ONLY_SOURCES:
                leaks.append(child_path)
            leaks.extend(oracle_leak_paths(child, path=child_path))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            leaks.extend(oracle_leak_paths(child, path=f"{path}[{index}]"))
    return tuple(dict.fromkeys(leaks))


def assert_runtime_payload_oracle_free(value: Any) -> None:
    leaks = oracle_leak_paths(value)
    if leaks:
        preview = ",".join(leaks[:8])
        raise ValueError(f"runtime_trace_contains_oracle_annotation:{preview}")


def runtime_trace_envelope(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate and version one online runtime trace without rewriting it."""

    trace = copy.deepcopy(dict(payload))
    trace["schema_version"] = RUNTIME_TRACE_SCHEMA_VERSION
    assert_runtime_payload_oracle_free(trace)
    return trace


__all__ = [
    "ORACLE_ANNOTATION_SCHEMA_VERSION",
    "RUNTIME_DECISION_SCHEMA_VERSION",
    "RUNTIME_TRACE_SCHEMA_VERSION",
    "OracleAnnotation",
    "RuntimeDecisionSnapshot",
    "assert_runtime_payload_oracle_free",
    "oracle_leak_paths",
    "runtime_trace_envelope",
]
