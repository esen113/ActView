from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Optional, Tuple


@dataclass(frozen=True)
class PlanBundle:
    """Canonical, serialisable output of an offline plan adapter."""

    linear: Tuple[Mapping[str, Any], ...] = ()
    resolved_entities: Mapping[str, str] = field(default_factory=dict)
    plan_text: str = ""
    native_plan_text: str = ""
    gated_reasons: Tuple[Any, ...] = ()
    answer_agg: Any = None
    answer_agg_var: Any = None
    planner_source: str = ""
    compiler_status: str = "executable"
    runtime_plan_status: str = "executable"
    plan_validation_issues: Tuple[Mapping[str, Any], ...] = ()
    constraint_records: Tuple[Mapping[str, Any], ...] = ()
    constraint_coverage: float = 1.0
    source_clause_records: Tuple[Mapping[str, Any], ...] = ()
    source_coverage: float = 1.0
    simplification_records: Tuple[Mapping[str, Any], ...] = ()
    extensions: Mapping[str, Any] = field(default_factory=dict)

    @property
    def executable(self) -> bool:
        return (
            self.runtime_plan_status == "executable"
            and not self.plan_validation_issues
            and self.constraint_coverage == 1.0
            and self.source_coverage == 1.0
        )

    def to_dict(self) -> Dict[str, Any]:
        output = {
            "linear": copy.deepcopy(list(self.linear)),
            "resolved_entities": copy.deepcopy(dict(self.resolved_entities)),
            "plan_text": self.plan_text,
            "native_plan_text": self.native_plan_text,
            "gated_reasons": copy.deepcopy(list(self.gated_reasons)),
            "answer_agg": copy.deepcopy(self.answer_agg),
            "answer_agg_var": copy.deepcopy(self.answer_agg_var),
            "planner_source": self.planner_source,
            "compiler_status": self.compiler_status,
            "runtime_plan_status": self.runtime_plan_status,
            "plan_validation_issues": copy.deepcopy(list(self.plan_validation_issues)),
            "constraint_records": copy.deepcopy(list(self.constraint_records)),
            "constraint_coverage": self.constraint_coverage,
            "source_clause_records": copy.deepcopy(list(self.source_clause_records)),
            "source_coverage": self.source_coverage,
            "simplification_records": copy.deepcopy(list(self.simplification_records)),
        }
        for key, value in self.extensions.items():
            if key not in output:
                output[str(key)] = copy.deepcopy(value)
        return output

    def digest(self) -> str:
        raw = json.dumps(
            self.to_dict(),
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def plan_bundle_from_pipeline(
    pipeline_output: Any,
    *,
    planner_source: str,
) -> PlanBundle:
    """Convert compiler output once and fail closed on incomplete coverage."""

    compiler_status = str(getattr(pipeline_output, "status", "executable") or "executable")
    issues = [copy.deepcopy(item) for item in (getattr(pipeline_output, "validation_issues", []) or [])]
    constraints = [copy.deepcopy(item) for item in (getattr(pipeline_output, "constraint_records", []) or [])]
    sources = [copy.deepcopy(item) for item in (getattr(pipeline_output, "source_clause_records", []) or [])]
    try:
        constraint_coverage = float(
            getattr(pipeline_output, "constraint_coverage", 1.0 if not constraints else 0.0)
        )
    except (TypeError, ValueError):
        constraint_coverage = 0.0
    try:
        source_coverage = float(getattr(pipeline_output, "source_coverage", 1.0))
    except (TypeError, ValueError):
        source_coverage = 0.0

    runtime_status = compiler_status
    if compiler_status == "executable" and constraint_coverage != 1.0:
        runtime_status = "invalid_plan"
        issues.append(
            {
                "kind": "incomplete_constraint_coverage",
                "constraint_coverage": constraint_coverage,
            }
        )
    if compiler_status == "executable" and source_coverage != 1.0:
        runtime_status = "invalid_plan"
        issues.append(
            {
                "kind": "incomplete_source_coverage",
                "source_coverage": source_coverage,
            }
        )
    executable = runtime_status == "executable" and not issues
    return PlanBundle(
        linear=tuple(
            copy.deepcopy(list(getattr(pipeline_output, "stage_linear_steps", []) or []))
            if executable
            else []
        ),
        plan_text=str(getattr(pipeline_output, "plan_text", "") or ""),
        native_plan_text=str(getattr(pipeline_output, "L2_native_plan_text", "") or ""),
        gated_reasons=tuple(copy.deepcopy(list(getattr(pipeline_output, "gated_reasons", []) or []))),
        answer_agg=copy.deepcopy(getattr(pipeline_output, "answer_agg", None)),
        answer_agg_var=copy.deepcopy(getattr(pipeline_output, "answer_agg_var", None)),
        planner_source=str(planner_source or ""),
        compiler_status=compiler_status,
        runtime_plan_status=runtime_status,
        plan_validation_issues=tuple(issues),
        constraint_records=tuple(constraints),
        constraint_coverage=constraint_coverage,
        source_clause_records=tuple(sources),
        source_coverage=source_coverage,
        simplification_records=tuple(
            copy.deepcopy(list(getattr(pipeline_output, "simplification_records", []) or []))
        ),
    )


_PLAN_BUNDLE_FIELDS = frozenset(
    {
        "linear",
        "resolved_entities",
        "plan_text",
        "native_plan_text",
        "gated_reasons",
        "answer_agg",
        "answer_agg_var",
        "planner_source",
        "compiler_status",
        "runtime_plan_status",
        "plan_validation_issues",
        "constraint_records",
        "constraint_coverage",
        "source_clause_records",
        "source_coverage",
        "simplification_records",
    }
)


def plan_bundle_from_mapping(
    mapping: Mapping[str, Any],
    pipeline_output: Any,
    *,
    planner_source: str,
) -> PlanBundle:
    """Preserve adapter-specific metadata while enforcing common coverage gates."""

    base = plan_bundle_from_pipeline(
        pipeline_output,
        planner_source=planner_source,
    )
    raw = dict(mapping or {})
    extensions = {
        str(key): copy.deepcopy(value)
        for key, value in raw.items()
        if str(key) not in _PLAN_BUNDLE_FIELDS
    }
    executable = base.executable
    linear = tuple(copy.deepcopy(list(raw.get("linear") or base.linear))) if executable else ()
    return PlanBundle(
        linear=linear,
        resolved_entities=copy.deepcopy(
            dict(raw.get("resolved_entities") or base.resolved_entities)
        ),
        plan_text=str(raw.get("plan_text") or base.plan_text),
        native_plan_text=str(raw.get("native_plan_text") or base.native_plan_text),
        gated_reasons=tuple(
            copy.deepcopy(list(raw.get("gated_reasons") or base.gated_reasons))
        ),
        answer_agg=copy.deepcopy(
            raw.get("answer_agg") if "answer_agg" in raw else base.answer_agg
        ),
        answer_agg_var=copy.deepcopy(
            raw.get("answer_agg_var")
            if "answer_agg_var" in raw
            else base.answer_agg_var
        ),
        planner_source=str(raw.get("planner_source") or planner_source),
        compiler_status=base.compiler_status,
        runtime_plan_status=base.runtime_plan_status,
        plan_validation_issues=base.plan_validation_issues,
        constraint_records=base.constraint_records,
        constraint_coverage=base.constraint_coverage,
        source_clause_records=base.source_clause_records,
        source_coverage=base.source_coverage,
        simplification_records=base.simplification_records,
        extensions=extensions,
    )


def normalize_compiler_result(
    result: Any,
    *,
    planner_source: str,
) -> Tuple[PlanBundle, Any]:
    """Normalize either a pipeline output or ``(bundle, pipeline)`` result."""

    if (
        isinstance(result, tuple)
        and len(result) == 2
        and isinstance(result[0], Mapping)
    ):
        raw_bundle, pipeline_output = result
        return (
            plan_bundle_from_mapping(
                raw_bundle,
                pipeline_output,
                planner_source=planner_source,
            ),
            pipeline_output,
        )
    return (
        plan_bundle_from_pipeline(result, planner_source=planner_source),
        result,
    )


@dataclass(frozen=True)
class PlanAdapter:
    key: str
    compile_fn: Callable[..., Any]
    planner_source: str
    source_fn: Optional[Callable[..., Mapping[str, Any]]] = None
    normalize_fn: Callable[..., Tuple[PlanBundle, Any]] = normalize_compiler_result

    def compile(self, **kwargs: Any) -> Tuple[PlanBundle, Any]:
        output = self.compile_fn(**kwargs)
        bundle, pipeline = self.normalize_fn(output, planner_source=self.planner_source)
        from tot.runtime_contract import resolve_history_policy

        if resolve_history_policy().linear:
            from tot.planner.plan_schedule import schedule_plan_bundle

            bundle = schedule_plan_bundle(bundle)
        return bundle, pipeline

    def compile_source(
        self,
        *,
        raw: Mapping[str, Any],
        question: str,
        qid: str,
        services: Mapping[str, Any],
        compiler: Optional[Callable[..., Any]] = None,
    ) -> Tuple[PlanBundle, Any]:
        if self.source_fn is None:
            raise ValueError(f"plan_adapter_source_fn_missing:{self.key}")
        kwargs = dict(
            self.source_fn(
                raw=raw,
                question=question,
                qid=qid,
                services=services,
            )
        )
        return self.compile(compiler=compiler, **kwargs)


class PlanAdapterRegistry:
    """Explicit compiler registry; adapters never choose a hidden fallback."""

    def __init__(self) -> None:
        self._adapters: Dict[str, PlanAdapter] = {}

    def register(self, adapter: PlanAdapter) -> None:
        key = str(adapter.key or "").strip().lower()
        if not key:
            raise ValueError("plan_adapter_key_empty")
        if key in self._adapters and self._adapters[key] != adapter:
            raise ValueError(f"plan_adapter_already_registered:{key}")
        self._adapters[key] = adapter

    def resolve(self, key: str) -> PlanAdapter:
        normalised = str(key or "").strip().lower()
        adapter = self._adapters.get(normalised)
        if adapter is None:
            raise KeyError(f"unknown_plan_adapter:{key}")
        return adapter

    def keys(self) -> Tuple[str, ...]:
        return tuple(sorted(self._adapters))


__all__ = [
    "PlanAdapter",
    "PlanAdapterRegistry",
    "PlanBundle",
    "normalize_compiler_result",
    "plan_bundle_from_mapping",
    "plan_bundle_from_pipeline",
]
