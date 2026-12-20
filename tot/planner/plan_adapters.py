from __future__ import annotations

import copy
import re
from dataclasses import replace
from typing import Any, Callable, Mapping, Optional

from tot.protocol.planning import PlanAdapter, PlanAdapterRegistry, PlanBundle
from tot.protocol.profiles import BenchmarkProfile


class PlanSourceError(ValueError):
    """The declared profile adapter has no usable source annotation."""


def _compiler_or_default(
    compiler: Optional[Callable[..., Any]],
    loader: Callable[[], Callable[..., Any]],
) -> Callable[..., Any]:
    return compiler if callable(compiler) else loader()


def _freebase_compiler() -> Callable[..., Any]:
    from tot.planner.sql2linear_pipeline import compile_query

    return compile_query


def _wikidata_compiler() -> Callable[..., Any]:
    from tot.planner.wikidata_sql2linear_pipeline import compile_query

    return compile_query


def _grailqa_compiler() -> Callable[..., Any]:
    from tot.planner.grailqa_graphquery_pipeline import compile_graph_query

    return compile_graph_query


def _kqapro_compiler() -> Callable[..., Any]:
    from tot.planner.kqapro_kopl_to_plan import compile_program

    return compile_program


def _compile_freebase(*, compiler=None, **kwargs: Any) -> Any:
    return _compiler_or_default(compiler, _freebase_compiler)(**kwargs)


def _compile_wikidata(*, compiler=None, **kwargs: Any) -> Any:
    return _compiler_or_default(compiler, _wikidata_compiler)(**kwargs)


def _compile_grailqa(*, compiler=None, **kwargs: Any) -> Any:
    return _compiler_or_default(compiler, _grailqa_compiler)(**kwargs)


def _compile_kqapro(*, compiler=None, **kwargs: Any) -> Any:
    return _compiler_or_default(compiler, _kqapro_compiler)(**kwargs)


def _sparql_source_kwargs(
    *,
    raw: Mapping[str, Any],
    question: str,
    qid: str,
    services: Mapping[str, Any],
) -> Mapping[str, Any]:
    del qid
    sparql = str(
        raw.get("sparql")
        or raw.get("SPARQL")
        or raw.get("sparql_query")
        or ""
    ).strip()
    if not sparql:
        raise PlanSourceError("missing_planner_source:sparql")
    return {
        "sparql": sparql,
        "question": question,
        "label_resolver": services.get("label_resolver"),
        "property_range_resolver": services.get("property_range_resolver"),
        "backend_expr_materializer": services.get("backend_expr_materializer"),
        "backend_snapshot_hash": str(
            services.get("backend_snapshot_hash") or ""
        ),
        **({"dataset_snapshot_date": services["dataset_snapshot_date"]}
           if "dataset_snapshot_date" in services else {}),
    }


def _wikidata_source_kwargs(
    *,
    raw: Mapping[str, Any],
    question: str,
    qid: str,
    services: Mapping[str, Any],
) -> Mapping[str, Any]:
    kwargs = dict(
        _sparql_source_kwargs(
            raw=raw,
            question=question,
            qid=qid,
            services=services,
        )
    )
    kwargs.pop("property_range_resolver", None)
    kwargs.pop("backend_expr_materializer", None)
    kwargs.pop("backend_snapshot_hash", None)
    kwargs.pop("dataset_snapshot_date", None)
    kwargs["property_info_resolver"] = services.get("property_info_resolver")
    return kwargs


def _grailqa_source_kwargs(
    *,
    raw: Mapping[str, Any],
    question: str,
    qid: str,
    services: Mapping[str, Any],
) -> Mapping[str, Any]:
    del services
    if not isinstance(raw.get("graph_query"), Mapping):
        raise PlanSourceError("missing_planner_source:graph_query")
    return {"raw": dict(raw), "question": question, "qid": qid}


def _kqapro_source_kwargs(
    *,
    raw: Mapping[str, Any],
    question: str,
    qid: str,
    services: Mapping[str, Any],
) -> Mapping[str, Any]:
    del qid
    if not isinstance(raw.get("program"), list):
        raise PlanSourceError("missing_planner_source:program")
    return {
        "program": raw.get("program") or [],
        "question": question,
        "raw": dict(raw),
        "value_type_resolver": services.get("value_type_resolver"),
        "relation_inverse_resolver": services.get("relation_inverse_resolver"),
    }


plan_adapter_registry = PlanAdapterRegistry()
plan_adapter_registry.register(
    PlanAdapter(
        key="freebase_sql2linear",
        compile_fn=_compile_freebase,
        planner_source="freebase_sql2linear",
        source_fn=_sparql_source_kwargs,
    )
)
plan_adapter_registry.register(
    PlanAdapter(
        key="wikidata_sql2linear",
        compile_fn=_compile_wikidata,
        planner_source="wikidata_sql2linear",
        source_fn=_wikidata_source_kwargs,
    )
)
plan_adapter_registry.register(
    PlanAdapter(
        key="grailqa_graph_query",
        compile_fn=_compile_grailqa,
        planner_source="grailqa_graph_query",
        source_fn=_grailqa_source_kwargs,
    )
)
plan_adapter_registry.register(
    PlanAdapter(
        key="kqapro_kopl",
        compile_fn=_compile_kqapro,
        planner_source="kqapro_kopl",
        source_fn=_kqapro_source_kwargs,
    )
)


def compile_plan(
    adapter_key: str,
    *,
    compiler: Optional[Callable[..., Any]] = None,
    **kwargs: Any,
) -> tuple[PlanBundle, Any]:
    """Compile through one explicit adapter; no adapter performs fallback."""

    adapter = plan_adapter_registry.resolve(adapter_key)
    return adapter.compile(compiler=compiler, **kwargs)


def _webqsp_topic_anchor_fallback(
    bundle: PlanBundle,
    raw: Mapping[str, Any],
) -> PlanBundle:
    if bundle.compiler_status not in {"unsupported", "invalid_plan"}:
        return bundle
    mid = str(raw.get("topic_entity_mid") or "").strip()
    if mid.startswith(("ns:", "fb:")):
        mid = mid.split(":", 1)[1]
    if not re.fullmatch(r"m\.[A-Za-z0-9_\-]+", mid):
        return bundle
    name = str(raw.get("topic_entity_name") or "").strip()
    provenance = raw.get("parse_provenance")
    if not isinstance(provenance, Mapping):
        provenance = {}
    fallback_provenance = {
        "source": "official_webqsp_topic_entity",
        "topic_entity_mid": mid,
        "topic_entity_name": name,
        "parse": copy.deepcopy(dict(provenance)),
    }
    step = {
        "uid": "s0",
        "kind": "retrieve",
        "produces": "S0",
        "produces_type": None,
        "requires": [],
        "retrieve": {
            "anchor_id": mid,
            "keyword": name or mid,
            "provenance": {
                "source": "official_webqsp_topic_entity",
                "parse_id": provenance.get("parse_id"),
                "parse_index": provenance.get("parse_index"),
            },
        },
    }
    extensions = dict(bundle.extensions)
    extensions.update(
        {
            "source_linear": copy.deepcopy(list(bundle.linear)),
            "fallback_provenance": fallback_provenance,
        }
    )
    return replace(
        bundle,
        linear=(step,),
        resolved_entities={name: mid} if name else {},
        runtime_plan_status="topic_anchor_fallback",
        extensions=extensions,
    )


def apply_profile_plan_fallback(
    profile: BenchmarkProfile,
    bundle: PlanBundle,
    raw: Mapping[str, Any],
) -> PlanBundle:
    """Apply a declared, provenance-carrying profile fallback only."""

    fallback_key = str(profile.plan_fallback or "").strip()
    if not fallback_key:
        return bundle
    fallback = _PLAN_FALLBACKS.get(fallback_key)
    if fallback is None:
        raise PlanSourceError(f"unknown_plan_fallback:{fallback_key}")
    return fallback(bundle, raw)


_PLAN_FALLBACKS = {
    "webqsp_topic_anchor": _webqsp_topic_anchor_fallback,
}


def collect_runtime_plan_services(
    agent: Any,
    *,
    backend_snapshot_hash: str = "",
) -> dict[str, Any]:
    """Collect optional compiler services without selecting a benchmark."""

    gfunc = getattr(agent, "gfunc", None)
    return {
        "label_resolver": getattr(agent, "_label_for", None),
        "property_info_resolver": getattr(gfunc, "property_info", None),
        "property_range_resolver": getattr(gfunc, "property_expected_type", None),
        "value_type_resolver": getattr(gfunc, "property_value_type", None),
        "relation_inverse_resolver": getattr(gfunc, "relation_has_reciprocal_membership", None),
        "backend_expr_materializer": getattr(
            gfunc, "materialize_backend_expr", None
        ),
        "backend_snapshot_hash": str(backend_snapshot_hash or ""),
    }


def compile_profile_plan(
    profile: BenchmarkProfile,
    *,
    raw: Mapping[str, Any],
    question: str,
    qid: str,
    label_resolver: Optional[Callable[..., Any]] = None,
    property_info_resolver: Optional[Callable[..., Any]] = None,
    property_range_resolver: Optional[Callable[..., Any]] = None,
    value_type_resolver: Optional[Callable[..., Any]] = None,
    relation_inverse_resolver: Optional[Callable[..., Any]] = None,
    backend_expr_materializer: Optional[Callable[..., Any]] = None,
    backend_snapshot_hash: str = "",
    compiler: Optional[Callable[..., Any]] = None,
) -> tuple[PlanBundle, Any]:
    """Compile the one source declared by a benchmark profile.

    This function owns source-field dispatch. It never changes adapter after a
    compiler error, so callers cannot silently turn graph-query failures into a
    different SPARQL plan.
    """

    raw_mapping = dict(raw or {})
    adapter = plan_adapter_registry.resolve(profile.plan_adapter)
    bundle, pipeline_output = adapter.compile_source(
        raw=raw_mapping,
        question=question,
        qid=qid,
        services={
            "label_resolver": label_resolver,
            "property_info_resolver": property_info_resolver,
            "property_range_resolver": property_range_resolver,
            "value_type_resolver": value_type_resolver,
            "relation_inverse_resolver": relation_inverse_resolver,
            "backend_expr_materializer": backend_expr_materializer,
            "backend_snapshot_hash": backend_snapshot_hash,
            "dataset_snapshot_date": profile.dataset_snapshot_date,
        },
        compiler=compiler,
    )
    bundle = apply_profile_plan_fallback(profile, bundle, raw_mapping)
    return bundle, pipeline_output


__all__ = [
    "PlanSourceError",
    "apply_profile_plan_fallback",
    "collect_runtime_plan_services",
    "compile_plan",
    "compile_profile_plan",
    "plan_adapter_registry",
]
