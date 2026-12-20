from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import struct
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from tot.utils.cwq_sparql import (
    normalize_cwq_sparql_for_denotation_parity,
    normalize_cwq_sparql_for_virtuoso,
    normalize_webqsp_sparql_for_denotation_parity,
)
from tot.utils.kqapro_answer import kqapro_exact_match

from .profiles import BenchmarkProfile
from .answers import project_temporal_answer


def parity_value(value: Any) -> str:
    text = str("" if value is None else value).strip()
    if text.startswith("<http://rdf.freebase.com/ns/") and text.endswith(">"):
        text = text[len("<http://rdf.freebase.com/ns/") : -1]
    for prefix in ("http://rdf.freebase.com/ns/", "ns:", "fb:"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
            break
    if "^^" in text:
        text = text.split("^^", 1)[0]
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    return text.strip()


def parity_summary(values: Sequence[str]) -> Dict[str, Any]:
    ordered = sorted({str(value) for value in values if str(value).strip()})
    encoded = json.dumps(ordered, ensure_ascii=False, separators=(",", ":"))
    return {
        "count": len(ordered),
        "sample": ordered[:8],
        "sha256": hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
    }


def normalize_parity_value(value: Any, *, kind: str) -> str:
    text = parity_value(value)
    if not text:
        return ""
    kind_norm = str(kind or "value").strip().lower()
    if kind_norm == "bool":
        lowered = text.casefold()
        if lowered in {"1", "true", "yes"}:
            return "true"
        if lowered in {"0", "false", "no"}:
            return "false"
        return lowered
    if kind_norm == "count":
        try:
            return str(int(Decimal(text)))
        except (InvalidOperation, ValueError, TypeError):
            return text
    if kind_norm == "mid":
        return text
    if kind_norm == "text":
        return " ".join(text.casefold().split())
    temporal = project_temporal_answer(text)
    if temporal is not None:
        return temporal
    try:
        number = Decimal(text)
    except (InvalidOperation, ValueError):
        return " ".join(text.casefold().split())
    normalized = format(number.normalize(), "f")
    return normalized.rstrip("0").rstrip(".") if "." in normalized else normalized


def normalize_parity_values(values: Iterable[Any], *, kind: str) -> List[str]:
    return list(
        dict.fromkeys(
            normalized
            for normalized in (
                normalize_parity_value(value, kind=kind) for value in values
            )
            if normalized
        )
    )


def parity_comparison_key(
    value: Any,
    *,
    kind: str,
    datatype: str = "",
) -> str:
    normalized = normalize_parity_value(value, kind=kind)
    if not normalized or str(kind or "").strip().lower() != "value":
        return normalized
    datatype_local = str(datatype or "").rsplit("#", 1)[-1].casefold()
    try:
        if datatype_local == "float":
            return "xsd:float:" + struct.pack("!f", float(normalized)).hex()
        if datatype_local == "double":
            return "xsd:double:" + struct.pack("!d", float(normalized)).hex()
    except (OverflowError, ValueError, struct.error):
        pass
    return normalized


@dataclass(frozen=True)
class ParityContext:
    raw: Mapping[str, Any]
    fallback_answer: Any
    answer_agg: str
    dataset_key: str
    state: Mapping[str, Any]
    gfunc: Any
    backend_exprs: Mapping[str, Any]
    resolve_set_ref: Callable[[Any], Any]
    members_for_ref: Callable[[Any], Sequence[Any]]
    normalize_mid: Callable[[str], str]
    node_feature_values: Callable[[Sequence[Any], str], Sequence[Any]]


def build_parity_context(
    *,
    agent: Any,
    raw: Mapping[str, Any],
    fallback_answer: Any = None,
    answer_agg: Optional[str] = None,
    backend_exprs: Optional[Mapping[str, Any]] = None,
    materialized_sets: Optional[Mapping[str, Sequence[Any]]] = None,
    members_for_ref: Optional[Callable[[Any], Sequence[Any]]] = None,
    normalize_mid: Optional[Callable[[str], str]] = None,
    node_feature_values: Optional[Callable[[Sequence[Any], str], Sequence[Any]]] = None,
) -> ParityContext:
    """Build the read-only denotation view shared by clean SFT and replay VC."""

    state = getattr(getattr(agent, "_current", None), "state", None)
    state = state if isinstance(state, dict) else {}
    gfunc = getattr(agent, "gfunc", None)
    explicit_exprs = dict(backend_exprs or {})
    explicit_sets = {str(key): list(value) for key, value in (materialized_sets or {}).items()}

    def resolve_set_ref(ref: Any) -> Any:
        resolver = getattr(agent, "_resolve_set_ref_internal", None)
        if callable(resolver):
            try:
                return resolver(state, str(ref or "")) or ref
            except Exception:
                return ref
        return ref

    def default_normalize_mid(value: str) -> str:
        text = str(value or "").strip()
        return text[3:] if text.startswith(("ns:", "fb:")) else text

    normalize_mid_fn = normalize_mid or default_normalize_mid

    def default_members_for_ref(ref: Any) -> Sequence[Any]:
        internal = str(resolve_set_ref(ref) or ref or "")
        if internal in explicit_sets:
            return list(explicit_sets[internal])
        meta = (state.get("sets_meta") or {}).get(internal) or {}
        members = meta.get("members") if isinstance(meta, Mapping) else None
        if not isinstance(members, list) and isinstance(meta, Mapping):
            members = meta.get("typed_items")
        if isinstance(members, list) and not bool(meta.get("members_limited")):
            return list(members)
        expr = meta.get("backend_expr") if isinstance(meta, Mapping) else None
        if not isinstance(expr, dict):
            expr = explicit_exprs.get(internal)
        materialize = getattr(gfunc, "materialize_backend_expr", None)
        if not isinstance(expr, dict) or not callable(materialize):
            return list(members or [])
        limit = max(1, int(os.getenv("TOT_SFT_FINAL_MATERIALIZE_LIMIT", "2000")))
        try:
            result = materialize(copy.deepcopy(expr), sample_limit=limit + 1)
        except Exception:
            return []
        if (
            str((result or {}).get("status") or "").strip().lower() not in {"ok", "empty"}
            or bool((result or {}).get("members_limited"))
        ):
            return []
        values = list((result or {}).get("members") or [])
        return values if len(values) <= limit else []

    members_for_ref_fn = members_for_ref or default_members_for_ref

    def default_node_feature_values(candidates: Sequence[Any], attr: str) -> Sequence[Any]:
        output: List[Any] = []
        for item in candidates:
            if item is None:
                continue
            text = str(item).strip()
            mid = normalize_mid_fn(text)
            if mid.startswith(("m.", "g.")):
                value = None
                if attr and attr != "name":
                    getter = getattr(gfunc, "get_feature", None)
                    if callable(getter):
                        try:
                            value = getter(mid, attr)
                        except Exception:
                            value = None
                else:
                    labeler = getattr(agent, "_label_for", None)
                    if not callable(labeler):
                        labeler = getattr(gfunc, "label_for", None)
                    if callable(labeler):
                        try:
                            value = labeler(mid)
                        except Exception:
                            value = None
                output.append(value if value not in (None, "") else mid)
            else:
                output.append(item)
        return output

    return ParityContext(
        raw=copy.deepcopy(dict(raw or {})),
        fallback_answer=copy.deepcopy(fallback_answer),
        answer_agg=str(
            answer_agg
            if answer_agg is not None
            else (getattr(agent, "_plan_answer_agg", "") or "")
        ),
        dataset_key=str(
            getattr(agent, "dataset_key", "")
            or getattr(agent, "dataset", "")
            or ""
        ),
        state=state,
        gfunc=gfunc,
        backend_exprs=copy.deepcopy(explicit_exprs),
        resolve_set_ref=resolve_set_ref,
        members_for_ref=members_for_ref_fn,
        normalize_mid=normalize_mid_fn,
        node_feature_values=node_feature_values or default_node_feature_values,
    )


def _source_ref(plan_steps: Sequence[Mapping[str, Any]]) -> Tuple[Any, str, Mapping[str, Any]]:
    last_step = plan_steps[-1] if plan_steps else {}
    last_kind = str((last_step or {}).get("kind") or "").strip().lower()
    feature_cfg = (
        (last_step or {}).get("node_feature_scan")
        or (last_step or {}).get("node_feature")
        or {}
    )
    if last_kind in {"node_feature", "node_feature_scan"}:
        source_ref = feature_cfg.get("from_set")
        if not source_ref:
            requires = (last_step or {}).get("requires") or []
            source_ref = requires[-1] if requires else None
    else:
        source_ref = (last_step or {}).get("produces")
        if not source_ref:
            requires = (last_step or {}).get("requires") or []
            source_ref = requires[-1] if requires else None
    return source_ref, last_kind, feature_cfg


def _runtime_source_ref(
    state: Mapping[str, Any],
    planned_ref: Any,
    *,
    last_kind: str,
) -> Any:
    """Resolve the source actually consumed by a terminal projection.

    Grounding actions inserted by SFT generation can shift public ``S<n>``
    identifiers relative to PlanIR aliases.  ``sets_meta['Ans']`` is written
    by the executed NodeFeature transition and therefore owns the authoritative
    internal source.  Falling back to the planned reference preserves runtime
    inference and older traces that predate this attestation.
    """

    if last_kind not in {"node_feature", "node_feature_scan"}:
        return planned_ref
    projection = state.get("__last_projection_source__") or {}
    if isinstance(projection, Mapping):
        action_name = str(projection.get("action_name") or "").strip().lower()
        executed_ref = str(projection.get("from_set") or "").strip()
        if action_name == "nodefeature" and executed_ref:
            return executed_ref
    answer_meta = (state.get("sets_meta") or {}).get("Ans") or {}
    if not isinstance(answer_meta, Mapping):
        return planned_ref
    actual = answer_meta.get("actual")
    actual = actual if isinstance(actual, Mapping) else {}
    return actual.get("from_set") or answer_meta.get("from_set") or planned_ref


class FreebaseParityAdapter:
    prediction_evaluator = "freebase_complete_denotation_v1"

    @staticmethod
    def _runtime_source(context: ParityContext, plan_steps: Sequence[Mapping[str, Any]]):
        source_ref, last_kind, feature_cfg = _source_ref(plan_steps)
        source_ref = _runtime_source_ref(context.state, source_ref, last_kind=last_kind)
        internal = str(context.resolve_set_ref(source_ref) or source_ref or "")
        meta = (context.state.get("sets_meta") or {}).get(internal) or {}
        expr = meta.get("backend_expr") if isinstance(meta, Mapping) else None
        if not isinstance(expr, dict):
            expr = (context.backend_exprs or {}).get(internal)
        return source_ref, last_kind, feature_cfg, meta, expr

    @staticmethod
    def _prediction_items(value: Any) -> List[Any]:
        if isinstance(value, str) and value.strip().startswith("["):
            try:
                decoded = json.loads(value)
                if isinstance(decoded, list):
                    value = decoded
            except (ValueError, TypeError):
                pass
        return list(value) if isinstance(value, (list, tuple, set)) else ([] if value is None or value == "" else [value])

    @staticmethod
    def _prediction_key(value: Any) -> str:
        text = parity_value(value)
        kind = "mid" if text.startswith(("m.", "g.")) else "text" if isinstance(value, str) else "value"
        return normalize_parity_value(value, kind=kind)

    @staticmethod
    def _prediction_groups(gold: Any, resolve_label=None) -> Dict[str, set]:
        """One normalization of official identities and their scoped aliases."""
        items, key = FreebaseParityAdapter._prediction_items, FreebaseParityAdapter._prediction_key
        groups: Dict[str, set] = {}
        for item in items(gold):
            if isinstance(item, Mapping):
                identifier = next((item[name] for name in (
                    "answer_id", "AnswerArgument", "answer_argument", "EntityMid",
                    "entity_mid", "id", "value", "answer", "EntityName", "entity_name"
                ) if item.get(name) is not None and str(item[name]).strip()), "")
                aliases = [item[name] for name in ("answer", "EntityName", "entity_name", "label")
                           if item.get(name) is not None]
                aliases.extend(items(item.get("aliases")))
            else:
                identifier, aliases = item, []
            canonical = parity_value(identifier)
            if not canonical:
                continue
            if canonical.startswith(("m.", "g.")) and callable(resolve_label):
                try:
                    label = resolve_label(canonical)
                    if label:
                        aliases.append(label)
                except Exception:
                    # The ID remains evaluable; an unavailable alias is not a match.
                    pass
            groups.setdefault(key(identifier), set()).update(
                normalize_parity_value(value, kind="text") for value in aliases if str(value).strip())
        return groups

    @staticmethod
    def _evaluate_prediction_values(*, prediction: Any, gold: Any,
                                    fallback_match=None, resolve_label=None) -> Dict[str, Any]:
        """Match complete answer entities, keeping aliases inside their entity.

        A label shared by several gold entities cannot stand for all of them.
        Resolution is evaluation-only and never contributes online evidence.
        """
        groups = FreebaseParityAdapter._prediction_groups(gold, resolve_label)
        items, key = FreebaseParityAdapter._prediction_items, FreebaseParityAdapter._prediction_key
        matched, issues = set(), []
        for value in items(prediction):
            normalized = key(value)
            possible = ([normalized] if normalized in groups else
                        [identity for identity, aliases in groups.items()
                         if normalize_parity_value(value, kind="text") in aliases])
            if len(possible) != 1:
                issues.append("ambiguous_answer" if possible else "unexpected_answer")
            else:
                matched.add(possible[0])
        return {"exact_match": not issues and matched == set(groups),
                "evaluator": FreebaseParityAdapter.prediction_evaluator,
                "missing_count": len(set(groups) - matched), "issues": sorted(set(issues))}

    @staticmethod
    def evaluate_prediction(*, prediction: Any, gold: Any,
                            fallback_match=None, resolve_label=None) -> Dict[str, Any]:
        result = FreebaseParityAdapter._evaluate_prediction_values(
            prediction=prediction, gold=gold, resolve_label=resolve_label)
        if "ambiguous_answer" in result.get("issues", []):
            return {**result, "exact_match": None, "outcome": "unknown"}
        return result

    @staticmethod
    def failure_outcome(result: Mapping[str, Any]) -> Dict[str, str]:
        status = str(result.get("status") or "compiler_runtime_failure")
        return {
            "err_code": f"freebase_final_parity_{status}",
            "exclude_reason": status,
        }

    @staticmethod
    def _official_answer_items(raw: Mapping[str, Any], fallback: Any) -> Tuple[Any, str]:
        """Select official records without losing entity IDs or alias grouping."""
        answer_items: Any = raw.get("answers")
        source = "official_answers"
        parses = raw.get("Parses") or raw.get("parses")
        if isinstance(parses, list):
            selected = next(
                (
                    parse
                    for parse in parses
                    if isinstance(parse, dict)
                    and str(
                        parse.get("Sparql")
                        or parse.get("sparql")
                        or parse.get("SPARQL")
                        or ""
                    ).strip()
                ),
                None,
            )
            if isinstance(selected, dict):
                answer_items = selected.get("Answers") or selected.get("answers") or []
                source = "official_selected_parse_answers"
        if answer_items is None:
            answer_items = raw.get("answer")
        if answer_items is None:
            answer_items = fallback
            source = "sample_answer_fallback"
        if not isinstance(answer_items, (list, tuple, set)):
            answer_items = [answer_items] if answer_items is not None else []
        return answer_items, source

    @staticmethod
    def prediction_gold(row: Mapping[str, Any]) -> Any:
        raw = row.get("_offline_raw")
        raw = raw if isinstance(raw, Mapping) else row
        return FreebaseParityAdapter._official_answer_items(raw, row.get("answer"))[0]

    @staticmethod
    def _official_denotation(context: ParityContext) -> Tuple[str, List[str], str]:
        answer_items, source = FreebaseParityAdapter._official_answer_items(
            context.raw or {}, context.fallback_answer)

        values: List[Any] = []
        for item in answer_items:
            if not isinstance(item, dict):
                values.append(item)
                continue
            value = None
            for key in (
                "answer_id",
                "AnswerArgument",
                "answer_argument",
                "EntityMid",
                "entity_mid",
                "id",
                "value",
                "answer",
                "EntityName",
                "entity_name",
            ):
                candidate = item.get(key)
                if candidate is not None and str(candidate).strip():
                    value = candidate
                    break
            if value is not None:
                values.append(value)

        answer_agg = str(context.answer_agg or "").strip().lower()
        if answer_agg in {"count", "bool"}:
            kind = answer_agg
        else:
            preliminary = normalize_parity_values(values, kind="mid")
            kind = (
                "mid"
                if preliminary
                and all(value.startswith(("m.", "g.")) for value in preliminary)
                else "value"
            )
        return kind, normalize_parity_values(values, kind=kind), source

    @staticmethod
    def _gold_sparql_denotation(
        context: ParityContext,
        *,
        kind: str,
    ) -> Tuple[str, List[str], Optional[str], List[str]]:
        raw = dict(context.raw or {})
        sparql = str(
            raw.get("sparql")
            or raw.get("Sparql")
            or raw.get("SPARQL")
            or ""
        ).strip()
        if not sparql:
            parses = raw.get("Parses") or raw.get("parses") or []
            if isinstance(parses, list):
                for parse in parses:
                    if not isinstance(parse, dict):
                        continue
                    sparql = str(
                        parse.get("Sparql")
                        or parse.get("sparql")
                        or parse.get("SPARQL")
                        or ""
                    ).strip()
                    if sparql:
                        break
        if not sparql:
            return "sparql_missing", [], "gold SPARQL is unavailable", []
        cell_runner = getattr(context.gfunc, "sparql_cells_http", None)
        runner = getattr(context.gfunc, "sparql_rows_http", None)
        if not callable(runner):
            runner = getattr(context.gfunc, "_sparql_rows", None)
        if not callable(cell_runner) and not callable(runner):
            return (
                "executor_unavailable",
                [],
                "Freebase SPARQL executor is unavailable",
                [],
            )
        try:
            dataset_key = str(context.dataset_key or "").strip().lower()
            normalized_sparql = (
                normalize_cwq_sparql_for_denotation_parity(sparql)
                if dataset_key == "cwq"
                else (
                    normalize_webqsp_sparql_for_denotation_parity(sparql)
                    if dataset_key == "webqsp"
                    else normalize_cwq_sparql_for_virtuoso(sparql)
                )
            )
            rows = (
                cell_runner(normalized_sparql)
                if callable(cell_runner)
                else runner(normalized_sparql)
            ) or []
        except Exception as exc:
            return "query_error", [], f"{type(exc).__name__}: {exc}", []
        values: List[Any] = []
        datatypes: List[str] = []
        for row in rows:
            if not isinstance(row, (list, tuple)) or not row:
                continue
            cell = row[0]
            if isinstance(cell, dict):
                value = cell.get("value")
                datatype = str(cell.get("datatype") or "").strip()
                if datatype:
                    datatypes.append(datatype)
            else:
                value = cell
            if value is not None:
                values.append(value)
        return (
            "executed",
            normalize_parity_values(values, kind=kind),
            None,
            list(dict.fromkeys(datatypes)),
        )

    @staticmethod
    def _runtime_denotation(
        context: ParityContext,
        plan_steps: Sequence[Mapping[str, Any]],
        *,
        kind: str,
        expected_size: int,
    ) -> Tuple[str, List[str], str]:
        state = dict(context.state or {})
        kind_norm = str(kind or "value").strip().lower()
        if kind_norm in {"count", "bool"}:
            count_value = state.get("last_count_value")
            if count_value is None:
                return "missing_count", [], "runtime_state"
            if kind_norm == "bool":
                try:
                    count_value = "true" if int(count_value) > 0 else "false"
                except (TypeError, ValueError):
                    count_value = (
                        "true"
                        if str(count_value).strip().casefold() in {"1", "true", "yes"}
                        else "false"
                    )
            return (
                "materialized",
                normalize_parity_values([count_value], kind=kind_norm),
                "runtime_state",
            )

        source_ref, last_kind, feature_cfg, meta, expr = FreebaseParityAdapter._runtime_source(
            context, plan_steps)

        if (
            last_kind in {"node_feature", "node_feature_scan"}
            and kind_norm != "mid"
            and isinstance(expr, dict)
        ):
            attr = str(feature_cfg.get("attr") or "").strip()
            aggregate = getattr(context.gfunc, "aggregate_feature_values", None)
            if attr and callable(aggregate):
                try:
                    aggregate_result = aggregate(copy.deepcopy(expr), attr)
                except Exception as exc:
                    return (
                        f"feature_exception:{type(exc).__name__}",
                        [],
                        "node_feature_backend_expr",
                    )
                aggregate_status = str(
                    (aggregate_result or {}).get("status") or ""
                ).strip().lower()
                if aggregate_status not in {"ok", "empty"}:
                    return (
                        f"feature_{aggregate_status or 'failed'}",
                        [],
                        "node_feature_backend_expr",
                    )
                feature_values = [
                    item.get("value")
                    for item in ((aggregate_result or {}).get("values") or [])
                    if isinstance(item, dict) and item.get("value") is not None
                ]
                return (
                    "materialized",
                    normalize_parity_values(feature_values, kind=kind_norm),
                    "node_feature_backend_expr",
                )

        members: List[Any] = []
        source = "materialized_members"
        if isinstance(expr, dict):
            materialize = getattr(context.gfunc, "materialize_backend_expr", None)
            if not callable(materialize):
                return "materializer_unavailable", [], "backend_expr"
            try:
                result = materialize(
                    copy.deepcopy(expr),
                    sample_limit=max(1, int(expected_size) + 1),
                )
            except Exception as exc:
                return f"materialize_exception:{type(exc).__name__}", [], "backend_expr"
            result_status = str((result or {}).get("status") or "").strip().lower()
            if result_status not in {"ok", "empty"}:
                return f"materialize_{result_status or 'failed'}", [], "backend_expr"
            members = list((result or {}).get("members") or [])
            if bool((result or {}).get("members_limited")):
                return "materialized_members_incomplete", members, "backend_expr"
            source = "backend_expr"
        else:
            members = list(context.members_for_ref(source_ref))
            declared_size = None
            if isinstance(meta, dict):
                raw_size = meta.get("exact_size")
                if raw_size is None:
                    raw_size = meta.get("size")
                try:
                    declared_size = int(raw_size) if raw_size is not None else None
                except (TypeError, ValueError):
                    declared_size = None
            if bool((meta or {}).get("members_limited")) or (
                declared_size is not None and declared_size > len(set(map(str, members)))
            ):
                return "materialized_members_incomplete", members, source

        values: List[Any] = members
        if last_kind in {"node_feature", "node_feature_scan"} and kind_norm != "mid":
            attr = str(feature_cfg.get("attr") or "").strip()
            aggregate = getattr(context.gfunc, "aggregate_feature_values", None)
            mids = [context.normalize_mid(str(value)) for value in members]
            if (
                attr
                and mids
                and all(mid.startswith(("m.", "g.")) for mid in mids)
                and callable(aggregate)
            ):
                aggregate_result = aggregate({"op": "ids", "ids": mids}, attr)
                aggregate_status = str(
                    (aggregate_result or {}).get("status") or ""
                ).strip().lower()
                if aggregate_status not in {"ok", "empty"}:
                    return f"feature_{aggregate_status or 'failed'}", [], "node_feature"
                values = [
                    item.get("value")
                    for item in ((aggregate_result or {}).get("values") or [])
                    if isinstance(item, dict) and item.get("value") is not None
                ]
                source = "node_feature"
            else:
                values = list(context.node_feature_values(members, attr))
                source = "node_feature"
        return (
            "materialized",
            normalize_parity_values(values, kind=kind_norm),
            source,
        )

    def evaluate_any_hit(
        self,
        context: ParityContext,
        plan_steps: Sequence[Mapping[str, Any]],
        *,
        runtime_denotation: Optional[Tuple[str, List[str], str]] = None,
        comparison_datatype: str = "",
    ) -> Dict[str, Any]:
        """Check official-answer existence in the executed final set.

        This checker never reads the teacher's Finish answer or changes a
        generation action. An absent answer in a limited preview is unknown;
        entity answers are checked against the full expression using the
        backend's existing intersection algebra, preserving RDF term identity.
        """
        kind, official, official_source = self._official_denotation(context)
        _, _, _, _, expr = self._runtime_source(context, plan_steps)
        entity_expression = kind == "mid" and isinstance(expr, dict)
        if runtime_denotation is None and not entity_expression:
            runtime_denotation = self._runtime_denotation(
                context, plan_steps, kind=kind, expected_size=len(official))
        plan_status, plan_values, plan_source = (
            runtime_denotation if runtime_denotation is not None else
            ("not_requested", [], "backend_expr"))
        result: Dict[str, Any] = {
            "answer_criterion": "any_hit", "answer_basis": "official_answers",
            "official_source": official_source, "kind": kind,
            "plan_status": plan_status, "plan_source": plan_source,
            "official_answers": parity_summary(official),
            "plan_denotation": parity_summary(plan_values) if runtime_denotation is not None else None,
            "plan_official_any_hit": None, "any_hit_witness": parity_summary([]),
        }

        def finish(hit: Optional[bool], evidence: str, witness=(), error=None):
            return {**result, "plan_official_any_hit": hit, "criterion_passed": hit,
                    "passed": hit is True,
                    "status": "passed" if hit is True else "answer_miss" if hit is False else "evaluator_failure",
                    "any_hit_evidence": evidence, "any_hit_witness": parity_summary(list(witness)),
                    **({"any_hit_error": error} if error else {})}

        if official_source == "sample_answer_fallback":
            return finish(None, "official_answers_unavailable")
        if not official:
            return finish(False, "empty_official_answers")
        membership = getattr(context.gfunc, "backend_expr_membership", None)
        if entity_expression:
            # Membership is an RDF entity comparison, not a comparison between
            # an entity ID and a literal that happens to spell the same ID.
            if not callable(membership):
                return finish(None, "full_expression_membership_unavailable")
            try:
                receipt = membership(copy.deepcopy(expr), list(official)) or {}
            except Exception as exc:
                return finish(None, "full_expression_intersection_failed", error=f"{type(exc).__name__}: {exc}")
            if str(receipt.get("status") or "").lower() != "ok" or receipt.get("complete") is not True:
                return finish(None, "full_expression_intersection_failed", error=str(receipt.get("reason") or receipt.get("status") or "failed"))
            witness = set(normalize_parity_values(receipt.get("matched_ids") or [], kind=kind)) & set(official)
            if witness:
                return finish(True, "full_expression_intersection", witness)
            return finish(False, "full_expression_intersection")
        if plan_status not in {"materialized", "materialized_members_incomplete"}:
            return finish(None, "runtime_denotation_unavailable")
        key = lambda value: parity_comparison_key(value, kind=kind, datatype=comparison_datatype)
        witness = set(map(key, official)) & set(map(key, plan_values))
        if witness:
            return finish(True, "runtime_denotation_witness", witness)
        return finish(False if plan_status == "materialized" else None,
                      "complete_runtime_denotation" if plan_status == "materialized" else "limited_runtime_denotation")

    def evaluate(
        self,
        context: ParityContext,
        plan_steps: Sequence[Mapping[str, Any]],
        answer_criterion: str = "exact",
        **_kwargs: Any,
    ) -> Dict[str, Any]:
        if answer_criterion not in {"exact", "any_hit"}:
            raise ValueError(f"unsupported_answer_criterion:{answer_criterion}")
        kind, official, official_source = self._official_denotation(context)
        if answer_criterion == "any_hit" and kind == "mid":
            # Existence does not require either complete answer enumeration or
            # execution of the dataset's SPARQL. Exact diagnostics remain an
            # explicit separate evaluation, including drift/query failures.
            return {**self.evaluate_any_hit(context, plan_steps),
                "gold_sparql_status": "not_requested", "gold_sparql_error": None,
                "gold_sparql_datatypes": [], "gold_sparql_denotation": None,
                "plan_gold_match": None, "gold_official_match": None,
                "plan_official_match": None, "exact_evaluation_status": "not_requested",
                "comparison_datatype": "", "plan_missing_from_gold": None,
                "plan_extra_vs_gold": None, "official_missing_from_gold": None,
                "gold_extra_vs_official": None}
        gold_status, gold, gold_error, gold_datatypes = self._gold_sparql_denotation(
            context,
            kind=kind,
        )
        if gold_status != "executed" and answer_criterion == "exact":
            return {
                "passed": False,
                "status": "evaluator_failure",
                "kind": kind,
                "official_source": official_source,
                "gold_sparql_status": gold_status,
                "gold_sparql_error": gold_error,
                "gold_sparql_datatypes": gold_datatypes,
                "official_answers": parity_summary(official),
                "gold_sparql_denotation": parity_summary(gold),
                "plan_denotation": parity_summary([]),
                "plan_gold_match": False,
                "gold_official_match": False,
                "plan_official_match": False,
            }

        plan_status, plan_values, plan_source = self._runtime_denotation(
            context,
            plan_steps,
            kind=kind,
            expected_size=max(len(official), len(gold)),
        )
        numeric_datatypes = [
            datatype
            for datatype in gold_datatypes
            if str(datatype).rsplit("#", 1)[-1].casefold() in {"float", "double"}
        ]
        comparison_datatype = (
            numeric_datatypes[0]
            if numeric_datatypes
            and len(set(gold_datatypes)) == 1
            and len(set(numeric_datatypes)) == 1
            else ""
        )

        def comparison_key(value: Any) -> str:
            return parity_comparison_key(
                value,
                kind=kind,
                datatype=comparison_datatype,
            )

        official_set = {comparison_key(value) for value in official}
        gold_set = {comparison_key(value) for value in gold}
        plan_set = {comparison_key(value) for value in plan_values}
        gold_official_match = gold_status == "executed" and gold_set == official_set
        plan_gold_match = gold_status == "executed" and plan_status == "materialized" and plan_set == gold_set
        plan_official_match = plan_status == "materialized" and plan_set == official_set
        if gold_status != "executed":
            status = "evaluator_failure"
        elif not gold_official_match:
            status = "dataset_drift"
        elif not plan_gold_match:
            status = "compiler_runtime_failure"
        else:
            status = "passed"
        result = {
            "passed": status == "passed",
            "status": status,
            "kind": kind,
            "official_source": official_source,
            "plan_status": plan_status,
            "plan_source": plan_source,
            "gold_sparql_status": gold_status,
            "gold_sparql_error": gold_error,
            "gold_sparql_datatypes": gold_datatypes,
            "comparison_datatype": comparison_datatype,
            "official_answers": parity_summary(official),
            "gold_sparql_denotation": parity_summary(gold),
            "plan_denotation": parity_summary(plan_values),
            "plan_gold_match": bool(plan_gold_match),
            "gold_official_match": bool(gold_official_match),
            "plan_official_match": bool(plan_official_match),
            "plan_missing_from_gold": sorted(gold_set - plan_set)[:8],
            "plan_extra_vs_gold": sorted(plan_set - gold_set)[:8],
            "official_missing_from_gold": sorted(official_set - gold_set)[:8],
            "gold_extra_vs_official": sorted(gold_set - official_set)[:8],
        }
        if answer_criterion == "any_hit":
            any_hit = self.evaluate_any_hit(context, plan_steps,
                runtime_denotation=(plan_status, plan_values, plan_source),
                comparison_datatype=comparison_datatype)
            result.update(any_hit)
            result["exact_evaluation_status"] = status
        return result

    def evaluate_plan_vs_gold(
        self,
        context: ParityContext,
        plan_steps: Sequence[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        # Diagnostic projection of the same comparison, never a second evaluator.
        result = self.evaluate(context, plan_steps)
        passed = result["plan_gold_match"]
        return {**result, "gate": "runtime_plan_vs_gold_sparql", "diagnostic_only": True,
                "passed": passed, "status": ("passed" if passed else result["status"])}


class GrailQAParityAdapter(FreebaseParityAdapter):
    @staticmethod
    def failure_outcome(result: Mapping[str, Any]) -> Dict[str, str]:
        status = str(result.get("status") or "mismatch")
        return {
            "err_code": f"grailqa_final_parity_{status}",
            "exclude_reason": "grailqa_final_parity_failed",
        }

    @staticmethod
    def _gold_denotation(context: ParityContext) -> Tuple[str, List[str]]:
        raw = dict(context.raw or {})
        answers = raw.get("answer")
        if answers is None:
            answers = raw.get("answers")
        if not isinstance(answers, (list, tuple)):
            answers = [answers] if answers is not None else []
        answer_types = set()
        values: List[str] = []
        for answer in answers:
            if isinstance(answer, dict):
                answer_type = str(answer.get("answer_type") or "").strip().lower()
                if answer_type:
                    answer_types.add(answer_type)
                value = answer.get("answer_argument")
                if value is None:
                    value = answer.get("AnswerArgument")
                if value is None:
                    value = answer.get("value")
            else:
                value = answer
            normalized = parity_value(value)
            if normalized:
                values.append(normalized)
        all_mids = bool(values) and all(
            str(value).startswith(("m.", "g.")) for value in values
        )
        kind = "mid" if answer_types == {"entity"} and all_mids else "value"
        if str(context.answer_agg or "").strip().lower() == "count":
            kind = "count"
        return kind, list(dict.fromkeys(values))

    def evaluate(
        self,
        context: ParityContext,
        plan_steps: Sequence[Mapping[str, Any]],
        **_kwargs: Any,
    ) -> Dict[str, Any]:
        kind, expected = self._gold_denotation(context)
        state = dict(context.state or {})
        actual: List[str] = []
        status = "available"
        source = "runtime_state"
        if kind == "count":
            count_value = state.get("last_count_value")
            if count_value is None:
                status = "missing_count"
            else:
                actual = [parity_value(count_value)]
        else:
            source_ref, last_kind, _feature_cfg = _source_ref(plan_steps)
            source_ref = _runtime_source_ref(
                state,
                source_ref,
                last_kind=last_kind,
            )
            internal = str(context.resolve_set_ref(source_ref) or source_ref or "")
            meta = (state.get("sets_meta") or {}).get(internal) or {}
            expr = meta.get("backend_expr") if isinstance(meta, dict) else None
            if not isinstance(expr, dict):
                expr = (context.backend_exprs or {}).get(internal)
            if isinstance(expr, dict):
                materialize = getattr(context.gfunc, "materialize_backend_expr", None)
                if not callable(materialize):
                    status = "materializer_unavailable"
                else:
                    try:
                        result = materialize(
                            copy.deepcopy(expr),
                            sample_limit=max(1, len(set(expected)) + 1),
                        )
                    except Exception as exc:
                        result = {"status": "failed", "reason": str(exc)}
                    result_status = str((result or {}).get("status") or "").strip().lower()
                    if result_status not in {"ok", "empty"}:
                        status = f"materialize_{result_status or 'failed'}"
                    else:
                        source = "backend_expr"
                        actual = [
                            parity_value(value)
                            for value in ((result or {}).get("members") or [])
                            if parity_value(value)
                        ]
            else:
                members = list(context.members_for_ref(source_ref))
                if not members and last_kind not in {"node_feature", "node_feature_scan"}:
                    last_step = plan_steps[-1] if plan_steps else {}
                    members = list(context.members_for_ref((last_step or {}).get("produces")))
                actual = [
                    parity_value(value) for value in members if parity_value(value)
                ]
                source = "materialized_members"
                declared_size: Optional[int] = None
                if isinstance(meta, dict):
                    raw_size = meta.get("exact_size")
                    if raw_size is None:
                        raw_size = meta.get("size")
                    try:
                        declared_size = int(raw_size) if raw_size is not None else None
                    except (TypeError, ValueError):
                        declared_size = None
                if bool((meta or {}).get("members_limited")) or (
                    declared_size is not None and declared_size > len(set(actual))
                ):
                    status = "materialized_members_incomplete"

        expected_set = set(expected)
        actual_set = set(actual)
        passed = status == "available" and expected_set == actual_set
        return {
            "passed": bool(passed),
            "status": "passed" if passed else ("mismatch" if status == "available" else status),
            "kind": kind,
            "source": source,
            "expected": parity_summary(expected),
            "actual": parity_summary(actual),
            "missing_sample": sorted(expected_set - actual_set)[:8],
            "extra_sample": sorted(actual_set - expected_set)[:8],
        }


class KQAProParityAdapter:
    prediction_evaluator = "kqapro_exact_text_v1"

    @staticmethod
    def failure_outcome(result: Mapping[str, Any]) -> Dict[str, str]:
        status = str(result.get("status") or "mismatch")
        return {
            "err_code": f"kqapro_final_parity_{status}",
            "exclude_reason": "kqapro_final_parity_failed",
        }

    @staticmethod
    def evaluate(
        _context: Optional[ParityContext] = None,
        _plan_steps: Sequence[Mapping[str, Any]] = (),
        *,
        prediction: Any,
        gold: Any,
    ) -> Dict[str, Any]:
        passed = kqapro_exact_match(prediction, gold)
        return {
            "passed": bool(passed),
            "status": "passed" if passed else "mismatch",
            "kind": "typed_exact",
            "prediction": copy.deepcopy(prediction),
            "gold": copy.deepcopy(gold),
        }

    @staticmethod
    def evaluate_prediction(
        *,
        prediction: Any,
        gold: Any,
        fallback_match: Optional[Callable[[Any, Any], bool]] = None,
        resolve_label: Optional[Callable[[str], str]] = None,
    ) -> Dict[str, Any]:
        exact_match = bool(kqapro_exact_match(prediction, gold))
        return {
            "exact_match": exact_match,
            "evaluator": "kqapro_exact_text_v1",
        }


class ParityAdapterRegistry:
    def __init__(self) -> None:
        self._adapters: Dict[str, Any] = {}

    def register(self, key: str, adapter: Any) -> None:
        normalized = str(key or "").strip().lower()
        if not normalized:
            raise ValueError("parity_adapter_key_empty")
        if normalized in self._adapters and self._adapters[normalized] is not adapter:
            raise ValueError(f"parity_adapter_already_registered:{normalized}")
        self._adapters[normalized] = adapter

    def resolve(self, key: str) -> Any:
        normalized = str(key or "").strip().lower()
        if normalized not in self._adapters:
            raise KeyError(f"unknown_parity_adapter:{key}")
        return self._adapters[normalized]

    def evaluate(
        self,
        key: str,
        context: Optional[ParityContext],
        plan_steps: Sequence[Mapping[str, Any]],
        **kwargs: Any,
    ) -> Dict[str, Any]:
        return self.resolve(key).evaluate(context, plan_steps, **kwargs)

    def evaluate_profile(
        self,
        profile: BenchmarkProfile,
        context: Optional[ParityContext],
        plan_steps: Sequence[Mapping[str, Any]],
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Evaluate terminal parity through the profile's declared adapter."""

        return self.evaluate(
            profile.answer_adapter,
            context,
            plan_steps,
            **kwargs,
        )

    def evaluate_prediction(
        self,
        key: str,
        *,
        prediction: Any,
        gold: Any,
        fallback_match: Callable[[Any, Any], bool],
        resolve_label: Optional[Callable[[str], str]] = None,
    ) -> Dict[str, Any]:
        """Run profile-specific exact scoring without dataset conditionals."""

        adapter = self.resolve(key)
        evaluator = getattr(adapter, "evaluate_prediction", None)
        if callable(evaluator):
            return dict(
                evaluator(
                    prediction=prediction,
                    gold=gold,
                    fallback_match=fallback_match,
                    resolve_label=resolve_label,
                )
            )
        exact_match = bool(fallback_match(prediction, gold))
        return {
            "exact_match": exact_match,
            "evaluator": "generic_exact_v1",
        }

    def prediction_evaluator_name(self, key: str) -> str:
        return str(
            getattr(self.resolve(key), "prediction_evaluator", "generic_exact_v1")
        )

    def prediction_gold(self, key: str, row: Mapping[str, Any]) -> Any:
        """Use the adapter's official answer records only for offline scoring."""
        select = getattr(self.resolve(key), "prediction_gold", None)
        return select(row) if callable(select) else row.get("answer")

    def failure_outcome(
        self,
        key: str,
        result: Mapping[str, Any],
    ) -> Dict[str, str]:
        adapter = self.resolve(key)
        builder = getattr(adapter, "failure_outcome", None)
        if not callable(builder):
            status = str(result.get("status") or "mismatch")
            return {
                "err_code": f"final_parity_{status}",
                "exclude_reason": "final_parity_failed",
            }
        return dict(builder(result))

    def evaluate_plan_vs_gold(
        self,
        key: str,
        context: ParityContext,
        plan_steps: Sequence[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        """Run an adapter's strict executable-gold denotation gate."""

        adapter = self.resolve(key)
        evaluator = getattr(adapter, "evaluate_plan_vs_gold", None)
        if not callable(evaluator):
            raise ValueError(f"parity_mode_unsupported:{key}:plan_vs_gold")
        return evaluator(context, plan_steps)

    def keys(self) -> Tuple[str, ...]:
        return tuple(sorted(self._adapters))


parity_adapter_registry = ParityAdapterRegistry()
parity_adapter_registry.register("freebase_denotation", FreebaseParityAdapter())
parity_adapter_registry.register("grailqa_denotation", GrailQAParityAdapter())
parity_adapter_registry.register("kqapro_exact", KQAProParityAdapter())


__all__ = [
    "FreebaseParityAdapter",
    "GrailQAParityAdapter",
    "KQAProParityAdapter",
    "ParityAdapterRegistry",
    "ParityContext",
    "build_parity_context",
    "normalize_parity_value",
    "normalize_parity_values",
    "parity_adapter_registry",
    "parity_comparison_key",
    "parity_summary",
    "parity_value",
]
