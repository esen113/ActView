from __future__ import annotations

import re
import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from tot.protocol.evidence import (
    EvidenceFrontier,
    evidence_source as _source,
    grounding_atom,
    grounding_atoms,
    grounding_atoms_match,
    grounding_values_match,
    requirement_reference_tokens,
)
from tot.protocol.actions import (
    BUILTIN_FIELDS,
    INSTANCE_OF_FIELDS,
    RETRIEVAL_QUERY_CONTRACT,
    ActionSchemaError,
    action_registry,
)
from tot.protocol.answers import answer_contract
from tot.protocol.literals import public_datatype_family, public_datatypes_compatible
from tot.protocol.profiles import BenchmarkProfile


FILTER_GROUNDING_CONTRACT_VERSION = "filter_grounding_v4"

_IDENTITY_FIELDS = {"id", "mid", "node_id"}
_ABSTRACT_INTERVAL_VALUES = {"current", "as_of_dataset", "reference_interval"}
_EQUALITY_OPERATORS = {"=", "==", "!="}
_ORDERED_OPERATORS = {"<", "<=", ">", ">="}
_TEXT_OPERATORS = {"contains", "icontains", "not_contains", "icontains_any", "regex", "lang"}


def _operator_type_authorization_rows(
    action: Mapping[str, Any], frontier: EvidenceFrontier,
) -> Tuple[str, List[Dict[str, Any]]]:
    """The sole datatype x operator gate, using only registry-scoped bindings.

    Do not probe values or infer types from an action's literal. In particular,
    a declared filter capability alone does not identify an unknown range as a
    resource. A hop-capable binding discloses that resource role even when
    literal alternatives coexist; an explicit resource type can select it.
    """
    name, args = str(action.get("name") or ""), action.get("args") or {}
    if name not in {"Filter", "OrderBy", "MatchFact"}:
        return "", []
    if (name == "MatchFact" and "value" not in args
            and "args.value" not in action.get("deferred_value_paths", ())):
        return "", []  # Attribute/fact projection does not compare a value.
    interval = name == "Filter" and args.get("attr") == "overlap"
    operator = ("overlap" if interval else str(args.get("dir") or "ASC").upper()
                if name == "OrderBy" else str(args.get("op") or "==").strip().lower())
    rows: List[Dict[str, Any]] = []
    for requirement in action_registry.schema_requirements_for(action):
        if requirement.kind not in {"field", "qualifier"}:
            continue
        # Resolve visibility independently of an action's requested type, so
        # an incompatible explicit type produces a type error, not a spurious
        # hidden-field error. No broader scope or private schema is consulted.
        source = frontier.resolve_schema_requirement(requirement)
        if source is None:
            continue  # Ordinary schema authorization owns missing visibility.
        requested = requirement.value_type
        types = tuple(source.get("value_types") or ())
        if not types and ("hop" in source.get("capabilities", ())
                          or requirement.entry_id in INSTANCE_OF_FIELDS):
            types = ("entity_reference",)
        elif (requested and public_datatype_family(requested) == "resource"
              and "hop" in source.get("capabilities", ())):
            # Literal alternatives do not erase the same binding's disclosed
            # resource role. Only an explicit resource request selects it;
            # untyped comparisons keep their existing interpretation.
            types = tuple(dict.fromkeys((*types, "entity_reference")))
        families = tuple(public_datatype_family(datatype) for datatype in types)
        effective = tuple(datatype for datatype in types
                          if not requested or public_datatypes_compatible(requested, datatype))
        reason = ""
        if args.get("field_cast"):
            if not types or not all(families):
                reason = "datatype_unknown"
            elif not set(families) <= {"numeric", "text", "boolean"}:
                reason = "datatype_operator_incompatible"
        elif not types or not all(families) or (requested and not public_datatype_family(requested)):
            reason = "datatype_unknown"
        elif not effective:
            reason = "datatype_operator_incompatible"
        else:
            effective_families = {public_datatype_family(datatype) for datatype in effective}
            if interval:
                compatible = effective_families <= {"temporal"}
            elif name == "OrderBy" or operator in _ORDERED_OPERATORS:
                # Text ordering exists in the backends (including KQA string
                # comparisons and Freebase lexical OrderBy); preserve it.
                compatible = effective_families <= {"numeric", "temporal", "quantity", "text"}
            elif operator in _EQUALITY_OPERATORS:
                compatible = True
            elif name == "Filter" and operator in _TEXT_OPERATORS:
                compatible = effective_families <= {"text"}
            elif name == "Filter" and operator == "exists":
                compatible = True
            else:
                compatible, reason = False, "operator_invalid"
            if not compatible and not reason:
                reason = "datatype_operator_incompatible"
        rows.append({
            "id": f"{requirement.path}.operator_type@{requirement.scope_kind}:{requirement.scope_id}",
            "path": requirement.path, "kind": "operator_type", "value": operator,
            "field": source["entry_id"], "datatype": requested,
            "value_types": list(types), "datatype_families": list(families),
            "scopes": [{"kind": requirement.scope_kind, "id": requirement.scope_id}],
            "resolved": not reason, "reason": reason, "source": source,
        })
    return next((row["reason"] for row in rows if not row["resolved"]), ""), rows


def schema_operator_requirements(
    descriptor: Mapping[str, Any], frontier: EvidenceFrontier,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Check public schema types before a deferred value has been read.

    This returns requirement rows, never executable authorization. A valid
    descriptor remains unwireable until normal authorization checks the fully
    materialized action, including its value and all public references.
    """
    bound = action_registry.bind_schema_references(descriptor, frontier.resolve_schema_requirement)
    return _operator_type_authorization_rows(bound, frontier)


def _scope(kind: str, value: str) -> Dict[str, str]:
    return {"kind": kind, "id": str(value or "").strip()}


def _requirement(
    requirement_id: str,
    kind: str,
    value: Any,
    *,
    scopes: Sequence[Mapping[str, str]] = (),
    field_name: str = "",
    allowed_sources: Sequence[str] = ("observation",),
    rule: str = "",
    datatype: str = "",
    datatype_source: str = "",
) -> Dict[str, Any]:
    out = {
        "id": requirement_id,
        "kind": kind,
        "value": value,
        "scopes": [dict(item) for item in scopes],
        "field": str(field_name or ""),
        "allowed_sources": list(allowed_sources),
        "rule": str(rule or ""),
    }
    if str(datatype or "").strip():
        out["datatype"] = str(datatype).strip()
        out["datatype_source"] = str(datatype_source or "public_action")
    return out


def extract_filter_requirements(action: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract every executable reference without consulting state or a plan."""

    name = str(action.get("name") or "").strip()
    if name not in {"Filter", "OrderBy"}:
        return {
            "valid": False,
            "reason": "setop_grounding_action_unsupported",
            "requirements": [],
        }
    try:
        canonical = action_registry.validate_structure(action)
    except ActionSchemaError as exc:
        reason = str(exc)
        if reason.startswith("action_unknown_argument:"):
            unknown = reason.rsplit(":", 1)[-1].split(",")
            return {
                "valid": False,
                "reason": "setop_grounding_unknown_argument",
                "unknown_arguments": unknown,
                "requirements": [],
            }
        if reason.startswith("action_nested_unknown_argument:"):
            unknown = reason.rsplit(":", 1)[-1].split(",")
            return {
                "valid": False,
                "reason": "dynamic_bounds_unknown_argument",
                "unknown_arguments": unknown,
                "requirements": [],
            }
        if reason.startswith("action_nested_argument_not_mapping:"):
            return {
                "valid": False,
                "reason": "dynamic_bounds_invalid",
                "requirements": [],
            }
        if reason.startswith("action_missing_argument:"):
            missing = set(reason.rsplit(":", 1)[-1].split(","))
            if "from_set" in missing:
                mapped_reason = "setop_missing_from_set"
            elif "attr" in missing:
                mapped_reason = "setop_missing_attr"
            elif "value" in missing:
                mapped_reason = "filter_value_missing"
            else:
                mapped_reason = reason
            return {"valid": False, "reason": mapped_reason, "requirements": []}
        return {
            "valid": False,
            "reason": reason,
            "requirements": [],
        }
    args = canonical["args"]

    from_set = str(args.get("from_set") or "").strip()
    attr = str(args.get("attr") or "").strip()
    if not from_set:
        return {"valid": False, "reason": "setop_missing_from_set", "requirements": []}
    if not attr:
        return {"valid": False, "reason": "setop_missing_attr", "requirements": []}

    requirements: List[Dict[str, Any]] = [
        _requirement("args.from_set", "set", from_set),
    ]
    source_scope = _scope("set", from_set)

    if name == "OrderBy":
        direction = str(args.get("dir") or "ASC").upper()
        if direction not in {"ASC", "DESC"}:
            return {
                "valid": False,
                "reason": "orderby_dir_invalid",
                "requirements": requirements,
            }
        requirements.append(
            _requirement(
                "args.attr",
                "field",
                attr,
                scopes=[source_scope],
                allowed_sources=("observation", "protocol"),
                rule="identity_field_is_public" if grounding_atom(attr) in _IDENTITY_FIELDS else "",
            )
        )
        requirements.append(
            _requirement(
                "args.dir",
                "protocol_option",
                direction,
                allowed_sources=("protocol",),
                rule="orderby_direction",
            )
        )
        return {"valid": True, "reason": "", "requirements": requirements}

    missing_policy = str(args.get("missing_policy") or "exclude").strip().lower()
    if missing_policy not in {"exclude", "include"}:
        return {
            "valid": False,
            "reason": "filter_missing_policy_invalid",
            "requirements": requirements,
        }
    requirements.append(_requirement(
        "args.missing_policy", "protocol_option", missing_policy,
        allowed_sources=("protocol",), rule="filter_missing_policy"))

    if attr != "overlap":
        if "dynamic_bounds" in args or "overlap_ops" in args:
            return {
                "valid": False,
                "reason": "filter_overlap_metadata_without_overlap",
                "requirements": requirements,
            }
        requirements.append(
            _requirement(
                "args.attr",
                "field",
                attr,
                scopes=[source_scope],
                allowed_sources=("observation", "protocol"),
                rule="identity_field_is_public" if grounding_atom(attr) in _IDENTITY_FIELDS else "",
            )
        )
        if "value" not in args or args.get("value") in (None, ""):
            return {
                "valid": False,
                "reason": "filter_value_missing",
                "requirements": requirements,
            }
        from tot.protocol.identity import named_resource_request
        named_query = named_resource_request(action)
        value_kind = "protocol_option" if named_query else (
            "class"
            if grounding_atom(attr) in {
                grounding_atom(value) for value in INSTANCE_OF_FIELDS
            }
            else "value"
        )
        requirements.append(
            _requirement(
                "args.value",
                value_kind,
                args.get("value"),
                scopes=[source_scope],
                field_name=attr,
                allowed_sources=("question", "observation", "protocol"),
                datatype=str(args.get("value_type") or (args.get("field_cast") and "xsd:decimal") or "").strip(),
                datatype_source="public_action",
                rule="named_resource_query" if named_query else "",
            )
        )
        if str(args.get("value_type") or "").strip():
            requirements.append(
                _requirement(
                    "args.value_type",
                    "protocol_option",
                    str(args.get("value_type") or "").strip(),
                    allowed_sources=("protocol",),
                    rule="public_literal_type",
                )
            )
        requirements.append(
            _requirement(
                "args.op",
                "protocol_option",
                str(args.get("op") or "==").strip(),
                allowed_sources=("protocol",),
                rule="filter_comparison_operator",
            )
        )
        return {"valid": True, "reason": "", "requirements": requirements}

    value = args.get("value")
    if not (isinstance(value, (list, tuple)) and len(value) == 4):
        return {
            "valid": False,
            "reason": "overlap_value_invalid",
            "requirements": requirements,
        }
    candidate_start = str(value[0] or "").strip()
    candidate_end = str(value[1] or "").strip()
    if not candidate_start or not candidate_end:
        return {
            "valid": False,
            "reason": "overlap_missing_pred",
            "requirements": requirements,
        }
    requirements.extend(
        [
            _requirement(
                "args.value[0]",
                "field",
                candidate_start,
                scopes=[source_scope],
                allowed_sources=("observation",),
            ),
            _requirement(
                "args.value[1]",
                "field",
                candidate_end,
                scopes=[source_scope],
                allowed_sources=("observation",),
            ),
        ]
    )

    dynamic = args.get("dynamic_bounds")
    if isinstance(dynamic, Mapping):
        anchor_id = str(dynamic.get("anchor_id") or "").strip()
        reference_set = str(dynamic.get("reference_set") or "").strip()
        start_attr = str(dynamic.get("start_attr") or "").strip()
        end_attr = str(dynamic.get("end_attr") or "").strip()
        if (not anchor_id and not reference_set) or not start_attr or not end_attr:
            return {
                "valid": False,
                "reason": "dynamic_bounds_missing_reference",
                "requirements": requirements,
            }
        dynamic_start_op = str(dynamic.get("start_op") or "<=").strip()
        dynamic_end_op = str(dynamic.get("end_op") or ">=").strip()
        if dynamic_start_op not in {"<", "<="} or dynamic_end_op not in {">", ">="}:
            return {
                "valid": False,
                "reason": "overlap_comparison_ops_invalid",
                "requirements": requirements,
            }
        if reference_set:
            requirements.append(
                _requirement(
                    "args.dynamic_bounds.reference_set",
                    "set",
                    reference_set,
                )
            )
        if anchor_id:
            requirements.append(
                _requirement(
                    "args.dynamic_bounds.anchor_id",
                    "entity",
                    anchor_id,
                    allowed_sources=("question", "observation"),
                )
            )
        reference_scopes = []
        if reference_set:
            reference_scopes.append(_scope("set", reference_set))
        if anchor_id:
            reference_scopes.append(_scope("entity", anchor_id))
        requirements.extend(
            [
                _requirement(
                    "args.dynamic_bounds.start_attr",
                    "field",
                    start_attr,
                    scopes=reference_scopes,
                    allowed_sources=("observation",),
                ),
                _requirement(
                    "args.dynamic_bounds.end_attr",
                    "field",
                    end_attr,
                    scopes=reference_scopes,
                    allowed_sources=("observation",),
                ),
            ]
        )
        for index, bound in enumerate(value[2:], start=2):
            atom = grounding_atom(bound)
            if atom == "reference_interval":
                requirements.append(
                    _requirement(
                        f"args.value[{index}]",
                        "protocol_option",
                        bound,
                        allowed_sources=("protocol",),
                        rule="dynamic_reference_interval_placeholder",
                    )
                )
            else:
                requirements.append(
                    _requirement(
                        f"args.value[{index}]",
                        "value",
                        bound,
                        scopes=reference_scopes,
                        field_name=start_attr if index == 2 else end_attr,
                        allowed_sources=("question", "observation"),
                    )
                )
        requirements.extend(
            [
                _requirement(
                    "args.dynamic_bounds.start_op",
                    "protocol_option",
                    dynamic_start_op,
                    allowed_sources=("protocol",),
                    rule="overlap_start_operator",
                ),
                _requirement(
                    "args.dynamic_bounds.end_op",
                    "protocol_option",
                    dynamic_end_op,
                    allowed_sources=("protocol",),
                    rule="overlap_end_operator",
                ),
            ]
        )
    else:
        for index, bound in enumerate(value[2:], start=2):
            atom = grounding_atom(bound)
            if atom == "reference_interval":
                return {
                    "valid": False,
                    "reason": "reference_interval_missing_dynamic_bounds",
                    "requirements": requirements,
                }
            requirements.append(
                _requirement(
                    f"args.value[{index}]",
                    "protocol_constant" if atom in _ABSTRACT_INTERVAL_VALUES else "value",
                    bound,
                    scopes=[source_scope],
                    field_name=candidate_start if index == 2 else candidate_end,
                    allowed_sources=("protocol",)
                    if atom in _ABSTRACT_INTERVAL_VALUES
                    else ("question", "observation"),
                    rule="question_interval_start" if index == 2 else "question_interval_end",
                )
            )

    overlap_ops = args.get("overlap_ops")
    if overlap_ops is not None and not (
        isinstance(overlap_ops, (list, tuple)) and len(overlap_ops) == 2
    ):
        return {
            "valid": False,
            "reason": "overlap_ops_invalid",
            "requirements": requirements,
        }
    normalized_overlap_ops = tuple(str(item or "").strip() for item in (overlap_ops or ("<=", ">=")))
    if normalized_overlap_ops[0] not in {"<", "<="} or normalized_overlap_ops[1] not in {">", ">="}:
        return {
            "valid": False,
            "reason": "overlap_comparison_ops_invalid",
            "requirements": requirements,
        }
    for index, operator in enumerate(normalized_overlap_ops):
        requirements.append(
            _requirement(
                f"args.overlap_ops[{index}]",
                "protocol_option",
                str(operator or ""),
                allowed_sources=("protocol",),
                rule="overlap_comparison_operator",
            )
        )
    return {"valid": True, "reason": "", "requirements": requirements}


def authorize_filter_grounding(
    action: Mapping[str, Any],
    frontier: EvidenceFrontier,
) -> Dict[str, Any]:
    try:
        # Validation must see deferred metadata before canonicalization drops
        # it. Binding is not authorization; unresolved keys remain for rows.
        action_registry.validate_structure(action)
        action = action_registry.bind_schema_references(action, frontier.resolve_schema_requirement)
    except ActionSchemaError as exc:
        if str(exc).startswith("schema_binding_"):
            return {"contract_version": FILTER_GROUNDING_CONTRACT_VERSION, "valid": False,
                    "reason": str(exc), "requirements": [], "unresolved_requirements": [],
                    "canonical_action": None, "uses_backend_probe": False, "uses_gold_plan": False}
        # The Filter extractor owns its existing wire-error explanations.
    extracted = extract_filter_requirements(action)
    result: Dict[str, Any] = {
        "contract_version": FILTER_GROUNDING_CONTRACT_VERSION,
        "valid": False,
        "reason": str(extracted.get("reason") or ""),
        "action_name": str(action.get("name") or ""),
        "requirements_complete": False,
        "requirements": [],
        "unresolved_requirements": [],
        "uses_backend_probe": False,
        "uses_gold_plan": False,
        "canonical_action": None,
    }
    if not extracted.get("valid"):
        if extracted.get("unknown_arguments"):
            result["unknown_arguments"] = list(extracted["unknown_arguments"])
        return result

    schema_rows = _schema_authorization_rows(action, frontier)
    type_reason, type_rows = _operator_type_authorization_rows(action, frontier)
    if type_reason:
        result.update(reason=type_reason, requirements=schema_rows + type_rows,
                      unresolved_requirements=[row["id"] for row in type_rows if not row["resolved"]])
        return result
    raw_requirements = list(extracted.get("requirements") or ())
    # Registry schema requirements are the sole owner of field/class uses.
    # The Filter extractor below continues to own literal/policy semantics.
    schema_paths = {row["id"] for row in schema_rows}
    non_schema = [raw for raw in raw_requirements if raw.get("kind") not in {"field", "class"}
                  and raw.get("id") not in schema_paths]
    for raw in raw_requirements:
        if raw.get("kind") == "field" and raw.get("id") not in schema_paths:
            if str(raw.get("value") or "").casefold() not in BUILTIN_FIELDS:
                raise ValueError("filter_schema_requirement_missing")
            non_schema.append({**raw, "kind": "protocol_option", "rule": "builtin_field"})
    ordered = [raw for raw in non_schema if raw.get("kind") == "set"] + schema_rows + type_rows + [raw for raw in non_schema if raw.get("kind") != "set"]
    unresolved: List[Dict[str, Any]] = []
    resolved_requirements: List[Dict[str, Any]] = []
    for raw in ordered:
        requirement = dict(raw)
        if "resolved" in requirement:
            resolved_requirements.append(requirement)
            if not requirement["resolved"]:
                unresolved.append(requirement)
            continue
        if (
            str(requirement.get("kind") or "") == "value"
            and not str(requirement.get("datatype") or "").strip()
            and str(requirement.get("field") or "").strip()
        ):
            matching_rows = [row for row in schema_rows
                             if row["value"] == requirement.get("field") and row.get("resolved")]
            public_types = tuple(dict.fromkeys(value_type for row in matching_rows
                                 for value_type in (row.get("source") or {}).get("value_types", ())))
            datatype = public_types[0] if len(public_types) == 1 else ""
            if datatype:
                requirement["datatype"] = datatype
                requirement["datatype_source"] = "public_property_range"
        if requirement.get("rule") == "named_resource_query":
            from tot.protocol.identity import named_reference_query_allowed
            source = _source("protocol", rule="named_resource_query") if named_reference_query_allowed(action, frontier) else None
        else:
            source = frontier.resolve(requirement)
        requirement["resolved"] = source is not None
        requirement["source"] = dict(source) if isinstance(source, Mapping) else None
        resolved_requirements.append(requirement)
        if source is None:
            unresolved.append(requirement)

    result["requirements"] = resolved_requirements
    result["unresolved_requirements"] = [
        str(item.get("id") or "") for item in unresolved
    ]
    if unresolved:
        first = unresolved[0]
        kind = str(first.get("kind") or "")
        result["reason"] = {
            "set": "setop_set_not_visible",
            "field": "setop_attr_not_visible",
            "entity": "filter_anchor_not_visible",
            "value": "setop_value_not_visible",
            "class": "setop_class_not_visible",
            "identity": "identity_not_visible",
            "policy": "filter_policy_not_grounded",
            "protocol_constant": "filter_protocol_constant_unavailable",
        }.get(kind, "filter_requirement_not_grounded")
        return result

    result.update(
        {
            "valid": True,
            "reason": "",
            "requirements_complete": True,
            "canonical_action": copy.deepcopy(action),
        }
    )
    return result


def _schema_authorization_rows(action: Mapping[str, Any], frontier: EvidenceFrontier) -> List[Dict[str, Any]]:
    """Resolve all schema uses through the registry and scoped evidence owner."""
    requirements = action_registry.schema_requirements(str(action.get("name") or ""), action.get("args") or {})
    path_counts = {requirement.path: sum(row.path == requirement.path for row in requirements) for requirement in requirements}
    rows: List[Dict[str, Any]] = []
    for requirement in requirements:
        source = frontier.resolve_schema_requirement(requirement)
        operator_checked = (
            requirement.kind in {"field", "qualifier"}
            and (action.get("name") in {"Filter", "OrderBy"}
                 or (action.get("name") == "MatchFact" and "value" in (action.get("args") or {})))
        )
        # Evidence resolves visibility only. Preserve the existing requested
        # type constraint for other schema uses here; comparison actions get
        # their structured type decision from the sole operator gate above.
        if (source is not None and requirement.value_type and not operator_checked
                and not any(public_datatypes_compatible(requirement.value_type, value_type)
                            for value_type in source.get("value_types", ()))):
            source = None
        scope = {"kind": requirement.scope_kind, "id": requirement.scope_id}
        row_id = requirement.path if path_counts[requirement.path] == 1 else f"{requirement.path}@{requirement.scope_kind}:{requirement.scope_id}"
        rows.append({
            "id": row_id, "path": requirement.path, "kind": requirement.kind,
            "value": requirement.entry_id, "capability": requirement.capability,
            "direction": requirement.direction, "scopes": [scope],
            "datatype": requirement.value_type, "unit": requirement.unit,
            "allowed_sources": ["observation"],
            "resolved": source is not None, "source": source,
        })
    return rows


@dataclass(frozen=True)
class AuthorizationResult:
    allowed: bool
    reason: str
    action_name: str
    requirements: Tuple[Mapping[str, Any], ...] = ()
    unresolved: Tuple[str, ...] = ()
    contract_version: str = "actview_authorization_v1"
    canonical_action: Optional[Mapping[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allowed": self.allowed,
            "valid": self.allowed,
            "reason": self.reason,
            "action_name": self.action_name,
            "requirements": [dict(item) for item in self.requirements],
            "unresolved_requirements": list(self.unresolved),
            "requirements_complete": self.allowed and not self.unresolved,
            "contract_version": self.contract_version,
            "uses_backend_probe": False,
            "uses_gold_plan": False,
            "canonical_action": copy.deepcopy(self.canonical_action),
        }


def _surface_values(
    frontier: EvidenceFrontier,
    set_id: str,
    *keys: str,
) -> set[str]:
    surface = frontier.surfaces_by_set.get(str(set_id or "")) or {}
    output: set[str] = set()
    for key in keys:
        output.update(str(item) for item in (surface.get(key) or ()) if str(item).strip())
    return output


def authorize_action(
    action: Mapping[str, Any],
    frontier: EvidenceFrontier,
    *,
    profile: Optional[BenchmarkProfile] = None,
    require_answer_evidence: bool = True,
) -> AuthorizationResult:
    """Pure authorization over a wire action and one public frontier.

    Offline consumers require answer evidence by default. Execution may accept
    a structurally valid Finish without certifying its answer provenance.
    Action ordering, budgets and duplicate protection remain outside.
    """

    try:
        canonical = action_registry.validate_structure(action)
        from .category_references import resolve_category_action
        canonical, category_proof = resolve_category_action(canonical, frontier)
        spec = action_registry.resolve(canonical["name"])
    except (ActionSchemaError, ValueError) as exc:
        return AuthorizationResult(False, str(exc), str(action.get("name") or ""))
    name = canonical["name"]
    args = canonical["args"]
    if name == "RetrieveNode" and "query" in args:
        if RETRIEVAL_QUERY_CONTRACT not in frontier.protocol_constants:
            return AuthorizationResult(False, "retrieve_query_unavailable", name)
        row = {"id": "args.query", "kind": "protocol_option", "value": args["query"],
               "resolved": True, "source": _source("protocol", rule=RETRIEVAL_QUERY_CONTRACT)}
        return AuthorizationResult(True, "", name, (row,), (), canonical_action=canonical)
    if profile is not None and "field_cast" in args and "numeric_field_casts" not in profile.capabilities:
        return AuthorizationResult(False, "numeric_field_cast_backend_unsupported", name)
    if profile is not None and "unit_policy" in args and "quantity_units" not in profile.capabilities:
        return AuthorizationResult(False, "quantity_unit_policy_backend_unsupported", name)
    if (profile is not None and name in {"Compare", "Project"} and args.get("mode") == "same_path"
            and "path_binding_compare_v1" not in profile.capabilities):
        return AuthorizationResult(False, "same_path_comparison_backend_unsupported", name)
    if profile is not None and spec.capability:
        if not profile.supports_action(
            spec.name,
            capability=spec.capability,
        ):
            return AuthorizationResult(False, f"action_not_available:{name}", name)

    from tot.protocol.identity import named_resource_request, named_reference_query_allowed
    named_query = named_resource_request(canonical)
    if named_query and not named_reference_query_allowed(canonical, frontier):
        return AuthorizationResult(False, "named_reference_query_unavailable", name)
    if name == "Expand" and named_query:
        row = {"id": "args.name", "kind": "protocol_option", "value": named_query["name"],
               "resolved": True, "source": _source("protocol", rule="named_resource_query")}
        return AuthorizationResult(True, "", name, (row,), (), canonical_action=canonical)

    if name in {"Filter", "OrderBy"}:
        if (name == "Filter" and args.get("missing_policy") == "include" and profile is not None
                and "filter_missing_include" not in profile.capabilities):
            return AuthorizationResult(False, "filter_missing_policy_backend_unsupported", name)
        result = authorize_filter_grounding(canonical, frontier)
        return AuthorizationResult(
            bool(result.get("valid")),
            str(result.get("reason") or ""),
            name,
            tuple(dict(item) for item in (result.get("requirements") or [])),
            tuple(str(item) for item in (result.get("unresolved_requirements") or [])),
            str(result.get("contract_version") or FILTER_GROUNDING_CONTRACT_VERSION),
            canonical_action=result.get("canonical_action"),
        )

    if name == "Finish":
        decision = answer_contract.authorize(args.get("final answer"), frontier)
        requirements = decision.requirements()
        unresolved = tuple(
            str(item.get("id") or "")
            for item in requirements
            if item.get("resolved") is not True
        )
        if not decision.allowed and not unresolved:
            unresolved = ("args.final answer",)
        return AuthorizationResult(
            decision.allowed or not require_answer_evidence,
            decision.reason if require_answer_evidence else "",
            name,
            requirements,
            unresolved,
            decision.contract_version,
            canonical_action=canonical if decision.allowed or not require_answer_evidence else None,
        )

    try:
        canonical = action_registry.bind_schema_references(canonical, frontier.resolve_schema_requirement)
    except ActionSchemaError as exc:
        return AuthorizationResult(False, str(exc), name)
    args = canonical["args"]

    type_reason, type_rows = _operator_type_authorization_rows(canonical, frontier)
    if type_reason:
        return AuthorizationResult(False, type_reason, name, tuple(type_rows),
                                   tuple(row["id"] for row in type_rows if not row["resolved"]))

    requirements: List[Dict[str, Any]] = list(type_rows)
    unresolved: List[str] = []

    for reference in action_registry.set_references(name, args):
        resolved = str(reference.value) in frontier.sets
        row = {
            "id": reference.path,
            "kind": "set",
            "value": reference.value,
            "resolved": resolved,
            "source": dict(frontier.sets.get(str(reference.value)) or {}) if resolved else None,
        }
        requirements.append(row)
        if not resolved:
            unresolved.append(reference.path)

    for reference in action_registry.entity_references(name, args):
        entity_id = str(reference.value or "").strip()
        resolved = entity_id in frontier.entities
        row = {
            "id": reference.path,
            "kind": "entity",
            "value": reference.value,
            "resolved": resolved,
            "source": (
                dict(frontier.entities.get(entity_id) or {}) if resolved else None
            ),
        }
        requirements.append(row)
        if not resolved:
            unresolved.append(reference.path)

    for row in _schema_authorization_rows(canonical, frontier):
        requirements.append(row)
        if not row["resolved"]:
            unresolved.append(row["id"])

    category_refs = [
        reference
        for reference in action_registry.all_references(canonical)
        if reference.kind == "category"
    ]
    for reference in category_refs:
        sources = [
            frontier.schema_category_source("entity_set", set_id, str(reference.value))
            or frontier.schema_category_source("fact_set", set_id, str(reference.value))
            for set_id in reference.source_sets
        ] + [
            frontier.schema_category_source("entity", entity_id, str(reference.value))
            for entity_id in reference.source_entities
        ] + [
            frontier.schema_category_source("catalog", catalog_id, str(reference.value))
            for catalog_id in reference.source_catalogs
        ]
        source = next((item for item in sources if item is not None), None)
        visible = bool(sources) and all(item is not None for item in sources)
        requirements.append(
            {
                "id": reference.path,
                "kind": "category",
                "value": reference.value,
                "scopes": (
                    [
                        {"kind": "set", "id": item}
                        for item in reference.source_sets
                    ]
                    + [
                        {"kind": "entity", "id": item}
                        for item in reference.source_entities
                    ]
                    + [{"kind": "catalog", "id": item} for item in reference.source_catalogs]
                ),
                "resolved": visible,
                "source": source,
            }
        )
        if not visible:
            unresolved.append(reference.path)

    special_refs = [
        reference
        for reference in action_registry.all_references(canonical)
        if reference.kind in {"bucket", "datatype"}
    ]
    for reference in special_refs:
        requirement = {
            "id": reference.path,
            "kind": reference.kind,
            "value": reference.value,
            "scopes": [
                {"kind": "set", "id": item}
                for item in reference.source_sets
            ],
            "allowed_sources": (
                ["protocol"]
                if reference.kind == "datatype"
                else ["observation"]
            ),
            "rule": "public_literal_type" if reference.kind == "datatype" else "",
        }
        source = (
            _source("protocol", rule="public_literal_type")
            if reference.kind == "datatype"
            else frontier.resolve(requirement)
        )
        resolved = source is not None
        requirements.append(
            {
                **requirement,
                "resolved": resolved,
                "source": dict(source) if isinstance(source, Mapping) else None,
            }
        )
        if not resolved:
            unresolved.append(reference.path)

    if name != "SelectSetBuckets":
        public_datatype = str(
            args.get("value_type") or args.get("datatype") or ""
        ).strip()
        public_field = str(
            args.get("key")
            or args.get("attr")
            or args.get("qualifier_key")
            or ""
        ).strip()
        structural_paths = {
            item.get("id") for item in requirements if isinstance(item, Mapping)
        }
        for reference in action_registry.all_references(canonical):
            if reference.path in structural_paths:
                continue
            if reference.kind not in {"value", "unit", "operator", "identity_lookup"}:
                continue
            if reference.kind == "operator":
                source = _source("protocol", rule="declared_action_option")
            elif reference.kind == "identity_lookup":
                source = frontier.resolve_identity_name_lookup(str(reference.value))
                if source is None:
                    source = frontier.resolve({"kind": "value", "value": reference.value,
                                               "allowed_sources": ["question", "observation"]})
            elif reference.kind == "unit":
                reference_scopes = [
                    {"kind": "set", "id": item}
                    for item in reference.source_sets
                ]
                source = frontier.resolve(
                    {
                        "kind": "unit",
                        "value": reference.value,
                        "allowed_sources": ["question", "observation"],
                        "scopes": reference_scopes,
                    }
                )
            elif named_query and reference.path == named_query["path"]:
                reference_scopes = []
                source = _source("protocol", rule="named_resource_query")
            else:
                reference_scopes = [
                    {"kind": "set", "id": item}
                    for item in reference.source_sets
                ] + [
                    {"kind": "entity", "id": item}
                    for item in reference.source_entities
                ]
                source = frontier.resolve(
                    {
                        "kind": "value",
                        "value": reference.value,
                        "field": public_field,
                        "datatype": public_datatype,
                        "allowed_sources": ["question", "observation", "protocol"],
                        "scopes": reference_scopes,
                    }
                )
            resolved = source is not None
            requirements.append(
                {
                    "id": reference.path,
                    "kind": reference.kind,
                    "value": reference.value,
                    **(
                        {
                            "field": public_field,
                            "datatype": public_datatype,
                            "scopes": reference_scopes,
                            "allowed_sources": ["question", "observation", "protocol"],
                        }
                        if reference.kind == "value"
                        else (
                            {
                                "scopes": reference_scopes,
                                "allowed_sources": ["question", "observation"],
                            }
                            if reference.kind == "unit"
                            else {}
                        )
                    ),
                    "resolved": resolved,
                    "source": dict(source) if isinstance(source, Mapping) else None,
                }
            )
            if not resolved:
                unresolved.append(reference.path)

    if unresolved:
        first = unresolved[0]
        kind = next(
            (str(item.get("kind") or "reference") for item in requirements if item.get("id") == first),
            "reference",
        )
        reason = {
            "set": "set_not_visible",
            "relation": "relation_not_visible",
            "field": "field_not_visible",
            "qualifier": "qualifier_not_visible",
            "category": "category_not_visible",
            "entity": "entity_not_visible",
            "value": "value_not_visible",
            "unit": "unit_not_visible",
            "class": "class_not_visible",
            "identity": "identity_not_visible",
            "identity_lookup": "identity_name_not_visible",
            "bucket": "bucket_not_visible",
        }.get(kind, "action_reference_not_visible")
        if kind == "set" and name in {"Union", "Intersect", "Diff"}:
            reason = "setop_set_not_visible"
        elif kind == "relation" and name == "Hop":
            reference = next(
                (
                    item
                    for item in action_registry.schema_references(name, args)
                    if item.path == first
                ),
                None,
            )
            reason = (
                "set_hop_rel_not_visible"
                if reference is not None and reference.source_sets
                else "hop_rel_not_visible"
            )
        elif kind == "category" and name in {"Expand", "ExpandSeq"}:
            category_value = next(
                (
                    str(item.get("value") or "").strip()
                    for item in requirements
                    if item.get("id") == first
                ),
                "",
            )
            reason = "expand_category_not_visible"
            if category_value:
                reason = f"{reason}:{category_value}"
        elif kind in {"relation", "qualifier"} and spec.capability == "typed_actions":
            reason = "typed_relation_not_visible"
        return AuthorizationResult(False, reason, name, tuple(requirements), tuple(unresolved))
    return AuthorizationResult(True, "", name, tuple(requirements) + category_proof, (), canonical_action=canonical)


# The public name used by every consumer after cutover.
authorize = authorize_action


__all__ = [
    "AuthorizationResult",
    "EvidenceFrontier",
    "FILTER_GROUNDING_CONTRACT_VERSION",
    "authorize",
    "authorize_action",
    "authorize_filter_grounding",
    "extract_filter_requirements",
    "grounding_atom",
    "grounding_atoms",
    "grounding_atoms_match",
    "grounding_values_match",
    "requirement_reference_tokens",
    "schema_operator_requirements",
]
