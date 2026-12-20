from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Mapping, Optional

from tot.protocol.actions import action_registry
from tot.protocol.authorization import authorize
from tot.protocol.evidence import EvidenceFrontier
from tot.protocol.profiles import BenchmarkProfile
from tot.protocol.literals import LITERAL_CONTRACT_VERSION


SCHEMA_VERSION = "tot.protocol_shadow.v1"
OWNER_VERSIONS = {
    "actions": "action_registry_v1",
    "authorization": "actview_authorization_v1",
    "catalog": "legacy_frontier_projection_v0",
    "evidence": "evidence_frontier_v2",
    "literals": LITERAL_CONTRACT_VERSION,
    "observation": "runtime_observation_projection_v0",
    "results": "result_contract_v1",
}


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(child) for key, child in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(child) for child in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _canonical_json(value: Any) -> str:
    return json.dumps(
        _jsonable(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _references(action: Mapping[str, Any]) -> list[Dict[str, Any]]:
    references = []
    for item in action_registry.all_references(action):
        references.append(
            {
                "kind": item.kind,
                "path": item.path,
                "value": _jsonable(item.value),
                "source_sets": list(item.source_sets),
                "source_entities": list(item.source_entities),
            }
        )
    references.sort(
        key=lambda item: (
            item["kind"],
            item["path"],
            _canonical_json(item["value"]),
        )
    )
    return references


def build_protocol_shadow(
    *,
    action: Optional[Mapping[str, Any]],
    frontier: EvidenceFrontier,
    profile: BenchmarkProfile,
    runtime_evidence: Optional[Mapping[str, Any]] = None,
    effects: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build read-only owner diagnostics from already captured public state."""

    evidence = dict(runtime_evidence or {})
    effect_payload = dict(effects or {})
    wire_action = action_registry.wire_copy(action) if isinstance(action, Mapping) else None
    references = _references(wire_action) if wire_action is not None else []
    decision = (
        authorize(wire_action, frontier, profile=profile).to_dict()
        if wire_action is not None
        else None
    )
    catalog_projection = {
        "fields": frontier.fields,
        "property_types": frontier.property_types,
        "classes": frontier.classes,
        "surfaces_by_set": frontier.surfaces_by_set,
        "surfaces_by_node": frontier.surfaces_by_node,
    }
    literal_projection = {
        "question": frontier.question,
        "question_temporal_values": frontier.question_temporal_values,
        "values": frontier.values,
        "visible_values": frontier.visible_values,
        "units": frontier.units,
        "protocol_constants": frontier.protocol_constants,
        "property_types": frontier.property_types,
    }
    observation_projection = evidence.get("observation")
    result_projection = {
        "result_set": evidence.get("result_set"),
        "semantic_attestation": evidence.get("semantic_attestation"),
        "error_code": evidence.get("error_code"),
        "result_fingerprint": effect_payload.get("result_fingerprint"),
    }
    payload = {
        "schema_version": SCHEMA_VERSION,
        **({"authorization_wire_action": wire_action} if wire_action and any(
            "category_labels" in args for args in (
                wire_action["args"].get("steps", []) if wire_action["name"] == "ExpandSeq"
                else [wire_action["args"]])) else {}),
        "shadow_only": True,
        "owner_versions": dict(OWNER_VERSIONS),
        "profile_digest": profile.digest(),
        "frontier_digest": frontier.digest,
        "requirements": references,
        "requirements_digest": _digest(references),
        "catalog_digest": _digest(catalog_projection),
        "literal_contract_digest": _digest(literal_projection),
        "observation_record_digest": _digest(observation_projection),
        "result_record_digest": _digest(result_projection),
        "decision_source": "tot.protocol.authorization.authorize:shadow",
        "authorization_decision": decision,
    }
    payload["diagnostic_digest"] = _digest(payload)
    return payload


def validate_protocol_shadow(
    shadow: Mapping[str, Any],
    *,
    action: Optional[Mapping[str, Any]],
    frontier: EvidenceFrontier,
    profile: BenchmarkProfile,
    runtime_evidence: Optional[Mapping[str, Any]] = None,
    effects: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    expected = build_protocol_shadow(
        action=action,
        frontier=frontier,
        profile=profile,
        runtime_evidence=runtime_evidence,
        effects=effects,
    )
    mismatches = []
    for key in (
        "schema_version",
        "shadow_only",
        "owner_versions",
        "profile_digest",
        "frontier_digest",
        "requirements_digest",
        "catalog_digest",
        "literal_contract_digest",
        "observation_record_digest",
        "result_record_digest",
        "decision_source",
        "authorization_decision",
        "diagnostic_digest",
    ):
        if _jsonable(shadow.get(key)) != _jsonable(expected.get(key)):
            mismatches.append(key)
    recorded_payload = dict(shadow)
    recorded_digest = str(recorded_payload.pop("diagnostic_digest", "") or "")
    if _digest(recorded_payload) != recorded_digest and "diagnostic_digest" not in mismatches:
        mismatches.append("diagnostic_digest")
    return {
        "valid": not mismatches,
        "mismatches": mismatches,
        "expected_diagnostic_digest": expected["diagnostic_digest"],
        "actual_diagnostic_digest": str(shadow.get("diagnostic_digest") or ""),
    }


__all__ = [
    "OWNER_VERSIONS",
    "SCHEMA_VERSION",
    "build_protocol_shadow",
    "validate_protocol_shadow",
]
