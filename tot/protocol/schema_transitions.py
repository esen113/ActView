"""Shared transition provenance, not an action planner or authorization owner.

Normal SFT freezes the same pre-action envelope and completes it after
normal runtime execution. Only schema surfaces are copied, never feature values.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from typing import Any, Mapping

from .actions import ActionSchemaError, action_registry
from .evidence import EvidenceFrontier, load_evidence_attestation
from .intents import coerce_semantic_intent


SCHEMA_TRANSITION_VERSION = "tot.schema_transition.v2"


def semantic_step_key(step: Mapping[str, Any], position: int) -> str:
    """One identity rule for both consumers, including the valid UID zero."""
    uid = step.get("uid")
    return str(uid) if uid is not None and str(uid).strip() else f"step:{position}"


def json_copy(value: Any) -> Any:
    """Canonical JSON metadata; reject unsupported values instead of repr()."""
    return json.loads(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False))


def metadata_digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _frontier(value: Any) -> EvidenceFrontier:
    if isinstance(value, EvidenceFrontier):
        return value
    if isinstance(value, Mapping) and "frontier" in value:
        return load_evidence_attestation(value)
    if isinstance(value, Mapping):
        return EvidenceFrontier.from_dict(value)
    raise TypeError("schema_transition_frontier_required")


def schema_surfaces(frontier: Any, *, scopes=None, taxonomy=None, scope_taxonomies=None) -> dict:
    """Compact metrics evidence; full state already belongs to attestation."""
    payload = _frontier(frontier).schema_frontiers
    result = {}
    for scope, surface in sorted(payload.items()):
        if scopes is not None and scope not in scopes:
            continue
        scoped_taxonomy = (scope_taxonomies or {}).get(scope, taxonomy)
        if scoped_taxonomy is not None and surface.get("taxonomy_digest") != scoped_taxonomy.digest:
            raise ValueError("taxonomy_digest_mismatch")
        field_ids = {row["entry_id"] for row in surface.get("bindings") or ()
                     if set(row.get("capabilities") or ()) & {"filter", "order"}}
        categories = surface.get("categories") or ()
        field_categories = [row for row in categories if set(row.get("capabilities") or ()) & {"filter", "order"}]
        cursors = []
        for cursor in surface.get("page_cursors") or ():
            parent = scoped_taxonomy.category(cursor.get("parent_category_id")) if scoped_taxonomy is not None else None
            public_pages = [row for row in categories if row.get("category_id") in {cursor.get("current_page_id"), cursor.get("next_page_id")}]
            capabilities = parent.capabilities if parent is not None else tuple(cap for row in public_pages for cap in row.get("capabilities") or ())
            cursors.append({**json_copy(cursor), "field_capable": bool(set(capabilities) & {"filter", "order"}) if capabilities else None})
        result[scope] = {
            **{key: json_copy(surface.get(key)) for key in ("scope", "taxonomy_digest", "view_digest", "state_digest")},
            "field_entry_count": len(field_ids),
            "direct_field_entry_count": len(field_ids & set(surface.get("direct_entry_ids") or ())),
            "has_field_candidates": bool(field_ids or field_categories),
            "semantic_field_category_count": sum(not row.get("is_page") for row in field_categories),
            "page_cursors": cursors,
        }
    return result


def semantic_metadata(plan: Any) -> dict:
    """Describe the actual intent (including deferred references), never a GT page."""
    raw = plan if isinstance(plan, Mapping) else {
        "semantic_intent": plan.semantic_intent, "intended_action": plan.intended_action,
        "authorization": plan.authorization.to_dict(),
    }
    intent_payload = raw.get("semantic_intent")
    intended = raw.get("intended_action") or {}
    intent = coerce_semantic_intent(intent_payload) if intent_payload else None
    # Non-value actions already are complete semantic descriptors. Do not hash
    # the next prerequisite: that would change one intent's identity each page.
    semantic = json_copy(intent.to_dict() if intent is not None else {
        "contract_version": "semantic_wire_action_v1", "action": intended,
    }) if intent is not None or intended else None
    descriptor = intent.schema_action() if intent is not None else intended
    requirements = []
    if descriptor:
        requirements.extend(asdict(item) for item in action_registry.schema_requirements_for(descriptor))
    # Reference field dependencies belong to the existing typed intent/registry.
    reference = getattr(intent, "value_source", None)
    if getattr(reference, "kind", "") == "feature_reference":
        requirements.extend(asdict(item) for item in action_registry.schema_requirements_for(reference.node_feature_action()))
    requirements = [json_copy(row) for row in requirements]
    unique = {metadata_digest(row): row for row in requirements}
    requirements = list(unique.values())  # Preserve the registry's semantic order.
    auth = raw.get("authorization") or {}
    requirement_ids = list(dict.fromkeys(str(row["id"]) for row in auth.get("requirements") or () if row.get("id")))
    unresolved = set(auth.get("unresolved_requirements") or ())
    schema_rows = [row for row in auth.get("requirements") or () if row.get("kind") in {"field", "relation", "class", "qualifier"}]
    current = next((row for row in schema_rows if row.get("id") in unresolved), next(iter(schema_rows), None))
    current_scopes = current.get("scopes") or () if current else ()
    return {
        "semantic_intent": semantic,
        "semantic_intent_digest": metadata_digest(semantic) if semantic is not None else None,
        "semantic_action": json_copy(descriptor),
        "schema_requirements": requirements,
        "requirement_ids": requirement_ids,
        "requirement_id": next(iter(auth.get("unresolved_requirements") or ()), requirement_ids[0] if len(requirement_ids) == 1 else None),
        "schema_keys": sorted({row["entry_id"] for row in requirements}),
        "schema_key": current.get("value") if current else None,
        "source_scope": json_copy(current_scopes[0]) if len(current_scopes) == 1 else None,
        "source_scopes": [{"kind": kind, "id": identifier} for kind, identifier in sorted({
            (row["scope_kind"], row["scope_id"]) for row in requirements})],
    }


def _identities(surfaces: Mapping[str, Any], requirements: list[dict], *, taxonomy=None, scope_taxonomies=None) -> dict:
    scopes = {row["scope_kind"] + ":" + row["scope_id"] for row in requirements}
    selected = {scope: surface for scope, surface in surfaces.items() if not scopes or scope in scopes}
    taxonomies = sorted({row["taxonomy_digest"] for row in selected.values() if row.get("taxonomy_digest")})
    if taxonomy is not None:
        if any(surface.get("taxonomy_digest") != (scope_taxonomies or {}).get(scope, taxonomy).digest
               for scope, surface in selected.items() if surface.get("taxonomy_digest")):
            raise ValueError("taxonomy_digest_mismatch")
        # Runtime protocol identity also applies to schema-free actions. Do
        # not copy unrelated surfaces, invent a view, or borrow a plan/gold
        # digest merely to make these transitions comparable.
        taxonomies = [taxonomy.digest]
    views = {scope: row["view_digest"] for scope, row in selected.items() if row.get("view_digest")}
    return {
        "taxonomy_digest": taxonomies[0] if len(taxonomies) == 1 else None,
        "taxonomy_digests": taxonomies,
        "scoped_schema_digest": next(iter(views.values())) if len(views) == 1 else None,
        "scoped_schema_digests": views,
    }


def grounding_metadata(plan: Any) -> dict:
    """Metadata carried by GroundingPlan before either consumer executes it."""
    metadata = semantic_metadata(plan)
    return {**metadata, **_identities(getattr(plan, "schema_frontiers", {}), metadata["schema_requirements"]),
            "frontier_before_digest": getattr(plan, "frontier_before_digest", "")}


def build_schema_transition(plan: Any, *, semantic_step_id: str, frontier_before: Any,
                            action: Mapping[str, Any] | None = None,
                            authorization: Mapping[str, Any] | None = None,
                            taxonomy: Any = None, scope_taxonomies: Mapping[str, Any] | None = None,
                            record_rejected_action: bool = False) -> dict:
    if not str(semantic_step_id).strip():
        raise ValueError("schema_transition_semantic_step_id_missing")
    raw = plan.to_dict() if not isinstance(plan, Mapping) else dict(plan)
    before = _frontier(frontier_before)
    expected_digest = raw.get("frontier_before_digest")
    if expected_digest and expected_digest != before.digest:
        raise ValueError("schema_transition_frontier_mismatch")
    metadata = semantic_metadata(raw)
    public_surfaces = before.schema_frontiers
    kind = str(raw.get("transition_kind") or "unresolved")
    selected = action if action is not None else raw.get("next_action")
    resolution = {"status": "resolved", "reason": ""}
    rejected_action = None
    try:
        wire = action_registry.wire_copy(selected) if selected else None
    except ActionSchemaError as exc:
        if not record_rejected_action:
            raise
        wire = None
        rejected_action = json_copy(selected)
        resolution = {"status": "rejected", "reason": str(exc)}
    relevant = {row["scope_kind"] + ":" + row["scope_id"] for row in metadata["schema_requirements"]}
    categories = []
    if wire and wire["name"] in {"Expand", "ExpandSeq"}:
        from .category_references import CategoryReferenceError, resolve_category_action
        try:
            resolved, _ = resolve_category_action(wire, before)
            steps = resolved["args"].get("steps") or [resolved["args"]]
        except CategoryReferenceError as exc:
            if not record_rejected_action:
                raise
            resolution = {"status": "rejected", "reason": exc.code}
            steps = []
        for step in steps:
            ids = step.get("category_ids") or ([step["category_id"]] if step.get("category_id") else [])
            for category_id in ids:
                candidates = [(scope, item) for scope, surface in public_surfaces.items()
                              for item in surface.get("categories") or () if item.get("category_id") == category_id
                              and (not step.get("from_set") or (surface.get("scope") or {}).get("id") == step["from_set"])
                              and (not step.get("catalog_scope") or scope == "catalog:" + step["catalog_scope"])]
                for scope, receipt in candidates:
                    relevant.add(scope)
                    row = {"scope": scope, **{key: json_copy(receipt.get(key)) for key in ("category_id", "capabilities", "is_page", "page_index")}, "semantic_depth": None}
                    scoped_taxonomy = (scope_taxonomies or {}).get(scope, taxonomy)
                    if scoped_taxonomy is not None:
                        if public_surfaces[scope].get("taxonomy_digest") != scoped_taxonomy.digest:
                            raise ValueError("taxonomy_digest_mismatch")
                        node, depth = scoped_taxonomy.category(category_id), 0
                        while node is not None and node.parent_id:
                            depth += int(not node.is_page)
                            node = scoped_taxonomy.category(node.parent_id)
                        row["semantic_depth"] = depth
                    categories.append(row)
    surfaces = schema_surfaces(before, scopes=relevant, taxonomy=taxonomy, scope_taxonomies=scope_taxonomies)
    envelope = {
        "schema_version": SCHEMA_TRANSITION_VERSION,
        "schema_disclosure_protocol": "tot.schema_disclosure.v2",
        "semantic_step_id": str(semantic_step_id),
        "prerequisite_for": str(semantic_step_id) if kind in {"schema_disclosure", "value_disclosure", "control_prerequisite"} else None,
        **metadata, **_identities(surfaces, metadata["schema_requirements"], taxonomy=taxonomy, scope_taxonomies=scope_taxonomies),
        "transition_kind": kind, "status": raw.get("status"), "reason": raw.get("reason", ""),
        # The planner owns classification. A custom explanation (e.g. a
        # gold-only literal's reason) must not erase its stable source code.
        "source": str(raw.get("source") or ""),
        "action": wire, "frontier_before_digest": before.digest,
        "frontier_after_digest": None, "schema_before": surfaces, "schema_after": None,
        "schema_scope_digests_before": {scope: surface.get("state_digest") for scope, surface in public_surfaces.items()},
        "selected_categories": categories,
        "action_resolution": resolution,
        **({"rejected_action": rejected_action} if rejected_action is not None else {}),
        "matches_planned_action": wire == raw.get("next_action"),
        # This is a receipt, never permission issued by the provenance writer.
        "authorization": json_copy(authorization) if authorization is not None else None,
        "success": None, "error_code": "", "comparison": None, "schema_inventory_events": [],
    }
    if scope_taxonomies:
        envelope["scope_taxonomy_digests"] = {scope: value.digest for scope, value in sorted(scope_taxonomies.items())}
    if raw.get("status") == "unresolved":
        # A failed transition has no executed-action authorization receipt.
        # Preserve the planner's existing check separately, never relabel it
        # as permission for an action that did not run. Successful steps gain
        # no additional payload or logging work.
        envelope["planning_authorization"] = json_copy(raw.get("authorization"))
    envelope["transition_digest"] = metadata_digest(envelope)
    return envelope


def complete_schema_transition(envelope: Mapping[str, Any], *, frontier_after: Any = None,
                               success: bool | None = None, error_code: str = "",
                               authorization: Mapping[str, Any] | None = None,
                               schema_inventory_events=(),
                               taxonomy: Any = None, scope_taxonomies: Mapping[str, Any] | None = None) -> dict:
    result = json_copy(envelope)
    if result.get("schema_version") != SCHEMA_TRANSITION_VERSION:
        raise ValueError("schema_transition_version_unsupported")
    original_digest = result.pop("transition_digest", "")
    if original_digest != metadata_digest(result):
        raise ValueError("schema_transition_digest_mismatch")
    if (taxonomy is not None and result.get("taxonomy_digest")
            and result["taxonomy_digest"] != taxonomy.digest):
        raise ValueError("taxonomy_digest_mismatch")
    if ((taxonomy is not None or scope_taxonomies is not None)
            and result.get("scope_taxonomy_digests", {}) != {scope: value.digest for scope, value in (scope_taxonomies or {}).items()}):
        raise ValueError("scope_taxonomy_digest_mismatch")
    if success not in (None, True, False) or (success is True and error_code):
        raise ValueError("schema_transition_result_inconsistent")
    result.update(success=success, error_code=str(error_code or ""))
    if frontier_after is not None:
        after = _frontier(frontier_after)
        result["frontier_after_digest"] = after.digest
        # New/changed output scopes contribute their initial surface metrics;
        # untouched unrelated scopes do not multiply the action's log payload.
        relevant = set(result["schema_before"])
        relevant.update(scope for scope, surface in after.schema_frontiers.items()
                        if (result.get("schema_scope_digests_before") or {}).get(scope) != surface.get("state_digest"))
        result["schema_after"] = schema_surfaces(after, scopes=relevant, taxonomy=taxonomy, scope_taxonomies=scope_taxonomies)
    if authorization is not None:
        result["authorization"] = json_copy(authorization)
    result["schema_inventory_events"] = json_copy(list(schema_inventory_events))
    result["transition_digest"] = metadata_digest(result)
    return result
