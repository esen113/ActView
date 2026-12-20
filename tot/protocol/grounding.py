from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from .actions import action_registry
from .authorization import AuthorizationResult, authorize, schema_operator_requirements
from .evidence import EvidenceFrontier, grounding_values_match
from .intents import (
    ClassReference, IdentityReference, FeatureReference, FilterIntent, ObservationLiteral,
    ProtocolConstant, PublicLiteral, QuestionLiteral, SemanticActionIntent, UnsupportedGoldOnly, coerce_semantic_intent,
)
from .profiles import BenchmarkProfile
from .identity import SCOPED_NAME_FILTER_CONTRACT, scoped_name_filter, public_class_selection_proof

GROUNDING_PLAN_VERSION = "actview_grounding_plan_v3"


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


@dataclass(frozen=True)
class GroundingPlan:
    status: str
    reason: str
    intended_action: Mapping[str, Any]
    authorization: AuthorizationResult
    prerequisites: Tuple[Mapping[str, Any], ...] = ()
    source: str = ""
    semantic_intent: Optional[Mapping[str, Any]] = None
    contract_version: str = GROUNDING_PLAN_VERSION
    frontier_before_digest: str = ""
    schema_frontiers: Mapping[str, Any] = field(default_factory=dict, repr=False)
    source_equivalence: Mapping[str, Any] = field(default_factory=dict, repr=False)
    class_selection_evidence: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @property
    def ready(self) -> bool:
        return self.status == "ready"

    @property
    def next_prerequisite(self) -> Optional[Mapping[str, Any]]:
        return copy.deepcopy(dict(self.prerequisites[0])) if self.prerequisites else None

    @property
    def next_action(self) -> Optional[Mapping[str, Any]]:
        if self.ready:
            return copy.deepcopy(dict(self.intended_action))
        return self.next_prerequisite

    @property
    def transition_kind(self) -> str:
        if self.ready:
            return "semantic_action"
        next_action = self.next_prerequisite or {}
        return ("schema_disclosure" if next_action.get("name") in {"Expand", "ExpandSeq"}
                else "value_disclosure" if next_action.get("name") in {"NodeFeature", "ForwardHop"}
                else "control_prerequisite" if next_action.get("name") == "SetView" else "")

    @property
    def unresolved_kinds(self) -> Tuple[str, ...]:
        return tuple(dict.fromkeys(str(row.get("kind")) for row in self.authorization.requirements
                                  if row.get("id") in self.authorization.unresolved and row.get("kind")))

    @property
    def needs_catalog_navigation(self) -> bool:
        return bool(set(self.unresolved_kinds) & {"relation", "field", "category", "class", "identity", "qualifier"}) or self.transition_kind == "schema_disclosure"

    def to_dict(self) -> Dict[str, Any]:
        from .schema_transitions import grounding_metadata

        return {
            "contract_version": self.contract_version, "status": self.status, "reason": self.reason,
            "intended_action": copy.deepcopy(dict(self.intended_action)),
            "next_action": self.next_action, "transition_kind": self.transition_kind,
            "authorization": self.authorization.to_dict(),
            "prerequisites": [copy.deepcopy(dict(item)) for item in self.prerequisites],
            "source": self.source,
            **({"source_equivalence": copy.deepcopy(dict(self.source_equivalence))} if self.source_equivalence else {}),
            **({"class_selection_evidence": copy.deepcopy(dict(self.class_selection_evidence))} if self.class_selection_evidence else {}),
            "semantic_intent": copy.deepcopy(dict(self.semantic_intent)) if self.semantic_intent is not None else None,
            **{key: value for key, value in grounding_metadata(self).items() if key != "semantic_intent"},
        }


class GroundingPlanner:
    """The sole offline next-transition compiler; never grants execution rights."""

    @staticmethod
    def choose_equivalent(plans, *, prepare=None):
        """Prepare only through the first ready choice; retain all declared proof."""
        declared = list(plans)
        if not declared:
            raise ValueError("grounding_action_options_empty")
        choices = declared
        if prepare is not None:
            choices = []
            for choice, proof in declared:
                plan = prepare(choice)
                choices.append((plan, proof))
                if plan.ready:
                    break
        plan, proof = min(choices, key=lambda item: (
            {"ready": 0, "prerequisites": 1}.get(item[0].status, 2),
            item[0].status == "prerequisites" and item[0].source == "public_object_disclosure",
        ))
        if not proof:
            proof = next((evidence for _candidate, evidence in declared
                          if evidence.get("reference_action") == plan.intended_action), {})
        return replace(plan, source_equivalence=proof) if proof else plan

    def plan(
        self,
        action: Optional[Mapping[str, Any]],
        frontier: EvidenceFrontier,
        *,
        profile: Optional[BenchmarkProfile] = None,
        visibility_probe: Optional[Mapping[str, Any]] = None,
        catalog_navigator: Optional[Callable[[Mapping[str, Any]], Optional[Mapping[str, Any]]]] = None,
        semantic_intent: Optional[Mapping[str, Any] | FilterIntent | SemanticActionIntent] = None,
        runtime_control: Optional[Mapping[str, Any]] = None,
        named_resource_query: Optional[Callable[[Mapping[str, Any]], Mapping[str, Any]]] = None,
        scoped_filter_equivalence: Optional[Callable[[Mapping[str, Any], str], Mapping[str, Any]]] = None,
        prerequisite_executed: Optional[Callable[[Mapping[str, Any]], bool]] = None,
    ) -> GroundingPlan:
        wire = copy.deepcopy(dict(action)) if action is not None else {}
        intent = None
        try:
            intent = coerce_semantic_intent(semantic_intent, action=action)
            if not wire:
                if intent is None:
                    raise ValueError("semantic_intent_missing")
                wire = intent.schema_action()
            action_registry.canonicalize(wire)
            if intent is not None and not intent.matches_action(wire):
                raise ValueError("semantic_intent_action_mismatch")
            schema_action = action_registry.bind_schema_references(wire, frontier.resolve_schema_requirement)
            requirements = action_registry.schema_requirements_for(schema_action)
        except Exception as exc:
            authorization = authorize(wire, frontier, profile=profile)
            return GroundingPlan("unresolved", str(exc), {}, authorization, source="semantic_intent_fail_closed",
                                 frontier_before_digest=frontier.digest, schema_frontiers=frontier.schema_frontiers)
        intent_payload = intent.to_dict() if intent is not None else None
        deferred = bool(intent is not None and intent.deferred)
        authorization = authorize(wire, frontier, profile=profile)
        if deferred:
            type_reason, type_rows = schema_operator_requirements(schema_action, frontier)
            if type_reason:
                # Descriptor checks can only supply a rejection here, never
                # turn a deferred semantic action into executable authority.
                authorization = AuthorizationResult(
                    False, type_reason, wire["name"], tuple(type_rows),
                    tuple(row["id"] for row in type_rows if not row["resolved"]),
                )

        equivalence = {}
        class_selection = {}
        def result(status: str, reason: str = "", *, prerequisite=None, final_action=None, source="shared_authorizer", auth=None):
            resolved_wire = final_action if final_action is not None else ({} if deferred else wire)
            return GroundingPlan(status, reason, copy.deepcopy(resolved_wire), auth or authorization,
                                 (copy.deepcopy(prerequisite),) if prerequisite is not None else (),
                                 source, intent_payload, frontier_before_digest=frontier.digest,
                                 schema_frontiers=frontier.schema_frontiers, source_equivalence=equivalence,
                                 class_selection_evidence=class_selection)

        if intent is not None:
            for _, _, value_source in intent.literal_sources():
                if isinstance(value_source, UnsupportedGoldOnly):
                    return result("unresolved", value_source.reason, source="unsupported_gold_only_value")

        # Source references and schema uses come solely from ActionRegistry.
        for reference in action_registry.set_references(wire["name"], wire.get("args") or {}):
            if str(reference.value) not in frontier.sets:
                return result("unresolved", "set_not_visible")
        for reference in action_registry.entity_references(wire["name"], wire.get("args") or {}):
            if str(reference.value) not in frontier.entities:
                return result("unresolved", "entity_not_visible")
        # A disclosed target's structural failure is terminal before any
        # reference disclosure/read. Authorization remains the only owner of
        # datatype/operator compatibility; do not reinterpret types here.
        if any(row.get("kind") == "operator_type" and not row.get("resolved")
               for row in authorization.requirements):
            return result("unresolved", authorization.reason)
        # Runtime supplies its current gate, not a prediction from future gold
        # steps. Compression preserves the source denotation; it never selects
        # buckets or upgrades a member preview into a complete set.
        control = runtime_control or {}
        if wire["name"] not in {"SetView", "SelectSetBuckets"}:
            if control.get("state") == "pending_bucket_select":
                return result("unresolved", "large_set_bucket_select_required", source="runtime_control")
            if control.get("state") == "pending_decision":
                if not control.get("source_available"):
                    return result("unresolved", "large_set_source_incomplete", source="runtime_control")
                compress = {"name": "SetView", "args": {"set": str(control.get("set") or ""), "mode": "compress"}}
                control_authorization = authorize(compress, frontier, profile=profile)
                if not control_authorization.allowed:
                    return result("unresolved", control_authorization.reason, source="runtime_control",
                                  auth=control_authorization)
                return result("prerequisites", "large_set_view_required", prerequisite=compress,
                              source="runtime_control", auth=control_authorization)
        if intent is not None:
            for _, value, source in intent.literal_sources():
                if isinstance(source, FeatureReference):
                    continue
                failure = self._literal_source_failure(value, source, intent.value_type, frontier)
                if failure:
                    return result("unresolved", failure, source="declared_value_source")

        for requirement in requirements:
            if frontier.resolve_schema_requirement(requirement) is None:
                expand, reason = self._schema_disclosure(schema_action, frontier, profile, visibility_probe, catalog_navigator)
                if expand is not None:
                    return result("prerequisites", "visibility_expand_required", prerequisite=expand, source="schema_navigator")
                # Preserve every existing public catalog route. Only when
                # none is available may this ordinary field Hop disclose objects;
                # its successful execution history forbids only the same read.
                if (isinstance(intent, FilterIntent)
                        and isinstance(intent.value_source, IdentityReference)
                        and wire["name"] == "Filter"
                        and wire.get("args", {}).get("value_type") == "entity_reference"
                        and not authorization.allowed
                        and set(authorization.unresolved) == {"args.value"}
                        and prerequisite_executed is not None):
                    args = wire["args"]
                    projection = {"name": "ForwardHop", "args": {
                        "from_set": args["from_set"], "rel": args["attr"], "k": 1}}
                    projection_auth = authorize(projection, frontier, profile=profile)
                    if (projection_auth.allowed
                            and not prerequisite_executed(projection_auth.canonical_action or projection)):
                        return result("prerequisites", "filter_object_identity_disclosure_required",
                                      prerequisite=projection, source="public_object_disclosure",
                                      auth=projection_auth)
                return result("unresolved", reason or authorization.reason or "schema_requirement_not_visible")

        from .identity import named_resource_request
        request = named_resource_request(wire)
        if (SCOPED_NAME_FILTER_CONTRACT in frontier.protocol_constants
                and wire.get("name") == "ClassSet" and not request and authorization.allowed
                and not frontier.provided_class_selection(str(wire["args"].get("type", "")))
                and any(query.get("kind") == "classes"
                        and any(row.get("public_id") == wire["args"].get("type")
                                for row in query.get("candidates") or ())
                        for query in frontier.identity_queries.values())):
            # A name-query selection needs its public disambiguation record.
            # Existing class-catalog navigation retains ordinary schema
            # authorization; it does not require a redundant name lookup.
            class_selection = public_class_selection_proof(frontier.identity_queries, str(wire["args"].get("type", "")))
            if not class_selection:
                return result("unresolved", "named_reference_disambiguation_unproven", source="public_disambiguation_check")
        scoped = scoped_name_filter(wire, "named_v2" if SCOPED_NAME_FILTER_CONTRACT in frontier.protocol_constants else "id")
        if scoped:
            request = None
            # A synthesis-only gate. The runtime action
            # loop has no source ID and does not call this planner.
            if authorization.allowed and intent is not None:
                for path, _, source in intent.literal_sources():
                    if path == "args.value" and isinstance(source, IdentityReference):
                        equivalence = (dict(scoped_filter_equivalence(wire, source.public_id))
                                       if scoped_filter_equivalence is not None else {})
                        if not (equivalence.get("complete") is True and equivalence.get("equivalent") is True):
                            return result("unresolved", equivalence.get("reason") or "named_filter_equivalence_unavailable",
                                          source="source_equivalence_check")
        if request and wire.get("name") != "Expand" and authorization.allowed and named_resource_query is not None:
            receipt = named_resource_query(request)
            if receipt.get("status") == "unique" and intent is not None:
                for path, _, source in intent.literal_sources():
                    if path == request["path"] and isinstance(source, IdentityReference) and receipt.get("resolved_ids") != [source.public_id]:
                        # Offline equivalence gate only. Reject a mismatch;
                        # never pass the source ID into lookup or select by GT.
                        return result("unresolved", "named_reference_identity_not_equivalent", source="source_equivalence_check")
            if receipt.get("status") not in {"unique", "name_set"}:
                if receipt.get("status") == "not_found" or not receipt.get("page_complete"):
                    return result("unresolved", "named_reference_" + str(receipt.get("status", "incomplete")), source="named_reference_query")
                visible = [query for query in frontier.identity_queries.values()
                           if query.get("name") == request["name"] and query.get("kind") == request["kind"]]
                latest = visible[-1] if visible else None
                if latest and not latest.get("next_after"):
                    if SCOPED_NAME_FILTER_CONTRACT in frontier.protocol_constants:
                        return result("unresolved", "named_reference_disambiguation_unproven", source="public_disambiguation_check")
                    # The adapter already uses a public ID if its source identity
                    # is in this page. No teacher ID is sent to the lookup owner.
                    return result("unresolved", "named_reference_source_not_in_candidates", source="named_reference_query")
                args = {"catalog_scope": request["kind"], "name": request["name"]}
                if latest:
                    args["after"] = latest["next_after"]
                expand = {"name": "Expand", "args": args}
                expansion_auth = authorize(expand, frontier, profile=profile)
                if not expansion_auth.allowed:
                    return result("unresolved", expansion_auth.reason, auth=expansion_auth)
                return result("prerequisites", "named_reference_disambiguation_required", prerequisite=expand,
                              source="named_reference_query", auth=expansion_auth)

        if intent is not None and isinstance(intent.value_source, FeatureReference):
            state, observed, datatype = self._feature_reference_value_state(intent, frontier)
            if state == "unobserved":
                feature_action = intent.value_source.node_feature_action()
                feature_authorization = authorize(feature_action, frontier, profile=profile)
                if feature_authorization.allowed:
                    return result("prerequisites", "feature_reference_value_required", prerequisite=feature_action,
                                  source="explicit_feature_reference", auth=feature_authorization)
                missing_scope = any(row.get("kind") in {"set", "entity"} and not row.get("resolved")
                                    for row in feature_authorization.requirements)
                if missing_scope:
                    return result("unresolved", "feature_reference_scope_missing", auth=feature_authorization)
                reference_probe = None
                if isinstance(visibility_probe, Mapping):
                    reference_probe = visibility_probe.get("feature_reference_visibility_probe") or visibility_probe.get("value_reference_visibility_probe")
                expand, reason = self._schema_disclosure(feature_action, frontier, profile, reference_probe, catalog_navigator)
                if expand is not None:
                    return result("prerequisites", "visibility_expand_required", prerequisite=expand,
                                  source="feature_reference_schema", auth=feature_authorization)
                return result("unresolved", reason or feature_authorization.reason, auth=feature_authorization)
            if state == "scope_missing":
                return result("unresolved", "feature_reference_scope_missing", source="explicit_feature_reference")
            if state != "matched":
                return result("unresolved", "feature_reference_value_" + state, source="explicit_feature_reference")
            wire = intent.materialize(observed)
            if not wire["args"].get("value_type") and datatype:
                wire["args"]["value_type"] = datatype
            authorization = authorize(wire, frontier, profile=profile)
            if not authorization.allowed:
                return result("unresolved", authorization.reason, final_action=wire, auth=authorization)
            return result("ready", final_action=wire, auth=authorization, source="explicit_feature_reference")

        if authorization.allowed:
            return result("ready")
        if (isinstance(intent, FilterIntent) and intent.evidence_request
                and authorization.reason == "setop_value_not_visible"):
            request = intent.evidence_request
            read = frontier.resolve_feature_read("set:" + request["from_set"], request["attr"])
            if read is not None:
                # A failed/incomplete or already complete read cannot be retried
                # indefinitely, nor can a hidden target be promoted to evidence.
                return result("unresolved", "filter_value_evidence_unavailable", source="explicit_value_disclosure")
            feature_action = {"name": "NodeFeature", "args": copy.deepcopy(dict(request))}
            feature_auth = authorize(feature_action, frontier, profile=profile)
            if feature_auth.allowed:
                return result("prerequisites", "filter_value_evidence_required", prerequisite=feature_action,
                              source="explicit_value_disclosure", auth=feature_auth)
            return result("unresolved", feature_auth.reason, auth=feature_auth)
        if any(row.get("kind") == "identity_lookup" and not row.get("resolved")
               for row in authorization.requirements):
            expand, reason = self._schema_disclosure(wire, frontier, profile, visibility_probe, catalog_navigator)
            if expand is not None:
                return result("prerequisites", "visibility_expand_required", prerequisite=expand, source="schema_navigator")
            return result("unresolved", reason or authorization.reason)
        return result("unresolved", authorization.reason or "grounding_prerequisite_unavailable")

    @staticmethod
    def _literal_source_failure(value: Any, source: Any, datatype: str, frontier: EvidenceFrontier) -> str:
        if isinstance(source, PublicLiteral):
            if _canonical_json(source.value) != _canonical_json(value) and not grounding_values_match(str(source.value), str(value), datatype):
                return "public_literal_value_mismatch"
            # No inferred provenance: the shared authorize(wire, frontier)
            # result below is the sole proof, exactly as in online execution.
            return ""
        if isinstance(source, QuestionLiteral):
            if _canonical_json(source.value) != _canonical_json(value) and not grounding_values_match(str(source.value), str(value), datatype):
                return "question_literal_value_mismatch"
            proof = frontier.resolve({"kind": "value", "value": source.value, "datatype": datatype, "allowed_sources": ["question"]})
            return "" if proof is not None else "question_literal_not_visible"
        if isinstance(source, ObservationLiteral):
            if _canonical_json(source.value) != _canonical_json(value) and not grounding_values_match(str(source.value), str(value), datatype):
                return "observation_literal_value_mismatch"
            proof = frontier.resolve({
                "kind": "value", "value": source.value, "datatype": datatype,
                "field": source.field, "scopes": [{"kind": source.scope_kind, "id": source.scope_id}],
                "allowed_sources": ["observation"], "strict_source": True,
            })
            return "" if proof is not None else "observation_literal_source_not_visible"
        if isinstance(source, ProtocolConstant):
            record = frontier.protocol_constants.get(source.name.casefold())
            if not isinstance(record, Mapping):
                return "protocol_constant_not_visible"
            actual = record.get("value", source.name)
            if not grounding_values_match(str(actual), str(value), datatype):
                return "protocol_constant_value_mismatch"
            if source.value is not None and not grounding_values_match(str(source.value), str(actual), datatype):
                return "protocol_constant_value_mismatch"
            return ""
        if isinstance(source, ClassReference):
            return "" if source.class_id == str(value) else "class_reference_value_mismatch"
        if isinstance(source, IdentityReference):
            return "" if (source.mention or source.public_id) == str(value) else "identity_reference_value_mismatch"
        return "value_source_unsupported"

    @staticmethod
    def _feature_reference_value_state(intent: FilterIntent | SemanticActionIntent, frontier: EvidenceFrontier) -> Tuple[str, Any, str]:
        reference = intent.value_source
        if not isinstance(reference, FeatureReference):
            return "unobserved", None, ""
        scopes = [f"set:{reference.from_set}"] if reference.from_set else [f"entity:{item}" for item in reference.scope_ids]
        observed = []
        states = []
        for scope in scopes:
            identifier = scope.split(":", 1)[1]
            if identifier not in (frontier.sets if scope.startswith("set:") else frontier.entities):
                return "scope_missing", None, ""
            try:
                read = frontier.resolve_feature_read(scope, reference.attr)
            except (ValueError, TypeError) as exc:
                states.append("ambiguous" if str(exc) == "feature_read_reference_ambiguous" else "invalid")
                continue
            if read is None:
                # A values-only record cannot prove that the read completed.
                # Do not repeatedly probe a value that was already observed.
                if reference.attr in (frontier.values.get(scope) or {}):
                    states.append("incomplete")
                else:
                    states.append("unobserved")
                continue
            states.append(read["status"])
            observed.extend(read["values"])
        for terminal in ("invalid", "ambiguous", "failed", "incomplete"):
            if terminal in states:
                return terminal, None, ""
        if "unobserved" in states:
            # A partial multi-entity batch is not a fresh read. Reissuing it
            # would probe already-consumed scopes and can loop indefinitely.
            return ("incomplete" if "complete" in states else "unobserved"), None, ""
        if not observed:
            return "missing", None, ""
        distinct = []
        for item in sorted(observed, key=_canonical_json):
            datatype = str(item["datatype"])
            if intent.value_type and not frontier._schema_type_supported(intent.value_type, (datatype,)):
                return "type_mismatch", None, ""
            value = f"{item['value']} {item['unit']}" if item.get("unit") else item["value"]
            if any(frontier._schema_type_supported(datatype, (prior_type,)) and
                   grounding_values_match(str(value), str(prior_value), datatype)
                   for prior_value, prior_type in distinct):
                continue
            distinct.append((value, datatype))
        if len(distinct) != 1:
            return "ambiguous", None, ""
        value, datatype = distinct[0]
        if not intent.deferred and not grounding_values_match(str(intent.value), str(value), intent.value_type or datatype):
            return "mismatch", None, ""
        return "matched", value, datatype

    @staticmethod
    def _probe_payload(visibility_probe: Optional[Mapping[str, Any]]) -> Mapping[str, Any]:
        if not isinstance(visibility_probe, Mapping):
            return {}
        for key in ("action_visibility_probe", "relation_expand_probe", "field_expand_probe"):
            if isinstance(visibility_probe.get(key), Mapping):
                return visibility_probe[key]
        return visibility_probe

    def catalog_prerequisite(self, visibility_probe: Optional[Mapping[str, Any]], *,
                             intended_action: Optional[Mapping[str, Any]] = None) -> Optional[Mapping[str, Any]]:
        probe = self._probe_payload(visibility_probe)
        if not (probe.get("checked") is True and probe.get("required") is True and probe.get("ok") is True):
            return None
        if intended_action is not None:
            expected = action_registry.canonicalize(intended_action)
            attested = probe.get("grounding_action") or probe.get("programmatic_grounding_action")
            if isinstance(attested, Mapping):
                try:
                    if _canonical_json(action_registry.canonicalize(attested)) != _canonical_json(expected):
                        return None
                    if action_registry.schema_requirements_for(attested) != action_registry.schema_requirements_for(intended_action):
                        return None
                except Exception:
                    return None
            elif str(probe.get("rel_gt") or "").strip():
                if str(probe["rel_gt"]) not in action_registry.schema_keys(expected["name"], expected.get("args") or {}):
                    return None
        next_action = probe.get("next_expand_action")
        if not isinstance(next_action, Mapping):
            steps = probe.get("catalog_steps") or probe.get("next_expand_steps") or ()
            if steps and isinstance(steps[0], Mapping):
                next_action = {"name": "Expand", "args": copy.deepcopy(dict(steps[0]))}
        if not isinstance(next_action, Mapping) or next_action.get("name") not in {"Expand", "ExpandSeq"}:
            return None
        if next_action.get("name") == "ExpandSeq":
            steps = (next_action.get("args") or {}).get("steps") or ()
            if not steps or not isinstance(steps[0], Mapping):
                return None
            next_action = {"name": "Expand", "args": copy.deepcopy(dict(steps[0]))}
        try:
            return action_registry.validate_structure(next_action)
        except Exception:
            return None

    def _schema_disclosure(self, action, frontier, profile, visibility_probe, catalog_navigator):
        probe = visibility_probe
        if catalog_navigator is not None:
            try:
                probe = catalog_navigator(copy.deepcopy(action))
            except Exception as exc:
                return None, f"catalog_navigation_error:{type(exc).__name__}"
            if isinstance(probe, Mapping):
                probe = {**probe, "checked": True}
        expand = self.catalog_prerequisite(probe, intended_action=action)
        if expand is None:
            return None, str((self._probe_payload(probe)).get("reason") or "")
        if not authorize(expand, frontier, profile=profile).allowed:
            return None, "catalog_prerequisite_not_authorized"
        return expand, ""

grounding_planner = GroundingPlanner()

__all__ = ["GROUNDING_PLAN_VERSION", "GroundingPlan", "GroundingPlanner", "grounding_planner"]
