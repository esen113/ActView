from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from tot.utils.profile_trace import profile_count, profile_operation

from .actions import INSTANCE_OF_FIELDS, SchemaRequirement
from .catalog import SCHEMA_DISCLOSURE_VERSION, SchemaBinding, SchemaEntry, SchemaFrontier, SchemaScope
from .literals import (
    canonical_temporal,
    canonical_url,
    extract_numeric_literals,
    question_numeric_derivations,
    literal_equivalent,
    numeric_datatype_kind,
    parse_numeric_decimal,
    public_datatypes_compatible,
    quantity_literal_in_text,
    temporal_literal_in_text,
    surface_literal_in_text,
    typed_numeric_equivalent,
    unit_literal_in_text,
    units_equivalent,
    url_literal_in_text,
)
from .results import typed_result_observation_record
from .identity import resolve_public_identity, identity_token, public_identity_semantics
from .category_references import public_category_display_names


EVIDENCE_ATTESTATION_SCHEMA_VERSION = "evidence_attestation_v1"


_PUBLIC_EVIDENCE_SEMANTIC_KEYS = frozenset(
    {
        "datatype",
        "result_kind",
        "unit",
        "value_type",
    }
)


def _public_evidence_semantics(source: Any) -> Dict[str, Any]:
    """Keep public value semantics while removing provenance metadata."""

    if not isinstance(source, Mapping):
        return {}
    return {
        str(key): _jsonable(value)
        for key, value in source.items()
        if str(key) in _PUBLIC_EVIDENCE_SEMANTIC_KEYS
        and value not in (None, "", [], {}, ())
    }


@dataclass(frozen=True)
class ObservationRecord:
    """One rendered observation and the authority emitted with that text.

    The record intentionally contains no backend state or oracle metadata.
    Its mutable dictionary projection remains compatible with the existing
    observation compression code while giving runtime, replay, SFT, and VC one
    schema owner.
    """

    step_idx: int
    observation_id: str
    action_json: str
    text: str
    compressed: bool = False
    compressed_id: Optional[str] = None
    raw: str = ""
    shown_nodes: Mapping[str, Any] = field(default_factory=dict)
    shown_sets: Mapping[str, Any] = field(default_factory=dict)
    shown_catalogs: Mapping[str, Any] = field(default_factory=dict)
    typed_results: Sequence[Mapping[str, Any]] = field(default_factory=tuple)
    visible_set_ids: Sequence[str] = field(default_factory=tuple)
    presentation_blocks: Sequence[Mapping[str, Any]] = field(default_factory=tuple)

    @staticmethod
    def render_blocks(blocks: Sequence[Mapping[str, Any]]) -> str:
        return "".join(str(block.get("prefix") or "") + str(block["text"])
                       for block in blocks if block.get("text")).strip()

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "step_idx": int(self.step_idx),
            "observation_id": str(self.observation_id),
            "action_json": str(self.action_json),
            "text": str(self.text),
            "compressed": bool(self.compressed),
            "compressed_id": self.compressed_id,
            "raw": str(self.raw if self.raw != "" else self.text),
            "shown_nodes": copy.deepcopy(dict(self.shown_nodes)),
            "shown_sets": copy.deepcopy(dict(self.shown_sets)),
            "shown_catalogs": copy.deepcopy(dict(self.shown_catalogs)),
            "typed_results": copy.deepcopy(list(self.typed_results)),
            "visible_set_ids": [
                str(set_id)
                for set_id in self.visible_set_ids
                if str(set_id).strip()
            ],
        }
        if self.presentation_blocks and self.render_blocks(self.presentation_blocks) == self.text.strip():
            result["presentation_blocks"] = copy.deepcopy(list(self.presentation_blocks))
        return result


@profile_operation("frontier.schema_projection")
def schema_frontier_observation(
    frontier: SchemaFrontier | Mapping[str, Any], *, public_scope_id: str = "",
    displayed_update: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Project one already-public schema surface into observation evidence.

    This does not consult a taxonomy, sample members or grant capabilities.
    Only exact entries and their disclosed bindings can become authority.
    ``public_scope_id`` is supplied by the existing set namespace owner.
    """
    raw = frontier.to_runtime_dict() if isinstance(frontier, SchemaFrontier) else dict(frontier)
    if displayed_update is not None:
        if displayed_update.get("scope") != raw.get("scope"):
            raise ValueError("schema_update_scope_mismatch")
        raw = copy.deepcopy(raw)
        for key in ("entries", "bindings", "categories", "page_cursors"):
            values = displayed_update.get(key) or []
            if any(item not in raw.get(key, ()) for item in values):
                raise ValueError("schema_update_not_in_frontier:" + key)
            raw[key] = list(values)
        raw["visible_entry_ids"] = [entry["public_id"] for entry in raw["entries"]]
        raw["visible_category_ids"] = [category["category_id"] for category in raw["categories"]]
        raw["direct_entry_ids"] = [key for key in raw.get("direct_entry_ids", ()) if key in raw["visible_entry_ids"]]
        raw["next_page_ids"] = [cursor["next_page_id"] for cursor in raw["page_cursors"] if cursor.get("next_page_id")]
        raw["entry_groups"] = {key: value for key, value in raw.get("entry_groups", {}).items()
                               if key in raw["visible_entry_ids"]}
        raw["disclosure_mode"] = "delta"
        raw["retired_category_ids"] = list(displayed_update.get("retired_category_ids") or ())
    if str(raw.get("schema_version") or "") != SCHEMA_DISCLOSURE_VERSION:
        raise ValueError("schema_frontier_version_invalid")
    raw_scope = raw.get("scope") or {}
    scope = SchemaScope(str(raw_scope.get("kind") or ""), str(public_scope_id or raw_scope.get("id") or ""))
    entries = tuple(SchemaEntry.from_dict(row) for row in raw.get("entries") or ())
    profile_count("frontier.schema_projection.entries", len(entries))
    by_entry = {entry.public_id: entry for entry in entries}
    visible_ids = tuple(_visible_strings(raw.get("visible_entry_ids") or ()))
    if len(by_entry) != len(entries) or set(visible_ids) != set(by_entry):
        raise ValueError("schema_frontier_visible_entries_mismatch")
    bindings = tuple(SchemaBinding(**dict(row)) for row in raw.get("bindings") or ())
    for binding in bindings:
        entry = by_entry.get(binding.entry_id)
        if entry is None or set(binding.capabilities) - set(entry.capabilities):
            raise ValueError("schema_frontier_binding_not_visible")
        if scope.kind not in entry.scope_kinds:
            raise ValueError("schema_frontier_entry_scope_mismatch")
        if set(binding.value_types) - set(entry.value_types):
            raise ValueError("schema_frontier_binding_type_not_visible")
        if binding.availability == "empty" and (
                raw.get("inventory_complete") is not True or scope.kind not in {"entity", "entity_set"}
                or not raw.get("view_digest") or not raw.get("taxonomy_digest")):
            raise ValueError("schema_empty_binding_requires_complete_entity_scope")
    if {binding.entry_id for binding in bindings} != set(visible_ids):
        raise ValueError("schema_frontier_bindings_missing")
    category_keys = ("category_id", "capabilities", "label", "description", "entry_count", "is_page", "page_index", "parent_id", "presentation_groups", "selector")
    categories = [{key: copy.deepcopy(row[key]) for key in category_keys if key in row} for row in raw.get("categories") or ()]
    category_ids = list(_visible_strings(raw.get("visible_category_ids") or ()))
    if set(category_ids) != {str(row.get("category_id") or "") for row in categories}:
        raise ValueError("schema_frontier_categories_mismatch")
    cursors = [{key: copy.deepcopy(row.get(key, [] if key == "seen_page_ids" else ""))
                for key in ("parent_category_id", "current_page_id", "next_page_id", "seen_page_ids")}
               for row in raw.get("page_cursors") or ()]
    next_ids = [str(row["next_page_id"]) for row in cursors if row["next_page_id"]]
    if set(next_ids) != set(raw.get("next_page_ids") or ()) or not set(next_ids) <= set(category_ids):
        raise ValueError("schema_frontier_next_page_mismatch")
    public = {
        "schema_version": SCHEMA_DISCLOSURE_VERSION,
        **({"category_reference_mode": raw["category_reference_mode"]}
           if raw.get("category_reference_mode") else {}),
        "scope": scope.to_dict(),
        **({"inventory_complete": True} if raw.get("inventory_complete") is True else {}),
        **{key: str(raw.get(key) or "") for key in ("taxonomy_digest", "view_digest", "state_digest")},
        "visible_category_ids": category_ids,
        "visible_entry_ids": list(visible_ids),
        "direct_entry_ids": list(_visible_strings(raw.get("direct_entry_ids") or ())),
        "categories": categories,
        "entries": [entry.to_public_dict() for entry in entries],
        "bindings": [binding.to_dict() for binding in bindings],
        "page_cursors": cursors,
        "next_page_ids": next_ids,
    }
    if public.get("category_reference_mode") == "label_v1":
        from .category_references import label_key
        selectors = [row.get("selector") for row in categories]
        if (any(not isinstance(value, str) or not value.strip() for value in selectors)
                or len({label_key(value) for value in selectors}) != len(selectors)):
            raise ValueError("schema_category_selectors_invalid")
    if raw.get("disclosure_mode") == "delta":
        public.update(disclosure_mode="delta", retired_category_ids=list(raw.get("retired_category_ids") or ()))
    if public.get("category_reference_mode") == "label_v1" and "category_display_names" in raw:
        # Page selectors already belong to the public frontier. Preserve their
        # spelling when a retained observation is projected and re-rendered.
        public["category_display_names"] = public_category_display_names(
            {**public, "category_display_names": raw["category_display_names"]})
    if raw.get("presentation_style") == "compact_v1":
        entry_groups = raw.get("entry_groups") or {}
        if set(entry_groups) - set(visible_ids):
            raise ValueError("schema_presentation_entry_not_visible")
        public.update(
            presentation_style="compact_v1",
            inventory_mode=str(raw.get("inventory_mode") or ""),
            presentation_groups=copy.deepcopy(raw.get("presentation_groups") or []),
            entry_groups=copy.deepcopy(entry_groups),
        )
    def ids_for(capabilities: set[str], *, qualifier: Optional[bool] = None) -> List[str]:
        return sorted({binding.entry_id for binding in bindings
                       if set(binding.capabilities) & capabilities
                       and (qualifier is None or ("qualify" in by_entry[binding.entry_id].capabilities) == qualifier)})
    return {
        "display_id": scope.id,
        "schema_frontier": public,
        "visible_rels": ids_for({"hop"}),
        "fields": ids_for({"filter", "order", "project"}, qualifier=False),
        "qualifiers": ids_for({"qualify", "filter", "project"}, qualifier=True),
        "visible_classes": ids_for({"class_select"}),
        "property_types": {entry.public_id: entry.datatype for entry in entries if entry.value_types},
        "visible_category_ids": category_ids,
    }


def feature_read_observation(read: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate a public NodeFeature read, including empty/failure outcomes."""
    requested_field = read.get("requested_field")
    if "requested_field" in read and (not isinstance(requested_field, str) or not requested_field.strip()):
        raise ValueError("feature_read_requested_field_invalid")
    status = str(read.get("status") or "").strip()
    complete = read.get("complete")
    if status not in {"complete", "incomplete", "failed"} or not isinstance(complete, bool):
        raise ValueError("feature_read_status_invalid")
    if (status == "complete") != complete:
        raise ValueError("feature_read_completeness_invalid")
    raw_values = read.get("values")
    if not isinstance(raw_values, (list, tuple)):
        raise ValueError("feature_read_values_invalid")
    values = []
    for item in raw_values:
        if not isinstance(item, Mapping) or "value" not in item or not str(item.get("datatype") or "").strip():
            raise ValueError("feature_read_typed_value_missing")
        if item["value"] is None or isinstance(item["value"], (dict, list, tuple, set)):
            raise ValueError("feature_read_scalar_value_invalid")
        values.append({"value": copy.deepcopy(item["value"]), "datatype": str(item["datatype"]).strip(),
                       **({"unit": str(item["unit"])} if str(item.get("unit") or "").strip() else {})})
    return {"status": status, "complete": complete, "values": values,
            **({"requested_field": requested_field.strip()} if requested_field is not None else {}),
            **({"error": str(read["error"])} if str(read.get("error") or "").strip() else {})}


def grounding_atom(value: Any) -> str:
    text = "" if value is None else str(value).strip()
    if not text:
        return ""
    if "^^" in text:
        text = text.split("^^", 1)[0].strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        text = text[1:-1]
    if text.startswith(("ns:", "fb:")):
        text = text[3:]
    return re.sub(r"\s+", " ", text).strip().casefold()


def grounding_atoms(value: Any) -> List[str]:
    if isinstance(value, Mapping):
        output: List[str] = []
        for key in sorted(value):
            output.extend(grounding_atoms(value[key]))
        return output
    if isinstance(value, (list, tuple, set, frozenset)):
        output = []
        for item in value:
            output.extend(grounding_atoms(item))
        return output
    atom = grounding_atom(value)
    return [atom] if atom else []


def grounding_atoms_match(expected: str, observed: str) -> bool:
    if not expected or not observed:
        return False
    if expected == observed:
        return True

    if ("-" in expected or "-" in observed or "t" in expected or "t" in observed) and literal_equivalent(
        expected,
        observed,
        datatype="date",
    ):
        return True
    if any(marker in expected for marker in ("://", "www.")) and any(
        marker in observed for marker in ("://", "www.")
    ):
        expected_url = canonical_url(expected)
        if expected_url and expected_url == canonical_url(observed):
            return True
    return False


def grounding_values_match(expected: str, observed: str, datatype: Any = "") -> bool:
    return (
        grounding_atoms_match(expected, observed)
        or literal_equivalent(expected, observed, datatype=datatype)
        or typed_numeric_equivalent(expected, observed, datatype)
    )


def requirement_reference_tokens(requirements: Iterable[Mapping[str, Any]]) -> List[str]:
    covered = {
        "answer",
        "bucket",
        "category",
        "class",
        "datatype",
        "entity",
        "identity",
        "identity_lookup",
        "field",
        "policy",
        "protocol_constant",
        "protocol_option",
        "relation",
        "set",
        "unit",
        "value",
    }
    tokens: List[str] = []

    def add(value: Any) -> None:
        if isinstance(value, Mapping):
            for key in sorted(value):
                add(value[key])
        elif isinstance(value, (list, tuple, set, frozenset)):
            for item in value:
                add(item)
        else:
            text = str(value or "").strip()
            if text and text not in tokens:
                tokens.append(text)

    for requirement in requirements or []:
        if isinstance(requirement, Mapping) and str(requirement.get("kind") or "") in covered:
            add(requirement.get("value"))
    return tokens


def evidence_source(kind: str, **extra: Any) -> Dict[str, Any]:
    output: Dict[str, Any] = {"kind": kind}
    output.update({key: value for key, value in extra.items() if value not in (None, "")})
    return output


def normalize_feature_key(value: Any) -> str:
    """Normalize only presentation delimiters, never schema semantics."""

    return str(value if value is not None else "").replace(",", "·").replace(
        "\n", " "
    ).replace("\r", " ").strip()


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in sorted(value.items(), key=lambda row: str(row[0]))}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_jsonable(item) for item in value), key=lambda item: json.dumps(item, sort_keys=True, default=str))
    return value


@dataclass
class EvidenceFrontier:
    """All public references executable from one model-visible state.

    The legacy Filter fields and the replay surface fields intentionally live
    in one object.  Runtime, SFT, VC, and replay may use different projections,
    but cannot invent a second authority model.
    """

    question: str = ""
    question_temporal_values: Tuple[str, ...] = ()
    sets: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    entities: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    unlabeled_entities: Tuple[str, ...] = ()
    fields: Mapping[str, Mapping[str, Mapping[str, Any]]] = field(default_factory=dict)
    values: Mapping[str, Mapping[str, Mapping[str, Mapping[str, Any]]]] = field(default_factory=dict)
    entity_labels: Mapping[str, Mapping[str, Mapping[str, str]]] = field(
        default_factory=dict
    )
    protocol_constants: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    property_types: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    classes: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    buckets_by_set: Mapping[str, Mapping[str, Mapping[str, Any]]] = field(default_factory=dict)
    units: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    surfaces_by_set: Mapping[str, Mapping[str, Sequence[str]]] = field(default_factory=dict)
    surfaces_by_node: Mapping[str, Mapping[str, Sequence[str]]] = field(default_factory=dict)
    visible_values: Mapping[str, Mapping[str, Sequence[str]]] = field(default_factory=dict)
    schema_frontiers: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    identity_queries: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    feature_reads: Mapping[str, Mapping[str, Mapping[str, Any]]] = field(default_factory=dict)

    @staticmethod
    def scope_key(scope: Mapping[str, str]) -> str:
        return f"{str(scope.get('kind') or '').strip()}:{str(scope.get('id') or '').strip()}"

    def resolve_feature_read(self, scope: str, reference: str) -> Optional[Dict[str, Any]]:
        """Find one public receipt by canonical key or its executed request.

        ``scope`` is a value-evidence key such as ``set:S0`` or
        ``entity:m.x``. ``requested_field`` is action provenance, not a
        provider alias table: it survives schema consumption only because
        that exact request and its receipt remain in the public observation.
        Ambiguity is an error, never an unseen value eligible for another read.
        """
        reference = str(reference).strip()
        matches = [read for field_name, read in (self.feature_reads.get(str(scope)) or {}).items()
                   if str(field_name) == reference or
                   (isinstance(read, Mapping) and read.get("requested_field") == reference)]
        if len(matches) > 1:
            raise ValueError("feature_read_reference_ambiguous")
        if not matches:
            return None
        read = matches[0]
        if not isinstance(read, Mapping):
            raise ValueError("feature_read_record_invalid")
        normalized = feature_read_observation(read)
        if isinstance(read.get("source"), Mapping):
            normalized["source"] = copy.deepcopy(dict(read["source"]))
        return normalized

    def resolve_schema_requirement(self, requirement: SchemaRequirement) -> Optional[Dict[str, Any]]:
        """Authorize one registry-declared use against an exact public binding."""
        fixed_class = (requirement.kind == "class" and any(
            row.get("entry_id") == requirement.entry_id and row.get("source_id") == "provided_starting_class"
            for row in (self.schema_frontiers.get("catalog:classes") or {}).get("bindings", ())))
        if requirement.kind == "identity" and requirement.entry_id in self.entities:
            # Already disclosed graph entities are resource identities too.
            # Only an exact public ID qualifies; no hidden label lookup.
            return {**dict(self.entities[requirement.entry_id]),
                    "entry_id": requirement.entry_id, "capability": "identity_select",
                    "capabilities": ["identity_select"], "value_types": ["entity_reference"],
                    "scope": "entity:" + requirement.entry_id}
        if requirement.kind in {"class", "identity"} and not fixed_class:
            kind = "classes" if requirement.kind == "class" else "identities"
            for receipt in self.identity_queries.values():
                for row in receipt.get("candidates", ()) if receipt.get("kind") == kind else ():
                    if row["public_id"] == requirement.entry_id:
                        return {**dict(receipt.get("source") or {}), "entry_id": row["public_id"],
                                "capability": requirement.capability, "value_types": ["entity_reference"],
                                "identity": dict(row)}
        key = f"{requirement.scope_kind}:{requirement.scope_id}"
        surface = self.schema_frontiers.get(key)
        if not isinstance(surface, Mapping):
            return None
        if requirement.scope_kind in {"entity_set", "fact_set"} and requirement.scope_id not in self.sets:
            return None
        if requirement.scope_kind == "entity" and requirement.scope_id not in self.entities:
            return None
        entries = [SchemaEntry.from_dict(row) for row in surface.get("entries") or ()]
        exact = next((entry for entry in entries if entry.public_id == requirement.entry_id), None)
        candidates = (exact,) if exact is not None else entries
        resolution = resolve_public_identity(requirement.entry_id, (
            replace(entry.public_identity, source_digest=entry.source_digest or str(surface.get("taxonomy_digest") or ""))
            for entry in candidates
        ))
        if resolution.status != "unique":
            return None
        entry_id = resolution.public_id
        for raw_binding in surface.get("bindings") or ():
            binding = SchemaBinding(**dict(raw_binding))
            if binding.entry_id != entry_id or not binding.supports(requirement.capability, direction=requirement.direction):
                continue
            if binding.availability == "empty" and surface.get("inventory_complete") is not True:
                continue
            # This owner resolves public schema/capability evidence. The
            # authorization owner decides datatype x operator compatibility.
            return {
                **dict(surface.get("source") or evidence_source("observation")),
                "scope": key,
                "entry_id": binding.entry_id,
                "capability": requirement.capability,
                "capabilities": list(binding.capabilities),
                "direction": binding.direction,
                **({"availability": binding.availability} if binding.availability else {}),
                "value_types": list(binding.value_types),
                "unit_families": list(binding.unit_families),
                "taxonomy_digest": str(surface.get("taxonomy_digest") or ""),
                "view_digest": str(surface.get("view_digest") or ""),
                **({"surface": "starting_class"} if binding.source_id == "provided_starting_class" else {}),
                **({"identity_resolution": resolution.to_dict()}
                   if resolution.basis != "canonical_id" else {}),
            }
        return None

    def provided_class_selection(self, identifier: str) -> bool:
        proof = self.resolve_schema_requirement(SchemaRequirement(
            "class", "args.type", identifier, "class_select", "catalog", "classes"))
        return bool(proof and proof.get("surface") == "starting_class")

    def resolve_identity_name_lookup(self, name: str) -> Optional[Dict[str, Any]]:
        """Prove a complete canonical-name lookup, not generic string equality."""
        matches = []
        for entity_id, source in self.entities.items():
            record = source.get("identity") or {}
            if (record.get("name_lookup_complete") is True
                    and identity_token(record.get("label", "")) == identity_token(name)):
                matches.append({"public_id": entity_id, **dict(source)})
        if not matches:
            return None
        return {"kind": "observation", "surface": "public_identity_candidates",
                "lookup": "canonical_name", "candidates": sorted(matches, key=lambda row: row["public_id"])}

    @staticmethod
    def _schema_type_supported(requested: str, disclosed: Sequence[str]) -> bool:
        return any(public_datatypes_compatible(requested, candidate) for candidate in disclosed)

    def schema_category_source(self, scope_kind: str, scope_id: str, category_id: str) -> Optional[Dict[str, Any]]:
        surface = self.schema_frontiers.get(f"{scope_kind}:{scope_id}")
        if not isinstance(surface, Mapping) or category_id not in surface.get("visible_category_ids", ()):
            return None
        category = next((row for row in surface.get("categories") or () if row.get("category_id") == category_id), {})
        if category.get("is_page") and category_id not in surface.get("next_page_ids", ()):
            return None
        return {**dict(surface.get("source") or evidence_source("observation")), "scope": f"{scope_kind}:{scope_id}"}

    @property
    def set_handles(self) -> Tuple[str, ...]:
        return tuple(sorted(str(key) for key in self.sets))

    @property
    @profile_operation("frontier.digest")
    def digest(self) -> str:
        # Observation IDs and prose questions identify where authority came
        # from, but do not change what is executable.  Excluding them makes a
        # restored frame comparable with the same runtime projection.
        return self._digest_normalized_payload(self._payload(include_sources=False))

    @staticmethod
    def _digest_normalized_payload(normalized: Mapping[str, Any]) -> str:
        # Call-local reuse only: EvidenceFrontier and its nested maps are
        # mutable, so memoizing its digest across calls would be incorrect.
        payload = {key: value for key, value in normalized.items()
                   if key not in {"question", "question_temporal_values"}}
        raw = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"), default=str)
        profile_count("frontier.digest.chars", len(raw))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _payload(self, *, include_sources: bool) -> Dict[str, Any]:
        payload = {
            "question": self.question,
            "question_temporal_values": list(self.question_temporal_values),
            "sets": self.sets,
            "entities": self.entities,
            "unlabeled_entities": list(self.unlabeled_entities),
            "fields": self.fields,
            "values": self.values,
            "entity_labels": self.entity_labels,
            "protocol_constants": self.protocol_constants,
            "property_types": self.property_types,
            "classes": self.classes,
            "buckets_by_set": self.buckets_by_set,
            "units": self.units,
            "surfaces_by_set": self.surfaces_by_set,
            "surfaces_by_node": self.surfaces_by_node,
            "visible_values": self.visible_values,
            "schema_frontiers": self.schema_frontiers,
            **({"identity_queries": self.identity_queries} if self.identity_queries else {}),
            "feature_reads": self.feature_reads,
        }
        if not include_sources:
            payload = self._without_sources(payload)
        profile_count("frontier.normalize.schema_scopes", len(self.schema_frontiers))
        with profile_operation("frontier.normalize"):
            return _jsonable(payload)

    def _without_sources(self, payload: Mapping[str, Any], *, normalized: bool = False) -> Dict[str, Any]:
        """Project authority without copying unchanged schema subtrees.

        This is the single projection for both raw payloads and an already
        normalized export. The latter is used read-only for a call-local hash.
        Value semantics are selected from the original source maps: filtering
        empty values *after* normalization could change their meaning (for
        example an empty set normalizes to an empty list).
        """
        projected = {
            "sets": sorted(self.sets),
            "entities": ({key: {"identity": public_identity_semantics(value["identity"])} if value.get("identity") else {}
                          for key, value in sorted(self.entities.items())}
                         if any(value.get("identity") for value in self.entities.values()) else sorted(self.entities)),
            "fields": {key: sorted(value) for key, value in self.fields.items()},
            "values": {
                scope: {
                    key: {
                        atom: _public_evidence_semantics(source)
                        for atom, source in sorted(values.items())
                    }
                    for key, values in fields.items()
                }
                for scope, fields in self.values.items()
            },
            "classes": sorted(self.classes),
            "buckets_by_set": {
                set_id: sorted(bucket_map)
                for set_id, bucket_map in self.buckets_by_set.items()
            },
            "units": sorted(self.units),
        }
        return {
            **payload,
            **(_jsonable(projected) if normalized else projected),
            "schema_frontiers": {
                key: {name: value for name, value in surface.items() if name != "source"}
                for key, surface in payload["schema_frontiers"].items()
            },
            **({"identity_queries": {
                key: {name: value for name, value in query.items() if name != "source"}
                for key, query in payload["identity_queries"].items()
            }} if payload.get("identity_queries") else {}),
            "feature_reads": {
                scope: {field: {key: value for key, value in read.items() if key != "source"}
                        for field, read in fields.items()}
                for scope, fields in payload["feature_reads"].items()
            },
        }

    def to_dict(self, *, include_sources: bool = True) -> Dict[str, Any]:
        payload = self._payload(include_sources=include_sources)
        authority = self._without_sources(payload, normalized=True) if include_sources else payload
        digest = self._digest_normalized_payload(authority)
        payload["schema_version"] = "evidence_frontier_v3"
        payload["set_handles"] = list(self.set_handles)
        payload["digest"] = digest
        return payload

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
        *,
        question: str = "",
        question_temporal_values: Sequence[str] = (),
        protocol_constants: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> "EvidenceFrontier":
        """Load either a v12 frontier or a read-only legacy attestation.

        Old golden-transition attestations contain the executable surface but
        not the richer source maps introduced by v12.  This adapter derives
        those maps only from the attested public fields.  It never parses a
        prompt, queries a backend, or invents a set member.
        """

        raw = dict(payload or {})
        exact_v12_payload = str(raw.get("schema_version") or "") in {
            "evidence_frontier_v1",
            "evidence_frontier_v2",
            "evidence_frontier_v3",
        }
        source = evidence_source("attestation", schema="legacy_frontier")
        set_handles = {
            str(item).strip()
            for item in (raw.get("set_handles") or ())
            if str(item).strip()
        }
        raw_sets_value = raw.get("sets")
        raw_sets = raw_sets_value if isinstance(raw_sets_value, Mapping) else {}
        set_handles.update(
            str(item).strip()
            for item in (
                raw_sets_value
                if isinstance(raw_sets_value, (list, tuple, set, frozenset))
                else raw_sets
            )
            if str(item).strip()
        )
        sets: Dict[str, Mapping[str, Any]] = {
            set_id: (
                dict(raw_sets.get(set_id) or {})
                if isinstance(raw_sets.get(set_id), Mapping)
                else dict(source)
            )
            for set_id in sorted(set_handles)
        }

        surfaces_by_set = (
            raw.get("surfaces_by_set")
            if isinstance(raw.get("surfaces_by_set"), Mapping)
            else {}
        )
        surfaces_by_node = (
            raw.get("surfaces_by_node")
            if isinstance(raw.get("surfaces_by_node"), Mapping)
            else {}
        )
        visible_values = (
            raw.get("visible_values")
            if isinstance(raw.get("visible_values"), Mapping)
            else {}
        )
        raw_entities_value = raw.get("entities")
        raw_entities = (
            raw_entities_value if isinstance(raw_entities_value, Mapping) else {}
        )
        entity_ids = {
            str(item).strip()
            for item in (
                *surfaces_by_node.keys(),
                *visible_values.keys(),
                *raw_entities.keys(),
                *(
                    raw_entities_value
                    if isinstance(
                        raw_entities_value,
                        (list, tuple, set, frozenset),
                    )
                    else ()
                ),
            )
            if str(item).strip()
        }
        entities: Dict[str, Mapping[str, Any]] = {
            entity_id: (
                dict(raw_entities.get(entity_id) or {})
                if isinstance(raw_entities.get(entity_id), Mapping)
                else dict(source)
            )
            for entity_id in sorted(entity_ids)
        }
        unlabeled_entities = tuple(
            sorted(
                str(item).strip()
                for item in (raw.get("unlabeled_entities") or ())
                if str(item).strip()
            )
        )

        raw_fields = raw.get("fields") if isinstance(raw.get("fields"), Mapping) else {}
        fields: Dict[str, Dict[str, Mapping[str, Any]]] = {}
        for scope, scope_fields in raw_fields.items():
            if isinstance(scope_fields, Mapping):
                items = scope_fields.items()
            elif isinstance(scope_fields, (list, tuple, set, frozenset)):
                items = ((field_name, source) for field_name in scope_fields)
            else:
                continue
            fields[str(scope)] = {
                str(field_name): (
                    dict(field_source)
                    if isinstance(field_source, Mapping)
                    else dict(source)
                )
                for field_name, field_source in items
                if str(field_name).strip()
            }

        def add_surface_fields(scope: str, surface: Any) -> None:
            if not isinstance(surface, Mapping):
                return
            bucket = fields.setdefault(scope, {})
            for field_name in surface.get("feature_keys") or ():
                normalized = normalize_feature_key(field_name)
                if normalized:
                    bucket.setdefault(normalized, dict(source))

        if not exact_v12_payload:
            for set_id, surface in surfaces_by_set.items():
                add_surface_fields(f"set:{set_id}", surface)
            for entity_id, surface in surfaces_by_node.items():
                add_surface_fields(f"entity:{entity_id}", surface)

        raw_values = raw.get("values") if isinstance(raw.get("values"), Mapping) else {}
        values: Dict[str, Dict[str, Dict[str, Mapping[str, Any]]]] = {}
        for scope, scope_fields in raw_values.items():
            if not isinstance(scope_fields, Mapping):
                continue
            values[str(scope)] = {}
            for field_name, atom_map in scope_fields.items():
                if isinstance(atom_map, Mapping):
                    atom_items = atom_map.items()
                elif isinstance(atom_map, (list, tuple, set, frozenset)):
                    atom_items = ((atom, source) for atom in atom_map)
                else:
                    continue
                values[str(scope)][str(field_name)] = {
                    str(atom): (
                        dict(atom_source)
                        if isinstance(atom_source, Mapping)
                        else dict(source)
                    )
                    for atom, atom_source in atom_items
                    if str(atom).strip()
                }

        raw_entity_labels = (
            raw.get("entity_labels")
            if isinstance(raw.get("entity_labels"), Mapping)
            else {}
        )
        entity_labels: Dict[str, Dict[str, Dict[str, str]]] = {}
        for scope, scope_fields in raw_entity_labels.items():
            if not isinstance(scope_fields, Mapping):
                continue
            for field_name, label_map in scope_fields.items():
                if not isinstance(label_map, Mapping):
                    continue
                labels = {
                    str(entity): str(label)
                    for entity, label in label_map.items()
                    if str(entity).strip() and str(label).strip()
                }
                if labels:
                    entity_labels.setdefault(str(scope), {})[
                        str(field_name)
                    ] = labels

        if not exact_v12_payload:
            for entity_id, feature_map in visible_values.items():
                if not isinstance(feature_map, Mapping):
                    continue
                scope = f"entity:{entity_id}"
                scope_values = values.setdefault(scope, {})
                for field_name, raw_atoms in feature_map.items():
                    atom_map = scope_values.setdefault(str(field_name), {})
                    atoms = (
                        raw_atoms.keys()
                        if isinstance(raw_atoms, Mapping)
                        else raw_atoms
                        if isinstance(raw_atoms, (list, tuple, set, frozenset))
                        else (raw_atoms,)
                    )
                    for atom in atoms:
                        normalized = grounding_atom(atom)
                        if normalized:
                            atom_map.setdefault(normalized, dict(source))

        raw_constants = (
            raw.get("protocol_constants")
            if isinstance(raw.get("protocol_constants"), Mapping)
            else {}
        )
        constants = {
            grounding_atom(key): (
                dict(value) if isinstance(value, Mapping) else evidence_source("protocol")
            )
            for key, value in {**raw_constants, **dict(protocol_constants or {})}.items()
            if grounding_atom(key)
        }
        property_types = (
            raw.get("property_types")
            if isinstance(raw.get("property_types"), Mapping)
            else {}
        )
        raw_classes_value = raw.get("classes")
        raw_classes = (
            raw_classes_value if isinstance(raw_classes_value, Mapping) else {}
        )
        raw_buckets = (
            raw.get("buckets_by_set")
            if isinstance(raw.get("buckets_by_set"), Mapping)
            else {}
        )
        raw_units_value = raw.get("units")
        raw_units = raw_units_value if isinstance(raw_units_value, Mapping) else {}

        def public_items(value: Any) -> Iterable[Tuple[Any, Any]]:
            if isinstance(value, Mapping):
                return value.items()
            if isinstance(value, (list, tuple, set, frozenset)):
                return ((item, source) for item in value)
            return ()

        return cls(
            question=str(question or raw.get("question") or ""),
            question_temporal_values=tuple(
                str(item)
                for item in (
                    question_temporal_values
                    or raw.get("question_temporal_values")
                    or ()
                )
                if str(item).strip()
            ),
            sets=sets,
            entities=entities,
            unlabeled_entities=unlabeled_entities,
            fields=fields,
            values=values,
            entity_labels=entity_labels,
            protocol_constants=constants,
            property_types=dict(property_types),
            classes={
                str(key): dict(value) if isinstance(value, Mapping) else dict(source)
                for key, value in public_items(raw_classes_value)
                if str(key).strip()
            },
            buckets_by_set={
                str(set_id): {
                    str(bucket_id): (
                        dict(bucket_source)
                        if isinstance(bucket_source, Mapping)
                        else dict(source)
                    )
                    for bucket_id, bucket_source in public_items(bucket_map)
                    if str(bucket_id).strip()
                }
                for set_id, bucket_map in raw_buckets.items()
            },
            units={
                grounding_atom(key): (
                    dict(value) if isinstance(value, Mapping) else dict(source)
                )
                for key, value in public_items(raw_units_value)
                if grounding_atom(key)
            },
            surfaces_by_set=dict(surfaces_by_set),
            surfaces_by_node=dict(surfaces_by_node),
            visible_values=dict(visible_values),
            schema_frontiers=copy.deepcopy(dict(raw.get("schema_frontiers") or {})),
            identity_queries=copy.deepcopy(dict(raw.get("identity_queries") or {})),
            feature_reads=copy.deepcopy(dict(raw.get("feature_reads") or {})),
        )

    @staticmethod
    def _source_observation_id(source: Any) -> str:
        if not isinstance(source, Mapping):
            return ""
        return str(source.get("observation_id") or "").strip()

    def to_legacy_visible_evidence(self) -> Dict[str, Any]:
        """Project the old GraphAgent evidence API from the canonical frontier.

        This adapter exists only while callers migrate. It does not parse a
        prompt, query a backend, or add authority beyond this frontier.
        """

        visible_mids = set(str(key) for key in self.surfaces_by_node)
        visible_set_ids = set(str(key) for key in self.sets)
        rels_by_mid = {
            mid: set(
                str(value)
                for value in (self.surfaces_by_node.get(mid) or {}).get(
                    "relations", ()
                )
            )
            for mid in visible_mids
        }

        feat_keys_by_mid: Dict[str, set[str]] = {}
        feat_values_by_mid: Dict[str, Dict[str, set[str]]] = {}
        feat_keys_by_set: Dict[str, set[str]] = {}
        feat_values_by_set: Dict[str, Dict[str, set[str]]] = {}
        feat_entity_labels_by_set: Dict[str, Dict[str, Dict[str, str]]] = {}
        feat_key_sources_by_mid: Dict[str, Dict[str, str]] = {}
        feat_value_sources_by_mid: Dict[str, Dict[str, Dict[str, str]]] = {}
        feat_key_sources_by_set: Dict[str, Dict[str, str]] = {}
        feat_value_sources_by_set: Dict[str, Dict[str, Dict[str, str]]] = {}

        def project_scope(
            scope: str,
            *,
            key_target: Dict[str, set[str]],
            value_target: Dict[str, Dict[str, set[str]]],
            key_source_target: Dict[str, Dict[str, str]],
            value_source_target: Dict[str, Dict[str, Dict[str, str]]],
            item_id: str,
        ) -> None:
            scope_fields = self.fields.get(scope) or {}
            key_target[item_id] = set(str(key) for key in scope_fields)
            key_source_target[item_id] = {
                str(key): observation_id
                for key, source in scope_fields.items()
                if (observation_id := self._source_observation_id(source))
            }
            scope_values = self.values.get(scope) or {}
            value_target[item_id] = {
                str(field_name): set(str(atom) for atom in atom_map)
                for field_name, atom_map in scope_values.items()
            }
            value_source_target[item_id] = {
                str(field_name): {
                    str(atom): observation_id
                    for atom, source in atom_map.items()
                    if (observation_id := self._source_observation_id(source))
                }
                for field_name, atom_map in scope_values.items()
            }

        for mid in sorted(visible_mids):
            project_scope(
                f"entity:{mid}",
                key_target=feat_keys_by_mid,
                value_target=feat_values_by_mid,
                key_source_target=feat_key_sources_by_mid,
                value_source_target=feat_value_sources_by_mid,
                item_id=mid,
            )
        for set_id in sorted(visible_set_ids):
            project_scope(
                f"set:{set_id}",
                key_target=feat_keys_by_set,
                value_target=feat_values_by_set,
                key_source_target=feat_key_sources_by_set,
                value_source_target=feat_value_sources_by_set,
                item_id=set_id,
            )
            labels = self.entity_labels.get(f"set:{set_id}") or {}
            feat_entity_labels_by_set[set_id] = {
                str(field_name): {
                    str(entity): str(label)
                    for entity, label in label_map.items()
                }
                for field_name, label_map in labels.items()
            }

        return {
            "visible_mids": visible_mids,
            "visible_rels_by_mid": rels_by_mid,
            "visible_feat_keys_by_mid": feat_keys_by_mid,
            "visible_feat_values_by_mid": feat_values_by_mid,
            "visible_feat_keys_by_set": feat_keys_by_set,
            "visible_feat_values_by_set": feat_values_by_set,
            "visible_feat_entity_labels_by_set": feat_entity_labels_by_set,
            "visible_set_ids": visible_set_ids,
            "mid_sources": {
                mid: observation_id
                for mid in visible_mids
                if (
                    observation_id := self._source_observation_id(
                        self.entities.get(mid)
                    )
                )
            },
            "feat_key_sources_by_mid": feat_key_sources_by_mid,
            "feat_value_sources_by_mid": feat_value_sources_by_mid,
            "feat_key_sources_by_set": feat_key_sources_by_set,
            "feat_value_sources_by_set": feat_value_sources_by_set,
            "set_sources": {
                set_id: observation_id
                for set_id in visible_set_ids
                if (
                    observation_id := self._source_observation_id(
                        self.sets.get(set_id)
                    )
                )
            },
        }

    def entity_id_for_visible_label(
        self,
        *,
        set_id: str,
        field: str,
        label: str,
    ) -> Optional[str]:
        """Resolve one public label/MID pair attested for the same set field."""

        scope = f"set:{str(set_id or '').strip()}"
        field_name = normalize_feature_key(field)
        label_atom = grounding_atom(label)
        pairs = (self.entity_labels.get(scope) or {}).get(field_name) or {}
        visible_atoms = (self.values.get(scope) or {}).get(field_name) or {}
        candidates = []
        for entity, visible_label in pairs.items():
            if not grounding_atoms_match(
                label_atom,
                grounding_atom(visible_label),
            ):
                continue
            label_visible = any(
                grounding_atoms_match(label_atom, grounding_atom(atom))
                for atom in visible_atoms
            )
            entity_visible = any(
                grounding_atoms_match(
                    grounding_atom(entity),
                    grounding_atom(atom),
                )
                for atom in visible_atoms
            )
            if label_visible and entity_visible:
                candidates.append(str(entity))
        unique = tuple(dict.fromkeys(candidates))
        return unique[0] if len(unique) == 1 else None

    def _question_source(self, value: Any, requirement: Optional[Mapping[str, Any]] = None) -> Optional[Dict[str, Any]]:
        atoms = grounding_atoms(value)
        if not atoms:
            return None
        requirement = requirement or {}
        datatype = str(requirement.get("datatype") or "").strip()
        question_norm = grounding_atom(self.question)
        boundary = {"question_interval_start": "start", "question_interval_end": "end"}.get(
            str(requirement.get("rule") or ""), "",
        )
        question_numeric = extract_numeric_literals(self.question)
        used_typed_numeric = False
        numeric_derivations = question_numeric_derivations(self.question) if numeric_datatype_kind(datatype) else []
        used_derivations = []

        if url_literal_in_text(value, self.question):
            return evidence_source(
                "question",
                datatype=datatype or "url",
                equivalence="canonical_url",
            )

        if datatype.casefold() == "quantity" and quantity_literal_in_text(
            value, self.question
        ):
            return evidence_source(
                "question",
                datatype=datatype,
                equivalence="typed_quantity",
            )

        if any(
            token in datatype.casefold()
            for token in ("date", "time", "year")
        ):
            if temporal_literal_in_text(value, self.question, datatype, boundary=boundary):
                return evidence_source(
                    "question", datatype=datatype,
                    equivalence="calendar_interval_boundary" if boundary else "canonical_temporal",
                )
            return None

        def visible(atom: str) -> bool:
            nonlocal used_typed_numeric
            # Stored time aliases include derived year/month endpoints. They
            # cannot grant scalar authority, including for untyped intents.
            # Resolve calendar syntax from the question through its one owner.
            if (not datatype and "-" in atom
                    and canonical_temporal(atom) is not None):
                return temporal_literal_in_text(atom, self.question, datatype, boundary=boundary)
            if numeric_datatype_kind(datatype):
                for derivation in numeric_derivations:
                    if grounding_values_match(atom, derivation["value"], datatype):
                        used_typed_numeric = True
                        used_derivations.append(derivation)
                        return True
                for observed in question_numeric:
                    observed_atom = grounding_atom(observed)
                    if grounding_values_match(atom, observed_atom, datatype):
                        used_typed_numeric = used_typed_numeric or not grounding_atoms_match(atom, observed_atom)
                        return True
                return False
            # Untyped public actions retain benign surface normalization such
            # as ``203,373`` -> ``203373``. An explicitly non-numeric type
            # (for example ``type.text``) is lexical and must not collapse
            # identifiers such as ``0012`` and ``12``.
            expected_number = parse_numeric_decimal(atom)
            if not datatype and expected_number is not None:
                return any(
                    parse_numeric_decimal(observed) == expected_number
                    for observed in question_numeric
                )
            if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", atom):
                return bool(re.search(rf"(?<![\w.]){re.escape(atom)}(?![\w.])", question_norm))
            pattern = re.escape(atom).replace(r"\ ", r"\s+")
            return bool(atom and re.search(rf"(?<!\w){pattern}(?!\w)", question_norm))

        if not all(visible(atom) for atom in atoms):
            return None
        return evidence_source(
            "question",
            datatype=datatype,
            equivalence="typed_numeric" if used_typed_numeric else "surface",
            **({"derivations": used_derivations} if used_derivations else {}),
        )

    def _field_source(self, requirement: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        field_atom = grounding_atom(requirement.get("value"))
        if requirement.get("rule") == "identity_field_is_public":
            return evidence_source("protocol", rule="identity_field_is_public")
        for scope in requirement.get("scopes") or []:
            scope_key = self.scope_key(scope)
            scope_fields = self.fields.get(scope_key) or {}
            for observed, source in scope_fields.items():
                if grounding_atoms_match(field_atom, grounding_atom(observed)):
                    return dict(source)
            scope_kind = str(scope.get("kind") or "").strip()
            scope_id = str(scope.get("id") or "").strip()
            surface = (
                self.surfaces_by_set.get(scope_id)
                if scope_kind == "set"
                else self.surfaces_by_node.get(scope_id)
                if scope_kind == "entity"
                else None
            ) or {}
            for family in ("relations", "feature_keys", "fields", "qualifiers"):
                for observed in surface.get(family) or ():
                    if grounding_atoms_match(field_atom, grounding_atom(observed)):
                        return evidence_source(
                            "observation",
                            scope=scope_key,
                            surface=family,
                        )
        return None

    def _observation_value_source(self, value: Any, requirement: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        expected = grounding_atoms(value)
        if not expected:
            return None
        datatype = str(requirement.get("datatype") or "").strip()
        field_name = grounding_atom(requirement.get("field"))
        candidates: List[Tuple[str, Mapping[str, Any]]] = []
        scoped_keys = [self.scope_key(scope) for scope in requirement.get("scopes") or []]

        def collect(scope_key: str, *, require_same_field: bool) -> None:
            for observed_field, atom_map in (self.values.get(scope_key) or {}).items():
                if require_same_field and field_name and not grounding_atoms_match(field_name, grounding_atom(observed_field)):
                    continue
                for observed, source in (atom_map or {}).items():
                    record = dict(source or {})
                    record.setdefault("kind", "observation")
                    record.update({"scope": scope_key, "field": str(observed_field), "scope_match": require_same_field})
                    candidates.append((grounding_atom(observed), record))

        for scope_key in scoped_keys:
            collect(scope_key, require_same_field=True)
        if not requirement.get("strict_source"):
            for scope_key in self.values:
                collect(scope_key, require_same_field=False)
            candidates.extend((grounding_atom(entity), source) for entity, source in self.entities.items())

        matched: List[Mapping[str, Any]] = []
        used_typed_numeric = False
        for expected_atom in expected:
            source = None
            for observed_atom, candidate in candidates:
                if grounding_values_match(expected_atom, observed_atom, datatype):
                    source = candidate
                    used_typed_numeric = used_typed_numeric or not grounding_atoms_match(expected_atom, observed_atom)
                    break
            if source is None:
                return None
            matched.append(source)
        source = dict(matched[0]) if matched else evidence_source("observation")
        source.setdefault("kind", "observation")
        if datatype:
            source.update({"datatype": datatype, "equivalence": "typed_numeric" if used_typed_numeric else "surface"})
        return source

    def resolve(self, requirement: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        kind = str(requirement.get("kind") or "")
        allowed = {str(item) for item in (requirement.get("allowed_sources") or [])}
        value = requirement.get("value")
        if kind == "set":
            source = self.sets.get(str(value or "").strip())
            return dict(source) if isinstance(source, Mapping) else None
        if kind == "field":
            return self._field_source(requirement)
        if kind == "entity":
            atom = grounding_atom(value)
            for entity, source in self.entities.items():
                if grounding_atoms_match(atom, grounding_atom(entity)):
                    return dict(source)
            return self._question_source(value, requirement) if "question" in allowed else None
        if kind in {"value", "policy"}:
            source = self._question_source(value, requirement) if "question" in allowed else None
            if source is not None:
                return source
            if "protocol" in allowed:
                for name, record in self.protocol_constants.items():
                    actual = record.get("value", name)
                    if grounding_values_match(str(value), str(actual), str(requirement.get("datatype") or "")):
                        return {**dict(record), "kind": "protocol", "name": name}
            return self._observation_value_source(value, requirement) if "observation" in allowed else None
        if kind == "protocol_constant":
            source = self.protocol_constants.get(grounding_atom(value))
            return dict(source) if isinstance(source, Mapping) else None
        if kind == "class":
            source = self.classes.get(str(value or "").strip())
            if isinstance(source, Mapping):
                return dict(source)
            if "question" in allowed and surface_literal_in_text(value, self.question):
                return evidence_source(
                    "question",
                    equivalence="surface_inflection",
                )
            return None
        if kind == "bucket":
            for scope in requirement.get("scopes") or ():
                if str(scope.get("kind") or "") != "set":
                    continue
                source = (self.buckets_by_set.get(str(scope.get("id") or "")) or {}).get(
                    str(value or "").strip()
                )
                if isinstance(source, Mapping):
                    return dict(source)
            return None
        if kind == "unit":
            atom = grounding_atom(value)
            source = self.units.get(atom)
            if isinstance(source, Mapping):
                return dict(source)
            for observed, observed_source in self.units.items():
                if units_equivalent(value, observed):
                    return {
                        **dict(observed_source or {}),
                        "equivalence": "canonical_unit",
                    }
            if "question" in allowed and unit_literal_in_text(
                value, self.question
            ):
                return evidence_source(
                    "question",
                    equivalence="canonical_unit",
                )
            source = self._question_source(value, requirement) if "question" in allowed else None
            if source is not None:
                return source
            return self._observation_value_source(value, requirement) if "observation" in allowed else None
        if kind == "protocol_option":
            return evidence_source("protocol", rule=str(requirement.get("rule") or "public_option"))
        return None


def _visible_strings(value: Any) -> Iterable[str]:
    values = value if isinstance(value, (list, tuple, set, frozenset)) else [value]
    for item in values:
        text = str(item or "").strip()
        if text:
            yield text


def _member_id(item: Any) -> str:
    if isinstance(item, Mapping):
        raw = next(
            (item.get(key) for key in ("to", "mid", "id", "src") if item.get(key)),
            "",
        )
    else:
        raw = item
    text = str(raw or "").strip()
    for prefix in ("ret:", "ns:"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
    return text.strip()


class EvidenceFrontierBuilder:
    """Build the sole executable frontier from structured observation records.

    Callers must pass the exact uncompressed records that were available to
    the model.  This builder deliberately has no backend, prompt parser, or
    oracle-plan dependency.
    """

    _SURFACE_KEYS = (
        "relations",
        "category_ids",
        "feature_keys",
        "fields",
        "qualifiers",
    )

    @staticmethod
    def _surface_bucket() -> Dict[str, set[str]]:
        return {key: set() for key in EvidenceFrontierBuilder._SURFACE_KEYS}

    @staticmethod
    def _public_set_id(
        raw_set_id: Any,
        *,
        internal_to_display: Mapping[str, Any],
        strict_namespace: bool,
    ) -> str:
        internal = str(raw_set_id or "").strip()
        if not internal or internal.endswith("_helper"):
            return ""
        display = str(internal_to_display.get(internal) or "").strip()
        if display:
            return display
        if strict_namespace and internal.startswith("__auto_set_"):
            raise RuntimeError(f"evidence_set_display_mapping_missing:{internal}")
        return internal

    @classmethod
    @profile_operation("frontier.project")
    def from_observation_records(
        cls,
        *,
        entries: Iterable[Mapping[str, Any]],
        sets_meta: Optional[Mapping[str, Any]] = None,
        internal_to_display: Optional[Mapping[str, Any]] = None,
        visible_set_ids: Optional[Iterable[Any]] = None,
        include_all_set_handles: bool = False,
        question: str = "",
        question_temporal_values: Iterable[Any] = (),
        protocol_constants: Optional[Mapping[str, Mapping[str, Any]]] = None,
        extra_entities: Optional[Mapping[str, Mapping[str, Any]]] = None,
        public_observation_values: Optional[
            Mapping[str, Mapping[str, Any]]
        ] = None,
        visible_classes: Optional[Mapping[str, Mapping[str, Any]]] = None,
        provided_classes: Optional[Mapping[str, Any]] = None,
        visible_buckets_by_set: Optional[Mapping[str, Mapping[str, Mapping[str, Any]]]] = None,
        visible_units: Optional[Mapping[str, Mapping[str, Any]]] = None,
        strict_namespace: bool = True,
    ) -> EvidenceFrontier:
        sets_meta = sets_meta or {}
        internal_to_display = internal_to_display or {}

        internal_public: Dict[str, str] = {}
        public_internal: Dict[str, str] = {}
        for raw_internal in sets_meta:
            internal = str(raw_internal or "").strip()
            public = cls._public_set_id(
                internal,
                internal_to_display=internal_to_display,
                strict_namespace=strict_namespace,
            )
            if not public:
                continue
            prior = public_internal.get(public)
            if prior is not None and prior != internal:
                raise RuntimeError(f"evidence_set_namespace_collision:{public}")
            internal_public[internal] = public
            public_internal[public] = internal

        requested_sets = set()
        if include_all_set_handles:
            requested_sets.update(internal_public.values())
        for raw_set in visible_set_ids or ():
            raw = str(raw_set or "").strip()
            if not raw:
                continue
            requested_sets.add(internal_public.get(raw, raw))

        sets: Dict[str, Dict[str, Any]] = {}
        entities: Dict[str, Dict[str, Any]] = {
            str(key): dict(value)
            for key, value in (extra_entities or {}).items()
            if str(key).strip() and isinstance(value, Mapping)
        }
        unlabeled_entities: set[str] = set()
        labeled_entities: set[str] = set()
        fields: Dict[str, Dict[str, Dict[str, Any]]] = {}
        values: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {}
        entity_labels: Dict[str, Dict[str, Dict[str, str]]] = {}
        property_types: Dict[str, Dict[str, Any]] = {}
        schema_frontiers: Dict[str, Dict[str, Any]] = {}
        identity_queries = {}
        feature_reads: Dict[str, Dict[str, Dict[str, Any]]] = {}
        set_surfaces: Dict[str, Dict[str, set[str]]] = {}
        node_surfaces: Dict[str, Dict[str, set[str]]] = {}
        visible_members_by_set: Dict[str, set[str]] = {}
        visible_values: Dict[str, Dict[str, set[str]]] = {}
        units: Dict[str, Dict[str, Any]] = {
            grounding_atom(key): dict(value)
            for key, value in (visible_units or {}).items()
            if grounding_atom(key) and isinstance(value, Mapping)
        }
        classes: Dict[str, Dict[str, Any]] = {
            str(key): dict(value)
            for key, value in (visible_classes or {}).items()
            if str(key).strip() and isinstance(value, Mapping)
        }

        def source_for(entry: Mapping[str, Any], *, surface: str = "") -> Dict[str, Any]:
            observation_id = str(
                entry.get("observation_id")
                or (
                    f"O{entry.get('step_idx')}"
                    if entry.get("step_idx") is not None
                    else ""
                )
                or ""
            ).strip()
            return evidence_source(
                "observation",
                observation_id=observation_id,
                surface=surface,
            )

        def public_set(raw: Any) -> str:
            raw_text = str(raw or "").strip()
            if raw_text in internal_public:
                return internal_public[raw_text]
            if raw_text in public_internal:
                return raw_text
            return cls._public_set_id(
                raw_text,
                internal_to_display=internal_to_display,
                strict_namespace=strict_namespace,
            )

        def add_schema_surfaces(record: Mapping[str, Any], entry_source: Mapping[str, Any], scope_id: str, kinds: set[str]) -> None:
            surfaces = list(record.get("schema_frontiers") or ())
            if isinstance(record.get("schema_frontier"), Mapping):
                surfaces.append(record["schema_frontier"])
            for raw_surface in surfaces:
                if not isinstance(raw_surface, Mapping):
                    raise ValueError("observation_schema_frontier_invalid")
                surface = schema_frontier_observation(raw_surface, public_scope_id=scope_id)["schema_frontier"]
                scope = surface["scope"]
                if scope["kind"] not in kinds:
                    raise ValueError("observation_schema_scope_mismatch")
                key = EvidenceFrontier.scope_key(scope)
                if surface.get("disclosure_mode") == "delta":
                    # Merge only records supplied by the selected history
                    # view. A backend's accumulated navigation is never an
                    # input. Retirement/cursor changes come from this output.
                    prior = schema_frontiers.get(key) or {}
                    if any(prior.get(name) != surface.get(name) for name in ("view_digest", "taxonomy_digest")):
                        prior = {}
                    retired = set(surface.get("retired_category_ids") or ())
                    for field_name, id_key in (("entries", "public_id"), ("categories", "category_id"),
                                               ("page_cursors", "parent_category_id")):
                        items = {item[id_key]: item for item in prior.get(field_name, ())
                                 if field_name != "categories" or item[id_key] not in retired}
                        items.update({item[id_key]: item for item in surface.get(field_name, ())})
                        surface[field_name] = list(items.values())
                    replaced_ids = set(raw_surface.get("visible_entry_ids") or ())
                    surface["bindings"] = [item for item in prior.get("bindings", ())
                                           if item["entry_id"] not in replaced_ids] + list(surface["bindings"])
                    surface["visible_entry_ids"] = [item["public_id"] for item in surface["entries"]]
                    surface["visible_category_ids"] = [item["category_id"] for item in surface["categories"]]
                    surface["next_page_ids"] = [item["next_page_id"] for item in surface["page_cursors"]
                                                if item.get("next_page_id") in surface["visible_category_ids"]]
                    if "category_display_names" in prior or "category_display_names" in surface:
                        surface["category_display_names"] = public_category_display_names({
                            **surface, "category_display_names": {
                                **prior.get("category_display_names", {}),
                                **surface.get("category_display_names", {}),
                            }})
                # Legacy snapshots replace a scope; explicit deltas above
                # accumulate only within the caller's exact visible window.
                schema_frontiers[key] = {**surface, "source": dict(entry_source)}

        def add_feature_reads(record: Mapping[str, Any], entry_source: Mapping[str, Any], scope: str) -> None:
            raw_reads = record.get("feature_reads") or {}
            if not isinstance(raw_reads, Mapping):
                raise ValueError("observation_feature_reads_invalid")
            for field_name, raw_read in raw_reads.items():
                if not str(field_name).strip() or not isinstance(raw_read, Mapping):
                    raise ValueError("observation_feature_read_invalid")
                read = feature_read_observation(raw_read)
                feature_reads.setdefault(scope, {})[str(field_name)] = {**read, "source": dict(entry_source)}
                for item in read["values"]:
                    source = {**dict(entry_source), "datatype": item["datatype"], "unit": item.get("unit", "")}
                    public_value = f"{item['value']} {item['unit']}" if item.get("unit") else item["value"]
                    add_value(scope, field_name, public_value, source)

        def add_set(set_id: str, source: Mapping[str, Any]) -> None:
            if not set_id:
                return
            requested_sets.add(set_id)
            sets.setdefault(set_id, dict(source))
            set_surfaces.setdefault(set_id, cls._surface_bucket())

        def add_field(scope: str, raw_field: Any, source: Mapping[str, Any]) -> str:
            field_name = normalize_feature_key(raw_field)
            if not scope or not field_name:
                return ""
            fields.setdefault(scope, {}).setdefault(field_name, dict(source))
            return field_name

        def add_value(
            scope: str,
            raw_field: Any,
            raw_value: Any,
            source: Mapping[str, Any],
        ) -> None:
            field_name = add_field(scope, raw_field, source)
            value_text = "" if raw_value is None else str(raw_value).strip()
            if not field_name or not value_text:
                return
            values.setdefault(scope, {}).setdefault(field_name, {}).setdefault(
                value_text, dict(source)
            )

        # Fixed prompt blocks such as KQA Pro's starting-entity catalog are
        # public observation evidence even though they live outside the
        # compressible Observation entries. Callers pass the exact structured
        # values rendered in that block; this builder never parses prompt text.
        for raw_value, raw_source in (public_observation_values or {}).items():
            value_text = str(raw_value or "").strip()
            if not value_text or not isinstance(raw_source, Mapping):
                continue
            add_value("global:public", "value", value_text, raw_source)

        def merge_surface(target: Dict[str, set[str]], record: Mapping[str, Any]) -> None:
            target["relations"].update(
                _visible_strings(record.get("visible_rels") or record.get("rels"))
            )
            target["category_ids"].update(
                _visible_strings(record.get("visible_category_ids"))
            )
            target["category_ids"].update(
                _visible_strings(record.get("expanded_leaf_category_ids"))
            )
            target["feature_keys"].update(
                normalize_feature_key(item)
                for item in _visible_strings(record.get("feat_keys"))
                if normalize_feature_key(item)
            )
            target["fields"].update(
                normalize_feature_key(item)
                for item in _visible_strings(record.get("fields"))
                if normalize_feature_key(item)
            )
            target["qualifiers"].update(
                normalize_feature_key(item)
                for item in _visible_strings(record.get("qualifiers"))
                if normalize_feature_key(item)
            )

        visible_entries = [
            entry
            for entry in entries or ()
            if isinstance(entry, Mapping) and not bool(entry.get("compressed"))
        ]
        profile_count("frontier.project.observations", len(visible_entries))
        for entry in visible_entries:
            entry_source = source_for(entry)
            for shown in (entry.get("shown_catalogs") or {}).values():
                receipt = shown.get("identity_query") if isinstance(shown, Mapping) else None
                if isinstance(receipt, Mapping):
                    key = str(receipt["kind"]) + ":" + str(receipt["name"]) + ":" + str(receipt.get("after", ""))
                    identity_queries[key] = {**copy.deepcopy(dict(receipt)), "source": dict(entry_source)}
            for raw_set in entry.get("visible_set_ids") or ():
                add_set(public_set(raw_set), {**entry_source, "surface": "set_registry"})

            shown_sets = entry.get("shown_sets") or {}
            if isinstance(shown_sets, Mapping):
                for raw_set, record in shown_sets.items():
                    if not isinstance(record, Mapping):
                        continue
                    set_id = str(record.get("display_id") or public_set(raw_set)).strip()
                    if not set_id:
                        continue
                    add_set(set_id, {**entry_source, "surface": "set_registry"})
                    add_schema_surfaces(record, entry_source, set_id, {"entity_set", "fact_set"})
                    add_feature_reads(record, entry_source, f"set:{set_id}")
                    surface = set_surfaces.setdefault(set_id, cls._surface_bucket())
                    merge_surface(surface, record)
                    visible_members_by_set.setdefault(set_id, set()).update(
                        member_id
                        for member_id in (
                            _member_id(item)
                            for item in (record.get("visible_member_ids") or ())
                        )
                        if member_id
                    )
                    scope = f"set:{set_id}"
                    for raw_field in (
                        list(_visible_strings(record.get("visible_rels") or record.get("rels")))
                        + list(_visible_strings(record.get("feat_keys")))
                        + list(_visible_strings(record.get("fields")))
                        + list(_visible_strings(record.get("qualifiers")))
                    ):
                        add_field(scope, raw_field, entry_source)
                    for raw_field, raw_values in (record.get("feat_values") or {}).items():
                        for raw_value in _visible_strings(raw_values):
                            add_value(scope, raw_field, raw_value, entry_source)
                            if normalize_feature_key(raw_field) in INSTANCE_OF_FIELDS:
                                classes.setdefault(raw_value, dict(entry_source))
                    for raw_class in _visible_strings(record.get("visible_classes")):
                        classes.setdefault(raw_class, dict(entry_source))
                        add_value(scope, "pred:instance_of", raw_class, entry_source)
                    for raw_field, label_map in (
                        record.get("feat_entity_labels") or {}
                    ).items():
                        if not isinstance(label_map, Mapping):
                            continue
                        for raw_entity, raw_label in label_map.items():
                            entity = _member_id(raw_entity)
                            label = str(raw_label or "").strip()
                            entity_source = {**entry_source, "surface": "feature_entity_label"}
                            if entity:
                                entities.setdefault(entity, dict(entity_source))
                                add_value(scope, raw_field, entity, entity_source)
                            if label:
                                add_value(scope, raw_field, label, entity_source)
                            if entity and label:
                                field_name = normalize_feature_key(raw_field)
                                if field_name:
                                    entity_labels.setdefault(scope, {}).setdefault(
                                        field_name, {}
                                    )[entity] = label
                                    labeled_entities.add(entity)
                                    unlabeled_entities.discard(entity)
                    for raw_field, raw_type in (
                        record.get("property_types") or {}
                    ).items():
                        field_name = normalize_feature_key(raw_field)
                        if field_name and str(raw_type or "").strip():
                            property_types.setdefault(
                                field_name,
                                {
                                    **entry_source,
                                    "value": str(raw_type).strip(),
                                    "scope": scope,
                                },
                            )

            shown_catalogs = entry.get("shown_catalogs") or {}
            if isinstance(shown_catalogs, Mapping):
                for catalog_id, record in shown_catalogs.items():
                    if isinstance(record, Mapping):
                        add_schema_surfaces(record, entry_source, str(catalog_id), {"catalog"})
                        candidates = record.get("identity_candidates") or ()
                        if candidates:
                            surface = record.get("schema_frontier") or {}
                            entries = {row["public_id"]: row for row in surface.get("entries") or ()}
                            if len(candidates) != len({row["public_id"] for row in candidates}):
                                raise ValueError("identity_candidate_duplicate_id")
                            from .identity import disclosed_identity_candidates
                            for candidate in disclosed_identity_candidates(candidates):
                                public = entries.get(candidate["public_id"])
                                if (public is None or "identity_select" not in public.get("capabilities", ())
                                        or public.get("label") != candidate["label"]
                                        or sorted(public.get("aliases") or ()) != sorted(candidate.get("aliases") or ())):
                                    raise ValueError("identity_candidate_not_disclosed")
                                metadata = json.loads(public.get("description") or "{}")
                                if any(candidate.get(key) != metadata.get(key) for key in ("types", "node_kind", "canonical_name_count", "proposals")
                                       if candidate.get(key) or metadata.get(key)):
                                    raise ValueError("identity_candidate_metadata_not_disclosed")
                                entities[candidate["public_id"]] = {**entry_source, "surface": "public_identity_candidates",
                                                                    "identity": copy.deepcopy(candidate)}

            shown_nodes = entry.get("shown_nodes") or {}
            if not isinstance(shown_nodes, Mapping):
                shown_nodes = {}
            for raw_node, record in shown_nodes.items():
                if not isinstance(record, Mapping):
                    continue
                node_id = _member_id(raw_node)
                if not node_id:
                    continue
                add_schema_surfaces(record, entry_source, node_id, {"entity"})
                add_feature_reads(record, entry_source, f"entity:{node_id}")
                raw_feature_values = record.get("feat_values") or {}
                public_name_values: List[str] = []
                if isinstance(raw_feature_values, Mapping):
                    for raw_field, raw_values in raw_feature_values.items():
                        if normalize_feature_key(raw_field) not in {
                            "name",
                            "type.object.name",
                            "label",
                        }:
                            continue
                        public_name_values.extend(_visible_strings(raw_values))
                node_source = {
                    **entry_source,
                    "surface": "node",
                    "has_public_label": bool(public_name_values),
                }
                prior_entity_source = dict(entities.get(node_id) or {})
                prior_entity_source.update(node_source)
                entities[node_id] = prior_entity_source
                if public_name_values:
                    labeled_entities.add(node_id)
                    unlabeled_entities.discard(node_id)
                elif node_id not in labeled_entities:
                    unlabeled_entities.add(node_id)
                surface = node_surfaces.setdefault(node_id, cls._surface_bucket())
                merge_surface(surface, record)
                scope = f"entity:{node_id}"
                for raw_field in (
                    list(_visible_strings(record.get("visible_rels") or record.get("rels")))
                    + list(_visible_strings(record.get("feat_keys")))
                    + list(_visible_strings(record.get("fields")))
                    + list(_visible_strings(record.get("qualifiers")))
                ):
                    add_field(scope, raw_field, entry_source)
                for raw_field, raw_values in (record.get("feat_values") or {}).items():
                    field_name = normalize_feature_key(raw_field)
                    for raw_value in _visible_strings(raw_values):
                        add_value(scope, field_name, raw_value, entry_source)
                        if field_name in INSTANCE_OF_FIELDS:
                            classes.setdefault(raw_value, dict(entry_source))
                        visible_values.setdefault(node_id, {}).setdefault(
                            field_name, set()
                        ).add(raw_value)
                for raw_field, raw_type in (
                    record.get("property_types") or {}
                ).items():
                    field_name = normalize_feature_key(raw_field)
                    if field_name and str(raw_type or "").strip():
                        property_types.setdefault(
                            field_name,
                            {
                                **entry_source,
                                "value": str(raw_type).strip(),
                                "scope": scope,
                            },
                        )

            typed_results = entry.get("typed_results") or ()
            if isinstance(typed_results, Mapping):
                typed_results = (typed_results,)
            for typed_index, typed_record in enumerate(typed_results):
                if not isinstance(typed_record, Mapping):
                    continue
                set_id = public_set(typed_record.get("display_id"))
                if not set_id:
                    continue
                typed_source = {
                    **entry_source,
                    "surface": "typed_result",
                    "typed_result_index": typed_index,
                    "result_kind": str(typed_record.get("kind") or "").strip(),
                }
                add_set(set_id, typed_source)
                set_scope = f"set:{set_id}"
                add_feature_reads(typed_record, typed_source, set_scope)
                set_surface = set_surfaces.setdefault(
                    set_id, cls._surface_bucket()
                )

                schema = typed_record.get("schema") or ()
                if isinstance(schema, Mapping):
                    schema = tuple(schema)
                if not isinstance(schema, (list, tuple, set, frozenset)):
                    schema = (schema,)
                for raw_field in schema:
                    if isinstance(raw_field, Mapping):
                        field_values = raw_field.keys()
                    else:
                        field_values = (raw_field,)
                    for field_value in field_values:
                        field_name = add_field(set_scope, field_value, typed_source)
                        if field_name:
                            set_surface["fields"].add(field_name)

                def add_typed_value(raw_value: Any, *, field_name: str = "value") -> None:
                    if isinstance(raw_value, Mapping):
                        for raw_key, nested in raw_value.items():
                            key = normalize_feature_key(raw_key)
                            if key:
                                add_field(set_scope, key, typed_source)
                                set_surface["fields"].add(key)
                            if key == "unit":
                                unit_atom = grounding_atom(nested)
                                if unit_atom:
                                    units.setdefault(unit_atom, dict(typed_source))
                            if key.casefold() in {
                                "entity",
                                "entity_id",
                                "id",
                                "mid",
                                "node",
                                "head",
                                "tail",
                            } and not isinstance(
                                nested, (Mapping, list, tuple, set, frozenset)
                            ):
                                entity_id = _member_id(nested)
                                if entity_id:
                                    entities.setdefault(entity_id, dict(typed_source))
                            if isinstance(nested, (Mapping, list, tuple, set, frozenset)):
                                add_typed_value(nested, field_name=key or field_name)
                            else:
                                add_value(set_scope, key or field_name, nested, typed_source)
                        return
                    if isinstance(raw_value, (list, tuple, set, frozenset)):
                        for nested in raw_value:
                            add_typed_value(nested, field_name=field_name)
                        return
                    add_value(set_scope, field_name, raw_value, typed_source)

                if "value" in typed_record:
                    add_typed_value(typed_record.get("value"))
                for preview_item in typed_record.get("preview_items") or ():
                    kind = str(typed_record.get("kind") or "")
                    if kind == "entity_set" and not isinstance(preview_item, Mapping):
                        entity_id = _member_id(preview_item)
                        if entity_id:
                            entities.setdefault(entity_id, dict(typed_source))
                    add_typed_value(preview_item)

                frontier_record = typed_record.get("frontier")
                if isinstance(frontier_record, Mapping):
                    merge_surface(set_surface, frontier_record)
                    for raw_field in (
                        list(_visible_strings(frontier_record.get("fields")))
                        + list(_visible_strings(frontier_record.get("feature_keys")))
                        + list(_visible_strings(frontier_record.get("qualifiers")))
                    ):
                        add_field(set_scope, raw_field, typed_source)
                    for raw_unit in _visible_strings(frontier_record.get("units")):
                        unit_atom = grounding_atom(raw_unit)
                        if unit_atom:
                            units.setdefault(unit_atom, dict(typed_source))

        # The registry can be rendered outside the Observation block.  The
        # caller attests those handles explicitly via visible_set_ids.
        for set_id in sorted(requested_sets):
            sets.setdefault(set_id, evidence_source("observation", surface="set_registry"))
            set_surfaces.setdefault(set_id, cls._surface_bucket())

        # A set may consume evidence rendered for an explicitly attested
        # preview member. Hidden runtime membership never grants authority.
        for set_id, member_ids in visible_members_by_set.items():
            if set_id not in sets:
                continue
            for node_id in member_ids:
                node_surface = node_surfaces.get(node_id)
                if node_surface:
                    for key in cls._SURFACE_KEYS:
                        set_surfaces[set_id][key].update(node_surface[key])
                entity_scope = f"entity:{node_id}"
                set_scope = f"set:{set_id}"
                for field_name, source in (fields.get(entity_scope) or {}).items():
                    fields.setdefault(set_scope, {}).setdefault(field_name, dict(source))
                for field_name, atom_map in (values.get(entity_scope) or {}).items():
                    for atom, source in atom_map.items():
                        values.setdefault(set_scope, {}).setdefault(
                            field_name, {}
                        ).setdefault(atom, dict(source))

        def freeze_surfaces(
            source: Mapping[str, Mapping[str, set[str]]],
        ) -> Dict[str, Dict[str, Tuple[str, ...]]]:
            return {
                item_id: {
                    key: tuple(sorted(surface.get(key) or ()))
                    for key in cls._SURFACE_KEYS
                }
                for item_id, surface in sorted(source.items())
            }

        # Fixed input is public independently of the selected history window.
        # Add exact class bindings only; never retain hidden dynamic categories.
        if provided_classes:
            fixed = schema_frontier_observation(provided_classes["schema_frontier"])["schema_frontier"]
            if fixed["scope"] != {"kind": "catalog", "id": "classes"}:
                raise ValueError("provided_classes_scope_invalid")
            ids = {entry["public_id"] for entry in fixed["entries"]}
            if (not ids or ids != {row["entry_id"] for row in fixed["bindings"]}
                    or any(row["capabilities"] != ["class_select"]
                           or row.get("source_id") != "provided_starting_class" for row in fixed["bindings"])
                    or fixed["categories"]):
                raise ValueError("provided_classes_bindings_invalid")
            prior = schema_frontiers.get("catalog:classes")
            if prior and prior["taxonomy_digest"] != fixed["taxonomy_digest"]:
                raise ValueError("provided_classes_taxonomy_mismatch")
            combined = dict(prior or fixed)
            combined["entries"] = list(fixed["entries"]) + [row for row in (prior or {}).get("entries", ())
                                                             if row["public_id"] not in ids]
            combined["bindings"] = list(fixed["bindings"]) + list((prior or {}).get("bindings", ()))
            combined["visible_entry_ids"] = [row["public_id"] for row in combined["entries"]]
            combined["direct_entry_ids"] = sorted(set(combined.get("direct_entry_ids", ())) | ids)
            schema_frontiers["catalog:classes"] = combined

        return EvidenceFrontier(
            question=str(question or ""),
            question_temporal_values=tuple(
                dict.fromkeys(str(item).strip() for item in question_temporal_values if str(item).strip())
            ),
            sets={key: dict(value) for key, value in sorted(sets.items())},
            entities={key: dict(value) for key, value in sorted(entities.items())},
            unlabeled_entities=tuple(sorted(unlabeled_entities)),
            fields={
                scope: {key: dict(value) for key, value in sorted(scope_fields.items())}
                for scope, scope_fields in sorted(fields.items())
            },
            values={
                scope: {
                    field_name: {
                        atom: dict(source)
                        for atom, source in sorted(atom_map.items())
                    }
                    for field_name, atom_map in sorted(field_map.items())
                }
                for scope, field_map in sorted(values.items())
            },
            entity_labels={
                scope: {
                    field_name: {
                        entity: label
                        for entity, label in sorted(label_map.items())
                    }
                    for field_name, label_map in sorted(field_map.items())
                }
                for scope, field_map in sorted(entity_labels.items())
            },
            protocol_constants={
                str(key): dict(value)
                for key, value in sorted((protocol_constants or {}).items())
            },
            property_types={
                key: dict(value) for key, value in sorted(property_types.items())
            },
            schema_frontiers={key: value for key, value in sorted(schema_frontiers.items())},
            identity_queries=identity_queries,
            feature_reads={key: value for key, value in sorted(feature_reads.items())},
            classes={
                str(key): dict(value)
                for key, value in sorted(classes.items())
            },
            buckets_by_set={
                str(set_id): {
                    str(bucket_id): dict(source)
                    for bucket_id, source in sorted(bucket_map.items())
                    if str(bucket_id).strip() and isinstance(source, Mapping)
                }
                for set_id, bucket_map in sorted((visible_buckets_by_set or {}).items())
                if str(set_id).strip() and isinstance(bucket_map, Mapping)
            },
            units={key: dict(value) for key, value in sorted(units.items())},
            surfaces_by_set=freeze_surfaces(set_surfaces),
            surfaces_by_node=freeze_surfaces(node_surfaces),
            visible_values={
                node_id: {
                    field_name: tuple(sorted(raw_values))
                    for field_name, raw_values in sorted(field_map.items())
                }
                for node_id, field_map in sorted(visible_values.items())
            },
        )


@profile_operation("attestation.payload_digest")
def _payload_digest(value: Mapping[str, Any], *, normalized: bool = False) -> str:
    raw = json.dumps(
        value if normalized else _jsonable(value),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@profile_operation("attestation.build")
def attest_evidence_frontier(frontier: EvidenceFrontier) -> Dict[str, Any]:
    """Freeze one pre-action frontier independently from authorization output."""

    payload = frontier.to_dict(include_sources=False)
    return {
        "schema_version": EVIDENCE_ATTESTATION_SCHEMA_VERSION,
        "frontier": payload,
        "frontier_digest": payload["digest"],
        "payload_digest": _payload_digest(payload, normalized=True),
    }


@profile_operation("attestation.load")
def load_evidence_attestation(attestation: Mapping[str, Any]) -> EvidenceFrontier:
    """Load and integrity-check one source-less pre-action frontier."""

    if not isinstance(attestation, Mapping):
        raise ValueError("evidence_attestation_not_mapping")
    if str(attestation.get("schema_version") or "") != EVIDENCE_ATTESTATION_SCHEMA_VERSION:
        raise ValueError("evidence_attestation_schema_unsupported")
    payload = attestation.get("frontier")
    if not isinstance(payload, Mapping):
        raise ValueError("evidence_attestation_frontier_missing")
    expected_payload_digest = str(attestation.get("payload_digest") or "")
    if not expected_payload_digest or _payload_digest(payload) != expected_payload_digest:
        raise ValueError("evidence_attestation_payload_digest_mismatch")
    frontier = EvidenceFrontier.from_dict(payload)
    expected_frontier_digest = str(attestation.get("frontier_digest") or "")
    if not expected_frontier_digest or frontier.digest != expected_frontier_digest:
        raise ValueError("evidence_attestation_frontier_digest_mismatch")
    return frontier

__all__ = [
    "EVIDENCE_ATTESTATION_SCHEMA_VERSION",
    "EvidenceFrontier",
    "EvidenceFrontierBuilder",
    "ObservationRecord",
    "schema_frontier_observation",
    "feature_read_observation",
    "attest_evidence_frontier",
    "evidence_source",
    "grounding_atom",
    "grounding_atoms",
    "grounding_atoms_match",
    "grounding_values_match",
    "load_evidence_attestation",
    "normalize_feature_key",
    "requirement_reference_tokens",
    "typed_result_observation_record",
]
