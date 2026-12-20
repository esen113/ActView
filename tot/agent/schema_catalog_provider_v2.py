"""Pure KQA Pro schema provider for disclosure protocol v2.

The provider imports the checked-in ``kqapro_qwen3_8b_leaf8_v1`` artifact.
It never inspects a question or a gold plan. Scoped inventory reads only schema
metadata on explicitly supplied members, never materializing a denotation or
publishing concrete fact values. The topology adaptation is deterministic:
the three frozen atomic-fallback buckets are represented as fixed ``.pNN``
pages rather than as 12/18/14 singleton children.

This module deliberately has no GraphAgent integration.  It produces only the
backend-independent :class:`SchemaTaxonomy` and :class:`SchemaView` contracts.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading
from dataclasses import replace
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

from tot.agent.kqapro_graph_funcs import _attribute_key, _qualifier_key, _raw_key, _relation_key
from tot.protocol.catalog import (
    SCHEMA_DIRECT_DISPLAY_THRESHOLD,
    SchemaCategory,
    SchemaBinding,
    SchemaEntry,
    SchemaInventory,
    SchemaNavigationPolicy,
    SchemaScope,
    SchemaTaxonomy,
    SchemaView,
)
from tot.protocol.literals import canonical_quantity


KQAPRO_SCHEMA_ARTIFACT_ID = "kqapro_qwen3_8b_leaf8_v1"
KQAPRO_SCHEMA_PROVIDER_ID = "kqapro_schema_catalog_v2"
KQAPRO_CAPABILITY_MAPPING_VERSION = "kqapro_schema_scoped_capabilities_v3"
KQAPRO_SCHEMA_ARTIFACT_DIR = (
    Path(__file__).resolve().parents[1]
    / "ontology"
    / "catalogs"
    / KQAPRO_SCHEMA_ARTIFACT_ID
)
KQAPRO_CLASS_SEMANTIC_PATHS = (
    Path(__file__).resolve().parents[1] / "ontology" / "kqapro_class_semantic_paths_v2.json"
)

_ROLE_CAPABILITIES: Mapping[str, Tuple[str, ...]] = {
    "rel": ("hop", "project"),
    "attr": ("filter", "order", "project"),
    "qual": ("filter", "project", "qualify"),
}

# These built-ins do not share all capabilities.  ``pred:name`` is a public
# projection field.  ``pred:instance_of`` can additionally constrain concept
# membership. ClassSet selects a separate, real concept entry. One SchemaEntry is
# retained for each predicate; capability-specific paths are categories only.
_PRED_CAPABILITIES: Mapping[str, Tuple[str, ...]] = {
    "pred:name": ("project",),
    "pred:instance_of": ("filter", "project"),
}
_PRED_ALIASES: Mapping[str, Tuple[str, ...]] = {
    "pred:name": ("name", "type.object.name", "fb:type.object.name"),
    "pred:instance_of": ("node_type", "type"),
}
_PRED_COMMON_CAPABILITIES = ("project",)
_PRED_INSTANCE_SELECTION_CAPABILITIES = ("filter",)
_PRED_INSTANCE_SELECTION_ROOT_ID = "kqapro.pred.instance-of-filter-v2"
_SCHEMA_SLICE = ("attr", "pred", "qual", "rel")
_RUNTIME_PROVIDER_LOCK = threading.RLock()

_SAFE_INVENTORY_KEYS = (
    "key",
    "label",
    "role",
    "description",
    "subject_concepts",
    "object_concepts",
    "value_types",
    "units",
    "directions",
)


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except FileNotFoundError as exc:
        raise ValueError(f"kqapro_schema_artifact_missing:{path.name}") from exc
    return digest.hexdigest()


def _text(value: Any) -> str:
    return str(value or "").strip()


def _strings(values: Iterable[Any]) -> Tuple[str, ...]:
    return tuple(sorted({_text(value) for value in values or () if _text(value)}))


def _load_json(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"kqapro_schema_artifact_missing:{path.name}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"kqapro_schema_artifact_invalid_json:{path.name}") from exc
    if not isinstance(value, Mapping):
        raise ValueError(f"kqapro_schema_artifact_not_object:{path.name}")
    return value


def _load_jsonl(path: Path) -> Tuple[Mapping[str, Any], ...]:
    rows = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, raw in enumerate(handle, 1):
                text = raw.strip()
                if not text:
                    continue
                try:
                    value = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"kqapro_schema_artifact_invalid_jsonl:{path.name}:{line_number}"
                    ) from exc
                if not isinstance(value, Mapping):
                    raise ValueError(
                        f"kqapro_schema_artifact_row_not_object:{path.name}:{line_number}"
                    )
                rows.append(value)
    except FileNotFoundError as exc:
        raise ValueError(f"kqapro_schema_artifact_missing:{path.name}") from exc
    return tuple(rows)


def _directions(values: Iterable[Any]) -> Tuple[str, ...]:
    normalized = _strings(
        "reverse" if _text(value).lower() == "backward" else _text(value).lower()
        for value in values or ()
    )
    invalid = set(normalized) - {"forward", "reverse"}
    if invalid:
        raise ValueError(f"kqapro_schema_direction_invalid:{sorted(invalid)[0]}")
    return normalized


def _unit_families(units: Iterable[Any]) -> Tuple[str, ...]:
    # The literal protocol owns aliases, dimensions and conversion semantics.
    # A neutral amount only asks that owner for schema metadata; no data value
    # is normalized or disclosed by this provider.
    return _strings(canonical_quantity(1, unit)[0] for unit in units or ())


def _scope_kinds(role: str) -> Tuple[str, ...]:
    if role == "qual":
        return ("fact_set",)
    if role == "pred":
        return ("entity", "entity_set")
    return ("entity", "entity_set", "fact_set")


def _scoped_capabilities(entry: SchemaEntry, scope_kind: str) -> Tuple[str, ...]:
    role = entry.public_id.split(":", 1)[0]
    if scope_kind == "fact_set":
        allowed = {"project"} if role == "rel" else {"filter", "project", "qualify"}
    else:
        allowed = {"hop"} if role == "rel" else set(entry.capabilities)
    return tuple(value for value in entry.capabilities if value in allowed)


def _entry_capabilities(public_id: str, role: str) -> Tuple[str, ...]:
    if role == "pred":
        capabilities = _PRED_CAPABILITIES.get(public_id)
        if capabilities is None:
            raise ValueError(f"kqapro_schema_unknown_builtin:{public_id}")
        return capabilities
    capabilities = _ROLE_CAPABILITIES.get(role)
    if capabilities is None:
        raise ValueError(f"kqapro_schema_unknown_role:{role or 'missing'}")
    return capabilities


def _category_capabilities(role: str) -> Tuple[str, ...]:
    if role == "pred":
        return _PRED_COMMON_CAPABILITIES
    capabilities = _ROLE_CAPABILITIES.get(role)
    if capabilities is None:
        raise ValueError(f"kqapro_schema_unknown_category_role:{role or 'missing'}")
    return capabilities


class KQAProSchemaCatalogProviderV2:
    """Import the frozen feature tree and optionally add the concept snapshot.

    Runtime callers use :func:`kqapro_schema_taxonomy` to obtain the complete,
    cached tree. Omitting concepts is reserved for explicit artifact inspection.
    """

    def __init__(
        self, artifact_dir: Optional[Path | str] = None, *,
        concepts: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> None:
        self.artifact_dir = Path(artifact_dir or KQAPRO_SCHEMA_ARTIFACT_DIR)
        self._taxonomy: Optional[SchemaTaxonomy] = None
        self._artifact_metadata: Optional[Mapping[str, Any]] = None
        self._concepts = None
        if concepts is not None:
            if not isinstance(concepts, Mapping) or not concepts:
                raise ValueError("kqapro_concept_snapshot_missing")
            self._concepts = {}
            for concept_id, info in sorted(concepts.items()):
                if not _text(concept_id) or not isinstance(info, Mapping):
                    raise ValueError("kqapro_concept_snapshot_invalid")
                self._concepts[_text(concept_id)] = {
                    "name": _text(info.get("name")),
                    "instanceOf": _strings(info.get("instanceOf") or ()),
                }

    @property
    def artifact_metadata(self) -> Mapping[str, Any]:
        if self._artifact_metadata is None:
            self._build_taxonomy()
        return dict(self._artifact_metadata or {})

    def taxonomy(self) -> SchemaTaxonomy:
        if self._taxonomy is None:
            self._taxonomy = self._build_taxonomy()
        return self._taxonomy

    def view(
        self,
        set_id: Any,
        reachable_entry_ids: Optional[Iterable[Any]] = None,
        *,
        schema_signature: str = "",
        inventory_mode: str = "provided_candidates",
        inventory_complete: bool = False,
        source_digest: str = "",
        scope_kind: str = "entity_set",
        bindings: Optional[Iterable[SchemaBinding]] = None,
    ) -> SchemaView:
        """Return a deterministic projection without consulting a backend.

        Missing inventory means unknown, not the complete global catalog. A
        caller claiming completeness must explicitly supply its scoped IDs.
        """

        taxonomy = self.taxonomy()
        if reachable_entry_ids is None:
            if inventory_complete:
                raise ValueError("kqapro_schema_complete_inventory_missing")
            reachable = ()
        else:
            reachable = _strings(reachable_entry_ids)
        known = {entry.public_id for entry in taxonomy.entries}
        unknown = sorted(set(reachable) - known)
        if unknown:
            raise ValueError(f"kqapro_schema_view_entry_unknown:{unknown[0]}")
        scope = SchemaScope(kind=scope_kind, id=_text(set_id))
        selected_entries = tuple(taxonomy.entry(entry_id) for entry_id in reachable)
        for entry in selected_entries:
            if scope.kind not in entry.scope_kinds:
                raise ValueError(f"kqapro_schema_scope_mismatch:{entry.public_id}")
        scoped_bindings = tuple(bindings) if bindings is not None else tuple(
            SchemaBinding(
                entry_id=entry.public_id,
                capabilities=_scoped_capabilities(entry, scope.kind),
                direction=direction,
                value_types=entry.value_types,
                unit_families=entry.unit_families,
                source_id=entry.source_id,
            )
            for entry in selected_entries
            for direction in (entry.directions or ("",))
        )
        # Reuse the protocol's one scope/binding validator.
        inventory = SchemaInventory(
            scope=scope,
            entries=selected_entries,
            bindings=scoped_bindings,
            complete=inventory_complete,
            mode=inventory_mode,
            source_digest=source_digest,
        )
        reachable = inventory.reachable_entry_ids
        projection_digest = _digest(
            {
                "capability_mapping_version": KQAPRO_CAPABILITY_MAPPING_VERSION,
                "taxonomy_digest": taxonomy.digest,
                "reachable_entry_ids": list(reachable),
                "inventory_mode": _text(inventory_mode),
                "scope_kind": scope.kind,
                "bindings": [binding.to_dict() for binding in inventory.bindings],
            }
        )
        return SchemaView(
            set_id=_text(set_id),
            taxonomy_digest=taxonomy.digest,
            reachable_entry_ids=reachable,
            schema_signature=_text(schema_signature) or projection_digest,
            inventory_mode=_text(inventory_mode),
            inventory_complete=bool(inventory_complete),
            source_digest=_text(source_digest) or projection_digest,
            scope_kind=scope.kind,
            bindings=inventory.bindings,
        )

    def _build_taxonomy(self) -> SchemaTaxonomy:
        artifact_paths = {
            name: self.artifact_dir / name
            for name in (
                "audit.json",
                "inventory.jsonl",
                "manifest.json",
                "relations.jsonl",
                "taxonomy.json",
            )
        }
        artifact_digests = {
            name: _file_digest(path)
            for name, path in sorted(artifact_paths.items())
        }
        manifest = _load_json(artifact_paths["manifest.json"])
        taxonomy_payload = _load_json(artifact_paths["taxonomy.json"])
        audit = _load_json(artifact_paths["audit.json"])
        inventory_rows = _load_jsonl(artifact_paths["inventory.jsonl"])
        assignment_rows = _load_jsonl(artifact_paths["relations.jsonl"])

        self._validate_artifact_headers(manifest, taxonomy_payload, audit)
        inventory_by_id = self._safe_inventory(inventory_rows)
        assignments = self._assignments(assignment_rows)
        expected_count = int(manifest.get("inventory_count") or 0)
        if expected_count <= 0 or len(inventory_by_id) != expected_count:
            raise ValueError(
                "kqapro_schema_inventory_count_mismatch:"
                f"{len(inventory_by_id)}:{expected_count}"
            )
        if set(assignments) != set(inventory_by_id):
            raise ValueError("kqapro_schema_assignment_inventory_mismatch")

        entries = tuple(
            self._schema_entry(row)
            for _public_id, row in sorted(inventory_by_id.items())
        )

        roots = taxonomy_payload.get("roots")
        if not isinstance(roots, Sequence) or isinstance(roots, (str, bytes)):
            raise ValueError("kqapro_schema_taxonomy_roots_invalid")

        atomic_sets = self._atomic_fallback_relation_sets(manifest)
        categories: list[SchemaCategory] = []
        root_ids: list[str] = []
        artifact_category_ids: set[str] = set()
        artifact_max_children = 0
        artifact_max_semantic_depth = 1

        def walk(
            raw_node: Mapping[str, Any],
            *,
            parent_id: str = "",
            semantic_depth: int = 1,
        ) -> None:
            nonlocal artifact_max_children, artifact_max_semantic_depth
            category_id = _text(raw_node.get("id"))
            role = _text(raw_node.get("role")).lower()
            if not category_id:
                raise ValueError("kqapro_schema_category_id_empty")
            if category_id in artifact_category_ids:
                raise ValueError(f"kqapro_schema_category_duplicate:{category_id}")
            artifact_category_ids.add(category_id)
            capabilities = _category_capabilities(role)
            raw_children = raw_node.get("children") or ()
            if not isinstance(raw_children, Sequence) or isinstance(
                raw_children, (str, bytes)
            ):
                raise ValueError(
                    f"kqapro_schema_category_children_invalid:{category_id}"
                )
            children = tuple(
                child for child in raw_children if isinstance(child, Mapping)
            )
            if len(children) != len(raw_children):
                raise ValueError(
                    f"kqapro_schema_category_child_not_object:{category_id}"
                )
            artifact_max_children = max(artifact_max_children, len(children))
            artifact_max_semantic_depth = max(
                artifact_max_semantic_depth, semantic_depth
            )
            relation_ids = _strings(raw_node.get("relations") or ())
            atomic_key = (role, relation_ids)
            is_atomic_fallback = atomic_key in atomic_sets

            if is_atomic_fallback:
                # The artifact's atomic recovery expands each item into one
                # child.  Preserve the recovery category itself and replace
                # that oversized public menu with frozen, stable pages.
                page_size = int(manifest.get("leaf_budget") or 0)
                if page_size <= 0:
                    raise ValueError("kqapro_schema_leaf_budget_invalid")
                page_count = (len(relation_ids) + page_size - 1) // page_size
                width = max(2, len(str(max(1, page_count))))
                page_ids = tuple(
                    f"{category_id}.p{index:0{width}d}"
                    for index in range(1, page_count + 1)
                )
                categories.append(
                    SchemaCategory(
                        category_id=category_id,
                        capabilities=capabilities,
                        label=_text(raw_node.get("label")),
                        description=_text(raw_node.get("description")),
                        parent_id=parent_id,
                        page_ids=page_ids,
                    )
                )
                for index, page_id in enumerate(page_ids, 1):
                    start = (index - 1) * page_size
                    categories.append(
                        SchemaCategory(
                            category_id=page_id,
                            capabilities=capabilities,
                            label=f"{_text(raw_node.get('label'))} page {index}",
                            parent_id=category_id,
                            entry_ids=relation_ids[start : start + page_size],
                            is_page=True,
                            page_index=index,
                        )
                    )
                return

            child_ids = tuple(_text(child.get("id")) for child in children)
            entry_ids = () if children else relation_ids
            categories.append(
                SchemaCategory(
                    category_id=category_id,
                    capabilities=capabilities,
                    label=_text(raw_node.get("label")),
                    description=_text(raw_node.get("description")),
                    parent_id=parent_id,
                    child_ids=child_ids,
                    entry_ids=entry_ids,
                )
            )
            for child in children:
                child_role = _text(child.get("role")).lower()
                if child_role != role:
                    raise ValueError(
                        f"kqapro_schema_category_role_mismatch:{category_id}"
                    )
                walk(
                    child,
                    parent_id=category_id,
                    semantic_depth=semantic_depth + 1,
                )

        for root in roots:
            if not isinstance(root, Mapping):
                raise ValueError("kqapro_schema_taxonomy_root_not_object")
            root_ids.append(_text(root.get("id")))
            walk(root)

        # ``kqapro.pred`` remains the exact frozen project path shared by both
        # built-ins.  This supplemental v2 root maps only the extra capabilities
        # of pred:instance_of and does not duplicate the SchemaEntry.
        categories.append(
            SchemaCategory(
                category_id=_PRED_INSTANCE_SELECTION_ROOT_ID,
                capabilities=_PRED_INSTANCE_SELECTION_CAPABILITIES,
                label="Concept membership",
                description="Filter using the built-in concept membership field.",
                entry_ids=("pred:instance_of",),
            )
        )
        root_ids.append(_PRED_INSTANCE_SELECTION_ROOT_ID)

        leaf_budget = int(manifest.get("leaf_budget") or 0)
        if leaf_budget <= 0:
            raise ValueError("kqapro_schema_leaf_budget_invalid")
        # Compatibility is declared from the frozen source topology before
        # atomic fallback menus are converted to pages.  In this artifact the
        # value is 18; it must not silently fall back to the protocol default 6.
        max_children = max(1, artifact_max_children)
        mapping_source = {
            "artifact_id": KQAPRO_SCHEMA_ARTIFACT_ID,
            "artifact_digests": artifact_digests,
            "artifact_catalog_version": _text(manifest.get("catalog_version")),
            "inventory_fingerprint": _text(manifest.get("inventory_fingerprint")),
            "capability_mapping_version": KQAPRO_CAPABILITY_MAPPING_VERSION,
            "schema_slice": list(_SCHEMA_SLICE),
            "class_taxonomy_included": False,
            "role_capabilities": {
                **{key: list(value) for key, value in _ROLE_CAPABILITIES.items()},
                "pred:name": list(_PRED_CAPABILITIES["pred:name"]),
                "pred:instance_of": list(
                    _PRED_CAPABILITIES["pred:instance_of"]
                ),
            },
            "atomic_page_size": leaf_budget,
            "artifact_max_children": artifact_max_children,
        }
        source_digest = _digest(mapping_source)
        taxonomy = SchemaTaxonomy(
            provider_id=KQAPRO_SCHEMA_PROVIDER_ID,
            entries=entries,
            categories=tuple(categories),
            root_ids=tuple(root_ids),
            policy=SchemaNavigationPolicy(
                direct_display_threshold=SCHEMA_DIRECT_DISPLAY_THRESHOLD,
                leaf_entry_budget=leaf_budget,
                max_semantic_depth=max(1, artifact_max_semantic_depth),
                max_children_per_category=max_children,
                page_size=leaf_budget,
            ),
            source_digest=source_digest,
        )
        self._validate_assignment_paths(taxonomy, assignments)
        self._artifact_metadata = {
            **mapping_source,
            "source_digest": source_digest,
            "entry_count": len(entries),
            "category_count": len(categories),
            "derived_atomic_page_count": sum(
                1 for category in categories if category.is_page
            ),
            "feature_policy": taxonomy.policy.to_dict(),
            "feature_policy_source": "frozen_artifact_topology",
        }
        return self._with_concept_taxonomy(taxonomy) if self._concepts is not None else taxonomy

    def _with_concept_taxonomy(self, feature_taxonomy: SchemaTaxonomy) -> SchemaTaxonomy:
        from tot.ontology.schema_taxonomy import SchemaPathPart, build_schema_taxonomy, semantic_path_prefixes

        concepts = self._concepts or {}
        concept_inventory = _concept_inventory(concepts, SchemaScope("catalog", "classes"))
        paths: Dict[str, Tuple[Any, ...]] = {}
        visiting: set[str] = set()
        semantic_artifact = _load_json(KQAPRO_CLASS_SEMANTIC_PATHS)
        if semantic_artifact.get("source_role") != "kqapro_concept_semantics":
            raise ValueError("kqapro_concept_semantic_source_invalid")
        semantic_prefixes = semantic_path_prefixes(semantic_artifact)
        roots = {key for key, info in concepts.items() if not info["instanceOf"]}
        missing_roots = roots - set(semantic_prefixes)
        concept_policy = SchemaNavigationPolicy()
        # Small custom ontologies can expose their own named root concepts
        # directly. A large unknown forest cannot silently become an alphabet
        # index; its new root concepts need a reviewed semantic assignment.
        if (missing_roots and len(roots) > concept_policy.max_children_per_category
                and len(concepts) > concept_policy.direct_display_threshold):
            raise ValueError(f"kqapro_concept_semantic_path_missing:{sorted(missing_roots)[0]}")
        use_prefixes = not missing_roots

        def ancestors(concept_id: str) -> Tuple[Any, ...]:
            if concept_id in paths:
                return paths[concept_id]
            if concept_id in visiting:
                raise ValueError(f"kqapro_concept_hierarchy_cycle:{concept_id}")
            visiting.add(concept_id)
            parent_ids = concepts[concept_id]["instanceOf"]
            unknown = sorted(set(parent_ids) - set(concepts))
            if unknown:
                raise ValueError(f"kqapro_concept_parent_unknown:{unknown[0]}")
            # Validate all public parent branches, including those not chosen
            # as this taxonomy's deterministic primary disclosure path.
            for parent_id in parent_ids:
                ancestors(parent_id)
            ordered = sorted(parent_ids, key=lambda item: (concepts[item]["name"].casefold(), item))
            # A semantic cut point may start a new navigation topic inside an
            # ontology chain (sound -> music, for example). Keep the KB edges
            # untouched; only the disclosure path follows the nearest declared
            # semantic anchor rather than blindly inheriting a remote root.
            path = ()
            if use_prefixes and concept_id in semantic_prefixes:
                path = semantic_prefixes[concept_id]
            elif ordered:
                parent_id = ordered[0]
                path = (*paths[parent_id], SchemaPathPart(parent_id, concepts[parent_id]["name"]))
            visiting.remove(concept_id)
            paths[concept_id] = path
            return path

        for concept_id in concepts:
            if not concepts[concept_id]["name"]:
                raise ValueError(f"kqapro_concept_label_missing:{concept_id}")
            ancestors(concept_id)
        concept_taxonomy = build_schema_taxonomy(
            concept_inventory.entries,
            paths=paths,
            provider_id=KQAPRO_SCHEMA_PROVIDER_ID,
            namespace="kqapro.class",
            policy=concept_policy,
            source_digest=_digest({
                "concept_snapshot_digest": concept_inventory.source_digest,
                "semantic_artifact_digest": _digest(semantic_artifact) if use_prefixes else "",
            }),
        )
        source_digest = _digest({
            "feature_source_digest": feature_taxonomy.source_digest,
            "concept_snapshot_digest": concept_inventory.source_digest,
            "concept_taxonomy_digest": concept_taxonomy.digest,
            "concept_policy": concept_policy.to_dict(),
        })
        taxonomy = SchemaTaxonomy(
            provider_id=KQAPRO_SCHEMA_PROVIDER_ID,
            entries=(*feature_taxonomy.entries, *concept_taxonomy.entries),
            categories=(*feature_taxonomy.categories, *concept_taxonomy.categories),
            root_ids=(*feature_taxonomy.root_ids, *concept_taxonomy.root_ids),
            policy=feature_taxonomy.policy,
            source_digest=source_digest,
        )
        self._artifact_metadata = {
            **dict(self._artifact_metadata or {}),
            "class_taxonomy_included": True,
            "schema_slice": [*_SCHEMA_SLICE, "class"],
            "class_count": len(concept_inventory.entries),
            "concept_snapshot_digest": concept_inventory.source_digest,
            "concept_policy": concept_policy.to_dict(),
            "concept_primary_parent_rule": "label_casefold_then_id",
            "concept_semantic_artifact_digest": _digest(semantic_artifact) if use_prefixes else "",
            "concept_semantic_root_count": len(roots) if use_prefixes else 0,
            "concept_semantic_cut_point_count": len(set(semantic_prefixes).intersection(concepts) - roots) if use_prefixes else 0,
            "source_digest": source_digest,
            "entry_count": len(taxonomy.entries),
            "category_count": len(taxonomy.categories),
        }
        return taxonomy

    @staticmethod
    def _validate_artifact_headers(
        manifest: Mapping[str, Any],
        taxonomy: Mapping[str, Any],
        audit: Mapping[str, Any],
    ) -> None:
        catalog_versions = {
            _text(value.get("catalog_version"))
            for value in (manifest, taxonomy, audit)
        }
        schema_versions = {
            _text(value.get("schema_version"))
            for value in (manifest, taxonomy, audit)
        }
        if "" in catalog_versions or len(catalog_versions) != 1:
            raise ValueError("kqapro_schema_catalog_version_mismatch")
        if "" in schema_versions or len(schema_versions) != 1:
            raise ValueError("kqapro_schema_artifact_schema_version_mismatch")
        if audit.get("valid") is not True or audit.get("errors"):
            raise ValueError("kqapro_schema_artifact_audit_failed")

    @staticmethod
    def _safe_inventory(
        rows: Sequence[Mapping[str, Any]],
    ) -> Dict[str, Mapping[str, Any]]:
        output: Dict[str, Mapping[str, Any]] = {}
        for raw in rows:
            safe = {key: raw.get(key) for key in _SAFE_INVENTORY_KEYS}
            public_id = _text(safe.get("key"))
            if not public_id:
                raise ValueError("kqapro_schema_inventory_key_empty")
            if public_id in output:
                raise ValueError(f"kqapro_schema_inventory_duplicate:{public_id}")
            output[public_id] = safe
        return output

    @staticmethod
    def _assignments(
        rows: Sequence[Mapping[str, Any]],
    ) -> Dict[str, Mapping[str, Any]]:
        output: Dict[str, Mapping[str, Any]] = {}
        for row in rows:
            public_id = _text(row.get("relation"))
            if not public_id:
                raise ValueError("kqapro_schema_assignment_key_empty")
            if public_id in output:
                raise ValueError(f"kqapro_schema_assignment_duplicate:{public_id}")
            output[public_id] = {
                "role": _text(row.get("role")).lower(),
                "leaf_id": _text(row.get("leaf_id")),
                "category_ids": tuple(row.get("category_ids") or ()),
            }
        return output

    @staticmethod
    def _atomic_fallback_relation_sets(
        manifest: Mapping[str, Any],
    ) -> set[Tuple[str, Tuple[str, ...]]]:
        diagnostics = manifest.get("build_diagnostics")
        fallbacks = (
            diagnostics.get("atomic_fallbacks")
            if isinstance(diagnostics, Mapping)
            else ()
        ) or ()
        output: set[Tuple[str, Tuple[str, ...]]] = set()
        for item in fallbacks:
            if not isinstance(item, Mapping):
                continue
            role = _text(item.get("role")).lower()
            relations = _strings(item.get("relations") or ())
            if role and relations:
                output.add((role, relations))
        return output

    @staticmethod
    def _schema_entry(
        row: Mapping[str, Any], *, source_id: str = KQAPRO_SCHEMA_ARTIFACT_ID,
    ) -> SchemaEntry:
        public_id = _text(row.get("key"))
        role = _text(row.get("role")).lower()
        safe_source = {key: row.get(key) for key in _SAFE_INVENTORY_KEYS}
        aliases = _PRED_ALIASES.get(public_id, ())
        return SchemaEntry(
            public_id=public_id,
            capabilities=_entry_capabilities(public_id, role),
            label=_text(row.get("label")),
            description=_text(row.get("description")),
            aliases=aliases,
            domain_types=_strings(row.get("subject_concepts") or ()),
            range_types=_strings(row.get("object_concepts") or ()),
            value_types=_strings(row.get("value_types") or ()),
            units=_strings(row.get("units") or ()),
            unit_families=_unit_families(row.get("units") or ()),
            scope_kinds=_scope_kinds(role),
            directions=_directions(row.get("directions") or ()),
            source_id=source_id,
            source_digest=_digest({
                **safe_source, "aliases": aliases,
                "capability_mapping_version": KQAPRO_CAPABILITY_MAPPING_VERSION,
            }),
        )

    @staticmethod
    def _validate_assignment_paths(
        taxonomy: SchemaTaxonomy,
        assignments: Mapping[str, Mapping[str, Any]],
    ) -> None:
        """Verify every frozen assignment survives the deterministic adapter."""

        for public_id, assignment in assignments.items():
            entry = taxonomy.entry(public_id)
            if entry is None:
                raise ValueError(f"kqapro_schema_entry_unmapped:{public_id}")
            role = _text(assignment.get("role")).lower()
            if role != public_id.split(":", 1)[0]:
                raise ValueError(f"kqapro_schema_assignment_role_mismatch:{public_id}")
            source_path = tuple(
                _text(category_id)
                for category_id in (assignment.get("category_ids") or ())
                if _text(category_id)
            )
            leaf_id = _text(assignment.get("leaf_id"))
            if not source_path or not leaf_id or source_path[-1] != leaf_id:
                raise ValueError(
                    f"kqapro_schema_assignment_path_invalid:{public_id}"
                )
            for capability in entry.capabilities:
                path = taxonomy.path_for(public_id, capability)
                if not path:
                    raise ValueError(
                        f"kqapro_schema_capability_path_missing:{public_id}:{capability}"
                    )
                if role == "pred":
                    expected_path = (
                        source_path
                        if capability in _PRED_COMMON_CAPABILITIES
                        else (_PRED_INSTANCE_SELECTION_ROOT_ID,)
                    )
                    if path != expected_path:
                        raise ValueError(
                            "kqapro_schema_builtin_path_mismatch:"
                            f"{public_id}:{capability}"
                        )
                    continue

                if taxonomy.category(leaf_id) is not None:
                    # Normal frozen branches retain every category ID and the
                    # exact leaf assignment for all role capabilities.
                    if path != source_path:
                        raise ValueError(
                            "kqapro_schema_assignment_path_mismatch:"
                            f"{public_id}:{capability}"
                        )
                    continue

                # The only removed artifact nodes are singleton children of a
                # declared atomic fallback. Their parent ID is preserved and
                # their sorted public_id membership moves to one fixed page.
                preserved_path = source_path[:-1]
                if not preserved_path or tuple(path[:-1]) != preserved_path:
                    raise ValueError(
                        "kqapro_schema_atomic_path_mismatch:"
                        f"{public_id}:{capability}"
                    )
                parent = taxonomy.category(preserved_path[-1])
                page = taxonomy.category(path[-1])
                if (
                    parent is None
                    or page is None
                    or not page.is_page
                    or page.category_id not in parent.page_ids
                    or page.parent_id != parent.category_id
                    or public_id not in page.entry_ids
                ):
                    raise ValueError(
                        "kqapro_schema_atomic_page_mismatch:"
                        f"{public_id}:{capability}"
                    )


def _concept_inventory(concepts: Any, scope: SchemaScope) -> SchemaInventory:
    entries = []
    complete = isinstance(concepts, Mapping) and bool(concepts)
    for public_id, info in sorted(concepts.items() if isinstance(concepts, Mapping) else ()):
        if not isinstance(info, Mapping) or not _text(public_id):
            complete = False
            continue
        source = {
            "id": _text(public_id),
            "label": _text(info.get("name")),
            "parents": _strings(info.get("instanceOf") or ()),
        }
        entries.append(
            SchemaEntry(
                public_id=_text(public_id),
                label=source["label"],
                capabilities=("class_select",),
                scope_kinds=("catalog",),
                source_id="kqapro_concept_schema",
                source_digest=_digest(source),
            )
        )
    return SchemaInventory(
        scope=scope,
        entries=tuple(entries),
        bindings=tuple(
            SchemaBinding(
                entry_id=entry.public_id,
                capabilities=entry.capabilities,
                source_id=entry.source_id,
            )
            for entry in entries
        ),
        complete=complete,
        mode="frozen_concept_catalog",
        source_digest=_digest([entry.to_dict() for entry in entries]),
    )


def kqapro_schema_taxonomy(
    gfunc: Any, *, artifact_dir: Optional[Path | str] = None, retrieval: bool = False,
) -> SchemaTaxonomy:
    """Return one complete taxonomy per immutable graph/artifact snapshot.

    KQAProGraphFuncs owns a frozen KB; its lifetime identifies that snapshot.
    Repeated sets do not reload artifacts, hash concepts or rebuild categories.
    A new KB snapshot requires a new graph-functions instance.
    """

    artifact_path = Path(artifact_dir or KQAPRO_SCHEMA_ARTIFACT_DIR).resolve()
    key = (str(artifact_path), KQAPRO_CAPABILITY_MAPPING_VERSION)
    with _RUNTIME_PROVIDER_LOCK:
        cache = getattr(gfunc, "_schema_catalog_provider_v2_cache", None)
        if cache is None:
            cache = {}
            setattr(gfunc, "_schema_catalog_provider_v2_cache", cache)
        if key not in cache:
            provider = KQAProSchemaCatalogProviderV2(
                artifact_path, concepts=getattr(gfunc, "concepts", None),
            )
            if provider._concepts is None:
                raise ValueError("kqapro_concept_snapshot_missing")
            provider.taxonomy()
            cache[key] = provider
        taxonomy = cache[key].taxonomy()
        if not retrieval:
            return taxonomy
        physical_cache = getattr(gfunc, "_schema_retrieval_taxonomy_cache", None)
        if physical_cache is None:
            physical_cache = {}
            setattr(gfunc, "_schema_retrieval_taxonomy_cache", physical_cache)
        if key not in physical_cache:
            # Physical directions are public properties of the entire frozen
            # KB, independent of a question, current scope or teacher entity.
            physical: Dict[str, set[str]] = {}
            for fact in (getattr(gfunc, "_facts", {}) or {}).values():
                if fact.get("kind") == "relation":
                    identifier = _relation_key(fact.get("key"))
                    if identifier:
                        physical.setdefault(identifier, set()).update(_directions((fact.get("direction"),)))
            observations = tuple((identifier, tuple(sorted(directions)))
                                 for identifier, directions in sorted(physical.items()))
            physical_digest = _digest(observations)
            entries = []
            for entry in taxonomy.entries:
                directions = _strings((*entry.directions, *physical.get(entry.public_id, ())))
                entries.append(
                    replace(entry, directions=directions,
                            source_digest=_digest({"artifact": entry.source_digest, "physical_directions": physical_digest}))
                    if directions != entry.directions else entry
                )
            physical_cache[key] = replace(
                taxonomy, entries=tuple(entries),
                source_digest=_digest({"artifact": taxonomy.source_digest, "physical_directions": physical_digest}),
            )
        return physical_cache[key]


def kqapro_schema_inventory(
    gfunc: Any,
    *,
    scope: SchemaScope,
    member_ids: Iterable[Any] = (),
    member_ids_complete: bool = False,
    backend_expr: Mapping[str, Any] | None = None,
    retrieval: bool = False,
) -> SchemaInventory:
    """Read only schema on an explicit public scope, without executing it.

    Incomplete member prefixes remain additive evidence. A fact scope exposes
    only those facts' own predicates and qualifiers, never all facts belonging
    to their entity owners. The catalog scope contains real concept IDs; its
    taxonomy topology is intentionally independent of the attribute artifact.
    """

    if not isinstance(scope, SchemaScope):
        raise TypeError("kqapro_schema_scope_invalid")
    concepts = getattr(gfunc, "concepts", {}) or {}
    if scope.kind == "catalog":
        return _concept_inventory(concepts, scope)

    entities = getattr(gfunc, "entities", {}) or {}
    facts = getattr(gfunc, "_facts", {}) or {}
    canonical_id = getattr(gfunc, "canonical_id", _text)
    retrieval_scope = bool(
        scope.kind == "entity_set" and isinstance(backend_expr, Mapping)
        and backend_expr.get("op") == "snapshot" and backend_expr.get("kind") == "entity_set"
        and "retrieval_scope" in backend_expr
    )
    if retrieval_scope:
        member_ids = backend_expr.get("items") or ()
        member_ids_complete = True
    members = _strings(canonical_id(value) for value in member_ids)
    if scope.kind == "entity":
        if members and members != (_text(canonical_id(scope.id)),):
            raise ValueError("kqapro_schema_entity_scope_members_mismatch")
        members = (_text(canonical_id(scope.id)),)
        member_ids_complete = True
    if scope.kind not in {"entity", "entity_set", "fact_set"}:
        raise ValueError(f"kqapro_schema_scope_unsupported:{scope.kind}")

    complete = bool(member_ids_complete) and all(
        isinstance(getattr(gfunc, name, None), Mapping)
        for name in ("_facts", "_attribute_facts", "_relation_facts")
    )
    rows: list[Dict[str, Any]] = []

    def add(
        key: str,
        role: str,
        *,
        value_metadata: Iterable[Mapping[str, Any]] = (),
        direction: str = "",
    ) -> None:
        nonlocal complete
        raw_key = _text(key)
        if not raw_key:
            complete = False
            return
        public_id = (
            {"attr": _attribute_key, "qual": _qualifier_key, "rel": _relation_key}[role](raw_key)
            if role != "pred"
            else f"pred:{raw_key}"
        )
        # Emit schema facts, not a second per-key aggregation. SchemaInventory
        # is the only owner of canonical entry/binding union and deduplication.
        for metadata in tuple(value_metadata) or ({},):
            if not isinstance(metadata, Mapping):
                complete = False
                continue
            value_type = _text(metadata.get("type")).lower()
            unit = _text(metadata.get("unit"))
            rows.append(
                {
                    "key": public_id,
                    "label": _raw_key(public_id),
                    "role": role,
                    "value_types": (value_type,) if value_type else (),
                    "units": (unit,) if unit else (),
                    "directions": _directions((direction,)) if direction else (),
                }
            )

    def inspect_fact(fact_id: Any, *, include_qualifiers: bool) -> None:
        nonlocal complete
        fact = facts.get(_text(fact_id))
        inspect_fact_metadata(fact, include_qualifiers=include_qualifiers)

    def inspect_fact_metadata(fact: Any, *, include_qualifiers: bool) -> None:
        nonlocal complete
        if not isinstance(fact, Mapping):
            complete = False
            return
        kind = _text(fact.get("kind"))
        if kind == "relation":
            add(_text(fact.get("key")), "rel", direction=_text(fact.get("direction")))
        elif kind == "attribute":
            add(_text(fact.get("key")), "attr", value_metadata=(fact.get("value") or {},))
        else:
            complete = False
        if include_qualifiers:
            for key, values in sorted((fact.get("qualifiers") or {}).items()):
                add(_text(key), "qual", value_metadata=values or ())

    if scope.kind == "fact_set":
        for fact_id in members:
            inspect_fact(fact_id, include_qualifiers=True)
    else:
        # These are universal entity operations, not assertions that an
        # instance/value exists. They remain well-defined on a proven empty
        # entity set so Filter/NodeFeature can propagate that empty result.
        if complete and not members:
            add("name", "pred", value_metadata=({"type": "string"},))
            add("instance_of", "pred", value_metadata=({"type": "entity_reference"},))
        valid_members = []
        for member_id in members:
            if member_id not in entities and member_id not in concepts:
                complete = False
                continue
            valid_members.append(member_id)
            if retrieval_scope and callable(getattr(gfunc, "schema_facts_for_members", None)):
                continue
            add("name", "pred", value_metadata=({"type": "string"},))
            add("instance_of", "pred", value_metadata=({"type": "entity_reference"},))
            summary = getattr(gfunc, "schema_facts_for_member", None)
            if callable(summary):
                for fact in summary(member_id):
                    inspect_fact_metadata(fact, include_qualifiers=False)
                continue
            for fact_id in (getattr(gfunc, "_attribute_facts", {}) or {}).get(member_id, ()):
                inspect_fact(fact_id, include_qualifiers=False)
            for fact_id in (getattr(gfunc, "_relation_facts", {}) or {}).get(member_id, ()):
                inspect_fact(fact_id, include_qualifiers=False)
        if retrieval_scope and valid_members and callable(getattr(gfunc, "schema_facts_for_members", None)):
            add("name", "pred", value_metadata=({"type": "string"},))
            add("instance_of", "pred", value_metadata=({"type": "entity_reference"},))
            for fact in gfunc.schema_facts_for_members(valid_members):
                inspect_fact_metadata(fact, include_qualifiers=False)

    normalized_rows = tuple(sorted(rows, key=_canonical_json))
    representations = {}
    entry_rows, binding_rows = [], []
    for row in normalized_rows:
        # Local immutable-object reuse only: keep every occurrence, its order
        # and the full source digest. Canonical union stays in SchemaInventory.
        key = tuple(row.items())
        representation = representations.get(key)
        if representation is None:
            entry = KQAProSchemaCatalogProviderV2._schema_entry(
                row, source_id="kqapro_public_scope_schema",
            )
            row_bindings = tuple(
                SchemaBinding(
                    entry_id=entry.public_id,
                    capabilities=_scoped_capabilities(entry, scope.kind),
                    direction=direction,
                    value_types=entry.value_types,
                    unit_families=entry.unit_families,
                    source_id="kqapro_public_scope_schema",
                )
                for direction in (entry.directions or ("",))
            )
            representation = representations[key] = (entry, row_bindings)
        entry_rows.append(representation[0])
        binding_rows.extend(representation[1])
    entries, bindings = tuple(entry_rows), tuple(binding_rows)
    if complete and scope.kind in {"entity", "entity_set"} and callable(getattr(gfunc, "frozen_relation_inventory", None)):
        # A closed local snapshot can prove a known predicate absent. Keep
        # these directional proofs distinct from observed edges; the shared
        # navigator exposes them only through an explicit public root Expand.
        taxonomy = kqapro_schema_taxonomy(gfunc, retrieval=retrieval or retrieval_scope)
        observed = {(binding.entry_id, binding.direction) for binding in bindings}
        empty_entries, empty_bindings = [], []
        known = set(gfunc.frozen_relation_inventory())
        for entry_id in taxonomy.entry_ids_for("hop"):
            entry = taxonomy.entry(entry_id)
            if entry_id not in known or scope.kind not in entry.scope_kinds:
                continue
            for direction in entry.directions:
                if (entry_id, direction) not in observed:
                    empty_entries.append(entry)
                    empty_bindings.append(SchemaBinding(
                        entry_id=entry_id, capabilities=("hop",), direction=direction,
                        source_id="kqapro_complete_scope_absence", availability="empty"))
        entries += tuple(empty_entries)
        bindings += tuple(empty_bindings)
    return SchemaInventory(
        scope=scope,
        entries=entries,
        bindings=bindings,
        complete=complete,
        mode="complete_members" if complete else "partial_members_additive",
        source_digest=_digest(
            {"scope": scope.to_dict(), "members": members, "schema": normalized_rows,
             "empty_bindings": [binding.to_dict() for binding in bindings if binding.availability]}
        ),
    )


__all__ = [
    "KQAPRO_CAPABILITY_MAPPING_VERSION",
    "KQAPRO_SCHEMA_ARTIFACT_DIR",
    "KQAPRO_SCHEMA_ARTIFACT_ID",
    "KQAPRO_SCHEMA_PROVIDER_ID",
    "KQAProSchemaCatalogProviderV2",
    "kqapro_schema_inventory",
    "kqapro_schema_taxonomy",
]
