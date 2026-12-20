from __future__ import annotations

import re
import threading
import weakref
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set, Tuple

from tot.agent.backend_expr_semantics import freebase_predicate_capabilities
from tot.protocol.catalog import (
    CatalogEntry,
    CatalogSnapshot,
    CatalogView,
    SchemaBinding,
    SchemaEntry,
    SchemaInventory,
    SchemaNavigationPolicy,
    SchemaScope,
    SchemaTaxonomy,
    StaticCatalogProvider,
)
from tot.protocol.literals import is_catalog_field_datatype, is_literal_datatype


# These are intrinsic ResultRecord properties, not backend schema fields that
# a model can navigate or use as Filter/OrderBy keys.
_INTRINSIC_OBSERVATION_FIELDS = frozenset({"name", "node_type"})
from tot.protocol.profiles import BenchmarkProfile


_STATIC_CATALOG_CACHE: "weakref.WeakKeyDictionary[Any, Dict[Tuple[str, str], CatalogSnapshot]]" = (
    weakref.WeakKeyDictionary()
)
_STATIC_CATALOG_CACHE_LOCK = threading.Lock()
_FREEBASE_SCHEMA_INDEX_CACHE: "weakref.WeakKeyDictionary[Any, _FreebaseSchemaIndex]" = weakref.WeakKeyDictionary()
_FREEBASE_SCHEMA_TAXONOMY_CACHE: "weakref.WeakKeyDictionary[Any, SchemaTaxonomy]" = weakref.WeakKeyDictionary()


@dataclass(frozen=True)
class _FreebaseSchemaIndex:
    """Derived metadata of the already frozen canonical ontology entries."""

    entries: Tuple[SchemaEntry, ...]
    physical_entries_by_type: Mapping[str, Tuple[str, ...]]

    @cached_property
    def by_id(self) -> Mapping[str, SchemaEntry]:
        return MappingProxyType({entry.public_id: entry for entry in self.entries})

    @cached_property
    def source_digest(self) -> str:
        return _entry_source_digest({entry.public_id: entry.source_digest for entry in self.entries})

    @cached_property
    def declared_entries_by_type(self) -> Mapping[str, Tuple[str, ...]]:
        by_type: Dict[str, Set[str]] = {}
        for entry in self.entries:
            if entry.supports("class_select"):
                continue
            for type_id in (*entry.domain_types, *entry.range_types):
                by_type.setdefault(type_id, set()).add(entry.public_id)
        return MappingProxyType({key: tuple(sorted(values)) for key, values in by_type.items()})

    def lineage_candidates(self, lineage: Iterable[str], output_type: str) -> Tuple[SchemaEntry, ...]:
        # Only narrow the scan. Direction, capability and exact physical-type
        # checks remain in the inventory owner below, unchanged.
        identifiers = set(self.physical_entries_by_type.get(output_type, ()))
        for type_id in lineage:
            identifiers.update(self.declared_entries_by_type.get(type_id, ()))
        return tuple(self.by_id[key] for key in sorted(identifiers) if key in self.by_id)


class SchemaInventoryBackendError(RuntimeError):
    """A failed read without usable schema is not a successful empty menu."""

    def __init__(self, receipt: Mapping[str, Any]) -> None:
        self.reason = str(receipt.get("reason") or "schema_query_failed")
        self.query_digests = tuple(receipt.get("query_digests") or ())
        self.backend_expression_digest = str(receipt.get("backend_expression_digest") or "")
        super().__init__(
            "schema_inventory_backend_failed: " + self.reason
            + "; query_digests=" + ",".join(self.query_digests)
            + "; backend_expression_digest=" + self.backend_expression_digest
        )


def _text(value: Any) -> str:
    return str(value or "").strip()


def _raw_kqa_key(value: str) -> str:
    text = _text(value)
    return text.split(":", 1)[1] if ":" in text else text


def _entry_source_digest(value: Mapping[str, Any]) -> str:
    import hashlib
    import json

    raw = json.dumps(
        dict(value),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _freebase_category_path(public_id: str, kind: str) -> Tuple[str, ...]:
    parts = tuple(part for part in _text(public_id).split(".") if part)
    return (kind, *parts[:2])


def _kqapro_category_path(public_id: str, kind: str) -> Tuple[str, ...]:
    raw = _raw_kqa_key(public_id).casefold()
    head = raw.split(" ", 1)[0].split("-", 1)[0] if raw else ""
    return tuple(value for value in (kind, head) if value)


def _freebase_is_literal_type(value: str) -> bool:
    return is_catalog_field_datatype(value)


def _schema_backend_kind(gfunc: Any) -> str:
    """Dispatch schema providers by backend capabilities, never benchmark."""

    if callable(getattr(gfunc, "frozen_relation_inventory", None)) and hasattr(gfunc, "concepts"):
        return "kqapro"
    if all(hasattr(gfunc, name) for name in ("property_domain_map", "property_range_map", "roles")):
        return "freebase"
    raise ValueError(f"schema_backend_unsupported:{type(gfunc).__name__}")


def schema_taxonomy_for_backend(gfunc: Any, *, retrieval: bool = False) -> SchemaTaxonomy:
    """One schema entry point, with an explicit extension protocol for backends."""

    extension = getattr(gfunc, "schema_taxonomy", None)
    if callable(extension):
        result = extension()
    elif _schema_backend_kind(gfunc) == "freebase":
        result = freebase_schema_taxonomy(gfunc)
    else:
        from tot.agent.schema_catalog_provider_v2 import kqapro_schema_taxonomy

        result = kqapro_schema_taxonomy(gfunc, retrieval=retrieval)
    if not isinstance(result, SchemaTaxonomy):
        raise TypeError("schema_backend_taxonomy_invalid")
    return result


def public_class_choice_metadata(gfunc: Any, public_ids: Iterable[str]) -> Dict[str, dict]:
    """Project frozen type semantics for EVERY requested public candidate.

    No question, chosen ID, plan, instance values or usage counts participate.
    This is descriptive catalog metadata, not a field disclosure for a set.
    """
    from tot.protocol.identity import PUBLIC_CLASS_CHOICE_CONTRACT
    from tot.ontology.freebase_schema_taxonomy import (
        freebase_semantic_source, freebase_semantic_prefixes, freebase_semantic_subjects,
        load_freebase_schema_taxonomy_artifact, ontology_label,
    )

    taxonomy = schema_taxonomy_for_backend(gfunc)
    entries = [entry for identifier in sorted(set(public_ids))
               if (entry := taxonomy.entry(identifier)) is not None and entry.supports("class_select")]
    concepts = getattr(gfunc, "concepts", None)
    parents = getattr(gfunc, "type_parents", {}) or {}
    prefixes, contexts = {}, {}
    if not isinstance(concepts, Mapping):
        prefixes = freebase_semantic_prefixes(entries, parents, load_freebase_schema_taxonomy_artifact())
        contexts = {row["source_key"]: row["identity_text"] for row in
                    freebase_semantic_subjects(entries, parents, property_examples=0)}

    def label(identifier):
        entry = taxonomy.entry(identifier)
        if entry is not None and entry.label:
            return entry.label
        # Bare resource handles are not semantic descriptions.
        return "" if re.fullmatch(r"[mg]\.[A-Za-z0-9_]+|Q\d+", identifier) else ontology_label(identifier.rsplit(".", 1)[-1])

    result = {}
    for entry in entries:
        identifier = entry.public_id
        concept = (concepts.get(identifier) or {}) if isinstance(concepts, Mapping) else {}
        parent_ids = concept.get("instanceOf", ()) if isinstance(concepts, Mapping) else parents.get(identifier, ())
        source = "" if isinstance(concepts, Mapping) else freebase_semantic_source(entry)
        context = "" if not source or re.fullmatch(r"[mg]\.[A-Za-z0-9_]+", source) else contexts.get(source, "")
        description = str(concept.get("description") or entry.description or "")
        if description.startswith("KB types:"):
            description = ""  # Already displayed as types; not a native definition.
        relations = []
        properties = sorted((getattr(gfunc, "properties_by_domain", {}) or {}).get(identifier, ()))
        for key in properties[:3]:
            prop = taxonomy.entry(key)
            if prop is not None:
                relations.append({"id": key, "label": prop.label or ontology_label(key.rsplit(".", 1)[-1]),
                                  "domain_labels": [label(value) for value in prop.domain_types if label(value)],
                                  "range_labels": [label(value) for value in prop.range_types if label(value)]})
        result[identifier] = {
            "contract": PUBLIC_CLASS_CHOICE_CONTRACT, "public_id": identifier,
            "source_digest": entry.source_digest, "ontology_context": context,
            "catalog_path": [part.label for part in prefixes.get(source, ())],
            "description": " ".join(description.split())[:240],
            "parents": [{"id": value, "label": label(value)} for value in sorted(set(parent_ids))[:4] if label(value)],
            "relation_constraints": relations,
        }
    return result


def schema_inventory_for_backend(
    gfunc: Any,
    *,
    scope: SchemaScope,
    member_ids: Iterable[Any] = (),
    member_ids_complete: bool = False,
    backend_expr: Mapping[str, Any] | None = None,
    retrieval: bool = False,
) -> SchemaInventory:
    """Route scope inventories without materializing backend expressions."""

    extension = getattr(gfunc, "schema_inventory", None)
    if callable(extension):
        result = extension(
            scope=scope, member_ids=member_ids,
            member_ids_complete=member_ids_complete, backend_expr=backend_expr,
        )
    elif _schema_backend_kind(gfunc) == "freebase":
        result = freebase_schema_inventory(
            gfunc, scope=scope, member_ids=member_ids,
            member_ids_complete=member_ids_complete, backend_expr=backend_expr,
        )
    else:
        from tot.agent.schema_catalog_provider_v2 import kqapro_schema_inventory

        retrieval_input = (
            {"backend_expr": backend_expr}
            if scope.kind == "entity_set" and isinstance(backend_expr, Mapping)
            and backend_expr.get("op") == "snapshot" and "retrieval_scope" in backend_expr else {}
        )
        result = kqapro_schema_inventory(
            gfunc, scope=scope, member_ids=member_ids,
            member_ids_complete=member_ids_complete,
            **retrieval_input,
            **({"retrieval": True} if retrieval else {}),
        )
    if not isinstance(result, SchemaInventory) or result.scope != scope:
        raise TypeError("schema_backend_inventory_invalid")
    return result


def freebase_schema_entries(gfunc: Any) -> Tuple[SchemaEntry, ...]:
    """Read the loaded ontology, without reading graph values or choosing pages.

    Unlike the legacy catalog, enumeration properties use the shared literal
    type owner instead of preserving their old relation-menu placement. A
    physical predicate with additional observed capabilities is merged by
    ``SchemaInventory`` rather than represented by a second kind-specific ID.
    """

    return _freebase_schema_index(gfunc).entries


def _freebase_schema_index(gfunc: Any) -> _FreebaseSchemaIndex:
    try:
        with _STATIC_CATALOG_CACHE_LOCK:
            cached = _FREEBASE_SCHEMA_INDEX_CACHE.get(gfunc)
        if cached is not None:
            return cached
    except TypeError:
        pass
    domains: Mapping[str, str] = getattr(gfunc, "property_domain_map", {}) or {}
    ranges: Mapping[str, str] = getattr(gfunc, "property_range_map", {}) or {}
    parents: Mapping[str, Iterable[str]] = getattr(gfunc, "type_parents", {}) or {}
    reverse: Mapping[str, str] = getattr(gfunc, "reverse_map", {}) or {}
    declarations = getattr(gfunc, "property_declarations", {}) or {}
    occurrences = getattr(gfunc, "physical_type_occurrences", {}) or {}
    identities = getattr(gfunc, "identity_declarations", {}) or {}
    properties = set(domains) | set(ranges) | set(getattr(gfunc, "roles", ()) or ())
    properties.update(reverse)
    properties.update(reverse.values())
    properties.update(declarations)
    entries: List[SchemaEntry] = []
    classes = set(parents)
    classes.update(identity.public_id for identity in identities.values() if "type.type" in identity.types)
    for ancestors in parents.values():
        classes.update((ancestors,) if isinstance(ancestors, str) else ancestors or ())
    known_types = classes | set(domains.values()) | set(ranges.values())
    known_types.update(value for declaration in declarations.values()
                       for value in (*declaration.domain_types, *declaration.range_types))
    identity_paths = {}
    for identity in identities.values():
        native_keys = tuple(sorted({key[1:].replace("/", ".") for key in identity.ontology_keys
                                    if key[1:].replace("/", ".") in known_types}))
        source = (identity.public_id if not re.fullmatch(r"[mg]\.[A-Za-z0-9_]+", identity.public_id) else
                  native_keys[0] if len(native_keys) == 1 else identity.public_id)
        identity_paths[identity.public_id] = (source, native_keys)
    for public_id in sorted({_text(value) for value in properties if _text(value)}):
        domain = _text(domains.get(public_id))
        range_id = _text(ranges.get(public_id))
        declaration = declarations.get(public_id)
        domain_types = declaration.domain_types if declaration is not None else ((domain,) if domain else ())
        range_types = declaration.range_types if declaration is not None else ((range_id,) if range_id else ())
        literal_types = tuple(value for value in range_types if is_literal_datatype(value))
        resource_types = tuple(value for value in range_types if not is_literal_datatype(value))
        occurrence = occurrences.get(public_id)
        if occurrence is not None:
            # RDF observations provide schema evidence, not replacement
            # declarations or scalar execution-map entries.
            classes.update(occurrence.subject_types)
            classes.update(occurrence.object_types)
        classes.update(domain_types)
        classes.update(resource_types)
        if declaration is None:
            capabilities = freebase_predicate_capabilities(literal=is_literal_datatype(range_id))
        else:
            # Unknown range is a candidate upper bound, not an assertion that
            # it stores entities or numeric literals. Typed authorization still
            # requires publicly known types. Mixed predicates remain one entry.
            kinds = ([True] if literal_types else []) + ([False] if resource_types else [])
            if not range_types:
                kinds = [True, False]
            capabilities = tuple(sorted({capability for literal in kinds
                                         for capability in freebase_predicate_capabilities(literal=literal)}))
        if occurrence is not None:
            observed_kinds = ([True] if occurrence.literal_datatypes else []) + ([False] if occurrence.resource_objects else [])
            capabilities = tuple(sorted(set(capabilities) | {
                capability for literal in observed_kinds
                for capability in freebase_predicate_capabilities(literal=literal)
            }))
            # Preserve declared datatype vocabulary where it exists. Otherwise
            # expose only actual RDF datatype IRIs, never infer from lexemes.
            if not literal_types:
                literal_types = occurrence.literal_datatypes
        # The public display shorthand resolves to the same ontology object;
        # it is not a second entry or a runtime authorization exception.
        aliases = ("name", "fb:type.object.name", "ns:type.object.name") if public_id == "type.object.name" else ()
        if declaration is not None:
            aliases = tuple(sorted(set(aliases) | set(declaration.aliases)))
        entries.append(
            SchemaEntry(
                public_id=public_id,
                capabilities=capabilities,
                label=declaration.label if declaration is not None else "",
                description=declaration.description if declaration is not None else "",
                semantic_source_id=(identity_paths[public_id][0] if public_id in identity_paths else
                                    identity_paths[domain_types[0]][0]
                                    if len(domain_types) == 1 and domain_types[0] in identity_paths else ""),
                aliases=aliases,
                domain_types=domain_types,
                range_types=range_types,
                value_types=literal_types,
                scope_kinds=("entity", "entity_set"),
                directions=("forward", "reverse") if "hop" in capabilities else ("forward",),
                source_id="freebase_public_ontology",
                source_digest=_entry_source_digest(
                    {
                        "public_id": public_id,
                        "domain": domain,
                        "range": range_id,
                        "inverse": _text(reverse.get(public_id)),
                        "aliases": aliases,
                        "capabilities": capabilities,
                        **({
                            "declared_domains": domain_types, "declared_ranges": range_types,
                            "declared_reverse": declaration.reverse_properties,
                            **({"label": declaration.label} if declaration.label else {}),
                            **({"description": declaration.description} if declaration.description else {}),
                        } if declaration is not None else {}),
                        **({
                            "observed_subject_types": occurrence.subject_types,
                            "observed_object_types": occurrence.object_types,
                            "observed_literal_datatypes": occurrence.literal_datatypes,
                            "observed_resource_objects": occurrence.resource_objects,
                            "physical_type_source_digest": gfunc.physical_type_source.source_digest,
                        } if occurrence is not None else {}),
                    }
                ),
            )
        )
    for class_id in sorted({_text(value) for value in classes if _text(value)}):
        if is_literal_datatype(class_id):
            continue
        ancestors = parents.get(class_id) or ()
        if isinstance(ancestors, str):
            ancestors = (ancestors,)
        entries.append(
            SchemaEntry(
                public_id=class_id,
                capabilities=("class_select",),
                scope_kinds=("catalog", "entity", "entity_set"),
                source_id="freebase_public_ontology",
                source_digest=_entry_source_digest(
                    {"class": class_id, "parents": sorted(set(ancestors))}
                ),
            )
        )
    identity_source = getattr(gfunc, "identity_source", None)
    for identity in identities.values():
        # External authority/Wikipedia keys are native metadata but not
        # ontology paths. Bind only keys naming a known schema type.
        semantic_source, native_keys = identity_paths[identity.public_id]
        description = "KB types: " + ", ".join(identity.types)
        if native_keys:
            description += "; ontology keys: " + ", ".join(native_keys)
        if identity.public_id in declarations:
            # A resource can itself be both a type and a property. Its one
            # native public description is authoritative for every role.
            description = declarations[identity.public_id].description
        entries.append(SchemaEntry(
            identity.public_id, ("identity_select",), label=identity.label, aliases=identity.aliases,
            description=description, semantic_source_id=semantic_source,
            value_types=("entity_reference",), scope_kinds=("catalog",),
            source_id=identity_source.source_id, source_digest=identity_source.source_digest,
        ))
    # Canonicalization is deliberately delegated to the protocol owner. The
    # ontology itself can describe the same ID through several metadata tables.
    physical_entries_by_type: Dict[str, Set[str]] = {}
    for identifier, occurrence in occurrences.items():
        for type_id in (*occurrence.subject_types, *occurrence.object_types):
            physical_entries_by_type.setdefault(type_id, set()).add(identifier)
    result = _FreebaseSchemaIndex(SchemaInventory(
        scope=SchemaScope(kind="catalog", id="schema"),
        entries=tuple(entries),
        bindings=(),
        complete=False,
        mode="ontology_definitions",
    ).entries, MappingProxyType({key: tuple(sorted(values))
                               for key, values in physical_entries_by_type.items()}))
    try:
        with _STATIC_CATALOG_CACHE_LOCK:
            _FREEBASE_SCHEMA_INDEX_CACHE[gfunc] = result
    except TypeError:
        pass
    return result


def freebase_navigation_parents(gfunc: Any) -> Dict[str, Sequence[str]]:
    """Return the semantic ancestry used to build the public Freebase catalog."""
    parents = getattr(gfunc, "type_parents", {}) or {}
    # Native instance types are public semantic ancestry for identity
    # navigation only. Reuse the existing unique-ancestor/ambiguity policy;
    # never choose the first type, mutate the execution ontology, or place
    # every multi-typed identity under the unrelated metaclass type.type.
    parents = dict(parents)
    for identity in (getattr(gfunc, "identity_declarations", {}) or {}).values():
        if re.fullmatch(r"[mg]\.[A-Za-z0-9_]+", identity.public_id) and "type.type" not in identity.types:
            parents[identity.public_id] = tuple(sorted(set(parents.get(identity.public_id, ())) | set(identity.types)))
    return parents


def freebase_schema_taxonomy(gfunc: Any) -> SchemaTaxonomy:
    """One immutable ontology tree per backend instance, shared by all sets."""

    from tot.ontology.schema_taxonomy import build_schema_taxonomy
    from tot.ontology.freebase_schema_taxonomy import (
        freebase_schema_paths,
        freebase_semantic_prefixes,
        freebase_semantic_source,
        load_freebase_schema_taxonomy_artifact,
    )

    try:
        with _STATIC_CATALOG_CACHE_LOCK:
            cached = _FREEBASE_SCHEMA_TAXONOMY_CACHE.get(gfunc)
        if cached is not None:
            return cached
    except TypeError:
        pass
    entries = freebase_schema_entries(gfunc)
    parents = freebase_navigation_parents(gfunc)
    artifact = load_freebase_schema_taxonomy_artifact()
    prefixes = freebase_semantic_prefixes(entries, parents, artifact)
    paths = freebase_schema_paths(entries, parents, prefixes=prefixes)
    result = build_schema_taxonomy(
        entries,
        paths=paths,
        provider_id=artifact["provider_id"],
        namespace="fb",
        policy=SchemaNavigationPolicy(**artifact["navigation_policy"]),
        max_pages_per_leaf=artifact["max_pages_per_leaf"],
        required_semantic_prefix_levels={
            entry.public_id: len(prefixes[freebase_semantic_source(entry)]) for entry in entries
        },
        source_digest=_entry_source_digest({
            "ontology_entries": {entry.public_id: entry.source_digest for entry in entries},
            "semantic_artifact": artifact,
        }),
    )
    try:
        with _STATIC_CATALOG_CACHE_LOCK:
            _FREEBASE_SCHEMA_TAXONOMY_CACHE[gfunc] = result
    except TypeError:
        pass
    return result


def _freebase_inventory_query_scope(
    gfunc: Any, backend_expr: Mapping[str, Any] | None,
    member_ids: Iterable[Any], member_ids_complete: bool,
) -> Tuple[Dict[str, Any] | None, bool]:
    """Choose complete IDs, unknown full expression, or additive sample IDs.

    This selection is shared by both public catalog adapters; the backend
    remains the sole compiler/query owner and independently rejects known
    output types and incomplete expressions.
    """
    ids = sorted({_text(value) for value in member_ids if _text(value)})
    if member_ids_complete:
        return {"op": "ids", "ids": ids}, True
    infer_type = getattr(gfunc, "_backend_expr_output_type", None)
    if isinstance(backend_expr, Mapping) and callable(infer_type):
        if not infer_type(dict(backend_expr)):
            return dict(backend_expr), True
    return ({"op": "ids", "ids": ids} if ids else None), False


def freebase_schema_inventory(
    gfunc: Any,
    *,
    scope: SchemaScope,
    member_ids: Iterable[Any] = (),
    member_ids_complete: bool = False,
    backend_expr: Mapping[str, Any] | None = None,
) -> SchemaInventory:
    """Project ontology candidates and schema-only observations onto a scope.

    Type lineage is a candidate projection, not proof that a field is absent.
    Explicit member IDs use the backend's bounded directional schema query.
    Complete expressions are queried only when structural output type is
    unknown and complete members are unavailable. A query on a sample only
    adds positive observations; it cannot exclude missing fields.
    """

    if scope.kind not in {"catalog", "entity", "entity_set"}:
        raise ValueError(f"freebase_schema_scope_unsupported:{scope.kind}")
    index = _freebase_schema_index(gfunc)
    static_entries, static_by_id, source_digest = index.entries, index.by_id, index.source_digest
    if scope.kind == "catalog":
        catalog_capabilities = {"classes": "class_select", "identities": "identity_select"}
        if scope.id not in catalog_capabilities:
            raise ValueError(f"freebase_schema_catalog_unsupported:{scope.id}")
        capability = catalog_capabilities[scope.id]
        class_entries = tuple(
            entry for entry in static_entries if entry.supports(capability)
        )
        return SchemaInventory(
            scope=scope,
            entries=class_entries,
            bindings=tuple(
                SchemaBinding(
                    entry_id=entry.public_id,
                    capabilities=(capability,),
                    value_types=("entity_reference",) if capability == "identity_select" else (),
                    source_id="freebase_public_ontology",
                )
                for entry in class_entries
            ),
            complete=True,
            mode="ontology_class_catalog",
            source_digest=source_digest,
        )

    entries: List[SchemaEntry] = []
    bindings: List[SchemaBinding] = []
    modes: List[str] = []
    # These backend helpers are structural metadata operations, not SPARQL.
    infer_type = getattr(gfunc, "_backend_expr_output_type", None)
    lineage_fn = getattr(gfunc, "_schema_type_lineage", None)
    output_type = (
        infer_type(dict(backend_expr))
        if callable(infer_type) and isinstance(backend_expr, Mapping)
        else None
    )
    lineage = set(
        lineage_fn(output_type)
        if output_type and callable(lineage_fn)
        else (output_type,)
        if output_type
        else ()
    )
    occurrences = getattr(gfunc, "physical_type_occurrences", {}) or {}
    physical_type_source = getattr(gfunc, "physical_type_source", None)
    offline_class_complete = bool(
        physical_type_source is not None and lineage
        and isinstance(backend_expr, Mapping) and backend_expr.get("op") == "class"
    )
    if lineage:
        modes.append("type_lineage_candidates")
        if physical_type_source is not None:
            modes.append("frozen_type_capability_upper_bound")
        for entry in index.lineage_candidates(lineage, output_type):
            if entry.supports("class_select"):
                continue
            occurrence = occurrences.get(entry.public_id)
            # Declared domains/ranges are inherited applicability. Physical
            # occurrences attest only their exact stored RDF type: sharing a
            # broad parent does not make a person's field a city's field.
            # ClassSet(T) selects stored type T, which the complete index
            # already covers directly, including its inherited declarations.
            forward = bool(lineage.intersection(entry.domain_types)) or bool(
                occurrence and output_type in occurrence.subject_types
            )
            backward = entry.supports("hop") and bool(
                lineage.intersection(entry.range_types)
                or (occurrence and output_type in occurrence.object_types)
            )
            if not (forward or backward):
                continue
            entries.append(entry)
            directions = (("forward",) if forward else ()) + (
                ("reverse",) if backward else ()
            )
            for direction in directions:
                bindings.append(
                    SchemaBinding(
                        entry_id=entry.public_id,
                        capabilities=(
                            entry.capabilities if direction == "forward" else ("hop",)
                        ),
                        direction=direction,
                        value_types=entry.value_types if direction == "forward" else (),
                        source_id="freebase_frozen_type_capabilities" if occurrence is not None else "freebase_type_lineage_candidates",
                    )
                )

    ids = tuple(sorted({_text(value) for value in member_ids if _text(value)}))
    if scope.kind == "entity" and not ids:
        ids = (scope.id,)
        member_ids_complete = True
    if scope.kind == "entity" and ids != (scope.id,):
        raise ValueError("freebase_schema_entity_scope_members_mismatch")
    if member_ids_complete and not ids:
        # An empty denotation does not erase its declared output type. Keep
        # schema candidates already derived from that type (including reverse
        # directions); no member/value query or gold hint is needed. Without
        # a declared schema the lists remain empty, as before.
        return SchemaInventory(
            scope=scope,
            entries=tuple(entries),
            bindings=tuple(bindings),
            complete=True,
            mode="+".join([*modes, "complete_empty_members"]),
            source_digest=source_digest,
        )

    def observe(
        public_id: Any, capabilities: Tuple[str, ...], source: str,
        *, direction: str, value_types: Tuple[str, ...] = (),
    ) -> None:
        identifier = _text(public_id)
        if not identifier or identifier in _INTRINSIC_OBSERVATION_FIELDS:
            return
        static = static_by_id.get(identifier)
        # Known fields keep the canonical ontology's datatype vocabulary. The
        # backend retains physical XSD datatype observations in query metadata;
        # inventing another datatype conversion owner here would be incorrect.
        literal_types = ()
        if "filter" in capabilities:
            literal_types = static.value_types if static is not None and static.value_types else value_types
        if static is not None:
            entries.append(static)
        entries.append(
            SchemaEntry(
                public_id=identifier,
                capabilities=capabilities,
                value_types=literal_types,
                scope_kinds=("entity", "entity_set"),
                directions=(direction,),
                source_id=source,
                source_digest=_entry_source_digest(
                    {"id": identifier, "capabilities": capabilities, "source": source}
                ),
            )
        )
        bindings.append(
            SchemaBinding(
                entry_id=identifier,
                capabilities=capabilities,
                direction=direction,
                value_types=literal_types,
                source_id=source,
            )
        )

    aggregate_fn = getattr(gfunc, "catalog_inventory_for_backend_expr", None)
    complete = offline_class_complete
    if offline_class_complete and not member_ids_complete:
        # The frozen index covers this explicit class. An additive preview
        # query cannot improve its coverage and must not downgrade it when
        # the preview is incomplete. Complete member inventories retain their
        # existing exact-scope path (including the empty-set case).
        catalog_expr, query_scope_complete = None, False
    else:
        catalog_expr, query_scope_complete = _freebase_inventory_query_scope(
            gfunc, backend_expr, ids, member_ids_complete,
        )
    full_expression = catalog_expr is not None and not member_ids_complete and query_scope_complete
    if catalog_expr is not None and callable(aggregate_fn):
        try:
            aggregate = aggregate_fn(catalog_expr)
        except Exception as exc:
            aggregate = {"status": "failed", "reason": str(exc)}
        status = (
            _text(aggregate.get("status"))
            if isinstance(aggregate, Mapping)
            else "failed"
        )
        if isinstance(aggregate, Mapping) and aggregate.get("limited", False):
            status = "limited"
        raw_bindings = aggregate.get("bindings") if isinstance(aggregate, Mapping) else None
        if isinstance(raw_bindings, (tuple, list)):
            complete = bool(query_scope_complete and aggregate.get("complete") and status in {"ok", "empty"})
            for binding in raw_bindings:
                if not isinstance(binding, Mapping):
                    complete = False
                    continue
                direction = _text(binding.get("direction"))
                capabilities = tuple(binding.get("capabilities") or ())
                if direction not in {"forward", "reverse"} or not capabilities:
                    complete = False
                    continue
                observe(
                    binding.get("entry_id"), capabilities,
                    "freebase_backend_expr_schema" if full_expression else "freebase_member_schema",
                    direction=direction, value_types=tuple(binding.get("value_types") or ()),
                )
        elif status != "failed":
            status = "unsupported"
        if status == "failed" and not bindings:
            raise SchemaInventoryBackendError(
                aggregate if isinstance(aggregate, Mapping) else {"reason": "schema_inventory_response_invalid"}
            )
        if complete:
            modes.append("backend_expr_exact_inventory" if full_expression else "complete_members_directional")
        elif full_expression:
            modes.append("backend_expr_schema_" + (status if status not in {"ok", "empty"} else "incomplete"))
        elif status in {"ok", "empty"}:
            modes.append("partial_members_additive")
        else:
            modes.append("member_schema_" + (status or "failed"))
    elif catalog_expr is not None:
        modes.append("backend_expr_schema_unsupported" if full_expression else "member_schema_unsupported")
    return SchemaInventory(
        scope=scope,
        entries=tuple(entries),
        bindings=tuple(bindings),
        complete=complete,
        mode="+".join(dict.fromkeys(modes)) or "schema_inventory_unavailable",
        source_digest=source_digest,
    )


def freebase_catalog_snapshot(
    gfunc: Any,
    profile: BenchmarkProfile,
) -> CatalogSnapshot:
    """Project the loaded public Freebase ontology into the shared contract."""

    domains: Mapping[str, str] = getattr(gfunc, "property_domain_map", {}) or {}
    ranges: Mapping[str, str] = getattr(gfunc, "property_range_map", {}) or {}
    roles: Set[str] = set(getattr(gfunc, "roles", set()) or set())
    properties = sorted(set(domains) | set(ranges) | roles)
    entries: List[CatalogEntry] = []
    class_ids: Set[str] = set()
    for prop in properties:
        domain = _text(domains.get(prop))
        range_id = _text(ranges.get(prop))
        if domain:
            class_ids.add(domain)
        if range_id and not _freebase_is_literal_type(range_id):
            class_ids.add(range_id)
        kind = "field" if _freebase_is_literal_type(range_id) else "relation"
        source_payload = {
            "property": prop,
            "domain": domain,
            "range": range_id,
            "kind": kind,
        }
        entries.append(
            CatalogEntry(
                public_id=prop,
                kind=kind,
                domains=(domain,) if domain else (),
                ranges=(range_id,) if range_id else (),
                applicable_set_kinds=("entity_set", "fact_set") if kind == "field" else ("entity_set",),
                datatype_or_range=range_id,
                stable_category_path=_freebase_category_path(prop, kind),
                source_id="freebase_public_ontology",
                source_digest=_entry_source_digest(source_payload),
            )
        )
    entries.extend(
        CatalogEntry(
            public_id=class_id,
            kind="class",
            applicable_set_kinds=("entity_set",),
            stable_category_path=("class", *tuple(class_id.split(".")[:2])),
            source_id="freebase_public_ontology",
            source_digest=_entry_source_digest({"class": class_id}),
        )
        for class_id in sorted(class_ids)
    )
    return StaticCatalogProvider(
        provider_id="freebase_public_ontology_v1",
        profile_key=profile.key,
        entries=entries,
        source_ids=("fb_roles", "fb_types", "reverse_properties"),
    ).snapshot()


def kqapro_catalog_snapshot(
    gfunc: Any,
    profile: BenchmarkProfile,
) -> CatalogSnapshot:
    """Project the frozen KQA Pro KB schema, never an episode result."""

    inventory_fn = getattr(gfunc, "frozen_relation_inventory", None)
    if not callable(inventory_fn):
        raise ValueError("kqapro_catalog_inventory_unavailable")
    key_types: Mapping[str, str] = getattr(gfunc, "_key_types", {}) or {}
    entries: List[CatalogEntry] = []
    for public_id in sorted({_text(value) for value in inventory_fn() if _text(value)}):
        if public_id.startswith("attr:") or public_id == "pred:name":
            kind = "field"
            set_kinds = ("entity_set", "fact_set")
        elif public_id.startswith("qual:"):
            kind = "qualifier"
            set_kinds = ("fact_set",)
        else:
            kind = "relation"
            set_kinds = ("entity_set",)
        entries.append(
            CatalogEntry(
                public_id=public_id,
                kind=kind,
                applicable_set_kinds=set_kinds,
                datatype_or_range=_text(key_types.get(_raw_kqa_key(public_id))),
                stable_category_path=_kqapro_category_path(public_id, kind),
                source_id="kqapro_frozen_kb_schema",
                source_digest=_entry_source_digest(
                    {
                        "public_id": public_id,
                        "kind": kind,
                        "datatype": _text(
                            key_types.get(_raw_kqa_key(public_id))
                        ),
                    }
                ),
            )
        )
    concepts: Mapping[str, Mapping[str, Any]] = getattr(gfunc, "concepts", {}) or {}
    for concept_id in sorted(concepts):
        info = concepts.get(concept_id) or {}
        name = _text(info.get("name"))
        entries.append(
            CatalogEntry(
                public_id=concept_id,
                kind="class",
                applicable_set_kinds=("entity_set",),
                stable_category_path=("class",),
                aliases=(name,) if name else (),
                source_id="kqapro_frozen_kb_schema",
                source_digest=_entry_source_digest(
                    {"class": concept_id, "name": name}
                ),
            )
        )
    return StaticCatalogProvider(
        provider_id="kqapro_frozen_kb_schema_v1",
        profile_key=profile.key,
        entries=entries,
        source_ids=("kqapro_kb_schema",),
    ).snapshot()


def backend_catalog_snapshot(
    *,
    backend: str,
    gfunc: Any,
    profile: BenchmarkProfile,
) -> CatalogSnapshot:
    normalized = _text(backend).lower().replace("-", "_")
    cache_key = (normalized, profile.key)
    try:
        with _STATIC_CATALOG_CACHE_LOCK:
            backend_cache = _STATIC_CATALOG_CACHE.get(gfunc)
            cached = backend_cache.get(cache_key) if backend_cache else None
        if cached is not None:
            return cached
    except (TypeError, AttributeError):
        # Some test doubles or extension objects cannot be weak-referenced.
        backend_cache = None

    if normalized == "freebase_sparql":
        snapshot = freebase_catalog_snapshot(gfunc, profile)
    elif normalized == "kqapro":
        snapshot = kqapro_catalog_snapshot(gfunc, profile)
    else:
        raise ValueError(f"catalog_backend_unsupported:{backend}")

    try:
        with _STATIC_CATALOG_CACHE_LOCK:
            backend_cache = _STATIC_CATALOG_CACHE.setdefault(gfunc, {})
            backend_cache[cache_key] = snapshot
    except (TypeError, AttributeError):
        pass
    return snapshot


def _static_entry_by_id(
    snapshot: CatalogSnapshot,
    public_id: str,
    preferred_kind: str,
) -> CatalogEntry | None:
    exact = snapshot.entry(preferred_kind, public_id)
    if exact is not None:
        return exact
    return snapshot.entry_by_public_id(public_id)


def _dynamic_entry(public_id: str, kind: str, source_id: str) -> CatalogEntry:
    category_path = (
        _freebase_category_path(public_id, kind)
        if source_id.startswith("freebase")
        else _kqapro_category_path(public_id, kind)
    )
    return CatalogEntry(
        public_id=public_id,
        kind=kind,
        applicable_set_kinds=("fact_set",)
        if kind == "qualifier"
        else ("entity_set", "fact_set")
        if kind == "field"
        else ("entity_set",),
        stable_category_path=category_path,
        source_id=source_id,
        source_digest=_entry_source_digest(
            {"public_id": public_id, "kind": kind, "source": source_id}
        ),
    )


def scoped_backend_catalog_view(
    *,
    backend: str,
    gfunc: Any,
    profile: BenchmarkProfile,
    set_id: str,
    member_ids: Iterable[Any] = (),
    member_ids_complete: bool = False,
    backend_expr: Mapping[str, Any] | None = None,
    static_snapshot: CatalogSnapshot | None = None,
    set_kind: str = "entity_set",
    set_types: Iterable[Any] = (),
) -> CatalogView:
    """Return deterministic schema observed from public ontology and members.

    This adapter may query the backend to produce a future public catalog
    observation. Authorization never calls it and cannot see undisclosed
    entries.
    """

    normalized_backend = _text(backend).lower().replace("-", "_")
    snapshot = static_snapshot or backend_catalog_snapshot(
        backend=normalized_backend,
        gfunc=gfunc,
        profile=profile,
    )
    if snapshot.profile_key != profile.key:
        raise ValueError(
            f"catalog_profile_mismatch:{snapshot.profile_key}:{profile.key}"
        )

    by_key: Dict[Tuple[str, str], CatalogEntry] = {}
    effective_types = {_text(value) for value in set_types if _text(value)}
    if normalized_backend == "freebase_sparql" and not effective_types:
        get_type = getattr(gfunc, "get_type", None)
        if callable(get_type):
            for member_id in sorted({_text(value) for value in member_ids if _text(value)}):
                try:
                    raw_types = get_type(member_id) or ()
                except Exception:
                    raw_types = ()
                if isinstance(raw_types, str):
                    raw_types = (raw_types,)
                effective_types.update(_text(value) for value in raw_types if _text(value))

    for entry in snapshot.entries_for_set_schema(
        set_kind=set_kind,
        set_types=effective_types,
        entry_kinds=(
            ("relation", "field", "qualifier", "class")
            if normalized_backend == "kqapro"
            else ("relation", "field")
        ),
    ):
        if entry.public_id in _INTRINSIC_OBSERVATION_FIELDS:
            continue
        if (
            normalized_backend == "freebase_sparql"
            and entry.domains
            and not effective_types
        ):
            continue
        by_key.setdefault(entry.key, entry)

    def add(
        public_id: Any,
        kind: str,
        source_id: str,
        *,
        authoritative_kind: bool = False,
    ) -> None:
        identifier = _text(public_id)
        if not identifier:
            return
        if identifier in _INTRINSIC_OBSERVATION_FIELDS:
            return
        if authoritative_kind:
            for key in tuple(by_key):
                if key[1] == identifier:
                    by_key.pop(key, None)
        entry = _static_entry_by_id(snapshot, identifier, kind)
        if entry is None or entry.kind != kind:
            entry = _dynamic_entry(identifier, kind, source_id)
        by_key.setdefault(entry.key, entry)

    inventory_fn = (
        getattr(gfunc, "relation_surface_inventory_for_backend_expr", None)
        or getattr(gfunc, "relation_inventory_for_backend_expr", None)
    )
    if isinstance(backend_expr, Mapping) and callable(inventory_fn):
        try:
            inventory = inventory_fn(dict(backend_expr))
        except Exception:
            inventory = {}
        values = (
            inventory.get("relations")
            if isinstance(inventory, Mapping)
            else inventory
        ) or ()
        for public_id in values:
            existing = _static_entry_by_id(snapshot, _text(public_id), "relation")
            add(
                public_id,
                existing.kind if existing is not None else "relation",
                f"{normalized_backend}_backend_expr_schema",
            )

    # Match the v2 provider's metadata-only selection. Known types never cause
    # an expression scan; unknown denotations can use one exact schema query.
    aggregate: Mapping[str, Any] = {}
    if normalized_backend == "freebase_sparql" and (
        isinstance(backend_expr, Mapping) or member_ids_complete
    ):
        aggregate_catalog = getattr(
            gfunc, "catalog_inventory_for_backend_expr", None
        )
        if callable(aggregate_catalog):
            catalog_expr, _ = _freebase_inventory_query_scope(
                gfunc, backend_expr, member_ids, member_ids_complete,
            )
            try:
                aggregate = aggregate_catalog(catalog_expr) if catalog_expr is not None else {}
            except Exception:
                aggregate = {}
            if isinstance(aggregate, Mapping) and str(
                aggregate.get("status") or ""
            ).lower() in {"ok", "empty"}:
                predicate_kinds = aggregate.get("predicate_kinds") or {}
                for public_id in aggregate.get("relations") or ():
                    kinds = (
                        predicate_kinds.get(public_id)
                        if isinstance(predicate_kinds, Mapping)
                        else ()
                    ) or ()
                    normalized_kinds = {
                        _text(value) for value in kinds if _text(value)
                    } & {"relation", "field"}
                    if not normalized_kinds:
                        continue
                    # The aggregate query observes values on this exact public
                    # denotation.  It is stronger evidence than an incomplete
                    # ontology range.  A mixed predicate remains filterable;
                    # its relation capability is already carried by the legacy
                    # relation surface when applicable.
                    effective_kind = (
                        "field" if "field" in normalized_kinds else "relation"
                    )
                    add(
                        public_id,
                        effective_kind,
                        "freebase_backend_expr_predicate_catalog",
                        authoritative_kind=True,
                    )

    list_relations = getattr(gfunc, "list_relations", None)
    list_features = getattr(gfunc, "list_features", None)
    # The aggregate Freebase query is complete for an immutable materialized
    # set.  Per-member probes would repeat the same work N times and are only
    # needed for partial/sample views or backends without aggregate support.
    inspect_members = not (
        normalized_backend == "freebase_sparql"
        and member_ids_complete
        and isinstance(aggregate, Mapping)
        and str(aggregate.get("status") or "").lower() in {"ok", "empty"}
    )
    for member_id in (
        sorted({_text(value) for value in member_ids if _text(value)})
        if inspect_members
        else ()
    ):
        if callable(list_relations):
            try:
                relations = list_relations(member_id) or ()
            except Exception:
                relations = ()
            for public_id in relations:
                text = _text(public_id)
                if normalized_backend == "kqapro" and text.startswith("attr:"):
                    kind = "field"
                elif normalized_backend == "kqapro" and text.startswith("qual:"):
                    kind = "qualifier"
                elif text == "pred:name":
                    kind = "field"
                else:
                    kind = "relation"
                add(text, kind, f"{normalized_backend}_member_schema")
        if callable(list_features):
            try:
                fields = list_features(member_id) or ()
            except Exception:
                fields = ()
            for public_id in fields:
                add(
                    public_id,
                    "field",
                    f"{normalized_backend}_member_schema",
                )
    return CatalogView(
        set_id=set_id,
        provider_id=snapshot.provider_id,
        static_catalog_digest=snapshot.digest,
        entries=tuple(by_key.values()),
        source_ids=("backend_expr_schema", "member_schema"),
    )


def kqapro_class_lineage(
    gfunc: Any,
    values: Iterable[Any],
) -> Tuple[Tuple[str, str], ...]:
    """Return direct KQA classes and public ancestors in stable BFS order."""

    concepts: Mapping[str, Mapping[str, Any]] = getattr(gfunc, "concepts", {}) or {}
    queue = [_text(value) for value in values if _text(value)]
    output: List[Tuple[str, str]] = []
    seen: Set[str] = set()
    while queue:
        class_id = queue.pop(0)
        if not class_id or class_id in seen:
            continue
        seen.add(class_id)
        info = concepts.get(class_id) or {}
        output.append((class_id, _text(info.get("name"))))
        queue.extend(
            _text(parent)
            for parent in (info.get("instanceOf") or ())
            if _text(parent) and _text(parent) not in seen
        )
    return tuple(output)


def merge_catalog_reachability(
    legacy_ids: Sequence[Any],
    view: CatalogView,
) -> Tuple[str, ...]:
    """Preserve the old order and append newly reachable catalog objects."""

    output: List[str] = []
    seen: Set[str] = set()
    for raw in legacy_ids:
        value = _text(raw)
        if value and value not in seen:
            seen.add(value)
            output.append(value)
    for value in view.reachable_public_ids:
        if value not in seen:
            seen.add(value)
            output.append(value)
    return tuple(output)


def catalog_additions(
    legacy_ids: Sequence[Any],
    view: CatalogView,
) -> Tuple[CatalogEntry, ...]:
    """Return typed entries not already present in the legacy public surface.

    The catalog is a schema supplement.  Existing relation/category ordering
    remains owned by the frozen relation-surface protocol and must not be
    rebuilt merely to attach a type to an already-visible identifier.
    """

    existing = {_text(value) for value in legacy_ids if _text(value)}
    return tuple(
        entry
        for entry in view.entries
        # Legacy ids are an untyped relation surface.  They must not suppress a
        # field capability proven by the shared catalog owner. Other kinds keep
        # the frozen legacy de-duplication behavior.
        if entry.public_id not in existing or entry.kind == "field"
    )


__all__ = [
    "backend_catalog_snapshot",
    "catalog_additions",
    "freebase_catalog_snapshot",
    "freebase_schema_entries",
    "freebase_schema_inventory",
    "freebase_schema_taxonomy",
    "kqapro_catalog_snapshot",
    "kqapro_class_lineage",
    "merge_catalog_reachability",
    "scoped_backend_catalog_view",
    "schema_inventory_for_backend",
    "schema_taxonomy_for_backend",
]
