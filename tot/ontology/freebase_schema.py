"""Load the public Freebase schema without importing a database backend."""

from __future__ import annotations

import os
import re
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple


class FreebaseSchemaError(ValueError):
    """A malformed public ontology record cannot produce usable schema."""

    def __init__(self, *, source_path: str, line_number: int, columns: Tuple[str, ...], reason: str, table: str = "role"):
        code = f"freebase_{table}_structure_invalid"
        self.details = {
            "code": code,
            "reason": reason,
            "source_path": source_path,
            "line_number": line_number,
            "columns": columns,
        }
        super().__init__(f"{code}:{source_path}:{line_number}:{reason}")


@dataclass(frozen=True)
class _TSVRow:
    source_path: str
    line_number: int
    columns: Tuple[str, ...]


@dataclass(frozen=True)
class FreebasePropertyDeclaration:
    """Available schema facts; an empty record does not assert a stored type."""

    public_id: str
    domain_types: Tuple[str, ...]
    range_types: Tuple[str, ...]
    reverse_properties: Tuple[str, ...]
    label: str = ""
    description: str = ""
    aliases: Tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, value: Any) -> "FreebasePropertyDeclaration":
        keys = ("public_id", "domain_types", "range_types", "reverse_properties")
        optional = {"label", "description", "aliases"}
        if (not isinstance(value, dict) or not set(keys) <= set(value)
                or set(value) - set(keys) - optional):
            raise ValueError("freebase_property_declaration_structure_invalid")

        def identifier(item):
            if not isinstance(item, str) or not re.fullmatch(r"[A-Za-z0-9_.$-]+", item):
                raise ValueError("freebase_property_declaration_identifier_invalid")
            return item

        payload = {"public_id": identifier(value["public_id"])}
        for key in keys[1:]:
            items = value[key]
            if not isinstance(items, list):
                raise ValueError("freebase_property_declaration_alternatives_invalid")
            normalized = tuple(identifier(item) for item in items)
            if normalized != tuple(sorted(set(normalized))):
                raise ValueError("freebase_property_declaration_alternatives_not_canonical")
            payload[key] = normalized
        for key in ("label", "description"):
            item = value.get(key, "")
            if not isinstance(item, str) or item != item.strip():
                raise ValueError("freebase_property_declaration_text_invalid")
            payload[key] = item
        aliases = value.get("aliases", [])
        if (not isinstance(aliases, list)
                or any(not isinstance(item, str) or not item or item != item.strip() for item in aliases)
                or aliases != sorted(set(aliases))):
            raise ValueError("freebase_property_declaration_aliases_invalid")
        payload["aliases"] = tuple(aliases)
        return cls(**payload)


@dataclass(frozen=True)
class FreebaseDeclarationSource:
    """Immutable imported evidence; not a runtime overlay or type resolver."""

    properties: Tuple[FreebasePropertyDeclaration, ...]
    source_id: str
    source_digest: str
    snapshot_consistency: str


@dataclass(frozen=True)
class FreebaseIdentityDeclaration:
    """Fixed KB resource identity metadata, not an instance feature sample."""

    public_id: str
    types: Tuple[str, ...]
    label: str = ""
    aliases: Tuple[str, ...] = ()
    ontology_keys: Tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or set(value) != {"public_id", "types", "label", "aliases", "ontology_keys"}:
            raise ValueError("freebase_identity_structure_invalid")
        checked = FreebasePropertyDeclaration.from_dict({
            "public_id": value["public_id"], "domain_types": value["types"],
            "range_types": [], "reverse_properties": [], "label": value["label"], "aliases": value["aliases"],
        })
        keys = value["ontology_keys"]
        if (not isinstance(keys, list) or keys != sorted(set(keys))
                or any(not isinstance(key, str) or not re.fullmatch(r"/[A-Za-z0-9_$-]+(?:/[A-Za-z0-9_$-]+)+", key) for key in keys)):
            raise ValueError("freebase_identity_ontology_keys_invalid")
        if not checked.domain_types:
            raise ValueError("freebase_identity_types_missing")
        return cls(checked.public_id, checked.domain_types, checked.label, checked.aliases, tuple(keys))


@dataclass(frozen=True)
class FreebaseIdentitySource:
    identities: Tuple[FreebaseIdentityDeclaration, ...]
    source_id: str
    source_digest: str
    snapshot_consistency: str


@dataclass(frozen=True)
class FreebasePhysicalPredicateSource:
    """Frozen occurrence IDs, not invented domain/range declarations."""

    predicates: Tuple[str, ...]
    source_id: str
    source_digest: str
    snapshot_consistency: str


@dataclass(frozen=True)
class FreebasePredicateTypeOccurrence:
    """Observed RDF types, deliberately separate from schema declarations."""

    public_id: str
    subject_types: Tuple[str, ...]
    object_types: Tuple[str, ...]
    literal_datatypes: Tuple[str, ...]
    resource_objects: bool

    @classmethod
    def from_dict(cls, value):
        keys = {"public_id", "subject_types", "object_types", "literal_datatypes", "resource_objects"}
        if not isinstance(value, dict) or set(value) != keys:
            raise ValueError("freebase_physical_types_record_invalid")
        if type(value["resource_objects"]) is not bool or (value["object_types"] and not value["resource_objects"]):
            raise ValueError("freebase_physical_types_object_kind_invalid")
        checked = FreebasePropertyDeclaration.from_dict({
            "public_id": value["public_id"], "domain_types": value["subject_types"],
            "range_types": value["object_types"], "reverse_properties": [],
        })
        datatypes = value["literal_datatypes"]
        if (not isinstance(datatypes, list)
                or any(not isinstance(item, str) or not re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", item)
                       or any(char.isspace() for char in item) for item in datatypes)
                or datatypes != sorted(set(datatypes))):
            raise ValueError("freebase_physical_types_datatypes_invalid")
        return cls(checked.public_id, checked.domain_types, checked.range_types, tuple(datatypes), value["resource_objects"])


@dataclass(frozen=True)
class FreebasePhysicalTypeSource:
    predicate_types: Tuple[FreebasePredicateTypeOccurrence, ...]
    source_id: str
    source_digest: str
    snapshot_consistency: str
    physical_dictionary_digest: str


def _load_schema_export_records(export_dir, *, version, coverage, record_name, parser, error_prefix,
                                omitted_zero_count=False, manifest_validator=None):
    """One complete-file/hash/order reader for both offline schema sources."""
    directory = Path(export_dir)
    with (directory / "manifest.json").open(encoding="utf-8") as source:
        manifest = json.load(source)
    if (not isinstance(manifest, dict)
            or manifest.get("schema_version") != version
            or manifest.get("traversal_complete") is not True
            or manifest.get("coverage") != coverage):
        raise ValueError(error_prefix + "_incomplete")
    source_id = manifest.get("source_id")
    consistency = manifest.get("snapshot_consistency")
    if not isinstance(source_id, str) or not source_id.strip() or consistency != "not_transaction_verified":
        raise ValueError(error_prefix + "_source_invalid")
    if manifest_validator is not None:
        manifest_validator(manifest)
    files, counts = manifest.get("files"), manifest.get("counts")
    if not isinstance(files, dict) or not isinstance(counts, dict):
        raise ValueError(error_prefix + "_structure_invalid")
    descriptor = files.get(record_name)
    if not isinstance(descriptor, dict):
        raise ValueError(error_prefix + "_structure_invalid")
    # The importer owns this filename; a manifest cannot redirect it to an
    # arbitrary local path or silently substitute an unfinished stream.
    filename = record_name + ".jsonl"
    if descriptor.get("path") != filename:
        raise ValueError(error_prefix + "_path_invalid")
    expected = descriptor.get("sha256")
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError(error_prefix + "_digest_invalid")
    # The original declaration exporter serializes Counter without zero keys.
    # Preserve its empty-export format; a nonempty file still fails the exact
    # count check. New physical exports must carry an explicit count.
    count = counts.get(record_name, 0 if omitted_zero_count else None)
    if type(count) is not int or count < 0:
        raise ValueError(error_prefix + "_count_invalid")
    digest = hashlib.sha256()
    records = []
    previous = ""
    with (directory / filename).open("rb") as source:
        for line in source:
            digest.update(line)
            record = parser(json.loads(line))
            identifier = getattr(record, "public_id", record)
            if identifier <= previous:
                raise ValueError(error_prefix + "_order_invalid")
            records.append(record)
            previous = identifier
    if digest.hexdigest() != expected:
        raise ValueError(error_prefix + "_digest_mismatch")
    if len(records) != count:
        raise ValueError(error_prefix + "_count_mismatch")
    return tuple(records), source_id, expected, consistency


def load_freebase_property_declarations(export_dir: str | os.PathLike[str]) -> FreebaseDeclarationSource:
    """Read all declared alternatives without upgrading snapshot guarantees."""
    return FreebaseDeclarationSource(*_load_schema_export_records(
        export_dir, version="tot.freebase_declaration_export.v1",
        coverage="explicit_type.property_subjects", record_name="properties",
        parser=FreebasePropertyDeclaration.from_dict, error_prefix="freebase_property_export",
        omitted_zero_count=True,
    ))


def load_freebase_identities(export_dir) -> FreebaseIdentitySource:
    ranges = {}
    def validate_ranges(manifest):
        declared = manifest.get("ranges")
        if not isinstance(declared, dict) or declared.get("type.type", {}).get("complete") is not True:
            raise ValueError("freebase_identity_export_ranges_incomplete")
        for identifier, receipt in declared.items():
            _physical_predicate_record({"public_id": identifier})
            if not isinstance(receipt, dict) or type(receipt.get("limit")) is not int or receipt["limit"] <= 0:
                raise ValueError("freebase_identity_export_range_invalid")
            if receipt.get("complete") is True:
                if type(receipt.get("count")) is not int or not 0 <= receipt["count"] <= receipt["limit"]:
                    raise ValueError("freebase_identity_export_range_invalid")
                ranges[identifier] = receipt["count"]
            elif receipt.get("complete") is not False or receipt.get("reason") != "range_overflow" or "count" in receipt:
                raise ValueError("freebase_identity_export_range_invalid")
    result = FreebaseIdentitySource(*_load_schema_export_records(
        export_dir, version="tot.freebase_identity_export.v1",
        coverage="ontology_types_and_complete_bounded_ranges", record_name="identities",
        parser=FreebaseIdentityDeclaration.from_dict, error_prefix="freebase_identity_export",
        manifest_validator=validate_ranges,
    ))
    observed = {identifier: 0 for identifier in ranges}
    for record in result.identities:
        memberships = set(record.types) & ranges.keys()
        if not memberships:
            raise ValueError("freebase_identity_export_membership_missing")
        for identifier in memberships:
            observed[identifier] += 1
    if observed != ranges:
        raise ValueError("freebase_identity_export_membership_coverage_mismatch")
    return result


def _physical_predicate_record(value):
    if not isinstance(value, dict) or set(value) != {"public_id"}:
        raise ValueError("freebase_physical_predicate_record_invalid")
    # Reuse the schema ID validator; empty metadata here is not a declaration.
    return FreebasePropertyDeclaration.from_dict({
        **value, "domain_types": [], "range_types": [], "reverse_properties": [],
    }).public_id


def load_freebase_physical_predicates(export_dir: str | os.PathLike[str]) -> FreebasePhysicalPredicateSource:
    """Read a terminal physical-ID export; never infer types from occurrence."""
    return FreebasePhysicalPredicateSource(*_load_schema_export_records(
        export_dir, version="tot.freebase_physical_predicate_export.v1",
        coverage="default_dataset_freebase_predicate_ids", record_name="predicates",
        parser=_physical_predicate_record, error_prefix="freebase_physical_predicate_export",
    ))


def load_freebase_physical_types(export_dir, physical_source: FreebasePhysicalPredicateSource) -> FreebasePhysicalTypeSource:
    """Require exact coverage of the complete frozen predicate dictionary."""
    def validate_parent(manifest):
        if manifest.get("physical_dictionary_digest") != physical_source.source_digest:
            raise ValueError("freebase_physical_types_dictionary_mismatch")
    result = FreebasePhysicalTypeSource(*_load_schema_export_records(
        export_dir, version="tot.freebase_physical_type_export.v1",
        coverage="complete_physical_dictionary_entity_types_and_rdf_datatypes",
        record_name="predicate_types", parser=FreebasePredicateTypeOccurrence.from_dict,
        error_prefix="freebase_physical_types_export", manifest_validator=validate_parent,
    ), physical_source.source_digest)
    if tuple(record.public_id for record in result.predicate_types) != physical_source.predicates:
        raise ValueError("freebase_physical_types_dictionary_coverage_mismatch")
    return result


@dataclass(eq=False)
class FreebaseSchemaSnapshot:
    """Ontology data accepted by the catalog provider, with no graph execution.

    Identity equality lets the provider cache entries for each loaded snapshot.
    Each load owns fresh collections, also usable by the mutable graph backend.
    """

    roles: Set[str] = field(default_factory=set)
    property_domain_map: Dict[str, str] = field(default_factory=dict)
    property_range_map: Dict[str, str] = field(default_factory=dict)
    properties_by_domain: Dict[str, List[str]] = field(default_factory=lambda: defaultdict(list))
    properties_by_range: Dict[str, List[str]] = field(default_factory=lambda: defaultdict(list))
    type_parents: Dict[str, List[str]] = field(default_factory=lambda: defaultdict(list))
    reverse_map: Dict[str, str] = field(default_factory=dict)
    property_declarations: Dict[str, FreebasePropertyDeclaration] = field(default_factory=dict)
    declaration_source: FreebaseDeclarationSource | None = None
    physical_predicate_source: FreebasePhysicalPredicateSource | None = None
    physical_type_source: FreebasePhysicalTypeSource | None = None
    physical_type_occurrences: Dict[str, FreebasePredicateTypeOccurrence] = field(default_factory=dict)
    identity_source: FreebaseIdentitySource | None = None
    identity_declarations: Dict[str, FreebaseIdentityDeclaration] = field(default_factory=dict)


def merge_freebase_property_declarations(
    baseline: FreebaseSchemaSnapshot, source: FreebaseDeclarationSource,
) -> FreebaseSchemaSnapshot:
    return merge_freebase_schema_sources(baseline, declarations=source)


def merge_freebase_schema_sources(
    baseline: FreebaseSchemaSnapshot, *, declarations: FreebaseDeclarationSource | None = None,
    physical: FreebasePhysicalPredicateSource | None = None,
    physical_types: FreebasePhysicalTypeSource | None = None,
) -> FreebaseSchemaSnapshot:
    """Build one fresh schema; scalar maps are conservative projections.

    Keep all declared alternatives for navigation. Scalar legacy consumers
    receive only singleton facts; inverse aliases additionally require an
    unambiguous reciprocal pair. Contradictory baseline facts are rejected,
    not overwritten. The baseline and the imported source remain untouched.
    """
    if baseline.declaration_source is not None:
        raise ValueError("freebase_declaration_source_already_bound")
    if baseline.physical_predicate_source is not None:
        raise ValueError("freebase_physical_predicate_source_already_bound")
    if baseline.physical_type_source is not None:
        raise ValueError("freebase_physical_type_source_already_bound")
    if physical_types is not None and (
        physical is None or physical_types.physical_dictionary_digest != physical.source_digest
        or tuple(row.public_id for row in physical_types.predicate_types) != physical.predicates
    ):
        raise ValueError("freebase_physical_types_dictionary_coverage_mismatch")
    source = declarations
    imported = {item.public_id: item for item in source.properties} if source is not None else {}
    if source is not None and len(imported) != len(source.properties):
        raise ValueError("freebase_property_export_order_invalid")
    physical_ids = physical.predicates if physical is not None else ()
    if physical_ids != tuple(sorted(set(physical_ids))):
        raise ValueError("freebase_physical_predicate_export_order_invalid")
    for identifier in physical_ids:
        _physical_predicate_record({"public_id": identifier})
    identifiers = (set(baseline.roles) | set(baseline.property_domain_map)
                   | set(baseline.property_range_map) | set(baseline.reverse_map)
                   | set(baseline.reverse_map.values()) | set(imported) | set(physical_ids))
    declarations = {}
    for identifier in sorted(identifiers):
        declaration = imported.get(identifier)
        effective = {}
        for key, previous in (
            ("domain_types", baseline.property_domain_map.get(identifier)),
            ("range_types", baseline.property_range_map.get(identifier)),
            ("reverse_properties", baseline.reverse_map.get(identifier)),
        ):
            values = getattr(declaration, key) if declaration is not None else ()
            if previous and values and previous not in values:
                raise ValueError(f"freebase_declaration_baseline_conflict:{identifier}:{key}")
            effective[key] = tuple(sorted(set(values) | ({previous} if previous else set())))
        declarations[identifier] = FreebasePropertyDeclaration(
            identifier, **effective,
            label=declaration.label if declaration is not None else "",
            description=declaration.description if declaration is not None else "",
            aliases=declaration.aliases if declaration is not None else (),
        )
    result = FreebaseSchemaSnapshot(
        roles=set(baseline.roles) | set(imported) | set(physical_ids),
        type_parents=defaultdict(list, {key: list(values) for key, values in baseline.type_parents.items()}),
        property_declarations=declarations, declaration_source=source,
        physical_predicate_source=physical,
        physical_type_source=physical_types,
        physical_type_occurrences={row.public_id: row for row in physical_types.predicate_types} if physical_types else {},
    )
    inverses = defaultdict(set)
    for identifier, declaration in declarations.items():
        for key, scalar, by_type in (
            ("domain_types", result.property_domain_map, result.properties_by_domain),
            ("range_types", result.property_range_map, result.properties_by_range),
        ):
            values = getattr(declaration, key)
            if len(values) == 1:
                scalar[identifier] = values[0]
            for value in values:
                by_type[value].append(identifier)
        for inverse in declaration.reverse_properties:
            inverses[identifier].add(inverse)
            inverses[inverse].add(identifier)
    for identifier, candidates in inverses.items():
        if len(candidates) == 1:
            inverse = next(iter(candidates))
            if inverses[inverse] == {identifier}:
                result.reverse_map[identifier] = inverse
    return result


def freebase_type_id(value: Any) -> str:
    """Normalize the namespace shorthand used by ontology and expressions."""

    type_id = str(value or "").strip()
    if type_id.startswith("ns:") or type_id.startswith("fb:"):
        type_id = type_id[3:]
    return type_id


def _freebase_table_paths(ontology_dir: str | os.PathLike[str]) -> Dict[str, Path | None]:
    directory = Path(ontology_dir)
    return {
        name: next((path for suffix in (".tsv", ".txt", "")
                    if (path := directory / (name + suffix)).is_file()), None)
        for name in ("fb_roles", "fb_types", "reverse_properties")
    }


def freebase_schema_input_paths(ontology_dir: str | os.PathLike[str]) -> Tuple[Path, ...]:
    """Effective loader inputs for provenance, sharing table precedence.

    Required declaration paths are returned even if missing inside a present
    directory: an incomplete publication is not the old valid ontology.
    Audit-only export differences and shadowed table fallbacks are not inputs.
    """
    paths = [path for path in _freebase_table_paths(ontology_dir).values() if path is not None]
    declarations = Path(ontology_dir) / "fb_property_declarations"
    if declarations.exists():
        paths.extend(declarations / name for name in ("manifest.json", "properties.jsonl"))
    physical = Path(ontology_dir) / "fb_physical_predicates"
    if physical.exists():
        paths.extend(physical / name for name in ("manifest.json", "predicates.jsonl"))
    types = Path(ontology_dir) / "fb_physical_types"
    if types.exists():
        paths.extend(types / name for name in ("manifest.json", "predicate_types.jsonl"))
    identities = Path(ontology_dir) / "fb_identities"
    if identities.exists():
        paths.extend(identities / name for name in ("manifest.json", "identities.jsonl"))
    return tuple(paths)


def _read_tsv(path: Path | None) -> List[_TSVRow]:
    if path is None:
        return []
    rows: List[_TSVRow] = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t") if "\t" in line else re.split(r"\s+", line)
            rows.append(_TSVRow(str(path), line_number, tuple(parts)))
    return rows


def load_freebase_schema(ontology_dir: str | os.PathLike[str] = "tot/ontology") -> FreebaseSchemaSnapshot:
    """Read optional ontology files through the shared schema input contract.

    For each table, the first existing ``.tsv``, ``.txt``, or extensionless
    file wins. Property domain/range keep their first nonempty declarations;
    inverse mappings retain the last assignment in input order.
    Roles require two or three nonempty identifier columns; malformed input
    raises ``FreebaseSchemaError`` before any partial snapshot is returned.
    Subclass records require a subject, predicate, object and optional final
    dot; extra columns must not silently turn a joined record into a class ID.
    A published ``fb_property_declarations`` directory extends this same input
    through the lossless declaration owner. An unfinished directory fails
    closed; no benchmark-specific environment switch selects a second loader.
    """

    snapshot = FreebaseSchemaSnapshot()
    table_paths = _freebase_table_paths(ontology_dir)
    roles_rows = _read_tsv(table_paths["fb_roles"])
    for row in roles_rows:
        cols = tuple(value.strip() for value in row.columns)
        reason = ""
        if len(cols) not in (2, 3):
            reason = "column_count"
        elif any(not value or re.search(r"\s", value) for value in cols):
            reason = "invalid_identifier"
        if reason:
            raise FreebaseSchemaError(
                source_path=row.source_path, line_number=row.line_number,
                columns=row.columns, reason=reason,
            )
        prop = cols[1]
        snapshot.roles.add(prop)
        if len(cols) == 3:
            domain, prop, rng = cols
            if prop not in snapshot.property_domain_map:
                snapshot.property_domain_map[prop] = domain
                snapshot.properties_by_domain[domain].append(prop)
            if prop not in snapshot.property_range_map:
                snapshot.property_range_map[prop] = rng
                snapshot.properties_by_range[rng].append(prop)

    type_rows = _read_tsv(table_paths["fb_types"])
    for row in type_rows:
        cols = tuple(value.strip() for value in row.columns)
        if len(cols) < 2 or cols[1] != "meta.subclassOf":
            continue
        if len(cols) == 4 and cols[-1] == ".":
            cols = cols[:3]
        reason = ""
        if len(cols) != 3:
            reason = "column_count"
        elif any(not value or re.search(r"\s", value) for value in cols):
            reason = "invalid_identifier"
        if reason:
            raise FreebaseSchemaError(
                source_path=row.source_path, line_number=row.line_number,
                columns=row.columns, reason=reason, table="type",
            )
        child = freebase_type_id(str(cols[0]).strip().rstrip("."))
        parent = freebase_type_id(str(cols[2]).strip().rstrip("."))
        if child and parent and parent not in snapshot.type_parents[child]:
            snapshot.type_parents[child].append(parent)

    reverse_rows = _read_tsv(table_paths["reverse_properties"])
    for row in reverse_rows:
        cols = row.columns
        if len(cols) >= 2:
            left, right = cols[0].strip(), cols[1].strip()
            if left and right:
                snapshot.reverse_map[left] = right
                snapshot.reverse_map[right] = left
    declarations_dir = Path(ontology_dir) / "fb_property_declarations"
    physical_dir = Path(ontology_dir) / "fb_physical_predicates"
    types_dir = Path(ontology_dir) / "fb_physical_types"
    if declarations_dir.exists() or physical_dir.exists() or types_dir.exists():
        if types_dir.exists() and not physical_dir.exists():
            raise ValueError("freebase_physical_types_dictionary_required")
        physical = load_freebase_physical_predicates(physical_dir) if physical_dir.exists() else None
        snapshot = merge_freebase_schema_sources(
            snapshot,
            declarations=load_freebase_property_declarations(declarations_dir) if declarations_dir.exists() else None,
            physical=physical,
            physical_types=load_freebase_physical_types(types_dir, physical) if types_dir.exists() else None,
        )
    identities_dir = Path(ontology_dir) / "fb_identities"
    if identities_dir.exists():
        snapshot.identity_source = load_freebase_identities(identities_dir)
        snapshot.identity_declarations = {row.public_id: row for row in snapshot.identity_source.identities}
    return snapshot
