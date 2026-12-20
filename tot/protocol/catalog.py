from __future__ import annotations

import copy
import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

from tot.utils.profile_trace import profile_count, profile_operation
from tot.utils.immutable_json import FrozenJSONDict
from .identity import PublicIdentity, IdentityResolution, identity_token, resolve_public_identity


CATALOG_SCHEMA_VERSION = "tot.catalog.v1"
CATALOG_ENTRY_KINDS = frozenset({"relation", "field", "qualifier", "class"})

SCHEMA_DISCLOSURE_VERSION = "tot.schema_disclosure.v2"
SCHEMA_ENTRY_CAPABILITIES = frozenset(
    {
        "hop",
        "filter",
        "order",
        "project",
        "qualify",
        "class_select",
        "identity_select",
    }
)
SCHEMA_DIRECT_DISPLAY_THRESHOLD = 20
SCHEMA_LEAF_ENTRY_BUDGET = 8
SCHEMA_NAVIGATION_PAGE_SIZE = 8
SCHEMA_SCOPE_KINDS = frozenset({"entity", "entity_set", "fact_set", "catalog"})
SCHEMA_DIRECTIONS = frozenset({"forward", "reverse"})


def schema_presentation_group(capabilities: Iterable[str], *, scope_kind: str,
                              scope_id: str = "") -> str:
    """One scoped entry has one primary display group, independent of actions."""
    caps = set(capabilities)
    if scope_kind == "catalog":
        return "classes" if scope_id == "classes" else "identities"
    if scope_kind == "fact_set":
        return "fact_features"
    return "relations" if "hop" in caps else "features"


def _text(value: Any) -> str:
    return str(value or "").strip()


def _strings(values: Iterable[Any]) -> Tuple[str, ...]:
    return tuple(sorted({_text(value) for value in values or () if _text(value)}))


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CatalogEntry:
    """One public schema object that may be disclosed to the model.

    Entries contain ontology facts only. They must never contain a question,
    QID, answer, gold plan, or per-episode backend result.
    """

    public_id: str
    kind: str
    domains: Tuple[str, ...] = ()
    ranges: Tuple[str, ...] = ()
    applicable_set_kinds: Tuple[str, ...] = ()
    datatype_or_range: str = ""
    stable_category_path: Tuple[str, ...] = ()
    aliases: Tuple[str, ...] = ()
    source_id: str = ""
    source_digest: str = ""

    def __post_init__(self) -> None:
        public_id = _text(self.public_id)
        kind = _text(self.kind).lower()
        if not public_id:
            raise ValueError("catalog_public_id_empty")
        if kind not in CATALOG_ENTRY_KINDS:
            raise ValueError(f"catalog_entry_kind_invalid:{kind or 'missing'}")
        object.__setattr__(self, "public_id", public_id)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "domains", _strings(self.domains))
        object.__setattr__(self, "ranges", _strings(self.ranges))
        object.__setattr__(
            self,
            "applicable_set_kinds",
            _strings(self.applicable_set_kinds),
        )
        object.__setattr__(
            self,
            "datatype_or_range",
            _text(self.datatype_or_range).lower(),
        )
        object.__setattr__(
            self,
            "stable_category_path",
            tuple(
                _text(value)
                for value in self.stable_category_path
                if _text(value)
            ),
        )
        object.__setattr__(self, "aliases", _strings(self.aliases))
        object.__setattr__(self, "source_id", _text(self.source_id))
        object.__setattr__(self, "source_digest", _text(self.source_digest))

    @property
    def key(self) -> Tuple[str, str]:
        return self.kind, self.public_id

    def to_dict(self) -> Dict[str, Any]:
        return {
            "public_id": self.public_id,
            "kind": self.kind,
            "domains": list(self.domains),
            "ranges": list(self.ranges),
            "applicable_set_kinds": list(self.applicable_set_kinds),
            "datatype_or_range": self.datatype_or_range,
            "stable_category_path": list(self.stable_category_path),
            "aliases": list(self.aliases),
            "source_id": self.source_id,
            "source_digest": self.source_digest,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CatalogEntry":
        return cls(
            public_id=value.get("public_id", ""),
            kind=value.get("kind", ""),
            domains=tuple(value.get("domains") or ()),
            ranges=tuple(value.get("ranges") or ()),
            applicable_set_kinds=tuple(
                value.get("applicable_set_kinds") or ()
            ),
            datatype_or_range=value.get("datatype_or_range", ""),
            stable_category_path=tuple(
                value.get("stable_category_path") or ()
            ),
            aliases=tuple(value.get("aliases") or ()),
            source_id=value.get("source_id", ""),
            source_digest=value.get("source_digest", ""),
        )


def visible_catalog_entry_delta(
    before: Mapping[str, Any] | None,
    after: Mapping[str, Any] | None,
) -> Tuple[CatalogEntry, ...]:
    """Return newly disclosed catalog entries in deterministic public order."""

    prior = {
        _text(public_id)
        for public_id in (before or {})
        if _text(public_id)
    }
    entries = []
    for public_id, payload in (after or {}).items():
        identifier = _text(public_id)
        if not identifier or identifier in prior:
            continue
        record = payload if isinstance(payload, Mapping) else {}
        entries.append(
            CatalogEntry(
                public_id=identifier,
                kind=_text(record.get("kind") or "relation"),
                aliases=tuple(record.get("aliases") or ()),
            )
        )
    return tuple(sorted(entries, key=lambda item: (item.kind, item.public_id)))


@dataclass(frozen=True)
class CatalogSnapshot:
    """Deterministic, immutable public catalog produced by one adapter."""

    provider_id: str
    profile_key: str
    entries: Tuple[CatalogEntry, ...]
    source_ids: Tuple[str, ...] = ()
    schema_version: str = CATALOG_SCHEMA_VERSION

    def __post_init__(self) -> None:
        provider_id = _text(self.provider_id)
        profile_key = _text(self.profile_key).lower()
        if not provider_id:
            raise ValueError("catalog_provider_id_empty")
        if not profile_key:
            raise ValueError("catalog_profile_key_empty")
        normalized = tuple(
            sorted(
                (
                    entry
                    if isinstance(entry, CatalogEntry)
                    else CatalogEntry.from_dict(entry)
                    for entry in self.entries or ()
                ),
                key=lambda entry: (entry.kind, entry.public_id),
            )
        )
        seen = set()
        for entry in normalized:
            if entry.key in seen:
                raise ValueError(
                    f"catalog_entry_duplicate:{entry.kind}:{entry.public_id}"
                )
            seen.add(entry.key)
        object.__setattr__(self, "provider_id", provider_id)
        object.__setattr__(self, "profile_key", profile_key)
        object.__setattr__(self, "entries", normalized)
        object.__setattr__(self, "source_ids", _strings(self.source_ids))
        object.__setattr__(self, "schema_version", _text(self.schema_version))

    @cached_property
    def digest(self) -> str:
        return _digest(self.to_dict(include_digest=False))

    @cached_property
    def _entry_by_key(self) -> Dict[Tuple[str, str], CatalogEntry]:
        """Index immutable entries once for all set views in this process."""

        return {entry.key: entry for entry in self.entries}

    @cached_property
    def _entry_by_public_id(self) -> Dict[str, CatalogEntry]:
        # A public id normally has one kind. Preserve the old deterministic
        # first-match fallback for malformed/mixed ontology records.
        output: Dict[str, CatalogEntry] = {}
        for entry in self.entries:
            output.setdefault(entry.public_id, entry)
        return output

    @cached_property
    def _entries_by_kind(self) -> Dict[str, Tuple[CatalogEntry, ...]]:
        return {
            kind: tuple(entry for entry in self.entries if entry.kind == kind)
            for kind in sorted(CATALOG_ENTRY_KINDS)
        }

    def to_dict(self, *, include_digest: bool = True) -> Dict[str, Any]:
        payload = {
            "schema_version": self.schema_version,
            "provider_id": self.provider_id,
            "profile_key": self.profile_key,
            "source_ids": list(self.source_ids),
            "entries": [entry.to_dict() for entry in self.entries],
        }
        if include_digest:
            payload["digest"] = self.digest
        return payload

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CatalogSnapshot":
        snapshot = cls(
            provider_id=value.get("provider_id", ""),
            profile_key=value.get("profile_key", ""),
            entries=tuple(
                CatalogEntry.from_dict(entry)
                for entry in (value.get("entries") or ())
            ),
            source_ids=tuple(value.get("source_ids") or ()),
            schema_version=value.get("schema_version", CATALOG_SCHEMA_VERSION),
        )
        recorded = _text(value.get("digest"))
        if recorded and recorded != snapshot.digest:
            raise ValueError("catalog_snapshot_digest_mismatch")
        return snapshot

    def entry(self, kind: str, public_id: str) -> Optional[CatalogEntry]:
        key = (_text(kind).lower(), _text(public_id))
        return self._entry_by_key.get(key)

    def entry_by_public_id(self, public_id: str) -> Optional[CatalogEntry]:
        return self._entry_by_public_id.get(_text(public_id))

    def entries_of_kind(self, kind: str) -> Tuple[CatalogEntry, ...]:
        normalized = _text(kind).lower()
        return self._entries_by_kind.get(normalized, ())

    def entries_for_set_schema(
        self,
        *,
        set_kind: str,
        set_types: Iterable[Any] = (),
        entry_kinds: Iterable[Any] = (),
    ) -> Tuple[CatalogEntry, ...]:
        """Select public schema entries without consulting episode data.

        Domain/range metadata is descriptive unless a profile supplies a
        complete type-lineage proof. A direct type mismatch is not such a
        proof: Freebase properties are commonly inherited through supertypes
        and role types. Reachability therefore filters only by declared set
        kind here. Consumers may rank domain-compatible entries first, but
        must not delete the remaining public schema.
        """

        kind = _text(set_kind).lower() or "entity_set"
        # Normalize for deterministic callers and future ranking, but never
        # use an incomplete direct-type set as a deny-list.
        _types = {_text(value) for value in set_types if _text(value)}
        allowed_kinds = {
            _text(value).lower() for value in entry_kinds if _text(value)
        }
        output = []
        for entry in self.entries:
            if allowed_kinds and entry.kind not in allowed_kinds:
                continue
            if entry.applicable_set_kinds and kind not in entry.applicable_set_kinds:
                continue
            output.append(entry)
        return tuple(output)

    def summary(self) -> Dict[str, Any]:
        counts = {
            kind: len(self.entries_of_kind(kind))
            for kind in sorted(CATALOG_ENTRY_KINDS)
        }
        return {
            "schema_version": self.schema_version,
            "provider_id": self.provider_id,
            "profile_key": self.profile_key,
            "source_ids": list(self.source_ids),
            "entry_count": len(self.entries),
            "kind_counts": counts,
            "digest": self.digest,
        }


@dataclass(frozen=True)
class CatalogView:
    """Bounded schema entries applicable to one public set frontier."""

    set_id: str
    provider_id: str
    static_catalog_digest: str
    entries: Tuple[CatalogEntry, ...]
    source_ids: Tuple[str, ...] = ()
    schema_version: str = CATALOG_SCHEMA_VERSION

    def __post_init__(self) -> None:
        set_id = _text(self.set_id)
        provider_id = _text(self.provider_id)
        static_digest = _text(self.static_catalog_digest)
        if not set_id:
            raise ValueError("catalog_view_set_id_empty")
        if not provider_id:
            raise ValueError("catalog_view_provider_id_empty")
        if not static_digest:
            raise ValueError("catalog_view_static_digest_empty")
        normalized = tuple(
            sorted(
                (
                    entry
                    if isinstance(entry, CatalogEntry)
                    else CatalogEntry.from_dict(entry)
                    for entry in self.entries or ()
                ),
                key=lambda entry: (entry.kind, entry.public_id),
            )
        )
        seen = set()
        for entry in normalized:
            if entry.key in seen:
                raise ValueError(
                    f"catalog_view_entry_duplicate:{entry.kind}:{entry.public_id}"
                )
            seen.add(entry.key)
        object.__setattr__(self, "set_id", set_id)
        object.__setattr__(self, "provider_id", provider_id)
        object.__setattr__(self, "static_catalog_digest", static_digest)
        object.__setattr__(self, "entries", normalized)
        object.__setattr__(self, "source_ids", _strings(self.source_ids))

    @cached_property
    def digest(self) -> str:
        return _digest(self.to_dict(include_digest=False))

    @property
    def reachable_public_ids(self) -> Tuple[str, ...]:
        return tuple(sorted({entry.public_id for entry in self.entries}))

    def resolve(self, kind: str, value: Any) -> Optional[CatalogEntry]:
        """Resolve a public identifier or alias without consulting a backend."""

        normalized_kind = _text(kind).lower()
        text = _text(value)
        folded = text.casefold()
        if not text:
            return None
        exact = next(
            (
                entry
                for entry in self.entries
                if entry.kind == normalized_kind and entry.public_id == text
            ),
            None,
        )
        if exact is not None:
            return exact
        return next(
            (
                entry
                for entry in self.entries
                if entry.kind == normalized_kind
                and folded in {alias.casefold() for alias in entry.aliases}
            ),
            None,
        )

    def to_dict(self, *, include_digest: bool = True) -> Dict[str, Any]:
        payload = {
            "schema_version": self.schema_version,
            "set_id": self.set_id,
            "provider_id": self.provider_id,
            "static_catalog_digest": self.static_catalog_digest,
            "source_ids": list(self.source_ids),
            "entries": [entry.to_dict() for entry in self.entries],
        }
        if include_digest:
            payload["digest"] = self.digest
        return payload

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CatalogView":
        view = cls(
            set_id=value.get("set_id", ""),
            provider_id=value.get("provider_id", ""),
            static_catalog_digest=value.get("static_catalog_digest", ""),
            entries=tuple(
                CatalogEntry.from_dict(entry)
                for entry in (value.get("entries") or ())
            ),
            source_ids=tuple(value.get("source_ids") or ()),
            schema_version=value.get("schema_version", CATALOG_SCHEMA_VERSION),
        )
        recorded = _text(value.get("digest"))
        if recorded and recorded != view.digest:
            raise ValueError("catalog_view_digest_mismatch")
        return view

    def summary(self) -> Dict[str, Any]:
        counts = {
            kind: sum(1 for entry in self.entries if entry.kind == kind)
            for kind in sorted(CATALOG_ENTRY_KINDS)
        }
        return {
            "schema_version": self.schema_version,
            "set_id": self.set_id,
            "provider_id": self.provider_id,
            "static_catalog_digest": self.static_catalog_digest,
            "source_ids": list(self.source_ids),
            "entry_count": len(self.entries),
            "kind_counts": counts,
            "digest": self.digest,
        }


# ---------------------------------------------------------------------------
# Schema Disclosure Protocol v2
# ---------------------------------------------------------------------------
#
# The classes below are the single, backend-agnostic owner of schema
# navigation. They consume a frozen taxonomy and a set-scoped projection;
# they never inspect a question, execute a backend
# query, or construct a public action.


@dataclass(frozen=True)
class SchemaNavigationPolicy:
    direct_display_threshold: int = SCHEMA_DIRECT_DISPLAY_THRESHOLD
    leaf_entry_budget: int = SCHEMA_LEAF_ENTRY_BUDGET
    max_semantic_depth: int = 4
    max_children_per_category: int = 6
    page_size: int = SCHEMA_NAVIGATION_PAGE_SIZE

    def __post_init__(self) -> None:
        for field_name in (
            "direct_display_threshold",
            "leaf_entry_budget",
            "max_semantic_depth",
            "max_children_per_category",
            "page_size",
        ):
            value = int(getattr(self, field_name))
            if value <= 0:
                raise ValueError(f"schema_navigation_policy_invalid:{field_name}")
            object.__setattr__(self, field_name, value)

    def to_dict(self) -> Dict[str, int]:
        return {
            "direct_display_threshold": self.direct_display_threshold,
            "leaf_entry_budget": self.leaf_entry_budget,
            "max_semantic_depth": self.max_semantic_depth,
            "max_children_per_category": self.max_children_per_category,
            "page_size": self.page_size,
        }


@dataclass(frozen=True)
class SchemaScope:
    """A public schema source, including the catalog before the first set."""

    kind: str
    id: str

    def __post_init__(self) -> None:
        kind, identifier = _text(self.kind).lower(), _text(self.id)
        if kind not in SCHEMA_SCOPE_KINDS or not identifier:
            raise ValueError("schema_scope_invalid")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "id", identifier)

    def to_dict(self) -> Dict[str, str]:
        return {"kind": self.kind, "id": self.id}


@dataclass(frozen=True)
class SchemaBinding:
    """Capabilities actually offered for an entry in one inventory's scope.

    Global predicate capabilities are not execution rights. For example the
    same relation is traversable on an entity set and projectable on facts.
    """

    entry_id: str
    capabilities: Tuple[str, ...]
    direction: str = ""
    value_types: Tuple[str, ...] = ()
    unit_families: Tuple[str, ...] = ()
    source_id: str = ""
    availability: str = ""

    def __post_init__(self) -> None:
        entry_id = _text(self.entry_id)
        capabilities = _strings(_text(item).lower() for item in self.capabilities)
        direction = _text(self.direction).lower()
        if not entry_id or not capabilities:
            raise ValueError("schema_binding_empty")
        if set(capabilities) - SCHEMA_ENTRY_CAPABILITIES:
            raise ValueError("schema_binding_capability_invalid")
        if direction and direction not in SCHEMA_DIRECTIONS:
            raise ValueError("schema_binding_direction_invalid")
        if self.availability not in {"", "empty"}:
            raise ValueError("schema_binding_availability_invalid")
        if self.availability == "empty" and (set(capabilities) != {"hop"} or not direction):
            raise ValueError("schema_empty_binding_requires_directional_hop")
        object.__setattr__(self, "entry_id", entry_id)
        object.__setattr__(self, "capabilities", capabilities)
        object.__setattr__(self, "direction", direction)
        object.__setattr__(self, "value_types", _strings(self.value_types))
        object.__setattr__(self, "unit_families", _strings(self.unit_families))
        object.__setattr__(self, "source_id", _text(self.source_id))

    def supports(self, capability: str, *, direction: str = "") -> bool:
        return capability in self.capabilities and (
            not direction or self.direction == direction
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "capabilities": list(self.capabilities),
            "direction": self.direction,
            "value_types": list(self.value_types),
            "unit_families": list(self.unit_families),
            "source_id": self.source_id,
            **({"availability": self.availability} if self.availability else {}),
        }


@dataclass(frozen=True)
class SchemaEntry:
    """One canonical public schema object for disclosure protocol v2.

    A predicate with several capabilities is represented once. Identity menus
    may contain fixed public resource names/IDs, never instance feature values.
    """

    public_id: str
    capabilities: Tuple[str, ...]
    label: str = ""
    aliases: Tuple[str, ...] = ()
    domain_types: Tuple[str, ...] = ()
    range_types: Tuple[str, ...] = ()
    value_types: Tuple[str, ...] = ()
    units: Tuple[str, ...] = ()
    unit_families: Tuple[str, ...] = ()
    scope_kinds: Tuple[str, ...] = ("entity_set", "entity")
    directions: Tuple[str, ...] = ()
    source_id: str = ""
    source_digest: str = ""
    description: str = ""
    semantic_source_id: str = ""

    def __post_init__(self) -> None:
        public_id = _text(self.public_id)
        capabilities = _strings(
            _text(value).lower() for value in self.capabilities or ()
        )
        if not public_id:
            raise ValueError("schema_entry_public_id_empty")
        if not capabilities:
            raise ValueError(f"schema_entry_capabilities_empty:{public_id}")
        invalid = sorted(set(capabilities) - SCHEMA_ENTRY_CAPABILITIES)
        if invalid:
            raise ValueError(
                f"schema_entry_capability_invalid:{public_id}:{invalid[0]}"
            )
        object.__setattr__(self, "public_id", public_id)
        object.__setattr__(self, "capabilities", capabilities)
        object.__setattr__(self, "label", _text(self.label))
        object.__setattr__(self, "description", _text(self.description))
        object.__setattr__(self, "semantic_source_id", _text(self.semantic_source_id))
        object.__setattr__(self, "aliases", _strings(self.aliases))
        object.__setattr__(self, "domain_types", _strings(self.domain_types))
        object.__setattr__(self, "range_types", _strings(self.range_types))
        object.__setattr__(self, "value_types", _strings(self.value_types))
        object.__setattr__(self, "units", _strings(self.units))
        object.__setattr__(self, "unit_families", _strings(self.unit_families))
        scopes = _strings(self.scope_kinds)
        directions = _strings(self.directions)
        if not scopes or set(scopes) - SCHEMA_SCOPE_KINDS:
            raise ValueError(f"schema_entry_scope_invalid:{public_id}")
        if set(directions) - SCHEMA_DIRECTIONS:
            raise ValueError(f"schema_entry_direction_invalid:{public_id}")
        object.__setattr__(self, "scope_kinds", scopes)
        object.__setattr__(self, "directions", directions)
        object.__setattr__(self, "source_id", _text(self.source_id))
        object.__setattr__(self, "source_digest", _text(self.source_digest))

    def supports(self, capability: Any) -> bool:
        return _text(capability).lower() in set(self.capabilities)

    @property
    def datatype(self) -> str:
        """Display only; type checking uses the structured alternatives."""

        return " | ".join(self.value_types)

    @cached_property
    def public_identity(self) -> PublicIdentity:
        return PublicIdentity(
            self.public_id, self.label, self.aliases, self.source_digest,
            label_is_reference=bool({"class_select", "identity_select"} & set(self.capabilities)),
        )

    @cached_property
    def public_reference_tokens(self) -> frozenset[str]:
        return self.public_identity.reference_tokens

    def matches_public_reference(self, value: Any) -> bool:
        """Match declared public aliases; labels are executable class names only."""
        reference = identity_token(value)
        return bool(reference) and reference in self.public_reference_tokens

    @cached_property
    def _canonical_key(self) -> str:
        # Sorting/union uses the full canonical content, not a replacement
        # hash. Lifetime follows this immutable entry; public dicts stay fresh.
        return _canonical_json(self.to_dict())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "public_id": self.public_id,
            "capabilities": list(self.capabilities),
            "label": self.label,
            **({"description": self.description} if self.description else {}),
            "aliases": list(self.aliases),
            "domain_types": list(self.domain_types),
            "range_types": list(self.range_types),
            "value_types": list(self.value_types),
            "units": list(self.units),
            "unit_families": list(self.unit_families),
            "scope_kinds": list(self.scope_kinds),
            "directions": list(self.directions),
            "source_id": self.source_id,
            "source_digest": self.source_digest,
            **({"semantic_source_id": self.semantic_source_id} if self.semantic_source_id else {}),
        }

    def to_public_dict(self) -> Dict[str, Any]:
        """Return schema-only metadata safe to place in an observation."""

        return {
            "public_id": self.public_id,
            "label": self.label,
            **({"description": self.description} if self.description else {}),
            "aliases": list(self.aliases),
            "capabilities": list(self.capabilities),
            "datatype": self.datatype,
            "value_types": list(self.value_types),
            "units": list(self.units),
            "unit_families": list(self.unit_families),
            "scope_kinds": list(self.scope_kinds),
            "directions": list(self.directions),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SchemaEntry":
        return cls(
            public_id=value.get("public_id", ""),
            capabilities=tuple(value.get("capabilities") or ()),
            label=value.get("label", ""),
            description=value.get("description", ""),
            semantic_source_id=value.get("semantic_source_id", ""),
            aliases=tuple(value.get("aliases") or ()),
            domain_types=tuple(value.get("domain_types") or ()),
            range_types=tuple(value.get("range_types") or ()),
            value_types=tuple(value.get("value_types") or ()),
            units=tuple(value.get("units") or ()),
            unit_families=tuple(value.get("unit_families") or ()),
            scope_kinds=tuple(value.get("scope_kinds") or ("entity_set", "entity")),
            directions=tuple(value.get("directions") or ()),
            source_id=value.get("source_id", ""),
            source_digest=value.get("source_digest", ""),
        )


@dataclass(frozen=True)
class SchemaInventory:
    """Deduplicated schema facts for a scope, with explicit coverage.

    This is the single normalization boundary for providers. Repeated member
    features merge here; providers never paginate or grant action authority.
    ``complete=False`` permits positive observations, not absence proofs.
    """

    scope: SchemaScope
    entries: Tuple[SchemaEntry, ...]
    bindings: Tuple[SchemaBinding, ...]
    complete: bool = False
    mode: str = ""
    source_digest: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.scope, SchemaScope):
            raise ValueError("schema_inventory_scope_invalid")
        unique_entries: Dict[str, SchemaEntry] = {}
        seen_entry_objects: set[int] = set()
        for entry in self.entries:
            if not isinstance(entry, SchemaEntry):
                raise ValueError("schema_inventory_entry_invalid")
            # Providers may reuse frozen facts without dropping source rows.
            if type(entry) is SchemaEntry:
                if id(entry) in seen_entry_objects:
                    continue
                seen_entry_objects.add(id(entry))
            key = entry._canonical_key if type(entry) is SchemaEntry else _canonical_json(entry.to_dict())
            unique_entries[key] = entry
        by_id: Dict[str, SchemaEntry] = {}
        for key in sorted(unique_entries):
            entry = unique_entries[key]
            previous = by_id.get(entry.public_id)
            if previous is None or previous == entry:
                by_id[entry.public_id] = entry
                continue
            if previous.label and entry.label and previous.label != entry.label:
                raise ValueError(f"schema_inventory_label_conflict:{entry.public_id}")
            if previous.description and entry.description and previous.description != entry.description:
                raise ValueError(f"schema_inventory_description_conflict:{entry.public_id}")
            if previous.semantic_source_id and entry.semantic_source_id and previous.semantic_source_id != entry.semantic_source_id:
                raise ValueError(f"schema_inventory_semantic_source_conflict:{entry.public_id}")
            union_fields = (
                "capabilities", "aliases", "domain_types", "range_types",
                "value_types", "units", "unit_families", "scope_kinds", "directions",
            )
            merged = {
                name: _strings((*getattr(previous, name), *getattr(entry, name)))
                for name in union_fields
            }
            by_id[entry.public_id] = replace(
                previous,
                **merged,
                label=previous.label or entry.label,
                description=previous.description or entry.description,
                semantic_source_id=previous.semantic_source_id or entry.semantic_source_id,
                source_id=";".join(_strings((previous.source_id, entry.source_id))),
                source_digest=_digest(_strings((previous.source_digest, entry.source_digest))),
            )
        by_binding: Dict[Tuple[str, str], SchemaBinding] = {}
        for binding in self.bindings:
            if not isinstance(binding, SchemaBinding):
                raise ValueError("schema_inventory_binding_invalid")
            key = (binding.entry_id, binding.direction)
            previous = by_binding.get(key)
            if type(binding) is SchemaBinding and previous is binding:
                continue  # This exact immutable binding already passed all checks.
            if binding.availability == "empty" and (not self.complete or self.scope.kind not in {"entity", "entity_set"}):
                raise ValueError("schema_empty_binding_requires_complete_entity_scope")
            entry = by_id.get(binding.entry_id)
            if entry is None:
                raise ValueError(f"schema_binding_entry_missing:{binding.entry_id}")
            if self.scope.kind not in entry.scope_kinds:
                raise ValueError(f"schema_binding_scope_mismatch:{binding.entry_id}")
            if set(binding.capabilities) - set(entry.capabilities):
                raise ValueError(f"schema_binding_capability_mismatch:{binding.entry_id}")
            if binding.direction and binding.direction not in entry.directions:
                raise ValueError(f"schema_binding_direction_mismatch:{binding.entry_id}")
            if entry.value_types and set(binding.value_types) - set(entry.value_types):
                raise ValueError(f"schema_binding_type_mismatch:{binding.entry_id}")
            if entry.unit_families and set(binding.unit_families) - set(entry.unit_families):
                raise ValueError(f"schema_binding_unit_mismatch:{binding.entry_id}")
            if previous is not None and previous.availability != binding.availability:
                raise ValueError("schema_binding_availability_conflict")
            by_binding[key] = binding if previous is None else replace(
                previous,
                capabilities=_strings((*previous.capabilities, *binding.capabilities)),
                value_types=_strings((*previous.value_types, *binding.value_types)),
                unit_families=_strings((*previous.unit_families, *binding.unit_families)),
                source_id=";".join(_strings((previous.source_id, binding.source_id))),
            )
        object.__setattr__(self, "entries", tuple(by_id[key] for key in sorted(by_id)))
        object.__setattr__(self, "bindings", tuple(by_binding[key] for key in sorted(by_binding)))
        object.__setattr__(self, "complete", bool(self.complete))
        object.__setattr__(self, "mode", _text(self.mode))
        object.__setattr__(self, "source_digest", _text(self.source_digest))

    @property
    def reachable_entry_ids(self) -> Tuple[str, ...]:
        return _strings(binding.entry_id for binding in self.bindings)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scope": self.scope.to_dict(),
            "entries": [entry.to_dict() for entry in self.entries],
            "bindings": [binding.to_dict() for binding in self.bindings],
            "complete": self.complete,
            "mode": self.mode,
            "source_digest": self.source_digest,
        }

    @cached_property
    def digest(self) -> str:
        return _digest(self.to_dict())

    def schema_view(self, taxonomy_digest: str) -> "SchemaView":
        return SchemaView(
            set_id=self.scope.id,
            scope_kind=self.scope.kind,
            taxonomy_digest=taxonomy_digest,
            reachable_entry_ids=self.reachable_entry_ids,
            bindings=self.bindings,
            inventory_mode=self.mode,
            inventory_complete=self.complete,
            source_digest=self.source_digest,
            schema_signature=self.digest,
        )


@dataclass(frozen=True)
class SchemaCategory:
    """One frozen semantic category or one frozen leaf page."""

    category_id: str
    capabilities: Tuple[str, ...]
    label: str
    description: str = ""
    parent_id: str = ""
    child_ids: Tuple[str, ...] = ()
    entry_ids: Tuple[str, ...] = ()
    page_ids: Tuple[str, ...] = ()
    is_page: bool = False
    page_index: int = 0

    def __post_init__(self) -> None:
        category_id = _text(self.category_id)
        capabilities = _strings(
            _text(value).lower() for value in self.capabilities or ()
        )
        if not category_id:
            raise ValueError("schema_category_id_empty")
        if not capabilities:
            raise ValueError(
                f"schema_category_capabilities_empty:{category_id}"
            )
        invalid = sorted(set(capabilities) - SCHEMA_ENTRY_CAPABILITIES)
        if invalid:
            raise ValueError(
                f"schema_category_capability_invalid:{category_id}:{invalid[0]}"
            )
        object.__setattr__(self, "category_id", category_id)
        object.__setattr__(self, "capabilities", capabilities)
        object.__setattr__(self, "label", _text(self.label))
        object.__setattr__(self, "description", _text(self.description))
        object.__setattr__(self, "parent_id", _text(self.parent_id))
        object.__setattr__(self, "child_ids", _strings(self.child_ids))
        object.__setattr__(self, "entry_ids", _strings(self.entry_ids))
        object.__setattr__(self, "page_ids", _strings(self.page_ids))
        object.__setattr__(self, "is_page", bool(self.is_page))
        object.__setattr__(self, "page_index", int(self.page_index or 0))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category_id": self.category_id,
            "capabilities": list(self.capabilities),
            "label": self.label,
            "description": self.description,
            "parent_id": self.parent_id,
            "child_ids": list(self.child_ids),
            "entry_ids": list(self.entry_ids),
            "page_ids": list(self.page_ids),
            "is_page": self.is_page,
            "page_index": self.page_index,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SchemaCategory":
        # ``capability`` is accepted only while reading an early v2 artifact.
        # Runtime/category serialization is canonical and always plural so one
        # field taxonomy can authorize filter, order, and project together.
        legacy_capability = _text(value.get("capability", "")).lower()
        return cls(
            category_id=value.get("category_id", ""),
            capabilities=tuple(
                value.get("capabilities")
                or ((legacy_capability,) if legacy_capability else ())
            ),
            label=value.get("label", ""),
            description=value.get("description", ""),
            parent_id=value.get("parent_id", ""),
            child_ids=tuple(value.get("child_ids") or ()),
            entry_ids=tuple(value.get("entry_ids") or ()),
            page_ids=tuple(value.get("page_ids") or ()),
            is_page=bool(value.get("is_page")),
            page_index=int(value.get("page_index") or 0),
        )


@dataclass(frozen=True)
class SchemaTaxonomy:
    """Validated immutable taxonomy shared by every set projection."""

    provider_id: str
    entries: Tuple[SchemaEntry, ...]
    categories: Tuple[SchemaCategory, ...]
    root_ids: Tuple[str, ...]
    policy: SchemaNavigationPolicy = SchemaNavigationPolicy()
    source_digest: str = ""
    schema_version: str = SCHEMA_DISCLOSURE_VERSION

    def __post_init__(self) -> None:
        provider_id = _text(self.provider_id)
        if not provider_id:
            raise ValueError("schema_taxonomy_provider_id_empty")
        entries = tuple(
            sorted(
                (
                    entry
                    if isinstance(entry, SchemaEntry)
                    else SchemaEntry.from_dict(entry)
                    for entry in self.entries or ()
                ),
                key=lambda item: item.public_id,
            )
        )
        raw_categories = tuple(
            category
            if isinstance(category, SchemaCategory)
            else SchemaCategory.from_dict(category)
            for category in self.categories or ()
        )
        by_id = {category.category_id: category for category in raw_categories}
        if len(by_id) != len(raw_categories):
            raise ValueError("schema_taxonomy_category_duplicate")
        normalized_categories = []
        for category in raw_categories:
            page_ids = tuple(
                sorted(
                    category.page_ids,
                    key=lambda page_id: (
                        int(by_id[page_id].page_index)
                        if page_id in by_id
                        else 0,
                        page_id,
                    ),
                )
            )
            normalized_categories.append(
                replace(category, page_ids=page_ids)
                if page_ids != category.page_ids
                else category
            )
        categories = tuple(
            sorted(normalized_categories, key=lambda item: item.category_id)
        )
        roots = _strings(self.root_ids)
        policy = (
            self.policy
            if isinstance(self.policy, SchemaNavigationPolicy)
            else SchemaNavigationPolicy(**dict(self.policy or {}))
        )
        object.__setattr__(self, "provider_id", provider_id)
        object.__setattr__(self, "entries", entries)
        object.__setattr__(self, "categories", categories)
        object.__setattr__(self, "root_ids", roots)
        object.__setattr__(self, "policy", policy)
        object.__setattr__(self, "source_digest", _text(self.source_digest))
        object.__setattr__(self, "schema_version", _text(self.schema_version))
        self._validate()

    @cached_property
    def _entry_by_id(self) -> Dict[str, SchemaEntry]:
        return {entry.public_id: entry for entry in self.entries}

    @cached_property
    def _category_by_id(self) -> Dict[str, SchemaCategory]:
        return {category.category_id: category for category in self.categories}

    @cached_property
    def _terminal_by_entry_capability(self) -> Dict[Tuple[str, str], str]:
        output: Dict[Tuple[str, str], str] = {}
        for category in self.categories:
            for entry_id in category.entry_ids:
                for capability in category.capabilities:
                    output[(entry_id, capability)] = category.category_id
        return output

    def _validate(self) -> None:
        entry_ids = [entry.public_id for entry in self.entries]
        if len(entry_ids) != len(set(entry_ids)):
            raise ValueError("schema_taxonomy_entry_duplicate")
        category_by_id = {item.category_id: item for item in self.categories}
        entry_by_id = {item.public_id: item for item in self.entries}
        if not self.root_ids and self.categories:
            raise ValueError("schema_taxonomy_roots_empty")
        unknown_roots = sorted(set(self.root_ids) - set(category_by_id))
        if unknown_roots:
            raise ValueError(f"schema_taxonomy_root_unknown:{unknown_roots[0]}")

        referenced: Dict[str, str] = {}
        membership: Dict[Tuple[str, str], str] = {}
        for category in self.categories:
            modes = sum(
                bool(values)
                for values in (
                    category.child_ids,
                    category.entry_ids,
                    category.page_ids,
                )
            )
            if modes > 1:
                raise ValueError(
                    f"schema_category_terminal_mode_conflict:{category.category_id}"
                )
            if category.is_page:
                if category.page_index <= 0 or category.child_ids or category.page_ids:
                    raise ValueError(
                        f"schema_category_page_invalid:{category.category_id}"
                    )
                if not category.parent_id:
                    raise ValueError(
                        f"schema_category_page_parent_missing:{category.category_id}"
                    )
                if len(category.entry_ids) > self.policy.page_size:
                    raise ValueError(
                        f"schema_category_page_over_budget:{category.category_id}"
                    )
            elif category.page_index:
                raise ValueError(
                    f"schema_category_nonpage_index:{category.category_id}"
                )
            if len(category.child_ids) > self.policy.max_children_per_category:
                raise ValueError(
                    f"schema_category_children_over_budget:{category.category_id}"
                )

            for child_id in (*category.child_ids, *category.page_ids):
                child = category_by_id.get(child_id)
                if child is None:
                    raise ValueError(
                        f"schema_category_child_unknown:{category.category_id}:{child_id}"
                    )
                expected_page = child_id in category.page_ids
                if child.is_page != expected_page:
                    raise ValueError(
                        f"schema_category_child_kind_mismatch:{category.category_id}:{child_id}"
                    )
                if child.parent_id != category.category_id:
                    raise ValueError(
                        f"schema_category_parent_mismatch:{child_id}:{category.category_id}"
                    )
                if child.capabilities != category.capabilities:
                    raise ValueError(
                        f"schema_category_capability_mismatch:{child_id}"
                    )
                if child_id in referenced:
                    raise ValueError(f"schema_category_multiple_parents:{child_id}")
                referenced[child_id] = category.category_id

            for entry_id in category.entry_ids:
                entry = entry_by_id.get(entry_id)
                if entry is None:
                    raise ValueError(
                        f"schema_category_entry_unknown:{category.category_id}:{entry_id}"
                    )
                unsupported = sorted(
                    set(category.capabilities) - set(entry.capabilities)
                )
                if unsupported:
                    raise ValueError(
                        f"schema_category_entry_capability_mismatch:{category.category_id}:{entry_id}"
                    )
                for capability in category.capabilities:
                    key = (entry_id, capability)
                    if key in membership:
                        raise ValueError(
                            f"schema_entry_capability_duplicate_path:{entry_id}:{capability}"
                        )
                    membership[key] = category.category_id

        for root_id in self.root_ids:
            root = category_by_id[root_id]
            if root.parent_id or root.is_page:
                raise ValueError(f"schema_taxonomy_root_invalid:{root_id}")
        for category in self.categories:
            if category.category_id not in self.root_ids:
                if category.category_id not in referenced:
                    raise ValueError(
                        f"schema_category_disconnected:{category.category_id}"
                    )
            elif category.category_id in referenced:
                raise ValueError(
                    f"schema_taxonomy_root_referenced:{category.category_id}"
                )

        for entry in self.entries:
            for capability in entry.capabilities:
                if (entry.public_id, capability) not in membership:
                    raise ValueError(
                        f"schema_entry_capability_unmapped:{entry.public_id}:{capability}"
                    )

        for category in self.categories:
            seen = set()
            current = category
            semantic_depth = 0
            while True:
                if current.category_id in seen:
                    raise ValueError(
                        f"schema_taxonomy_cycle:{category.category_id}"
                    )
                seen.add(current.category_id)
                # Capability roots are virtual and auto-projected by the
                # navigator, so they consume no public Expand action and must
                # not consume the semantic-depth budget either.
                if not current.is_page and current.parent_id:
                    semantic_depth += 1
                if not current.parent_id:
                    if current.category_id not in self.root_ids:
                        raise ValueError(
                            f"schema_category_path_root_invalid:{category.category_id}"
                        )
                    break
                parent = category_by_id.get(current.parent_id)
                if parent is None:
                    raise ValueError(
                        f"schema_category_parent_unknown:{current.category_id}"
                    )
                current = parent
            if semantic_depth > self.policy.max_semantic_depth:
                raise ValueError(
                    f"schema_category_depth_over_budget:{category.category_id}"
                )

        capability_counts = {
            capability: sum(
                1 for entry in self.entries if capability in entry.capabilities
            )
            for capability in SCHEMA_ENTRY_CAPABILITIES
        }
        for category in self.categories:
            if (
                not category.is_page
                and category.entry_ids
                and any(
                    capability_counts.get(capability, 0)
                    > self.policy.direct_display_threshold
                    for capability in category.capabilities
                )
                and len(category.entry_ids) > self.policy.leaf_entry_budget
            ):
                raise ValueError(
                    f"schema_category_leaf_over_budget:{category.category_id}"
                )

    @cached_property
    def digest(self) -> str:
        return _digest(self.to_dict(include_digest=False))

    @property
    def capabilities(self) -> Tuple[str, ...]:
        return tuple(
            sorted(
                {
                    capability
                    for root_id in self.root_ids
                    for capability in self._category_by_id[root_id].capabilities
                }
            )
        )

    def entry(self, public_id: Any) -> Optional[SchemaEntry]:
        return self._entry_by_id.get(_text(public_id))

    @cached_property
    def public_reference_index(self) -> Dict[str, Tuple[SchemaEntry, ...]]:
        index: Dict[str, list[SchemaEntry]] = {}
        for entry in self.entries:
            for token in entry.public_reference_tokens:
                index.setdefault(token, []).append(entry)
        return {token: tuple(entries) for token, entries in index.items()}

    def resolve_entry_identity(self, value: Any, capability: str = "") -> IdentityResolution:
        exact = self.entry(value)
        if exact is not None:
            matches = [exact] if not capability or exact.supports(capability) else []
        else:
            matches = [entry for entry in self.public_reference_index.get(identity_token(value), ())
                       if not capability or entry.supports(capability)]
        return resolve_public_identity(value, (entry.public_identity for entry in matches))

    def resolve_entry_reference(self, value: Any, capability: str = "") -> Optional[SchemaEntry]:
        return self.entry(self.resolve_entry_identity(value, capability).public_id)

    def category(self, category_id: Any) -> Optional[SchemaCategory]:
        return self._category_by_id.get(_text(category_id))

    def root_ids_for(self, capability: Any) -> Tuple[str, ...]:
        normalized = _text(capability).lower()
        return tuple(
            root_id
            for root_id in self.root_ids
            if normalized in self._category_by_id[root_id].capabilities
        )

    def entry_ids_for(self, capability: Any) -> Tuple[str, ...]:
        normalized = _text(capability).lower()
        return tuple(
            entry.public_id
            for entry in self.entries
            if normalized in entry.capabilities
        )

    def path_for(self, public_id: Any, capability: Any) -> Tuple[str, ...]:
        entry_id = _text(public_id)
        normalized = _text(capability).lower()
        terminal_id = self._terminal_by_entry_capability.get(
            (entry_id, normalized)
        )
        if not terminal_id:
            return ()
        output = []
        current = self._category_by_id[terminal_id]
        while True:
            output.append(current.category_id)
            if not current.parent_id:
                break
            current = self._category_by_id[current.parent_id]
        return tuple(reversed(output))

    def to_dict(self, *, include_digest: bool = True) -> Dict[str, Any]:
        payload = {
            "schema_version": self.schema_version,
            "provider_id": self.provider_id,
            "source_digest": self.source_digest,
            "policy": self.policy.to_dict(),
            "root_ids": list(self.root_ids),
            "entries": [entry.to_dict() for entry in self.entries],
            "categories": [category.to_dict() for category in self.categories],
        }
        if include_digest:
            payload["digest"] = self.digest
        return payload


@dataclass(frozen=True)
class SchemaView:
    """Set-scoped projection over one immutable schema taxonomy."""

    set_id: str
    taxonomy_digest: str
    reachable_entry_ids: Tuple[str, ...]
    schema_signature: str = ""
    inventory_mode: str = ""
    inventory_complete: bool = False
    source_digest: str = ""
    schema_version: str = SCHEMA_DISCLOSURE_VERSION
    scope_kind: str = "entity_set"
    bindings: Tuple[SchemaBinding, ...] = ()

    def __post_init__(self) -> None:
        set_id = _text(self.set_id)
        taxonomy_digest = _text(self.taxonomy_digest)
        if not set_id:
            raise ValueError("schema_view_set_id_empty")
        if not taxonomy_digest:
            raise ValueError("schema_view_taxonomy_digest_empty")
        scope = SchemaScope(self.scope_kind, set_id)
        bindings = tuple(
            sorted(
                (
                    binding if isinstance(binding, SchemaBinding)
                    else SchemaBinding(**dict(binding))
                    for binding in self.bindings
                ),
                key=lambda item: (item.entry_id, item.direction),
            )
        )
        if len({(item.entry_id, item.direction) for item in bindings}) != len(bindings):
            raise ValueError("schema_view_binding_duplicate")
        if bindings and set(self.reachable_entry_ids) != {item.entry_id for item in bindings}:
            raise ValueError("schema_view_binding_coverage_mismatch")
        if any(binding.availability == "empty" for binding in bindings) and (
                not self.inventory_complete or scope.kind not in {"entity", "entity_set"} or not self.source_digest):
            raise ValueError("schema_empty_binding_requires_complete_entity_scope")
        object.__setattr__(self, "scope_kind", scope.kind)
        object.__setattr__(self, "bindings", bindings)
        object.__setattr__(self, "set_id", set_id)
        object.__setattr__(self, "taxonomy_digest", taxonomy_digest)
        object.__setattr__(
            self,
            "reachable_entry_ids",
            _strings(self.reachable_entry_ids),
        )
        object.__setattr__(self, "schema_signature", _text(self.schema_signature))
        object.__setattr__(self, "inventory_mode", _text(self.inventory_mode))
        object.__setattr__(self, "inventory_complete", bool(self.inventory_complete))
        object.__setattr__(self, "source_digest", _text(self.source_digest))
        object.__setattr__(self, "schema_version", _text(self.schema_version))

    @cached_property
    def digest(self) -> str:
        return _digest(self.to_dict(include_digest=False))

    def to_dict(self, *, include_digest: bool = True) -> Dict[str, Any]:
        payload = {
            "schema_version": self.schema_version,
            "set_id": self.set_id,
            "scope_kind": self.scope_kind,
            "bindings": [binding.to_dict() for binding in self.bindings],
            "taxonomy_digest": self.taxonomy_digest,
            "reachable_entry_ids": list(self.reachable_entry_ids),
            "schema_signature": self.schema_signature,
            "inventory_mode": self.inventory_mode,
            "inventory_complete": self.inventory_complete,
            "source_digest": self.source_digest,
        }
        if include_digest:
            payload["digest"] = self.digest
        return payload

    @cached_property
    def _state_payload(self) -> "_SchemaViewPayload":
        return _SchemaViewPayload(self)

    def to_state_payload(self) -> Mapping[str, Any]:
        """Share validated immutable schema; public to_dict remains a copy."""
        return self._state_payload

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SchemaView":
        if isinstance(value, _SchemaViewPayload):
            # This private representation can only be made from an already
            # validated immutable view; its complete JSON content is frozen.
            return value._view
        payload = dict(value)
        expected_digest = payload.pop("digest", "")
        result = cls(**payload)
        if expected_digest and result.digest != expected_digest:
            raise ValueError("schema_view_digest_mismatch")
        return result


class _SchemaViewPayload(FrozenJSONDict):
    __slots__ = ("_view",)

    def __init__(self, view: SchemaView):
        if not isinstance(view, SchemaView):
            raise TypeError("schema_state_payload_view_required")
        super().__init__(view.to_dict())
        object.__setattr__(self, "_view", view)


@dataclass(frozen=True)
class SchemaPageSession:
    parent_category_id: str
    current_page_id: str
    seen_page_ids: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        parent_id = _text(self.parent_category_id)
        current_id = _text(self.current_page_id)
        if not parent_id or not current_id:
            raise ValueError("schema_page_session_invalid")
        seen = tuple(
            dict.fromkeys(
                _text(value)
                for value in (*self.seen_page_ids, current_id)
                if _text(value)
            )
        )
        object.__setattr__(self, "parent_category_id", parent_id)
        object.__setattr__(self, "current_page_id", current_id)
        object.__setattr__(self, "seen_page_ids", seen)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "parent_category_id": self.parent_category_id,
            "current_page_id": self.current_page_id,
            "seen_page_ids": list(self.seen_page_ids),
        }


@dataclass(frozen=True)
class SchemaNavigationState:
    taxonomy_digest: str
    view_digest: str
    expanded_category_ids: Tuple[str, ...] = ()
    page_sessions: Tuple[SchemaPageSession, ...] = ()
    schema_version: str = SCHEMA_DISCLOSURE_VERSION
    presentation_style: str = "legacy"

    def __post_init__(self) -> None:
        sessions = tuple(
            sorted(
                (
                    session
                    if isinstance(session, SchemaPageSession)
                    else SchemaPageSession(**dict(session))
                    for session in self.page_sessions or ()
                ),
                key=lambda item: item.parent_category_id,
            )
        )
        parent_ids = [session.parent_category_id for session in sessions]
        if len(parent_ids) != len(set(parent_ids)):
            raise ValueError("schema_page_session_duplicate")
        object.__setattr__(self, "taxonomy_digest", _text(self.taxonomy_digest))
        object.__setattr__(self, "view_digest", _text(self.view_digest))
        object.__setattr__(
            self,
            "expanded_category_ids",
            _strings(self.expanded_category_ids),
        )
        object.__setattr__(self, "page_sessions", sessions)
        object.__setattr__(self, "schema_version", _text(self.schema_version))

    @cached_property
    def digest(self) -> str:
        return _digest(self.to_dict(include_digest=False))

    @cached_property
    def sessions_by_parent(self) -> Dict[str, SchemaPageSession]:
        return {
            session.parent_category_id: session
            for session in self.page_sessions
        }

    def to_dict(self, *, include_digest: bool = True) -> Dict[str, Any]:
        payload = {
            "schema_version": self.schema_version,
            "taxonomy_digest": self.taxonomy_digest,
            "view_digest": self.view_digest,
            "expanded_category_ids": list(self.expanded_category_ids),
            "page_sessions": [session.to_dict() for session in self.page_sessions],
        }
        if self.presentation_style != "legacy":
            payload["presentation_style"] = self.presentation_style
        if include_digest:
            payload["digest"] = self.digest
        return payload

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SchemaNavigationState":
        payload = dict(value)
        expected_digest = payload.pop("digest", "")
        result = cls(**payload)
        if expected_digest and result.digest != expected_digest:
            raise ValueError("schema_navigation_digest_mismatch")
        return result


@dataclass(frozen=True)
class SchemaPageCursor:
    parent_category_id: str
    current_page_id: str
    next_page_id: str = ""
    seen_page_ids: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "parent_category_id": self.parent_category_id,
            "current_page_id": self.current_page_id,
            "next_page_id": self.next_page_id,
            "seen_page_ids": list(self.seen_page_ids),
        }


@dataclass(frozen=True)
class SchemaFrontier:
    taxonomy_digest: str
    view_digest: str
    state_digest: str
    visible_category_ids: Tuple[str, ...]
    visible_entry_ids: Tuple[str, ...]
    direct_entry_ids: Tuple[str, ...]
    categories: Tuple[Mapping[str, Any], ...]
    entries: Tuple[SchemaEntry, ...]
    page_cursors: Tuple[SchemaPageCursor, ...] = ()
    schema_version: str = SCHEMA_DISCLOSURE_VERSION
    bindings: Tuple[SchemaBinding, ...] = ()
    scope_kind: str = "entity_set"
    scope_id: str = ""
    inventory_complete: bool = False
    presentation_style: str = "legacy"
    inventory_mode: str = ""
    presentation_groups: Tuple[Mapping[str, Any], ...] = ()
    entry_groups: Tuple[Tuple[str, str], ...] = ()
    category_reference_mode: str = "id"
    category_display_names: Tuple[Tuple[str, str], ...] = ()

    @cached_property
    def next_page_ids(self) -> Tuple[str, ...]:
        return tuple(
            cursor.next_page_id
            for cursor in self.page_cursors
            if cursor.next_page_id
        )

    def to_runtime_dict(self) -> Dict[str, Any]:
        """Return bounded schema-only state safe for runtime/SFT prompts."""

        return {
            "schema_version": self.schema_version,
            **({"category_reference_mode": self.category_reference_mode,
                "category_display_names": dict(self.category_display_names)}
               if self.category_reference_mode != "id" else {}),
            **({"presentation_style": self.presentation_style,
                "inventory_mode": self.inventory_mode,
                "presentation_groups": [dict(group) for group in self.presentation_groups],
                "entry_groups": dict(self.entry_groups)}
               if self.presentation_style != "legacy" else {}),
            "scope": {"kind": self.scope_kind, "id": self.scope_id},
            **({"inventory_complete": True} if self.inventory_complete else {}),
            "taxonomy_digest": self.taxonomy_digest,
            "view_digest": self.view_digest,
            "state_digest": self.state_digest,
            "visible_category_ids": list(self.visible_category_ids),
            "visible_entry_ids": list(self.visible_entry_ids),
            "direct_entry_ids": list(self.direct_entry_ids),
            "categories": [dict(category) for category in self.categories],
            "entries": [entry.to_public_dict() for entry in self.entries],
            "bindings": [binding.to_dict() for binding in self.bindings],
            "page_cursors": [cursor.to_dict() for cursor in self.page_cursors],
            "next_page_ids": list(self.next_page_ids),
        }


@dataclass(frozen=True)
class SchemaNavigationDecision:
    ok: bool
    status: str
    reason: str = ""
    category_id: str = ""
    entry_id: str = ""
    capability: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "status": self.status,
            "reason": self.reason,
            "category_id": self.category_id,
            "entry_id": self.entry_id,
            "capability": self.capability,
        }


@dataclass(frozen=True)
class SchemaNavigationTransition:
    ok: bool
    reason: str
    state: SchemaNavigationState


@dataclass
class _SchemaProjection:
    validated: bool = False
    reachability: Optional[Dict[str, Tuple[str, ...]]] = None
    frontier: Optional[Tuple[SchemaView, SchemaNavigationState, SchemaFrontier]] = None
    routes: Optional[Dict[str, Tuple[str, ...]]] = None
    groups: Optional[Dict[str, str]] = None
    reachability_route_digest: str = ""


class SchemaNavigator:
    """Pure v2 taxonomy projection and progressive disclosure state machine."""

    _PROJECTION_CACHE_SIZE = 8

    def __init__(self, taxonomy: SchemaTaxonomy, *, presentation_style: str = "legacy",
                 category_reference_mode: str = "id") -> None:
        if not isinstance(taxonomy, SchemaTaxonomy):
            raise TypeError("schema_navigator_taxonomy_invalid")
        self.taxonomy = taxonomy
        if presentation_style not in {"legacy", "compact_v1"}:
            raise ValueError("schema_presentation_style_invalid")
        self.presentation_style = presentation_style
        from .category_references import CATEGORY_REFERENCE_MODES
        if category_reference_mode not in CATEGORY_REFERENCE_MODES:
            raise ValueError("category_reference_mode_invalid")
        self.category_reference_mode = category_reference_mode
        self._projection_taxonomy = taxonomy
        self._projections: OrderedDict[str, _SchemaProjection] = OrderedDict()

    def _projection_for(self, view: SchemaView) -> _SchemaProjection:
        if self._projection_taxonomy is not self.taxonomy:
            self._projections.clear()
            self._projection_taxonomy = self.taxonomy
        if type(view) is not SchemaView:
            return _SchemaProjection()
        # The digest pins scope, coverage, bindings and evidence, not just IDs.
        projection = self._projections.get(view.digest)
        if projection is None:
            projection = self._projections[view.digest] = _SchemaProjection()
            if len(self._projections) > self._PROJECTION_CACHE_SIZE:
                self._projections.popitem(last=False)
        else:
            self._projections.move_to_end(view.digest)
        return projection

    def initial_state(self, view: SchemaView) -> SchemaNavigationState:
        self._validate_view(view)
        return SchemaNavigationState(
            taxonomy_digest=self.taxonomy.digest,
            view_digest=view.digest,
            presentation_style=self.presentation_style,
        )

    @profile_operation("schema.view_validate")
    def _validate_view(self, view: SchemaView) -> None:
        if not isinstance(view, SchemaView):
            raise TypeError("schema_view_invalid")
        if view.taxonomy_digest != self.taxonomy.digest:
            raise ValueError("taxonomy_digest_mismatch")
        projection = self._projection_for(view)
        if projection.validated:
            profile_count("schema.view_cache.hit")
            return
        profile_count("schema.view_cache.miss")
        unknown = sorted(
            key for key in view.reachable_entry_ids if key not in self.taxonomy._entry_by_id
        )
        if unknown:
            raise ValueError(f"schema_view_entry_unknown:{unknown[0]}")
        if set(view.reachable_entry_ids) != {binding.entry_id for binding in view.bindings}:
            raise ValueError("schema_view_bindings_missing")
        # Reuse the provider boundary's validation; a view cannot manufacture
        # a capability, direction or scope absent from the pinned taxonomy.
        SchemaInventory(
            SchemaScope(view.scope_kind, view.set_id),
            tuple(self.taxonomy._entry_by_id[key] for key in view.reachable_entry_ids),
            view.bindings,
            complete=view.inventory_complete, source_digest=view.source_digest,
        )
        projection.validated = True

    def _validate_state(
        self,
        view: SchemaView,
        state: SchemaNavigationState,
    ) -> None:
        self._validate_view(view)
        if not isinstance(state, SchemaNavigationState):
            raise TypeError("schema_navigation_state_invalid")
        if state.presentation_style != self.presentation_style:
            raise ValueError("schema_presentation_style_mismatch")
        if state.taxonomy_digest != self.taxonomy.digest:
            raise ValueError("taxonomy_digest_mismatch")
        if state.view_digest != view.digest:
            raise ValueError("schema_view_digest_mismatch")
        unknown = sorted(
            key for key in state.expanded_category_ids if key not in self.taxonomy._category_by_id
        )
        if unknown:
            raise ValueError(f"schema_state_category_unknown:{unknown[0]}")
        expanded = set(state.expanded_category_ids)
        for category_id in expanded:
            category = self.taxonomy._category_by_id[category_id]
            if category.parent_id and category.parent_id not in self.taxonomy.root_ids:
                if category.parent_id not in expanded:
                    raise ValueError("schema_state_expansion_disconnected")
        reachable = self._reachable_ids_by_category(
            self._disclosure_view(view, expanded), route_view=view,
        )
        for session in state.page_sessions:
            parent = self.taxonomy.category(session.parent_category_id)
            if parent is None or not parent.page_ids or parent.category_id not in expanded:
                raise ValueError("schema_state_page_parent_invalid")
            pages = tuple(page for page in parent.page_ids if reachable.get(page))
            if session.current_page_id not in pages:
                raise ValueError("schema_state_page_current_invalid")
            expected = pages[:pages.index(session.current_page_id) + 1]
            if session.seen_page_ids != expected or not set(expected).issubset(expanded):
                raise ValueError("schema_state_page_history_invalid")

    @profile_operation("schema.reachability")
    def _reachable_ids_by_category(
        self,
        view: SchemaView,
        *,
        route_view: Optional[SchemaView] = None,
    ) -> Dict[str, Tuple[str, ...]]:
        route_view = route_view or view
        projection = self._projection_for(view)
        if (projection.reachability is not None
                and projection.reachability_route_digest == route_view.digest):
            profile_count("schema.reachability_cache.hit")
            return projection.reachability
        profile_count("schema.reachability_cache.miss")
        category_by_id = self.taxonomy._category_by_id
        profile_count("schema.reachability.bindings", len(view.bindings))
        allowed: Dict[str, set[str]] = {}
        for binding in view.bindings:
            allowed.setdefault(binding.entry_id, set()).update(binding.capabilities)
        # The frozen taxonomy already validates a unique terminal and parent
        # chain for each (entry, capability). Project those paths instead of
        # visiting every unrelated category for each set. Missing map keys
        # mean empty projections; all consumers use .get(), never iteration.
        terminal_by_entry = self.taxonomy._terminal_by_entry_capability
        routes = self._presentation_routes(route_view)[0] if self.presentation_style == "compact_v1" else {}
        projected: Dict[str, set[str]] = {}
        for entry_id, capabilities in allowed.items():
            terminal_ids = ({routes[entry_id][-1]} if routes else {
                terminal_by_entry[(entry_id, capability)]
                for capability in capabilities
                if (entry_id, capability) in terminal_by_entry
            })
            for category_id in terminal_ids:
                while category_id:
                    members = projected.setdefault(category_id, set())
                    if entry_id in members:
                        # An already traversed path also covered its ancestors.
                        break
                    members.add(entry_id)
                    category_id = category_by_id[category_id].parent_id
        profile_count("schema.reachability.categories_walked", len(projected))
        memo = {category_id: tuple(sorted(members))
                for category_id, members in projected.items()}
        projection.reachability = memo
        projection.reachability_route_digest = route_view.digest
        return memo

    def _presentation_routes(self, view: SchemaView):
        """Select once from existing taxonomy paths, never from a next action."""
        projection = self._projection_for(view)
        if projection.routes is not None:
            return projection.routes, projection.groups
        caps_by_entry: Dict[str, set[str]] = {}
        for binding in view.bindings:
            caps_by_entry.setdefault(binding.entry_id, set()).update(binding.capabilities)
        routes, groups = {}, {}
        for entry_id, capabilities in caps_by_entry.items():
            group = schema_presentation_group(
                capabilities, scope_kind=view.scope_kind, scope_id=view.set_id,
            )
            priorities = {
                "relations": ("hop",),
                "features": ("filter", "order", "project"),
                "fact_features": ("qualify", "filter", "project"),
                "classes": ("class_select",),
                "identities": ("identity_select",),
            }[group]
            path = next((self.taxonomy.path_for(entry_id, capability)
                         for capability in (*priorities, *sorted(capabilities))
                         if capability in capabilities and self.taxonomy.path_for(entry_id, capability)), ())
            if not path:
                raise ValueError("schema_entry_path_missing:" + entry_id)
            routes[entry_id], groups[entry_id] = path, group
        projection.routes, projection.groups = routes, groups
        return routes, groups

    def _disclosure_path(self, view: SchemaView, entry_id: str, capability: str) -> Tuple[str, ...]:
        if self.presentation_style == "compact_v1":
            return self._presentation_routes(view)[0].get(entry_id, ())
        return self.taxonomy.path_for(entry_id, capability)

    @profile_operation("schema.frontier")
    def frontier(
        self,
        view: SchemaView,
        state: SchemaNavigationState,
    ) -> SchemaFrontier:
        projection = self._projection_for(view)
        cached = projection.frontier
        if (cached is not None and type(view) is SchemaView
                and type(state) is SchemaNavigationState
                and cached[0] is view and cached[1] == state):
            profile_count("schema.frontier_cache.hit")
            # Entries/bindings/cursors are immutable. Category dictionaries
            # are public mutable output and must never alias the cached copy.
            return replace(cached[2], categories=copy.deepcopy(cached[2].categories),
                           presentation_groups=copy.deepcopy(cached[2].presentation_groups))
        profile_count("schema.frontier_cache.miss")
        result = self._build_frontier(view, state)
        # Retain one validated state per bounded view, not every visited page.
        # Identity gates reuse of the immutable view; external JSON restores
        # and any state/taxonomy changes still take the full validation path.
        projection.frontier = (
            view, state,
            replace(result, categories=copy.deepcopy(result.categories),
                    presentation_groups=copy.deepcopy(result.presentation_groups)),
        )
        return result

    def _empty_binding_root(self, binding: SchemaBinding) -> str:
        path = self.taxonomy.path_for(binding.entry_id, "hop")
        return path[0] if binding.availability == "empty" and path else ""

    def _disclosure_view(self, view: SchemaView, expanded: Iterable[str]) -> SchemaView:
        """Empty paths use the same taxonomy but require opening its root.

        Existing positive menus remain small. Opening the public root opts in
        to browsing complete-scope negative evidence through normal pages.
        """
        expanded = set(expanded)
        bindings = tuple(binding for binding in view.bindings
                         if not binding.availability or self._empty_binding_root(binding) in expanded)
        if bindings == view.bindings:
            return view
        return replace(view, bindings=bindings, reachable_entry_ids=_strings(binding.entry_id for binding in bindings))

    def _build_frontier(
        self,
        view: SchemaView,
        state: SchemaNavigationState,
    ) -> SchemaFrontier:
        self._validate_state(view, state)
        full_view = view
        closed_empty_roots = {}
        for binding in view.bindings:
            root = self._empty_binding_root(binding)
            if root and root not in state.expanded_category_ids:
                closed_empty_roots.setdefault(root, set()).add(binding.entry_id)
        view = self._disclosure_view(view, state.expanded_category_ids)
        reachable = set(view.reachable_entry_ids)
        reachable_by_category = self._reachable_ids_by_category(view, route_view=full_view)
        expanded = set(state.expanded_category_ids)
        sessions = state.sessions_by_parent
        visible_categories: list[str] = []
        visible_entries: set[str] = set()
        direct_entries: set[str] = set()
        page_cursors: list[SchemaPageCursor] = []
        bindings_by_entry: Dict[str, list[SchemaBinding]] = {}
        for binding in view.bindings:
            bindings_by_entry.setdefault(binding.entry_id, []).append(binding)

        def disclose(entry_ids: Iterable[str], capabilities: Iterable[str]) -> None:
            allowed = set(capabilities)
            for entry_id in entry_ids:
                if any(self.presentation_style == "compact_v1" or allowed.intersection(binding.capabilities)
                       for binding in bindings_by_entry.get(entry_id, ())):
                    # Categories select canonical entries, not separate pieces
                    # of authority for each action. An exact disclosed entry
                    # publishes all its existing scoped bindings below; never
                    # manufacture rights from the global entry capabilities.
                    visible_entries.add(entry_id)

        def add_category(category_id: str) -> None:
            if (
                reachable_by_category.get(category_id)
                and category_id not in visible_categories
            ):
                visible_categories.append(category_id)

        def nonempty_pages(category: SchemaCategory) -> Tuple[str, ...]:
            return tuple(
                page_id
                for page_id in category.page_ids
                if reachable_by_category.get(page_id)
            )

        def visit(category_id: str) -> None:
            if not reachable_by_category.get(category_id):
                return
            category = self.taxonomy._category_by_id[category_id]
            if category_id not in expanded:
                add_category(category_id)
                return
            if category.child_ids:
                for child_id in category.child_ids:
                    visit(child_id)
                return
            if category.page_ids:
                page_ids = nonempty_pages(category)
                if not page_ids:
                    return
                session = sessions.get(category_id)
                current_page_id = (
                    session.current_page_id
                    if session is not None
                    and session.current_page_id in page_ids
                    else page_ids[0]
                )
                current_index = page_ids.index(current_page_id)
                next_page_id = (
                    page_ids[current_index + 1]
                    if current_index + 1 < len(page_ids)
                    else ""
                )
                if next_page_id:
                    add_category(next_page_id)
                seen_page_ids = (
                    session.seen_page_ids
                    if session is not None
                    else (current_page_id,)
                )
                # A progressive page action discloses immutable schema facts.
                # Advancing the cursor must not revoke fields learned on an
                # earlier page, otherwise a model could browse past a field
                # and lose authorization to use it.
                for seen_page_id in seen_page_ids:
                    if seen_page_id in page_ids:
                        disclose(reachable_by_category.get(seen_page_id, ()), category.capabilities)
                page_cursors.append(
                    SchemaPageCursor(
                        parent_category_id=category_id,
                        current_page_id=current_page_id,
                        next_page_id=next_page_id,
                        seen_page_ids=seen_page_ids,
                    )
                )
                return
            disclose(reachable_by_category.get(category_id, ()), category.capabilities)

        large_root_ids: set[str] = set()
        presentation_groups = []
        if self.presentation_style == "compact_v1":
            routes, groups = self._presentation_routes(full_view)
            grouped_ids: Dict[str, set[str]] = {}
            for entry_id in reachable:
                grouped_ids.setdefault(groups[entry_id], set()).add(entry_id)
            # Opening negative-path evidence can make a formerly small group
            # heavy. Its initially disclosed positive entries stay public;
            # browsing more schema must not revoke an existing usable entry.
            positive_groups: Dict[str, set[str]] = {}
            for binding in full_view.bindings:
                if not binding.availability:
                    positive_groups.setdefault(groups[binding.entry_id], set()).add(binding.entry_id)
            for group, entry_ids in sorted(grouped_ids.items()):
                direct = view.scope_kind != "catalog" and len(entry_ids) <= self.taxonomy.policy.direct_display_threshold
                presentation_groups.append({"name": group, "entry_count": len(entry_ids),
                                            "display": "full" if direct else "grouped"})
                if direct:
                    direct_entries.update(entry_ids)
                    disclose(entry_ids, SCHEMA_ENTRY_CAPABILITIES)
                else:
                    large_root_ids.update(routes[entry_id][0] for entry_id in entry_ids)
                    positive_ids = positive_groups.get(group, set())
                    if view.scope_kind != "catalog" and len(positive_ids) <= self.taxonomy.policy.direct_display_threshold:
                        direct_entries.update(positive_ids)
                        disclose(positive_ids, SCHEMA_ENTRY_CAPABILITIES)
        for capability in (() if self.presentation_style == "compact_v1" else self.taxonomy.capabilities):
            capability_entries = {
                binding.entry_id
                for binding in view.bindings
                if binding.supports(capability)
            }
            if (
                len(capability_entries)
                <= self.taxonomy.policy.direct_display_threshold
            ):
                direct_entries.update(capability_entries)
                disclose(capability_entries, (capability,))
                continue
            large_root_ids.update(self.taxonomy.root_ids_for(capability))

        # A single category tree may intentionally serve several operations
        # (the normal field surface serves filter, order, and project).  Walk
        # each frozen root once so shared capabilities do not duplicate page
        # cursors or disclosure choices.
        for root_id in sorted(large_root_ids):
            root = self.taxonomy._category_by_id[root_id]
            # Capability roots are virtual containers.  They are projected
            # automatically so the public policy never learns a useless
            # ``Expand(schema_field)``-style action.
            if self.presentation_style == "compact_v1" and view.scope_kind == "catalog":
                visit(root_id)
            elif root.child_ids:
                for child_id in root.child_ids:
                    visit(child_id)
            else:
                # Small root leaves were handled by direct display above.
                # This fallback keeps malformed/legacy frozen artifacts
                # navigable without inventing a second topology owner.
                visit(root_id)

        if self.presentation_style == "compact_v1":
            # Every visible exact entry already publishes all currently
            # disclosable scoped bindings. Empty roots remain separate below.
            visible_categories = [cid for cid in visible_categories
                                  if self.taxonomy._category_by_id[cid].is_page
                                  or set(reachable_by_category.get(cid, ())) - visible_entries]
        visible_categories = sorted(
            set(visible_categories) | set(closed_empty_roots),
            key=lambda cid: (self.taxonomy._category_by_id[cid].label.casefold(), cid),
        )
        category_payloads = tuple(
            {
                "category_id": category_id,
                **({"presentation_groups": sorted({groups[entry_id]
                       for entry_id in closed_empty_roots.get(category_id, reachable_by_category.get(category_id, ()))})}
                   if self.presentation_style == "compact_v1" else {}),
                "capabilities": ["hop"] if category_id in closed_empty_roots else sorted({
                    capability
                    for entry_id in reachable_by_category.get(category_id, ())
                    for binding in bindings_by_entry[entry_id]
                    for capability in binding.capabilities
                    if capability in self.taxonomy._category_by_id[category_id].capabilities
                }),
                "label": ("Proven empty paths" if category_id in closed_empty_roots else self.taxonomy._category_by_id[category_id].label),
                "description": "Browse absent relations in this complete scope" if category_id in closed_empty_roots else self.taxonomy._category_by_id[
                    category_id
                ].description,
                "entry_count": len(closed_empty_roots.get(category_id, (
                    set(reachable_by_category.get(category_id, ())) - visible_entries
                    if self.presentation_style == "compact_v1" else reachable_by_category.get(category_id, ())
                ))),
                "is_page": self.taxonomy._category_by_id[category_id].is_page,
                "page_index": self.taxonomy._category_by_id[
                    category_id
                ].page_index,
            }
            for category_id in visible_categories
        )
        category_names = {}
        if self.category_reference_mode == "label_v1":
            from .category_references import publish_category_labels
            category_payloads = publish_category_labels(category_payloads, self.taxonomy, scope_kind=view.scope_kind)
            category_names = {item["category_id"]: item["selector"] for item in category_payloads}
            for cursor in page_cursors:
                for cid in (cursor.parent_category_id, cursor.current_page_id, cursor.next_page_id):
                    if cid and cid not in category_names:
                        category = self.taxonomy.category(cid)
                        row, = publish_category_labels((category.to_dict(),), self.taxonomy, scope_kind=view.scope_kind)
                        category_names[cid] = row["selector"]
        ordered_entry_ids = tuple(sorted(visible_entries))
        visible_bindings = tuple(
            binding for binding in view.bindings if binding.entry_id in visible_entries
        )
        return SchemaFrontier(
            taxonomy_digest=self.taxonomy.digest,
            view_digest=full_view.digest,
            state_digest=state.digest,
            visible_category_ids=tuple(visible_categories),
            visible_entry_ids=ordered_entry_ids,
            direct_entry_ids=tuple(sorted(direct_entries)),
            categories=category_payloads,
            entries=tuple(
                replace(
                    self.taxonomy._entry_by_id[entry_id],
                    capabilities=_strings(
                        capability for binding in bindings_by_entry[entry_id]
                        for capability in binding.capabilities
                    ),
                    scope_kinds=(view.scope_kind,),
                    value_types=_strings(value_type for binding in visible_bindings
                                         if binding.entry_id == entry_id
                                         for value_type in binding.value_types)
                    or self.taxonomy._entry_by_id[entry_id].value_types,
                    directions=_strings(binding.direction for binding in visible_bindings
                                        if binding.entry_id == entry_id),
                )
                for entry_id in ordered_entry_ids
            ),
            bindings=visible_bindings,
            scope_kind=view.scope_kind,
            scope_id=view.set_id,
            inventory_complete=full_view.inventory_complete,
            presentation_style=self.presentation_style,
            inventory_mode=full_view.inventory_mode,
            category_reference_mode=self.category_reference_mode,
            category_display_names=tuple(sorted(category_names.items())),
            presentation_groups=tuple(presentation_groups),
            entry_groups=tuple((entry_id, groups[entry_id]) for entry_id in ordered_entry_ids)
                         if self.presentation_style == "compact_v1" else (),
            page_cursors=tuple(
                sorted(
                    page_cursors,
                    key=lambda item: item.parent_category_id,
                )
            ),
        )

    def apply_expand(
        self,
        view: SchemaView,
        state: SchemaNavigationState,
        category_id: Any,
    ) -> SchemaNavigationTransition:
        self._validate_state(view, state)
        identifier = _text(category_id)
        category = self.taxonomy.category(identifier)
        if category is None:
            return SchemaNavigationTransition(
                ok=False,
                reason="category_not_visible",
                state=state,
            )
        current = self.frontier(view, state)
        if identifier not in set(current.visible_category_ids):
            return SchemaNavigationTransition(
                ok=False,
                reason="page_not_next" if category.is_page else "category_not_visible",
                state=state,
            )

        expanded = set(state.expanded_category_ids)
        expanded.add(identifier)
        sessions = dict(state.sessions_by_parent)
        reachable = set(view.reachable_entry_ids)
        reachable_by_category = self._reachable_ids_by_category(self._disclosure_view(view, expanded), route_view=view)
        if category.is_page:
            parent_id = category.parent_id
            session = sessions.get(parent_id)
            cursor = next(
                (
                    item
                    for item in current.page_cursors
                    if item.parent_category_id == parent_id
                ),
                None,
            )
            if session is None or cursor is None or cursor.next_page_id != identifier:
                return SchemaNavigationTransition(
                    ok=False,
                    reason="page_not_next",
                    state=state,
                )
            seen = tuple(
                dict.fromkeys((*session.seen_page_ids, identifier))
            )
            sessions[parent_id] = SchemaPageSession(
                parent_category_id=parent_id,
                current_page_id=identifier,
                seen_page_ids=seen,
            )
        else:
            def has_paging(node: SchemaCategory) -> bool:
                return bool(node.page_ids) or any(
                    has_paging(self.taxonomy._category_by_id[child])
                    for child in node.child_ids if reachable_by_category.get(child)
                )

            def open_selected(node: SchemaCategory) -> None:
                # Record every compressed edge in the actual navigation state,
                # not just the display. Only the chosen subtree may be opened.
                expanded.add(node.category_id)
                if node.page_ids:
                    first = next(page for page in node.page_ids if reachable_by_category.get(page))
                    expanded.add(first)
                    sessions[node.category_id] = SchemaPageSession(
                        parent_category_id=node.category_id,
                        current_page_id=first, seen_page_ids=(first,),
                    )
                    return
                children = tuple(self.taxonomy._category_by_id[child]
                                 for child in node.child_ids if reachable_by_category.get(child))
                small_unpaged = (
                    len(reachable_by_category.get(node.category_id, ()))
                    <= self.taxonomy.policy.direct_display_threshold
                    and not has_paging(node)
                )
                if len(children) == 1 or small_unpaged:
                    for child in children:
                        open_selected(child)

            open_selected(category)

        updated = SchemaNavigationState(
            taxonomy_digest=self.taxonomy.digest,
            view_digest=view.digest,
            expanded_category_ids=tuple(expanded),
            page_sessions=tuple(sessions.values()),
            presentation_style=self.presentation_style,
        )
        return SchemaNavigationTransition(ok=True, reason="", state=updated)

    def next_disclosure(
        self,
        view: SchemaView,
        state: SchemaNavigationState,
        public_id: Any,
        capability: Any,
        *,
        direction: str = "",
    ) -> SchemaNavigationDecision:
        self._validate_state(view, state)
        entry_id = _text(public_id)
        normalized_capability = _text(capability).lower()
        entry = self.taxonomy.resolve_entry_reference(entry_id, normalized_capability)
        if entry is not None:
            entry_id = entry.public_id
        if entry is None or entry_id not in set(view.reachable_entry_ids):
            return SchemaNavigationDecision(
                ok=False,
                status="error",
                reason="schema_entry_unreachable",
                entry_id=entry_id,
                capability=normalized_capability,
            )
        matching = tuple(binding for binding in view.bindings
                         if binding.entry_id == entry_id
                         and binding.supports(normalized_capability, direction=direction))
        if not matching:
            return SchemaNavigationDecision(
                ok=False,
                status="error",
                reason="schema_capability_mismatch",
                entry_id=entry_id,
                capability=normalized_capability,
            )
        current = self.frontier(view, state)
        if any(binding.entry_id == entry_id
               and binding.supports(normalized_capability, direction=direction)
               for binding in current.bindings):
            return SchemaNavigationDecision(
                ok=True,
                status="ready",
                entry_id=entry_id,
                capability=normalized_capability,
            )

        for binding in matching:
            root = self._empty_binding_root(binding)
            if root and root in current.visible_category_ids:
                return SchemaNavigationDecision(ok=True, status="expand", category_id=root,
                                                entry_id=entry_id, capability=normalized_capability)

        path = self._disclosure_path(view, entry_id, normalized_capability)
        if not path:
            return SchemaNavigationDecision(
                ok=False,
                status="error",
                reason="schema_entry_path_missing",
                entry_id=entry_id,
                capability=normalized_capability,
            )
        target_terminal = self.taxonomy.category(path[-1])
        if target_terminal is not None and target_terminal.is_page:
            cursor = next(
                (
                    item
                    for item in current.page_cursors
                    if item.parent_category_id == target_terminal.parent_id
                ),
                None,
            )
            if cursor is not None and cursor.next_page_id:
                return SchemaNavigationDecision(
                    ok=True,
                    status="expand",
                    category_id=cursor.next_page_id,
                    entry_id=entry_id,
                    capability=normalized_capability,
                )
        visible_categories = set(current.visible_category_ids)
        next_category_id = next(
            (category_id for category_id in path if category_id in visible_categories),
            "",
        )
        if next_category_id:
            return SchemaNavigationDecision(
                ok=True,
                status="expand",
                category_id=next_category_id,
                entry_id=entry_id,
                capability=normalized_capability,
            )
        return SchemaNavigationDecision(
            ok=False,
            status="error",
            reason="schema_frontier_inconsistent",
            entry_id=entry_id,
            capability=normalized_capability,
        )

    def consume(
        self,
        view: SchemaView,
        state: SchemaNavigationState,
        public_id: str,
        capability: str,
        *,
        direction: str = "",
    ) -> SchemaNavigationTransition:
        """Close the consumed branch in the existing Expand transaction.

        GraphAgent still owns when a successful action consumes disclosure,
        observation retention. This method only applies
        the corresponding taxonomy-state change, including the page session;
        it never keeps a second permanent authorization ledger.
        """

        ready = self.next_disclosure(view, state, public_id, capability, direction=direction)
        if ready.status != "ready":
            return SchemaNavigationTransition(False, "schema_entry_not_disclosed", state)
        path = self._disclosure_path(view, ready.entry_id, capability)
        if not path:
            return SchemaNavigationTransition(False, "schema_entry_path_missing", state)
        expanded = set(state.expanded_category_ids)
        sessions = dict(state.sessions_by_parent)
        terminal = self.taxonomy._category_by_id[path[-1]]
        branch = terminal.parent_id if terminal.is_page else terminal.category_id
        branch_category = self.taxonomy._category_by_id[branch]
        expanded.discard(branch)
        if branch_category.page_ids:
            expanded.difference_update(branch_category.page_ids)
            sessions.pop(branch, None)
        parent_id = branch_category.parent_id
        while parent_id and parent_id not in self.taxonomy.root_ids:
            parent = self.taxonomy._category_by_id[parent_id]
            if any(child in expanded for child in (*parent.child_ids, *parent.page_ids)):
                break
            expanded.discard(parent_id)
            parent_id = parent.parent_id
        return SchemaNavigationTransition(
            True, "", SchemaNavigationState(
                taxonomy_digest=state.taxonomy_digest,
                view_digest=state.view_digest,
                expanded_category_ids=tuple(expanded),
                page_sessions=tuple(sessions.values()),
                presentation_style=self.presentation_style,
            ),
        )


def schema_frontier_delta(before: Mapping[str, Any], after: Mapping[str, Any]) -> Dict[str, Any]:
    """Presentation-only difference. Never pass this as an evidence frontier."""
    if before.get("scope") != after.get("scope"):
        raise ValueError("schema_delta_scope_mismatch")
    if any(before.get(key) != after.get(key) for key in ("taxonomy_digest", "view_digest")):
        raise ValueError("schema_delta_view_mismatch")
    old_entries = {entry["public_id"]: entry for entry in before.get("entries", ())}
    old_bindings = before.get("bindings", ())
    changed = {entry["public_id"] for entry in after.get("entries", ())
               if old_entries.get(entry["public_id"]) != entry}
    changed.update(binding["entry_id"] for binding in after.get("bindings", ())
                   if binding not in old_bindings)
    old_categories = {item["category_id"]: item for item in before.get("categories", ())}
    old_cursors = {item["parent_category_id"]: item for item in before.get("page_cursors", ())}
    result = {
        "presentation_style": "compact_v1",
        **({"category_reference_mode": after["category_reference_mode"],
            "category_display_names": {**before.get("category_display_names", {}),
                                       **after.get("category_display_names", {})}}
           if after.get("category_reference_mode") else {}),
        "kind": "schema_update",
        "scope": after["scope"],
        "before_state_digest": before.get("state_digest"),
        "after_state_digest": after.get("state_digest"),
        "entries": [entry for entry in after.get("entries", ()) if entry["public_id"] in changed],
        "bindings": [binding for binding in after.get("bindings", ()) if binding["entry_id"] in changed],
        "entry_groups": {key: group for key, group in after.get("entry_groups", {}).items() if key in changed},
        "categories": [item for item in after.get("categories", ())
                       if old_categories.get(item["category_id"]) != item],
        "page_cursors": [item for item in after.get("page_cursors", ())
                         if old_cursors.get(item["parent_category_id"]) != item],
        "retired_category_ids": sorted(set(old_categories) - set(after.get("visible_category_ids", ()))),
    }
    return copy.deepcopy(result)


class StaticCatalogProvider:
    """Pure provider used by backend adapters and deterministic fixtures."""

    def __init__(
        self,
        *,
        provider_id: str,
        profile_key: str,
        entries: Sequence[CatalogEntry],
        source_ids: Sequence[str] = (),
    ) -> None:
        self._snapshot = CatalogSnapshot(
            provider_id=provider_id,
            profile_key=profile_key,
            entries=tuple(entries),
            source_ids=tuple(source_ids),
        )

    def snapshot(self) -> CatalogSnapshot:
        return self._snapshot


__all__ = [
    "CATALOG_ENTRY_KINDS",
    "CATALOG_SCHEMA_VERSION",
    "SCHEMA_DIRECT_DISPLAY_THRESHOLD",
    "SCHEMA_DISCLOSURE_VERSION",
    "SCHEMA_ENTRY_CAPABILITIES",
    "SCHEMA_LEAF_ENTRY_BUDGET",
    "SCHEMA_NAVIGATION_PAGE_SIZE",
    "SCHEMA_SCOPE_KINDS",
    "SCHEMA_DIRECTIONS",
    "CatalogEntry",
    "CatalogSnapshot",
    "CatalogView",
    "SchemaCategory",
    "SchemaScope",
    "SchemaBinding",
    "SchemaEntry",
    "SchemaInventory",
    "SchemaFrontier",
    "SchemaNavigationDecision",
    "SchemaNavigationPolicy",
    "SchemaNavigationState",
    "SchemaNavigationTransition",
    "SchemaNavigator",
    "SchemaPageCursor",
    "SchemaPageSession",
    "SchemaTaxonomy",
    "SchemaView",
    "StaticCatalogProvider",
    "visible_catalog_entry_delta",
]
