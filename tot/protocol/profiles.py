from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Dict, FrozenSet, Iterable, Optional, Tuple


RELATION_VISIBILITY_NONE = "none"
RELATION_VISIBILITY_FEATURE_EVIDENCE = "feature_evidence"
RELATION_VISIBILITY_SCHEMA_FRONTIER = "schema_frontier"

SCHEMA_DISCLOSURE_PROTOCOL_V1 = "schema_disclosure_v1"
SCHEMA_DISCLOSURE_PROTOCOL_V2 = "schema_disclosure_v2"
_SUPPORTED_SCHEMA_DISCLOSURE_PROTOCOLS = frozenset(
    {
        SCHEMA_DISCLOSURE_PROTOCOL_V1,
        SCHEMA_DISCLOSURE_PROTOCOL_V2,
    }
)


class UnknownProfileError(ValueError):
    """Raised when a dataset has no declared protocol capabilities."""


class ProfileBackendMismatchError(ValueError):
    """Raised when a profile is paired with an undeclared graph backend."""


@dataclass(frozen=True)
class SchemaDisclosureDeployment:
    """Pinned implementation contract for one schema-disclosure protocol.

    ``provider`` identifies the single runtime owner.  ``taxonomy_artifact``
    is a stable logical or repository artifact identifier; an optional digest
    can additionally pin its expected contents.  These are profile semantics,
    not runner/environment switches.
    """

    protocol: str
    provider: str
    taxonomy_artifact: str = ""
    taxonomy_digest: str = ""

    def __post_init__(self) -> None:
        protocol = str(self.protocol or "").strip()
        provider = str(self.provider or "").strip()
        artifact = str(self.taxonomy_artifact or "").strip()
        digest = str(self.taxonomy_digest or "").strip().lower()
        if protocol not in _SUPPORTED_SCHEMA_DISCLOSURE_PROTOCOLS:
            raise ValueError(f"schema_disclosure_protocol_unsupported:{protocol}")
        if not provider:
            raise ValueError(f"schema_disclosure_provider_missing:{protocol}")
        if protocol == SCHEMA_DISCLOSURE_PROTOCOL_V2 and not artifact:
            raise ValueError("schema_disclosure_v2_taxonomy_artifact_missing")
        if not artifact and not digest:
            raise ValueError(f"schema_disclosure_taxonomy_unpinned:{protocol}")
        if digest and (
            len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
        ):
            raise ValueError("schema_disclosure_taxonomy_digest_invalid")
        object.__setattr__(self, "protocol", protocol)
        object.__setattr__(self, "provider", provider)
        object.__setattr__(self, "taxonomy_artifact", artifact)
        object.__setattr__(self, "taxonomy_digest", digest)

    def digest(self) -> str:
        raw = json.dumps(
            asdict(self),
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SchemaDisclosureConfig:
    """Active disclosure deployment plus an optional non-authoritative shadow."""

    active: SchemaDisclosureDeployment
    shadow: Optional[SchemaDisclosureDeployment] = None

    def __post_init__(self) -> None:
        if not isinstance(self.active, SchemaDisclosureDeployment):
            raise TypeError("schema_disclosure_active_contract_required")
        if self.shadow is not None and not isinstance(
            self.shadow,
            SchemaDisclosureDeployment,
        ):
            raise TypeError("schema_disclosure_shadow_contract_invalid")
        if self.shadow is not None and self.shadow == self.active:
            raise ValueError("schema_disclosure_shadow_duplicates_active")

    def digest(self) -> str:
        raw = json.dumps(
            asdict(self),
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class BenchmarkProfile:
    """Immutable benchmark capability declaration.

    A profile selects adapters and policies.  It does not implement planner,
    authorization, execution, or answer semantics.
    """

    key: str
    aliases: Tuple[str, ...]
    backends: Tuple[str, ...]
    plan_adapter: str
    plan_fallback: str
    answer_adapter: str
    relation_surface: str
    filter_field_visibility: str
    schema_disclosure: SchemaDisclosureConfig
    action_extensions: FrozenSet[str] = frozenset()
    capabilities: FrozenSet[str] = frozenset()
    dataset_snapshot_date: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.schema_disclosure, SchemaDisclosureConfig):
            raise TypeError("benchmark_schema_disclosure_contract_required")

    def digest(self) -> str:
        payload = asdict(self)
        payload["action_extensions"] = sorted(self.action_extensions)
        payload["capabilities"] = sorted(self.capabilities)
        raw = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def supports_backend(self, backend: str) -> bool:
        return _normalise(backend) in {_normalise(item) for item in self.backends}

    def supports_action(self, action_name: str, *, capability: str = "") -> bool:
        return (
            str(action_name or "").strip() in self.action_extensions
            or not str(capability or "").strip()
            or str(capability).strip() in self.capabilities
        )

    def relation_visibility_mode(self, action_name: str, *, attr: str = "") -> str:
        """Resolve schema visibility without repeating dataset/backend policy."""

        name = str(action_name or "").strip()
        if name in {"Filter", "OrderBy"}:
            if str(attr or "").strip().casefold() == "overlap":
                return RELATION_VISIBILITY_FEATURE_EVIDENCE
            return str(
                self.filter_field_visibility
                or RELATION_VISIBILITY_SCHEMA_FRONTIER
            )
        return RELATION_VISIBILITY_SCHEMA_FRONTIER


def _normalise(value: object) -> str:
    return str(value or "").strip().lower().replace("-", "_")


class ProfileRegistry:
    """Single owner for benchmark-to-capability resolution."""

    def __init__(self, profiles: Iterable[BenchmarkProfile] = ()) -> None:
        self._profiles: Dict[str, BenchmarkProfile] = {}
        self._aliases: Dict[str, str] = {}
        for profile in profiles:
            self.register(profile)

    def register(self, profile: BenchmarkProfile) -> None:
        key = _normalise(profile.key)
        if not key:
            raise ValueError("profile_key_empty")
        existing = self._profiles.get(key)
        if existing is not None and existing != profile:
            raise ValueError(f"profile_already_registered:{key}")
        aliases = {_normalise(item) for item in (profile.key, *profile.aliases)}
        aliases.discard("")
        for alias in aliases:
            owner = self._aliases.get(alias)
            if owner is not None and owner != key:
                raise ValueError(f"profile_alias_conflict:{alias}:{owner}:{key}")
        self._profiles[key] = profile
        for alias in aliases:
            self._aliases[alias] = key

    def resolve(
        self,
        dataset: str,
        *,
        backend: Optional[str] = None,
    ) -> BenchmarkProfile:
        alias = _normalise(dataset)
        key = self._aliases.get(alias)
        if key is None:
            raise UnknownProfileError(f"unknown_benchmark_profile:{dataset}")
        profile = self._profiles[key]
        if backend and not profile.supports_backend(backend):
            raise ProfileBackendMismatchError(
                f"profile_backend_mismatch:{profile.key}:{backend}"
            )
        return profile

    def resolve_unique_backend(self, backend: str) -> BenchmarkProfile:
        """Resolve only when one declared profile owns the backend."""

        backend_key = _normalise(backend)
        matches = [
            profile
            for profile in self._profiles.values()
            if profile.supports_backend(backend_key)
        ]
        if len(matches) != 1:
            raise UnknownProfileError(
                f"backend_profile_not_unique:{backend}:{len(matches)}"
            )
        return matches[0]

    def keys(self) -> Tuple[str, ...]:
        return tuple(sorted(self._profiles))

    def digest(self) -> str:
        payload = {
            key: self._profiles[key].digest()
            for key in sorted(self._profiles)
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


COMMON_GRAPH_CAPABILITIES = frozenset(
    {
        "complete_relation_inventory",
        "stable_relation_taxonomy",
        "progressive_expand",
        "set_namespace",
        "count_empty",
    }
)

FREEBASE_CAPABILITIES = COMMON_GRAPH_CAPABILITIES | frozenset(
    {
        "freebase_mid",
        "cvt_projection",
        "temporal_overlap",
        "tie_preserving_topk",
        "path_binding_compare_v1",
        "numeric_field_casts",
        "filter_missing_include",
    }
)


# Freebase and KQA Pro declare their active v2 provider and source artifact.
# Manifest identities come from the loaded runtime taxonomy, whose digest
# includes its derived entries and navigation policy. Source-file hashes are
# not expected runtime taxonomy digests. Wikidata retains its v1 declaration.
FREEBASE_SCHEMA_DISCLOSURE = SchemaDisclosureConfig(
    active=SchemaDisclosureDeployment(
        protocol=SCHEMA_DISCLOSURE_PROTOCOL_V2,
        provider="freebase_public_ontology_v2",
        taxonomy_artifact="repo:tot/ontology/freebase_schema_taxonomy_v2.json",
    )
)

KQAPRO_SCHEMA_DISCLOSURE = SchemaDisclosureConfig(
    active=SchemaDisclosureDeployment(
        protocol=SCHEMA_DISCLOSURE_PROTOCOL_V2,
        provider="kqapro_schema_catalog_v2",
        taxonomy_artifact=(
            "repo:tot/ontology/catalogs/"
            "kqapro_qwen3_8b_leaf8_v1/taxonomy.json"
        ),
    ),
)

WIKIDATA_SCHEMA_DISCLOSURE = SchemaDisclosureConfig(
    active=SchemaDisclosureDeployment(
        protocol=SCHEMA_DISCLOSURE_PROTOCOL_V1,
        provider="wikidata_schema_surface_v1",
        taxonomy_artifact="builtin:wikidata_runtime_schema_v1",
    )
)


# Shared by Freebase profiles and compiler snapshot-literal normalization.
FREEBASE_DATASET_SNAPSHOT_DATE = "2015-08-10"


profile_registry = ProfileRegistry(
    [
        BenchmarkProfile(
            key="cwq",
            aliases=("complexwebquestions", "complex_web_questions"),
            backends=("freebase_sparql",),
            plan_adapter="freebase_sql2linear",
            plan_fallback="",
            answer_adapter="freebase_denotation",
            relation_surface="member_exact_v1",
            # Freebase fields are first disclosed through the public schema
            # catalog. GroundingPlanner inserts a NodeFeature prerequisite
            # only for an explicit FeatureReference dependency.
            filter_field_visibility="schema_frontier",
            schema_disclosure=FREEBASE_SCHEMA_DISCLOSURE,
            action_extensions=frozenset({"Compare", "Project"}),
            capabilities=FREEBASE_CAPABILITIES,
            dataset_snapshot_date=FREEBASE_DATASET_SNAPSHOT_DATE,
        ),
        BenchmarkProfile(
            key="webqsp",
            aliases=("websp", "webquestionssp", "web_questions_sp"),
            backends=("freebase_sparql",),
            plan_adapter="freebase_sql2linear",
            plan_fallback="webqsp_topic_anchor",
            answer_adapter="freebase_denotation",
            relation_surface="member_exact_v1",
            filter_field_visibility="schema_frontier",
            schema_disclosure=FREEBASE_SCHEMA_DISCLOSURE,
            action_extensions=frozenset({"Compare", "Project"}),
            capabilities=FREEBASE_CAPABILITIES | frozenset({"topic_entity_anchor"}),
            dataset_snapshot_date=FREEBASE_DATASET_SNAPSHOT_DATE,
        ),
        BenchmarkProfile(
            key="grailqa",
            aliases=("grail_qa",),
            backends=("freebase_sparql",),
            plan_adapter="grailqa_graph_query",
            plan_fallback="",
            answer_adapter="grailqa_denotation",
            relation_surface="schema_augmented_v1",
            filter_field_visibility="schema_frontier",
            schema_disclosure=FREEBASE_SCHEMA_DISCLOSURE,
            action_extensions=frozenset({"ClassSet", "Count", "Compare", "Project"}),
            capabilities=FREEBASE_CAPABILITIES
            | frozenset(
                {
                    "class_set",
                    "graph_query_cse",
                    "strict_hop_direction",
                }
            ),
            dataset_snapshot_date=FREEBASE_DATASET_SNAPSHOT_DATE,
        ),
        BenchmarkProfile(
            key="kqapro",
            aliases=("kqa_pro", "kqa-pro"),
            backends=("kqapro",),
            plan_adapter="kqapro_kopl",
            plan_fallback="",
            answer_adapter="kqapro_exact",
            relation_surface="member_exact_v1",
            filter_field_visibility="schema_frontier",
            schema_disclosure=KQAPRO_SCHEMA_DISCLOSURE,
            action_extensions=frozenset(
                {
                    "PathHop",
                    "Project",
                    "MatchFact",
                    "Compare",
                    "Derive",
                    "Join",
                    "Aggregate",
                    "Count",
                }
            ),
            capabilities=COMMON_GRAPH_CAPABILITIES
            | frozenset(
                {
                    "typed_actions",
                    "typed_finish_answer",
                    "fact_qualifiers",
                    "quantity_units",
                }
            ),
        ),
        BenchmarkProfile(
            key="lcquad2",
            aliases=("lc_quad2", "lc-quad2", "lcquad"),
            backends=("wikidata_sparql",),
            plan_adapter="wikidata_sql2linear",
            plan_fallback="",
            answer_adapter="wikidata_denotation",
            relation_surface="schema_augmented_v1",
            filter_field_visibility="schema_frontier",
            schema_disclosure=WIKIDATA_SCHEMA_DISCLOSURE,
            action_extensions=frozenset(
                {
                    "PathHop",
                    "Project",
                    "MatchFact",
                    "Compare",
                    "Derive",
                    "Join",
                    "Aggregate",
                    "ClassSet",
                    "Count",
                }
            ),
            capabilities=COMMON_GRAPH_CAPABILITIES
            | frozenset({"wikidata_qid", "class_set", "typed_actions"}),
        ),
    ]
)


__all__ = [
    "BenchmarkProfile",
    "FREEBASE_SCHEMA_DISCLOSURE",
    "KQAPRO_SCHEMA_DISCLOSURE",
    "ProfileBackendMismatchError",
    "ProfileRegistry",
    "RELATION_VISIBILITY_FEATURE_EVIDENCE",
    "RELATION_VISIBILITY_NONE",
    "RELATION_VISIBILITY_SCHEMA_FRONTIER",
    "SCHEMA_DISCLOSURE_PROTOCOL_V1",
    "SCHEMA_DISCLOSURE_PROTOCOL_V2",
    "SchemaDisclosureConfig",
    "SchemaDisclosureDeployment",
    "UnknownProfileError",
    "WIKIDATA_SCHEMA_DISCLOSURE",
    "profile_registry",
]
