"""Schema identity at dataset boundaries; no runtime schema is inferred here.

Clean SFT, chat conversion and training share this owner.
An unmarked row is legacy data, not evidence of the currently installed v2
runtime. Compatible multi-provider training binds each provider independently.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Dict, Mapping

from .catalog import SCHEMA_DISCLOSURE_VERSION, SchemaTaxonomy
from .prompt_contract import ObservationPresentationPolicy
from tot.runtime_contract import HistoryPolicy, history_policy_from_record, resource_reference_mode_from_record, category_reference_mode_from_record
from tot.runtime_starting_points import starting_point_policy_from_record, UNKNOWN_STARTING_POLICY


DATASET_IDENTITY_VERSION = "tot.schema_dataset_identity.v1"
LEGACY_SCHEMA_PROTOCOL = "legacy"
_IDENTITY_FIELDS = (
    "schema_disclosure_protocol", "provider_id", "taxonomy_digest", "provider_digest",
    "provider_source_digest", "ontology_digest", "schema_navigation_policy",
    "observation_presentation",
)


def schema_disclosure_provenance(taxonomy: SchemaTaxonomy, presentation=None, history_policy=None,
                                resource_reference_mode=None, category_reference_mode=None,
                                starting_point_policy=None) -> Dict[str, Any]:
    """Identify the actual immutable runtime schema for any exported dataset.

    SchemaEntry.to_dict() already produces public JSON values. Preserve the
    original UTF-8 canonicalization exactly (catalog's separate taxonomy hash
    uses ASCII escaping); moving this owner must not change existing digests.
    Call once per loaded backend, never once per action or set.
    """
    def digest(value: Any) -> str:
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    return {
        **({"starting_point_policy": starting_point_policy.name} if starting_point_policy is not None else {}),
        "schema_disclosure_protocol": taxonomy.schema_version,
        "taxonomy_digest": taxonomy.digest,
        "provider_id": taxonomy.provider_id,
        "provider_digest": digest({
            "provider_id": taxonomy.provider_id,
            "source_digest": taxonomy.source_digest,
        }),
        "provider_source_digest": taxonomy.source_digest,
        "ontology_digest": digest([entry.to_dict() for entry in taxonomy.entries]),
        "schema_navigation_policy": taxonomy.policy.to_dict(),
        **({"category_reference_mode": category_reference_mode_from_record(
            {"category_reference_mode": category_reference_mode})}
           if category_reference_mode is not None else {}),
        **({"observation_presentation": presentation.to_dict()} if presentation is not None else {}),
        **({"history_policy": history_policy.to_dict()} if history_policy is not None else {}),
        **({"resource_reference_mode": resource_reference_mode_from_record(
            {"resource_reference_mode": resource_reference_mode})}
           if resource_reference_mode is not None else {}),
    }


def _normalize_identity(value: Mapping[str, Any]) -> Dict[str, Any]:
    version = value.get("identity_version")
    if version not in (None, "", DATASET_IDENTITY_VERSION):
        raise ValueError("dataset_schema_identity_version_unsupported")
    result = {key: copy.deepcopy(value[key]) for key in _IDENTITY_FIELDS
              if value.get(key) not in (None, "", {})}
    protocol = result.get("schema_disclosure_protocol")
    if not isinstance(protocol, str) or not protocol.strip():
        raise ValueError("dataset_schema_identity_incomplete:schema_disclosure_protocol")
    for key, item in result.items():
        if key == "observation_presentation":
            result[key] = ObservationPresentationPolicy.from_dict(item).to_dict()
        elif key == "schema_navigation_policy":
            if not isinstance(item, Mapping):
                raise ValueError("dataset_schema_identity_invalid:schema_navigation_policy")
            result[key] = dict(item)
        elif not isinstance(item, str) or item != item.strip():
            raise ValueError(f"dataset_schema_identity_invalid:{key}")
    if protocol == SCHEMA_DISCLOSURE_VERSION:
        for key in ("provider_id", "taxonomy_digest"):
            if not result.get(key):
                raise ValueError(f"dataset_schema_identity_incomplete:{key}")
    if protocol == LEGACY_SCHEMA_PROTOCOL and len(result) != 1:
        raise ValueError("dataset_schema_identity_legacy_with_schema_metadata")
    return {"identity_version": DATASET_IDENTITY_VERSION, **result}


def schema_dataset_identity(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Read actual row/manifest provenance, or explicitly identify legacy data.

    Existing clean rows use top-level provenance, manifests may nest it under
    ``schema_disclosure``, and converted/exported rows use ``dataset_identity``.
    Conflicting redundant declarations fail closed instead of picking one.
    """
    if not isinstance(record, Mapping):
        raise ValueError("dataset_schema_row_not_mapping")
    declarations = []
    if any(record.get(key) not in (None, "", {}) for key in _IDENTITY_FIELDS):
        declarations.append(record)
    for key in ("schema_disclosure", "dataset_identity"):
        if record.get(key) is None:
            continue
        if not isinstance(record[key], Mapping):
            raise ValueError(f"dataset_schema_identity_invalid:{key}")
        declarations.append(record[key])
    if not declarations:
        return {"identity_version": DATASET_IDENTITY_VERSION,
                "schema_disclosure_protocol": LEGACY_SCHEMA_PROTOCOL}
    result: Dict[str, Any] = {}
    for declaration in declarations:
        for key in ("identity_version", *_IDENTITY_FIELDS):
            value = declaration.get(key)
            if value in (None, "", {}):
                continue
            if key in result and result[key] != value:
                raise ValueError(f"dataset_schema_identity_conflicting_declarations:{key}")
            result[key] = copy.deepcopy(value)
    return _normalize_identity(result)


def with_schema_dataset_identity(
    source_record: Mapping[str, Any], output_record: Mapping[str, Any],
) -> Dict[str, Any]:
    """Preserve source identity on a new output row without mutating either."""
    identity = schema_dataset_identity(source_record)
    result = copy.deepcopy(dict(output_record))
    if (any(result.get(key) not in (None, "", {}) for key in _IDENTITY_FIELDS)
            or result.get("dataset_identity") is not None or result.get("schema_disclosure") is not None):
        existing = schema_dataset_identity(result)
        if existing != identity:
            raise ValueError("dataset_schema_identity_output_mismatch")
    result["dataset_identity"] = identity
    starting_policy = starting_point_policy_from_record(source_record)
    output_starting = starting_point_policy_from_record(result)
    if output_starting != UNKNOWN_STARTING_POLICY and output_starting != starting_policy:
        raise ValueError("dataset_starting_point_policy_output_mismatch")
    if starting_policy != UNKNOWN_STARTING_POLICY:
        result["starting_point_policy"] = starting_policy
    reference_mode = resource_reference_mode_from_record(source_record)
    if ((result.get("resource_reference_mode") is not None or resource_reference_mode_from_record(result) != "id")
            and resource_reference_mode_from_record(result) != reference_mode):
        raise ValueError("dataset_resource_reference_mode_output_mismatch")
    if reference_mode != "id" or source_record.get("resource_reference_mode") is not None:
        result["resource_reference_mode"] = reference_mode
    category_mode = category_reference_mode_from_record(source_record)
    if ((result.get("category_reference_mode") is not None or category_reference_mode_from_record(result) != "id")
            and category_reference_mode_from_record(result) != category_mode):
        raise ValueError("dataset_category_reference_mode_output_mismatch")
    if category_mode != "id" or source_record.get("category_reference_mode") is not None:
        result["category_reference_mode"] = category_mode
    # Preserve the history contract through chat conversion without mixing
    # runtime policy into ontology/provider identity.
    history = history_policy_from_record(source_record)
    output_history = history_policy_from_record(result)
    if ((output_history != HistoryPolicy() or result.get("history_policy") is not None)
            and output_history != history):
        raise ValueError("dataset_history_policy_output_mismatch")
    if history != HistoryPolicy() or source_record.get("history_policy") is not None:
        result["history_policy"] = history.to_dict()
    return result


class DatasetIdentityGuard:
    """Streaming compatibility check across every selected training input.

    Protocol identity is dataset-wide. Taxonomy, ontology and provider recipe
    identity are provider-local, so two disclosed backends may legitimately
    have different taxonomies under the same protocol. Missing optional hashes
    are not invented; conflicting hashes/policies, when present, are rejected.
    """

    def __init__(self) -> None:
        self._protocol = ""
        self._providers: Dict[str, Dict[str, Any]] = {}
        self._rows = 0
        self._presentation_digest = ""
        self._history_policy = None
        self._resource_reference_mode = None
        self._category_reference_mode = None
        self._starting_point_policy = None

    def observe(self, record: Mapping[str, Any], *, source: str = "") -> Dict[str, Any]:
        try:
            identity = schema_dataset_identity(record)
            history = history_policy_from_record(record)
            reference_mode = resource_reference_mode_from_record(record)
            category_mode = category_reference_mode_from_record(record)
            starting_policy = starting_point_policy_from_record(record)
            if self._starting_point_policy is not None and self._starting_point_policy != starting_policy:
                raise ValueError("dataset_starting_point_policy_mismatch")
            if self._category_reference_mode is not None and self._category_reference_mode != category_mode:
                raise ValueError("dataset_category_reference_mode_mismatch")
            if self._resource_reference_mode is not None and self._resource_reference_mode != reference_mode:
                raise ValueError("dataset_resource_reference_mode_mismatch")
            if self._history_policy is not None and self._history_policy != history:
                raise ValueError("dataset_history_policy_mismatch")
            protocol = identity["schema_disclosure_protocol"]
            presentation = ObservationPresentationPolicy.from_dict(identity.get("observation_presentation"))
            presentation_digest = presentation.to_dict()["digest"]
            if self._presentation_digest and self._presentation_digest != presentation_digest:
                raise ValueError("dataset_observation_presentation_mismatch")
            if self._protocol and self._protocol != protocol:
                raise ValueError("dataset_schema_protocol_mismatch")
            provider = identity.get("provider_id", "")
            previous = self._providers.get(provider, {})
            for key in _IDENTITY_FIELDS:
                if key == "observation_presentation":
                    continue  # requested auto/explicit may share the same effective policy
                if key in previous and key in identity and previous[key] != identity[key]:
                    raise ValueError(f"dataset_schema_provider_identity_mismatch:{provider}:{key}")
        except ValueError as exc:
            raise ValueError(f"{exc}:{source}" if source else str(exc)) from exc
        self._protocol = protocol
        self._history_policy = history
        self._resource_reference_mode = reference_mode
        self._category_reference_mode = category_mode
        self._starting_point_policy = starting_policy
        self._presentation_digest = presentation_digest
        self._providers[provider] = {**previous, **copy.deepcopy(identity)}
        self._rows += 1
        return identity

    def summary(self) -> Dict[str, Any]:
        return {"identity_version": DATASET_IDENTITY_VERSION,
                "schema_disclosure_protocol": self._protocol,
                "row_count": self._rows,
                "resource_reference_mode": self._resource_reference_mode,
                "category_reference_mode": self._category_reference_mode,
                "starting_point_policy": self._starting_point_policy,
                "history_policy": self._history_policy.to_dict() if self._history_policy is not None else None,
                "providers": {key: copy.deepcopy(value) for key, value in sorted(self._providers.items())}}


__all__ = ["DATASET_IDENTITY_VERSION", "LEGACY_SCHEMA_PROTOCOL", "DatasetIdentityGuard",
           "schema_dataset_identity", "with_schema_dataset_identity", "schema_disclosure_provenance"]
