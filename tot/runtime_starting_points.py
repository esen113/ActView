from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List
from tot.utils.webqsp_parse import webqsp_parse_fields


STARTING_POINT_POLICIES = {"catalog_v1", "provided_roots_v1", "retrieve_tree"}
DEFAULT_STARTING_POINT_POLICY = "provided_roots_v1"
UNKNOWN_STARTING_POLICY = "legacy_unknown"


@dataclass(frozen=True)
class StartingPointPolicy:
    name: str = DEFAULT_STARTING_POINT_POLICY
    anchors: bool = True
    class_catalog: bool = True
    entity_names: bool = True

    @property
    def provided(self):
        return self.name == "provided_roots_v1"

    @property
    def query_retrieval(self):
        return self.name == "retrieve_tree"


def resolve_starting_point_policy(*, environ=None, anchor_default=True, class_default=True):
    """Single owner for new modes and the historical presentation switches."""
    env = os.environ if environ is None else environ
    name = env.get("TOT_STARTING_POINT_POLICY") or DEFAULT_STARTING_POINT_POLICY
    if name not in STARTING_POINT_POLICIES:
        raise ValueError("starting_point_policy_invalid:" + str(name))
    if name == "retrieve_tree":
        # This policy starts with a public query, independently of the legacy
        # question reader and presentation switches. Gold classes are hidden
        # too; the public schema catalog remains available.
        return StartingPointPolicy(name, False, class_default, False)
    def enabled(key, default):
        value = env.get(key)
        result = default if value is None else value.lower() in {"1", "true", "yes", "on"}
        if name == "provided_roots_v1" and value is not None and not result:
            raise ValueError("starting_point_policy_conflicting_switch:" + key)
        return result
    from tot.question_understanding import question_only_enabled
    # Use the owner predicate for live initialization; captured environments
    # are interpreted without consulting the caller's environment.
    question_only = (question_only_enabled() if environ is None else
                     str(env.get("TOT_QUESTION_UNDERSTANDING") or "legacy") not in {"legacy", ""})
    if name == "provided_roots_v1" and question_only:
        raise ValueError("starting_point_policy_question_only_conflict")
    return StartingPointPolicy(name,
        enabled("TOT_ANCHOR_POOL_IN_PROMPT", anchor_default),
        enabled("TOT_CLASS_POOL_IN_PROMPT", class_default),
        enabled("TOT_KQAPRO_ENTITY_POOL_IN_PROMPT", name == "provided_roots_v1"))


def starting_point_policy_from_record(record):
    """Read source declarations, never assume an unmarked file used today's default."""
    declarations = []
    for container in (record, *(record.get(key) or {} for key in
            ("dataset_identity", "schema_disclosure", "metadata"))):
        if container.get("starting_point_policy") is not None:
            declarations.append(container["starting_point_policy"])
    for configuration in (record.get("runtime_configuration"),
            (record.get("runtime_input_contract") or {}).get("runtime_configuration")):
        if configuration:
            from tot.runtime_contract import validate_runtime_configuration
            env = validate_runtime_configuration(configuration)["environment"]
            mode = env.get("TOT_STARTING_POINT_POLICY")
            if mode:
                declarations.append(mode)
    if any(mode not in STARTING_POINT_POLICIES | {UNKNOWN_STARTING_POLICY} for mode in declarations):
        raise ValueError("dataset_starting_point_policy_invalid")
    if len(set(declarations)) > 1:
        raise ValueError("dataset_starting_point_policy_conflict")
    return declarations[0] if declarations else UNKNOWN_STARTING_POLICY


def bind_starting_points(points, policy):
    """Bind an episode's limited projection; this digest is not dataset-wide."""
    points = copy.deepcopy(points or {"anchors": [], "classes": [], "entities": []})
    declared = points.pop("starting_point_policy", None)
    digest = points.pop("digest", None)
    if declared is not None and declared != policy.name:
        raise ValueError("episode_starting_point_policy_mismatch")
    points["starting_point_policy"] = policy.name
    actual = hashlib.sha256(json.dumps(points, ensure_ascii=False, sort_keys=True,
                                      separators=(",", ":")).encode()).hexdigest()
    if digest is not None and digest != actual:
        raise ValueError("episode_starting_points_digest_mismatch")
    return {**points, "digest": actual}


def provided_class_record(points, taxonomy):
    """Validate provided types with the public catalog and emit only class_select."""
    from tot.protocol.catalog import SchemaBinding, SchemaFrontier
    from tot.protocol.evidence import schema_frontier_observation
    entries = []
    for identifier in sorted({str(row.get("type") or "") for row in points.get("classes", [])}):
        entry = taxonomy.entry(identifier)
        if entry is None or "class_select" not in entry.capabilities or not entry.label:
            raise ValueError("provided_starting_class_unavailable:" + identifier)
        entries.append(entry)
    if not entries:
        return None
    ids = tuple(entry.public_id for entry in entries)
    frontier = SchemaFrontier(taxonomy_digest=taxonomy.digest, view_digest=taxonomy.digest,
        state_digest=points["digest"], visible_category_ids=(), visible_entry_ids=ids,
        direct_entry_ids=ids, categories=(), entries=tuple(entries), scope_kind="catalog", scope_id="classes",
        bindings=tuple(SchemaBinding(identifier, ("class_select",), source_id="provided_starting_class")
                       for identifier in ids))
    return schema_frontier_observation(frontier.to_runtime_dict())


def check_model_starting_policy(artifact, requested, *, manifest_path=None, subfolder=None,
                                revision=None, allow_migration=False, require_verified=False):
    """One startup check for local/HF adapters, SGLang aliases and training resume.

    An explicit manifest binds a server-side alias to its training artifact.
    A base model's manifest is never substituted for an adapter's manifest.
    """
    from pathlib import Path
    path = Path(manifest_path) if manifest_path else None
    if path is not None and not path.is_file():
        raise ValueError("model_data_manifest_missing:" + str(path))
    if path is None and artifact:
        location = Path(artifact)
        if location.is_dir():
            candidate = location / (subfolder or "") / "data_manifest.json"
            if candidate.is_file():
                path = candidate
        elif "/" in str(artifact) and not location.is_absolute():
            from huggingface_hub import hf_hub_download
            from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError
            try:
                path = Path(hf_hub_download(str(artifact), "data_manifest.json",
                                           subfolder=subfolder, revision=revision))
            except (EntryNotFoundError, LocalEntryNotFoundError):
                pass
    mode = starting_point_policy_from_record(json.loads(path.read_text())) if path else UNKNOWN_STARTING_POLICY
    if requested not in STARTING_POINT_POLICIES | {UNKNOWN_STARTING_POLICY}:
        raise ValueError("model_requested_starting_point_policy_invalid")
    if require_verified and (mode == UNKNOWN_STARTING_POLICY or requested == UNKNOWN_STARTING_POLICY):
        raise ValueError("model_starting_point_policy_unverified")
    conflict = mode != UNKNOWN_STARTING_POLICY and requested != UNKNOWN_STARTING_POLICY and mode != requested
    if conflict and not allow_migration:
        raise ValueError(f"model_starting_point_policy_mismatch:{mode}:{requested}")
    return {"artifact": str(artifact or ""), "manifest": str(path or ""),
            "trained_policy": mode, "runtime_policy": requested,
            "status": "migration" if conflict else "verified" if mode == requested and mode != UNKNOWN_STARTING_POLICY else "unverified"}


def project_runtime_starting_points(
    bundle: Dict[str, Any],
    sample: Dict[str, Any],
    *,
    policy: StartingPointPolicy = None,
) -> Dict[str, Any]:
    """Expose linked starting points without exposing gold operations."""

    from tot.question_understanding import question_only_enabled
    if (policy is None or not policy.query_retrieval) and question_only_enabled():
        # Neither benchmark topic entities nor compiler-derived starting IDs
        # enter the question-only path. Public lookup happens in reset_episode.
        return {"schema_version": 1, "anchors": [], "classes": [], "entities": [],
                "source": "question_only_public_lookup"}
    policy = policy or resolve_starting_point_policy()
    if policy.query_retrieval:
        return {"schema_version": 1, "anchors": [], "classes": [], "entities": [],
                "source": "retrieve_tree_query"}

    anchors: List[Dict[str, Any]] = []
    classes: List[Dict[str, Any]] = []
    entities: List[Dict[str, Any]] = []
    seen_anchors = set()
    seen_classes = set()
    seen_entities = set()

    def normalize_id(value: Any) -> str:
        text = str(value or "").strip()
        if text.startswith("http://rdf.freebase.com/ns/"):
            text = text.rsplit("/", 1)[-1]
        if text.startswith(("ns:", "fb:")):
            text = text.split(":", 1)[1]
        if text.startswith("/m/"):
            text = "m." + text.split("/m/", 1)[1]
        return text

    def add_anchor(anchor_id: Any, keyword: Any, source: str) -> None:
        normalized = normalize_id(anchor_id)
        if not normalized or normalized in seen_anchors:
            return
        seen_anchors.add(normalized)
        anchors.append(
            {
                "id": normalized,
                "keyword": " ".join(str(keyword or normalized).split()),
                "source": source,
            }
        )

    def add_class(type_id: Any, label: Any, source: str) -> None:
        normalized = normalize_id(type_id)
        if not normalized or normalized in seen_classes:
            return
        seen_classes.add(normalized)
        classes.append(
            {
                "type": normalized,
                "label": " ".join(str(label or "").split()),
                "source": source,
            }
        )

    def add_entity(name: Any, source: str) -> None:
        normalized = " ".join(str(name or "").split())
        if not normalized or normalized in seen_entities:
            return
        seen_entities.add(normalized)
        entities.append({"name": normalized, "source": source})

    sample = sample if isinstance(sample, dict) else {}
    parses = sample.get("Parses") or sample.get("parses")
    if isinstance(parses, list):
        sample = {**webqsp_parse_fields(parses), **sample}
    bundle = bundle if isinstance(bundle, dict) else {}
    add_anchor(
        sample.get("topic_entity_mid") or sample.get("TopicEntityMid"),
        sample.get("topic_entity_name") or sample.get("TopicEntityName"),
        "benchmark_topic_entity",
    )

    for step in list(bundle.get("linear") or []):
        if not isinstance(step, dict):
            continue
        kind = str(step.get("kind") or "").strip().lower()
        if kind == "retrieve":
            spec = step.get("retrieve") or {}
            if isinstance(spec, dict):
                add_anchor(
                    spec.get("anchor_id"),
                    spec.get("keyword"),
                    "linked_starting_entity",
                )
        elif kind in {"classset", "class_set", "class"}:
            spec = step.get("classset") or step.get("class_set") or step.get("class") or {}
            if isinstance(spec, dict):
                add_class(
                    spec.get("type") or step.get("type"),
                    spec.get("label")
                    or spec.get("friendly_name")
                    or step.get("class_label"),
                    "linked_starting_class",
                )
        elif kind == "project":
            spec = step.get("project") or {}
            if isinstance(spec, dict) and str(spec.get("source") or "") == "named_entities":
                add_entity(spec.get("name"), "linked_starting_entity_name")

    return {
        "schema_version": 1,
        "anchors": anchors,
        "classes": classes,
        "entities": entities,
    }
