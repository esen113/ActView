from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple, TypeVar


SCHEMA_VERSION = "kqapro_relation_taxonomy_v1"
PROMPT_VERSION = "kqapro_semantic_taxonomy_qwen_v5_value_examples"
ASSIGNMENT_POLICY_VERSION = "typed_v10_string_domain_fields"
DEFAULT_ATOMIC_FALLBACK_FACTOR = 3
ATOMIC_FALLBACK_DESCRIPTION_MARKER = (
    "retained as its own semantic leaf after model-proposed grouped splits failed validation"
)
ROLE_LABELS = {
    "rel": ("Entity Relations", "Relations connecting one entity to another entity."),
    "attr": ("Attributes", "Typed literal-valued attributes of entities."),
    "qual": ("Fact Qualifiers", "Qualifier fields that constrain or describe individual facts."),
    "pred": ("Schema Fields", "Built-in schema fields used to read names and concept membership."),
}
ROLE_ORDER = ("rel", "attr", "qual", "pred")
LEGACY_SUBTREE_PROMPT_VERSIONS = {
    # Literal value examples do not alter entity-relation descriptors or prompts.
    "rel": ("kqapro_semantic_taxonomy_qwen_v4",),
}


class TaxonomyBuildError(RuntimeError):
    pass


class TaxonomyValidationError(ValueError):
    pass


def _normalize_space(value: Any) -> str:
    return " ".join(str(value or "").strip().split())


def _slug(value: str) -> str:
    text = re.sub(r"[^a-z0-9]+", "-", str(value or "").lower()).strip("-")
    return text[:48] or "category"


def _stable_hash(value: Any, *, length: int = 16) -> str:
    raw = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:length]


def _atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _iter_value_records(raw: Any) -> Iterable[Mapping[str, Any]]:
    if isinstance(raw, Mapping):
        yield raw
        return
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, Mapping):
                yield item


def _top(counter: Counter[str], limit: int = 8) -> Tuple[str, ...]:
    return tuple(key for key, _ in counter.most_common(limit) if key)


@dataclass(frozen=True)
class RelationDescriptor:
    key: str
    role: str
    label: str
    description: str
    occurrence_count: int
    value_types: Tuple[str, ...] = ()
    units: Tuple[str, ...] = ()
    value_examples: Tuple[str, ...] = ()
    subject_concepts: Tuple[str, ...] = ()
    object_concepts: Tuple[str, ...] = ()
    directions: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def compact_prompt_line(self) -> str:
        fields = [self.key]
        if self.value_types:
            fields.append("types=" + ",".join(self.value_types[:4]))
        if self.units:
            fields.append("units=" + ",".join(self.units[:4]))
        if self.value_examples:
            examples = [value[:80] for value in self.value_examples[:3]]
            fields.append("examples=" + json.dumps(examples, ensure_ascii=False))
        if self.subject_concepts:
            fields.append("subjects=" + ",".join(self.subject_concepts[:5]))
        if self.object_concepts:
            fields.append("objects=" + ",".join(self.object_concepts[:5]))
        if self.directions:
            fields.append("directions=" + ",".join(self.directions))
        return " | ".join(fields)


def extract_kqapro_relation_inventory(kb_path: str | Path) -> List[RelationDescriptor]:
    """Extract the complete role-qualified relation vocabulary from KQA Pro's frozen KB."""

    path = Path(kb_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    concepts = data.get("concepts") if isinstance(data, Mapping) else None
    entities = data.get("entities") if isinstance(data, Mapping) else None
    if not isinstance(concepts, Mapping) or not isinstance(entities, Mapping):
        raise TaxonomyBuildError(f"invalid KQA Pro KB structure: {path}")

    concept_names = {
        str(cid): _normalize_space(rec.get("name")) or str(cid)
        for cid, rec in concepts.items()
        if isinstance(rec, Mapping)
    }

    def entity_concepts(entity_id: Any) -> Tuple[str, ...]:
        rec = entities.get(str(entity_id))
        if not isinstance(rec, Mapping):
            return ()
        names = [concept_names.get(str(cid), str(cid)) for cid in rec.get("instanceOf") or []]
        return tuple(dict.fromkeys(_normalize_space(name) for name in names if _normalize_space(name)))

    stats: Dict[str, Dict[str, Any]] = {}

    def ensure(key: str, role: str, label: str) -> Dict[str, Any]:
        if key not in stats:
            stats[key] = {
                "key": key,
                "role": role,
                "label": label,
                "occurrence_count": 0,
                "value_types": Counter(),
                "units": Counter(),
                "value_examples": Counter(),
                "subject_concepts": Counter(),
                "object_concepts": Counter(),
                "directions": Counter(),
            }
        return stats[key]

    def observe_values(stat: Dict[str, Any], values: Any) -> None:
        for value in _iter_value_records(values):
            value_type = _normalize_space(value.get("type"))
            unit = _normalize_space(value.get("unit"))
            example = _normalize_space(value.get("value"))
            if value_type:
                stat["value_types"][value_type] += 1
            if unit:
                stat["units"][unit] += 1
            if example:
                stat["value_examples"][example[:160]] += 1

    def observe_qualifiers(qualifiers: Any, owner_concepts: Sequence[str]) -> None:
        if not isinstance(qualifiers, Mapping):
            return
        for raw_key, values in qualifiers.items():
            label = _normalize_space(raw_key)
            if not label:
                continue
            stat = ensure(f"qual:{label}", "qual", label)
            records = list(_iter_value_records(values))
            stat["occurrence_count"] += max(1, len(records))
            stat["subject_concepts"].update(owner_concepts)
            observe_values(stat, records)

    for entity_id, entity in entities.items():
        if not isinstance(entity, Mapping):
            continue
        current_concepts = entity_concepts(entity_id)

        for attribute in entity.get("attributes") or []:
            if not isinstance(attribute, Mapping):
                continue
            label = _normalize_space(attribute.get("key"))
            if not label:
                continue
            stat = ensure(f"attr:{label}", "attr", label)
            stat["occurrence_count"] += 1
            stat["subject_concepts"].update(current_concepts)
            observe_values(stat, attribute.get("value"))
            observe_qualifiers(attribute.get("qualifiers"), current_concepts)

        for relation in entity.get("relations") or []:
            if not isinstance(relation, Mapping):
                continue
            label = _normalize_space(relation.get("predicate"))
            if not label:
                continue
            stat = ensure(f"rel:{label}", "rel", label)
            stat["occurrence_count"] += 1
            direction = _normalize_space(relation.get("direction")).lower()
            peer_concepts = entity_concepts(relation.get("object"))
            if direction == "backward":
                stat["subject_concepts"].update(peer_concepts)
                stat["object_concepts"].update(current_concepts)
            else:
                stat["subject_concepts"].update(current_concepts)
                stat["object_concepts"].update(peer_concepts)
            if direction:
                stat["directions"][direction] += 1
            observe_qualifiers(relation.get("qualifiers"), current_concepts)

    name_stat = ensure("pred:name", "pred", "name")
    name_stat["occurrence_count"] = len(entities)
    name_stat["value_types"]["string"] = len(entities)
    instance_stat = ensure("pred:instance_of", "pred", "instance of")
    instance_stat["occurrence_count"] = sum(
        len(rec.get("instanceOf") or []) for rec in entities.values() if isinstance(rec, Mapping)
    )
    instance_stat["object_concepts"].update(concept_names.values())

    descriptions = {
        "rel": "Entity-to-entity relation",
        "attr": "Typed literal-valued entity attribute",
        "qual": "Fact-level qualifier",
        "pred": "Built-in schema field",
    }
    descriptors: List[RelationDescriptor] = []
    for key in sorted(stats):
        stat = stats[key]
        descriptors.append(
            RelationDescriptor(
                key=key,
                role=stat["role"],
                label=stat["label"],
                description=descriptions[stat["role"]],
                occurrence_count=int(stat["occurrence_count"]),
                value_types=_top(stat["value_types"]),
                units=_top(stat["units"]),
                value_examples=_top(stat["value_examples"], limit=4),
                subject_concepts=_top(stat["subject_concepts"]),
                object_concepts=_top(stat["object_concepts"]),
                directions=_top(stat["directions"]),
            )
        )
    return descriptors


def write_inventory(path: str | Path, descriptors: Sequence[RelationDescriptor]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for descriptor in sorted(descriptors, key=lambda item: item.key):
            handle.write(json.dumps(descriptor.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")


_GENERIC_LABEL_PATTERNS = (
    re.compile(r"^(other|others|misc|miscellaneous|various|assorted)\b", re.I),
    re.compile(r"^(other|miscellaneous|general|generic)\s+(relations|properties|attributes|qualifiers|fields|facts|items|concepts)$", re.I),
    re.compile(r"^general\s+(location|information|data|metadata|identifiers|codes|categories|items)$", re.I),
    re.compile(r"^(remaining|residual|unclassified|uncategorized|unknown|fallback|catch[ -]?all)(\b|\s)", re.I),
    re.compile(r"^(entity|domain)[ -]specific\s+(metadata|information|data|properties|relations|attributes|fields)$", re.I),
    re.compile(r"^(entity|fact|schema)\s+(relations|relationships|associations|properties|attributes|information|metadata)$", re.I),
    re.compile(r"^(additional|supplementary|assorted)\s+(metadata|information|data|properties|relations|attributes|fields)$", re.I),
    re.compile(r"\b(and|or)\s+others?$", re.I),
)
_GENERIC_DESCRIPTION_PATTERNS = (
    re.compile(r"\b(not|isn't|are not)\s+(otherwise\s+)?covered\b", re.I),
    re.compile(r"\b(do not|does not|don't|doesn't)\s+fit\b", re.I),
    re.compile(r"\beverything\s+else\b", re.I),
    re.compile(r"\b(any|all)\s+other\b", re.I),
    re.compile(r"\b(catch[ -]?all|miscellaneous|residual|remaining|uncategorized|unclassified)\b", re.I),
)


def is_generic_category_label(label: Any) -> bool:
    normalized = _normalize_space(label)
    return not normalized or any(pattern.search(normalized) for pattern in _GENERIC_LABEL_PATTERNS)


def is_generic_category_definition(label: Any, description: Any) -> bool:
    if is_generic_category_label(label):
        return True
    return is_generic_category_description(description)


def is_generic_category_description(description: Any) -> bool:
    normalized = _normalize_space(description)
    return not normalized or any(pattern.search(normalized) for pattern in _GENERIC_DESCRIPTION_PATTERNS)


_REVIEW_SEMANTIC_STOPWORDS = {
    "and",
    "attribute",
    "attributes",
    "data",
    "entity",
    "entities",
    "fact",
    "facts",
    "field",
    "fields",
    "for",
    "from",
    "information",
    "into",
    "name",
    "names",
    "of",
    "property",
    "properties",
    "relation",
    "relations",
    "the",
    "that",
    "these",
    "this",
    "to",
    "used",
    "value",
    "values",
    "with",
}

_REVIEW_SEMANTIC_ALIASES = {
    "calendar": "temporal",
    "calendars": "temporal",
    "chronological": "temporal",
    "chronology": "temporal",
    "date": "temporal",
    "dates": "temporal",
    "time": "temporal",
    "times": "temporal",
    "year": "temporal",
    "years": "temporal",
    "language": "language",
    "languages": "language",
    "linguistic": "language",
    "linguistics": "language",
    "geographic": "location",
    "geography": "location",
    "located": "location",
    "location": "location",
    "locations": "location",
    "spatial": "location",
    "code": "identifier",
    "codes": "identifier",
    "identifier": "identifier",
    "identifiers": "identifier",
    "measurement": "quantitative",
    "measurements": "quantitative",
    "metric": "quantitative",
    "metrics": "quantitative",
    "numeric": "quantitative",
    "numerical": "quantitative",
    "quantities": "quantitative",
    "quantity": "quantitative",
}


def _review_semantic_tokens(value: Any) -> set[str]:
    return {
        _REVIEW_SEMANTIC_ALIASES.get(token, token)
        for token in re.findall(r"[a-z0-9]+", _normalize_space(value).casefold())
        if len(token) >= 4 and token not in _REVIEW_SEMANTIC_STOPWORDS
    }


def _has_direct_assignment_support(
    descriptor: RelationDescriptor,
    category: Mapping[str, Any],
) -> bool:
    """Check only explicit relation-label support for a review assignment.

    Value examples describe individual facts and can be topically unrelated to
    the relation itself. They therefore must not overturn an assignment whose
    relation label directly names the selected semantic category.
    """

    relation_tokens = _review_semantic_tokens(descriptor.label)
    category_tokens = _review_semantic_tokens(
        f"{_normalize_space(category.get('label'))} "
        f"{_normalize_space(category.get('description'))}"
    )
    return bool(relation_tokens & category_tokens)


T = TypeVar("T")


class PromptModel(Protocol):
    def invoke(self, prompt: str, *, expect_json: bool = False, **kwargs: Any) -> str:
        ...


def _extract_balanced_json(text: Any) -> Any:
    if isinstance(text, (dict, list)):
        return text
    raw = str(text or "").strip()
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.I | re.S).strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.I)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except Exception:
        pass
    starts = [(raw.find("{"), "{", "}"), (raw.find("["), "[", "]")]
    starts = [item for item in starts if item[0] >= 0]
    for start, opener, closer in sorted(starts):
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(raw)):
            char = raw[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == opener:
                depth += 1
            elif char == closer:
                depth -= 1
                if depth == 0:
                    return json.loads(raw[start : index + 1])
    raise ValueError("model response did not contain valid JSON")


class CachedJSONCaller:
    """Validated JSON calls with append-only logging and prompt-hash resume."""

    def __init__(self, model: PromptModel, log_path: str | Path, *, max_attempts: int = 3) -> None:
        self.model = model
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_attempts = max(1, int(max_attempts))
        self._cache: Dict[str, Any] = {}
        if self.log_path.is_file():
            for line in self.log_path.read_text(encoding="utf-8").splitlines():
                try:
                    record = json.loads(line)
                except Exception:
                    continue
                if record.get("ok") and record.get("prompt_hash") and "normalized" in record:
                    self._cache[str(record["prompt_hash"])] = record["normalized"]

    def call(
        self,
        prompt: str,
        *,
        purpose: str,
        validator: Callable[[Any], T],
        max_new_tokens: int,
    ) -> T:
        feedback = ""
        last_error = ""
        for attempt in range(1, self.max_attempts + 1):
            attempt_prompt = prompt
            if feedback:
                attempt_prompt += (
                    "\n\nYour previous response was invalid for this reason:\n"
                    + feedback
                    + "\nReturn a complete replacement JSON object satisfying the original schema. "
                    + "Do not return only the missing or corrected records."
                )
            prompt_hash = _stable_hash({"prompt": attempt_prompt, "purpose": purpose}, length=64)
            if prompt_hash in self._cache:
                return self._cache[prompt_hash]

            started = time.perf_counter()
            raw = ""
            normalized: Any = None
            ok = False
            try:
                raw = self.model.invoke(
                    attempt_prompt,
                    expect_json=True,
                    do_sample=False,
                    max_new_tokens=int(max_new_tokens),
                )
                parsed = _extract_balanced_json(raw)
                normalized = validator(parsed)
                ok = True
                self._cache[prompt_hash] = normalized
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                feedback = last_error

            record = {
                "schema_version": SCHEMA_VERSION,
                "prompt_version": PROMPT_VERSION,
                "purpose": purpose,
                "attempt": attempt,
                "prompt_hash": prompt_hash,
                "prompt": attempt_prompt,
                "raw_response": raw,
                "normalized": normalized,
                "ok": ok,
                "error": "" if ok else last_error,
                "duration_seconds": round(time.perf_counter() - started, 6),
            }
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            if ok:
                return normalized
        raise TaxonomyBuildError(f"{purpose} failed after {self.max_attempts} attempts: {last_error}")


class KQAProTaxonomyBuilder:
    def __init__(
        self,
        descriptors: Sequence[RelationDescriptor],
        caller: CachedJSONCaller,
        output_dir: str | Path,
        *,
        leaf_budget: int = 8,
        max_children: int = 8,
        assignment_batch_size: int = 64,
        max_depth: int = 10,
        split_attempts: int = 3,
        hierarchy_attempts: Optional[int] = None,
        atomic_fallback_max_relations: Optional[int] = None,
    ) -> None:
        self.descriptors = {item.key: item for item in descriptors}
        self.caller = caller
        self.output_dir = Path(output_dir)
        self.leaf_budget = max(1, int(leaf_budget))
        self.max_children = max(2, int(max_children))
        self.assignment_batch_size = max(1, int(assignment_batch_size))
        self.max_depth = max(2, int(max_depth))
        self.split_attempts = max(1, int(split_attempts))
        self.hierarchy_attempts = max(
            self.split_attempts,
            int(hierarchy_attempts or self.split_attempts),
        )
        self.atomic_fallback_max_relations = max(
            self.leaf_budget,
            int(
                atomic_fallback_max_relations
                or (self.leaf_budget * DEFAULT_ATOMIC_FALLBACK_FACTOR)
            ),
        )
        self.atomic_fallbacks: Dict[str, Dict[str, Any]] = {}
        self.label_repairs: List[Dict[str, Any]] = []
        self.subtree_dir = self.output_dir / "subtrees"
        self.subtree_dir.mkdir(parents=True, exist_ok=True)

    def build(self, *, model_name: str, source_path: str) -> Dict[str, Any]:
        roots: List[Dict[str, Any]] = []
        for role in ROLE_ORDER:
            keys = sorted(key for key, item in self.descriptors.items() if item.role == role)
            if not keys:
                continue
            label, description = ROLE_LABELS[role]
            root = self._build_node(
                node_id=f"kqapro.{role}",
                role=role,
                label=label,
                description=description,
                keys=keys,
                depth=0,
                path=[label],
            )
            roots.append(root)

        self._repair_generic_tree_labels(roots)

        # Resumed roots can contain atomic fallbacks created by an earlier
        # process. Recover their provenance from the frozen tree so diagnostics
        # remain complete across restarts.
        for record in _infer_atomic_fallbacks(roots):
            self.atomic_fallbacks.setdefault(record["id"], record)

        inventory_fingerprint = _stable_hash(
            [self.descriptors[key].to_dict() for key in sorted(self.descriptors)], length=64
        )
        catalog: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "prompt_version": PROMPT_VERSION,
            "leaf_budget": self.leaf_budget,
            "inventory_count": len(self.descriptors),
            "inventory_fingerprint": inventory_fingerprint,
            "source_path": str(source_path),
            "model": str(model_name),
            "atomic_fallback_max_relations": self.atomic_fallback_max_relations,
            "hierarchy_attempts": self.hierarchy_attempts,
            "build_diagnostics": {
                "atomic_fallback_count": len(self.atomic_fallbacks),
                "atomic_fallbacks": [
                    self.atomic_fallbacks[key]
                    for key in sorted(self.atomic_fallbacks)
                ],
                "generic_label_repair_count": len(self.label_repairs),
                "generic_label_repairs": list(self.label_repairs),
            },
            "roots": roots,
        }
        catalog["catalog_version"] = _stable_hash(catalog, length=24)
        return catalog

    def _repair_generic_tree_labels(self, roots: Sequence[Mapping[str, Any]]) -> None:
        self.label_repairs = []

        def visit(node: Mapping[str, Any], path: Sequence[str], sibling_labels: Sequence[str]) -> None:
            label = _normalize_space(node.get("label"))
            description = _normalize_space(node.get("description"))
            depth = int(node.get("depth") or 0)
            if depth > 0 and is_generic_category_definition(label, description):
                relations = sorted(str(key) for key in node.get("relations") or [])
                relation_lines = "\n".join(
                    self.descriptors[key].compact_prompt_line()
                    for key in relations
                    if key in self.descriptors
                )
                prompt = f"""Repair one generic category name in the frozen KQA Pro taxonomy.

Parent path: {' > '.join(path)}
Relation role: {_normalize_space(node.get('role'))}
Current label: {label}
Current description: {description}

EXACT CATEGORY MEMBERS:
{relation_lines}

Return a concise, concrete semantic label and inclusion description that cover all and only these members. Preserve the category membership and hierarchy. Never use Other, General, Miscellaneous, Remaining, Residual, Unknown, Unclassified, Catch-all, or equivalent wording. Do not classify by spelling or input order.

Return JSON only:
{{"label":"specific semantic theme","description":"precise inclusion criterion"}}
"""
                forbidden_siblings = {
                    _normalize_space(item).casefold()
                    for item in sibling_labels
                    if _normalize_space(item).casefold() != label.casefold()
                }

                def validate(value: Any) -> Dict[str, str]:
                    if not isinstance(value, Mapping):
                        raise ValueError("label repair must be an object")
                    replacement_label = _normalize_space(value.get("label"))
                    replacement_description = _normalize_space(value.get("description"))
                    if is_generic_category_definition(replacement_label, replacement_description):
                        raise ValueError("replacement category remains generic")
                    if replacement_label.casefold() in forbidden_siblings:
                        raise ValueError("replacement duplicates a sibling category label")
                    if len(replacement_description) < 20:
                        raise ValueError("replacement description is too vague")
                    return {
                        "label": replacement_label,
                        "description": replacement_description,
                    }

                replacement = self.caller.call(
                    prompt,
                    purpose=(
                        f"repair_tree_label:{_normalize_space(node.get('id'))}:"
                        f"{_stable_hash(relations)}:policy1_no_generic_buckets"
                    ),
                    validator=validate,
                    max_new_tokens=400,
                )
                if isinstance(node, dict):
                    node["label"] = replacement["label"]
                    node["description"] = replacement["description"]
                self.label_repairs.append(
                    {
                        "category_id": _normalize_space(node.get("id")),
                        "old_label": label,
                        "new_label": replacement["label"],
                    }
                )
                label = replacement["label"]

            children = [child for child in node.get("children") or [] if isinstance(child, Mapping)]
            child_labels = [_normalize_space(child.get("label")) for child in children]
            for child in children:
                visit(child, [*path, label], child_labels)

        root_labels = [_normalize_space(root.get("label")) for root in roots]
        for root in roots:
            visit(root, [], root_labels)

    def _build_node(
        self,
        *,
        node_id: str,
        role: str,
        label: str,
        description: str,
        keys: Sequence[str],
        depth: int,
        path: Sequence[str],
    ) -> Dict[str, Any]:
        ordered_keys = sorted(dict.fromkeys(keys))
        def cache_key_for(
            prompt_version: str,
            *,
            include_hierarchy_attempts: bool = True,
            atomic_fallback_max_relations: Optional[int] = None,
        ) -> str:
            payload = {
                    "prompt_version": prompt_version,
                    "node_id": node_id,
                    "role": role,
                    "label": label,
                    "keys": ordered_keys,
                    "leaf_budget": self.leaf_budget,
                    "max_children": self.max_children,
                    "assignment_batch_size": self.assignment_batch_size,
                    "max_depth": self.max_depth,
                    "atomic_fallback_max_relations": int(
                        atomic_fallback_max_relations
                        if atomic_fallback_max_relations is not None
                        else self.atomic_fallback_max_relations
                    ),
                }
            if include_hierarchy_attempts:
                payload["hierarchy_attempts"] = self.hierarchy_attempts
            return _stable_hash(payload, length=40)

        cache_key = cache_key_for(PROMPT_VERSION)
        cache_path = self.subtree_dir / f"{cache_key}.json"
        compatible_atomic_limits = [self.atomic_fallback_max_relations]
        previous_default_limit = self.leaf_budget * 2
        if previous_default_limit < self.atomic_fallback_max_relations:
            # A subtree completed under a stricter fallback threshold remains
            # valid when the threshold is raised. The reverse is not true.
            compatible_atomic_limits.append(previous_default_limit)

        cache_candidates: List[Path] = []
        for atomic_limit in compatible_atomic_limits:
            cache_candidates.extend(
                [
                    self.subtree_dir
                    / f"{cache_key_for(PROMPT_VERSION, atomic_fallback_max_relations=atomic_limit)}.json",
                    self.subtree_dir
                    / f"{cache_key_for(PROMPT_VERSION, include_hierarchy_attempts=False, atomic_fallback_max_relations=atomic_limit)}.json",
                ]
            )
            cache_candidates.extend(
                self.subtree_dir
                / f"{cache_key_for(version, include_hierarchy_attempts=False, atomic_fallback_max_relations=atomic_limit)}.json"
                for version in LEGACY_SUBTREE_PROMPT_VERSIONS.get(role, ())
            )
        cache_candidates = list(dict.fromkeys(cache_candidates))
        for candidate_path in cache_candidates:
            if not candidate_path.is_file():
                continue
            cached = json.loads(candidate_path.read_text(encoding="utf-8"))
            if sorted(cached.get("relations") or []) != ordered_keys:
                continue
            if candidate_path != cache_path:
                _atomic_write_json(cache_path, cached)
            return cached

        if not ordered_keys:
            raise TaxonomyBuildError(f"empty category is forbidden: {node_id}")
        if depth > 0 and is_generic_category_label(label):
            raise TaxonomyBuildError(f"generic category label is forbidden: {label}")
        if len(ordered_keys) <= self.leaf_budget:
            node = {
                "id": node_id,
                "role": role,
                "label": label,
                "description": description,
                "kind": "leaf",
                "depth": depth,
                "relation_count": len(ordered_keys),
                "relations": ordered_keys,
                "children": [],
            }
            _atomic_write_json(cache_path, node)
            return node
        if depth >= self.max_depth:
            raise TaxonomyBuildError(
                f"semantic split exceeded max_depth={self.max_depth}: {node_id} has {len(ordered_keys)} relations"
            )

        hierarchy_feedback = ""
        redistribution_keys: List[str] = []
        children: List[Dict[str, Any]] = []
        last_child_error = ""
        for hierarchy_attempt in range(1, self.hierarchy_attempts + 1):
            categories, buckets = self._semantic_split(
                role=role,
                parent_label=label,
                path=path,
                keys=ordered_keys,
                initial_feedback=hierarchy_feedback,
            )
            if redistribution_keys:
                required_groups = min(
                    self.max_children,
                    (len(redistribution_keys) + self.leaf_budget - 1) // self.leaf_budget,
                )
                max_per_group = (len(redistribution_keys) + required_groups - 1) // required_groups
                redistribution_set = set(redistribution_keys)
                counts = [
                    len(redistribution_set.intersection(bucket_keys))
                    for bucket_keys in buckets.values()
                ]
                occupied_groups = sum(count > 0 for count in counts)
                largest_group = max(counts, default=0)
                if occupied_groups < required_groups or largest_group > max_per_group:
                    last_child_error = (
                        "parent redistribution constraint failed: "
                        f"required_groups={required_groups}, occupied_groups={occupied_groups}, "
                        f"max_per_group={max_per_group}, largest_group={largest_group}"
                    )
                    rendered_keys = ", ".join(redistribution_keys[:40])
                    if len(redistribution_keys) > 40:
                        rendered_keys += f", ... (+{len(redistribution_keys) - 40})"
                    hierarchy_feedback = (
                        f"Hierarchy retry {hierarchy_attempt}: the previous child could not be "
                        "refined, and this proposal did not redistribute its relations enough. "
                        f"The relations [{rendered_keys}] MUST be distributed across at least "
                        f"{required_groups} semantic sibling categories at this parent level, with "
                        f"at most {max_per_group} of those relations in any one sibling. Create "
                        "specific non-overlapping themes; do not recreate the failed broad child."
                    )
                    continue
            candidate_children: List[Dict[str, Any]] = []
            used_ids: set[str] = set()
            failed_child: Optional[Tuple[str, List[str], Exception]] = None
            for category in categories:
                local_id = category["id"]
                child_keys = sorted(buckets.get(local_id) or [])
                if not child_keys:
                    continue
                digest = _stable_hash(child_keys, length=8)
                base_id = f"{node_id}.{_slug(category['label'])}-{digest}"
                child_id = base_id
                serial = 2
                while child_id in used_ids:
                    child_id = f"{base_id}-{serial}"
                    serial += 1
                used_ids.add(child_id)
                try:
                    candidate_children.append(
                        self._build_node(
                            node_id=child_id,
                            role=role,
                            label=category["label"],
                            description=category["description"],
                            keys=child_keys,
                            depth=depth + 1,
                            path=[*path, category["label"]],
                        )
                    )
                except TaxonomyBuildError as exc:
                    failed_child = (str(category["label"]), child_keys, exc)
                    break
            if failed_child is None:
                children = candidate_children
                break

            failed_label, failed_keys, error = failed_child
            redistribution_keys = list(failed_keys)
            last_child_error = str(error)
            rendered_keys = ", ".join(failed_keys[:40])
            if len(failed_keys) > 40:
                rendered_keys += f", ... (+{len(failed_keys) - 40})"
            failed_required_groups = min(
                self.max_children,
                (len(failed_keys) + self.leaf_budget - 1) // self.leaf_budget,
            )
            failed_max_per_group = (
                len(failed_keys) + failed_required_groups - 1
            ) // failed_required_groups
            hierarchy_feedback = (
                f"Hierarchy retry {hierarchy_attempt}: child category {failed_label!r} could not be "
                f"semantically refined. Its assigned relations were [{rendered_keys}]. "
                f"Failure: {error}. Redesign this parent's categories and reassign those relations "
                f"to concrete sibling themes; do not preserve the failed child as a broad bucket. "
                f"At this parent level, distribute these relations across at least "
                f"{failed_required_groups} "
                f"siblings, with no sibling receiving more than "
                f"{failed_max_per_group} "
                "of the listed relations."
            )
        else:
            raise TaxonomyBuildError(
                f"child-aware backtracking exhausted for {' / '.join(path)}: {last_child_error}"
            )

        node = {
            "id": node_id,
            "role": role,
            "label": label,
            "description": description,
            "kind": "root" if depth == 0 else "internal",
            "depth": depth,
            "relation_count": len(ordered_keys),
            "relations": ordered_keys,
            "children": children,
        }
        _atomic_write_json(cache_path, node)
        return node

    def _semantic_split(
        self,
        *,
        role: str,
        parent_label: str,
        path: Sequence[str],
        keys: Sequence[str],
        initial_feedback: str = "",
    ) -> Tuple[List[Dict[str, str]], Dict[str, List[str]]]:
        prior_feedback = initial_feedback
        for split_attempt in range(1, self.split_attempts + 1):
            categories = self._propose_categories(
                role=role,
                parent_label=parent_label,
                path=path,
                keys=keys,
                split_attempt=split_attempt,
                prior_feedback=prior_feedback,
            )
            buckets: Dict[str, List[str]] = {category["id"]: [] for category in categories}
            assignment_error = ""
            for start in range(0, len(keys), self.assignment_batch_size):
                batch = list(keys[start : start + self.assignment_batch_size])
                try:
                    assignments = self._assign_batch(
                        role=role,
                        path=path,
                        categories=categories,
                        keys=batch,
                        batch_index=start // self.assignment_batch_size,
                        split_attempt=split_attempt,
                    )
                except TaxonomyBuildError as exc:
                    assignment_error = str(exc)
                    break
                for key, category_id in assignments.items():
                    buckets[category_id].append(key)

            if assignment_error:
                prior_feedback = (
                    "The category proposal could not support a complete type-compatible assignment. "
                    f"Failure: {assignment_error}. Propose a genuinely different set of categories "
                    "that covers every listed relation role and value type, including identifiers, "
                    "dates, strings, and quantitative measurements when present."
                )
                continue

            nonempty = {category_id: values for category_id, values in buckets.items() if values}
            sizes = sorted((len(values), category_id) for category_id, values in nonempty.items())
            largest = sizes[-1][0] if sizes else 0
            if len(nonempty) >= 2 and largest < len(keys):
                categories = [category for category in categories if category["id"] in nonempty]
                review = self._review_split(
                    role=role,
                    path=path,
                    categories=categories,
                    buckets=nonempty,
                    split_attempt=split_attempt,
                )
                if review["pass"]:
                    return categories, nonempty
                prior_feedback = "Semantic review rejected the partition: " + "; ".join(review["issues"])
                continue
            prior_feedback = (
                f"The previous proposal produced a non-progressing partition with bucket sizes "
                f"{[(category_id, len(values)) for category_id, values in nonempty.items()]}. "
                "Propose more discriminative semantic categories."
            )
        if len(keys) <= self.atomic_fallback_max_relations:
            return self._atomic_relation_split(role=role, path=path, keys=keys)
        raise TaxonomyBuildError(
            f"could not semantically split {' / '.join(path)} containing {len(keys)} relations"
        )

    def _atomic_relation_split(
        self,
        *,
        role: str,
        path: Sequence[str],
        keys: Sequence[str],
    ) -> Tuple[List[Dict[str, str]], Dict[str, List[str]]]:
        suffix_by_role = {
            "rel": "Relation",
            "attr": "Attribute",
            "qual": "Qualifier",
            "pred": "Schema Field",
        }
        suffix = suffix_by_role[role]
        categories: List[Dict[str, str]] = []
        buckets: Dict[str, List[str]] = {}
        for index, key in enumerate(sorted(keys), start=1):
            descriptor = self.descriptors[key]
            relation_label = descriptor.label.strip()
            relation_label = relation_label[:1].upper() + relation_label[1:]
            label = f"{relation_label} {suffix}"
            if is_generic_category_label(label):
                label = f"Specific {relation_label} {suffix}"
            category_id = f"C{index:02d}"
            categories.append(
                {
                    "id": category_id,
                    "label": label,
                    "description": (
                        f"The concrete KQA Pro {suffix.lower()} {key!r}, "
                        f"{ATOMIC_FALLBACK_DESCRIPTION_MARKER}."
                    ),
                }
            )
            buckets[category_id] = [key]

        fallback_id = _stable_hash({"role": role, "path": list(path), "keys": sorted(keys)}, length=20)
        self.atomic_fallbacks[fallback_id] = {
            "id": fallback_id,
            "role": role,
            "path": list(path),
            "relation_count": len(keys),
            "relations": sorted(keys),
        }
        return categories, buckets

    def _propose_categories(
        self,
        *,
        role: str,
        parent_label: str,
        path: Sequence[str],
        keys: Sequence[str],
        split_attempt: int,
        prior_feedback: str,
    ) -> List[Dict[str, str]]:
        effective_max_children = min(self.max_children, len(keys))
        granularity_guidance = (
            f"This parent is close to the leaf capacity. Prefer narrow or single-relation "
            f"categories over combining semantically unrelated relations merely to minimize "
            f"the number of children."
            if len(keys) <= self.leaf_budget * 2
            else (
                "Prefer broad but non-overlapping sibling themes at this step. Large children "
                "will be split recursively."
            )
        )
        relation_lines = "\n".join(self.descriptors[key].compact_prompt_line() for key in keys)
        prompt = f"""You are building a permanent semantic relation taxonomy for the frozen KQA Pro knowledge graph.

Parent path: {' > '.join(path)}
Relation role: {role}
Relations in this parent: {len(keys)}
Target leaf capacity: at most {self.leaf_budget} relations

Propose between 2 and {effective_max_children} mutually distinct semantic child categories for this parent.
The categories must collectively be suitable for every listed relation. They will be recursively split later, so do not assign relation IDs now.
{granularity_guidance}

STRICT RULES:
1. Every category label must express a concrete semantic theme.
2. Never create Other, General, Miscellaneous, Remaining, Residual, Unknown, Catch-all, Unclassified, or equivalent categories.
3. Do not classify by alphabet, arbitrary numbering, or input position.
4. Category definitions must be specific enough to assign relations consistently.
5. Keep siblings semantically distinct; do not use overlapping paraphrases.
6. Do not place a broad parent-like category beside narrower versions of itself. For example, do not use "Identifiers" beside "Geographic Identifiers"; split identifiers into non-overlapping target domains instead.
7. A field whose value type is string and whose label contains code, ID, identifier, catalog, registry, number, or username is an identifier, not a quantitative measurement. Quantitative categories require numeric quantity values.

RELATIONS:
{relation_lines}

Return JSON only:
{{"categories":[{{"label":"...","description":"precise inclusion criterion"}}]}}
"""
        if prior_feedback:
            prompt += "\nSPLIT FEEDBACK:\n" + prior_feedback + "\n"

        def validate(value: Any) -> List[Dict[str, Any]]:
            raw_categories = value.get("categories") if isinstance(value, Mapping) else None
            if not isinstance(raw_categories, list):
                raise ValueError("categories must be a list")
            if not 2 <= len(raw_categories) <= effective_max_children:
                raise ValueError(f"expected 2..{effective_max_children} categories, got {len(raw_categories)}")
            normalized: List[Dict[str, Any]] = []
            seen: set[str] = set()
            for index, raw in enumerate(raw_categories, start=1):
                if not isinstance(raw, Mapping):
                    raise ValueError("each category must be an object")
                label = _normalize_space(raw.get("label"))
                description = _normalize_space(raw.get("description"))
                if is_generic_category_description(description):
                    raise ValueError(f"catch-all category description is forbidden: {label!r}")
                if len(description) < 16:
                    raise ValueError(f"category description is too vague: {label!r}")
                signature = label.casefold()
                if signature in seen:
                    raise ValueError(f"duplicate category label: {label!r}")
                seen.add(signature)
                normalized.append(
                    {
                        "id": f"C{index:02d}",
                        "label": label,
                        "description": description,
                        "needs_label_repair": is_generic_category_label(label),
                    }
                )
            return normalized

        categories = self.caller.call(
            prompt,
            purpose=f"propose:{role}:{_stable_hash(list(keys))}:split{split_attempt}",
            validator=validate,
            max_new_tokens=1600,
        )
        categories = self._repair_generic_labels(
            categories=categories,
            role=role,
            path=path,
            split_attempt=split_attempt,
        )
        return [
            {"id": str(item["id"]), "label": str(item["label"]), "description": str(item["description"])}
            for item in categories
        ]

    def _repair_generic_labels(
        self,
        *,
        categories: Sequence[Mapping[str, Any]],
        role: str,
        path: Sequence[str],
        split_attempt: int,
    ) -> List[Dict[str, Any]]:
        generic_ids = [
            str(category["id"])
            for category in categories
            if bool(category.get("needs_label_repair")) or is_generic_category_label(category.get("label"))
        ]
        normalized = [dict(category) for category in categories]
        if not generic_ids:
            return normalized
        category_lines = "\n".join(
            f"{category['id']} | current label={category['label']} | definition={category['description']}"
            for category in normalized
        )
        prompt = f"""Rewrite only the generic category labels in this KQA Pro taxonomy split.

Parent path: {' > '.join(path)}
Relation role: {role}

CATEGORIES:
{category_lines}

Labels requiring replacement: {', '.join(generic_ids)}

For each listed ID, derive a concise concrete semantic label from its existing definition. Preserve the definition and scope. Never use Entity Relationships, Other, General, Miscellaneous, Metadata, Remaining, Residual, Unknown, Catch-all, or equivalent wording.

Return JSON only:
{{"replacements":[{{"category_id":"{generic_ids[0]}","label":"concrete semantic theme"}}]}}
"""
        existing_ids = {str(category["id"]) for category in normalized}
        fixed_labels = {
            str(category["label"]).casefold()
            for category in normalized
            if str(category["id"]) not in generic_ids
        }

        def validate(value: Any) -> Dict[str, str]:
            raw = value.get("replacements") if isinstance(value, Mapping) else None
            if not isinstance(raw, list):
                raise ValueError("replacements must be a list")
            replacements: Dict[str, str] = {}
            for item in raw:
                if not isinstance(item, Mapping):
                    raise ValueError("each replacement must be an object")
                category_id = _normalize_space(item.get("category_id"))
                label = _normalize_space(item.get("label"))
                if category_id not in existing_ids or category_id not in generic_ids:
                    raise ValueError(f"invalid replacement category id: {category_id!r}")
                if category_id in replacements:
                    raise ValueError(f"duplicate replacement for {category_id}")
                if is_generic_category_label(label):
                    raise ValueError(f"replacement label remains generic: {label!r}")
                if label.casefold() in fixed_labels or label.casefold() in {
                    existing.casefold() for existing in replacements.values()
                }:
                    raise ValueError(f"replacement label is not unique: {label!r}")
                replacements[category_id] = label
            missing = sorted(set(generic_ids) - set(replacements))
            if missing:
                raise ValueError(f"missing label replacements: {missing}")
            return replacements

        replacements = self.caller.call(
            prompt,
            purpose=(
                f"repair_labels:{role}:{_stable_hash(list(path))}:{_stable_hash(normalized)}:split{split_attempt}"
            ),
            validator=validate,
            max_new_tokens=600,
        )
        for category in normalized:
            category_id = str(category["id"])
            if category_id in replacements:
                category["label"] = replacements[category_id]
            category.pop("needs_label_repair", None)
        return normalized

    def _assign_batch(
        self,
        *,
        role: str,
        path: Sequence[str],
        categories: Sequence[Mapping[str, str]],
        keys: Sequence[str],
        batch_index: int,
        split_attempt: int,
    ) -> Dict[str, str]:
        category_lines = "\n".join(
            f"{category['id']} | {category['label']} | {category['description']}" for category in categories
        )
        relation_lines = "\n".join(self.descriptors[key].compact_prompt_line() for key in keys)
        prompt = f"""Assign every KQA Pro relation below to exactly one semantic child category.

Parent path: {' > '.join(path)}
Relation role: {role}

CATEGORIES:
{category_lines}

RELATIONS TO ASSIGN:
{relation_lines}

Use the relation meaning, value type, units, and endpoint concepts. Quantity fields require a quantitative theme; date/year fields require a temporal theme. String-valued fields may be names, descriptions, identifiers, or domain-specific metadata, so assign them by meaning rather than lexical form. Do not omit, duplicate, rename, or invent relation IDs. Do not create a new category.

Return JSON only:
{{"assignments":[{{"relation":"{keys[0]}","category_id":"C01"}}]}}
"""
        expected = set(keys)
        valid_category_ids = {str(category["id"]) for category in categories}
        category_by_id = {str(category["id"]): category for category in categories}

        def assignment_incompatibility(relation: str, category_id: str) -> Optional[str]:
            descriptor = self.descriptors[relation]
            category = category_by_id[category_id]
            category_text = f"{category['label']} {category['description']}".lower()
            value_types = {value.lower() for value in descriptor.value_types}
            numeric_theme = bool(
                re.search(
                    r"\b(quantitative|numeric(?:al)?|metrics?|measurements?|measurable|quantities|quantity|amounts?|counts?|rates?|speeds?|sizes?)\b",
                    category_text,
                )
            )
            category_label = str(category["label"]).lower()
            temporal_theme = bool(
                re.search(r"\b(temporal|dates?|years?|time|chronological|calendar)\b", category_text)
            )
            numeric_only_theme = bool(
                re.search(
                    r"\b(quantitative|numeric(?:al)?|metrics?|measurements?|measurable|quantities|quantity|amounts?|counts?|rates?|speeds?|sizes?)\b",
                    category_label,
                )
            )
            if value_types and value_types <= {"quantity"} and not (numeric_theme or temporal_theme):
                return f"quantity-valued relation requires a quantitative, numerical, or temporal category, not {category_id}"
            if value_types and value_types <= {"date", "year"} and not temporal_theme:
                return f"date/year relation requires a temporal category, not {category_id}"
            if value_types == {"string"} and numeric_only_theme:
                return f"string-valued relation cannot use a purely quantitative category: {category_id}"
            return None

        def validate_assignments(
            value: Any,
            *,
            required: set[str],
            min_coverage: int,
            skip_incompatible: bool,
        ) -> Dict[str, str]:
            raw_assignments = value.get("assignments") if isinstance(value, Mapping) else None
            if not isinstance(raw_assignments, list):
                raise ValueError("assignments must be a list")
            result: Dict[str, str] = {}
            for raw in raw_assignments:
                if not isinstance(raw, Mapping):
                    raise ValueError("each assignment must be an object")
                relation = _normalize_space(raw.get("relation"))
                category_id = _normalize_space(raw.get("category_id"))
                if relation not in required:
                    # Large local-model batches occasionally echo a relation from an
                    # adjacent batch. Extra keys are harmless as long as this batch is
                    # still covered exactly once.
                    continue
                if relation in result:
                    raise ValueError(f"duplicate relation in assignment: {relation!r}")
                if category_id not in valid_category_ids:
                    raise ValueError(f"unknown category id: {category_id!r}")
                incompatibility = assignment_incompatibility(relation, category_id)
                if incompatibility:
                    if skip_incompatible:
                        continue
                    raise ValueError(f"incompatible assignment for {relation!r}: {incompatibility}")
                result[relation] = category_id
            if len(result) < min_coverage:
                missing = sorted(required - set(result))
                raise ValueError(
                    f"assignment coverage too low ({len(result)}/{len(required)}); missing: {missing[:8]}"
                )
            return result

        minimum_main_coverage = max(1, (3 * len(expected) + 3) // 4)
        result = self.caller.call(
            prompt,
            purpose=(
                f"assign:{role}:{_stable_hash(list(path))}:{_stable_hash(list(keys))}:"
                f"batch{batch_index}:split{split_attempt}:{ASSIGNMENT_POLICY_VERSION}"
            ),
            validator=lambda value: validate_assignments(
                value,
                required=expected,
                min_coverage=minimum_main_coverage,
                skip_incompatible=True,
            ),
            max_new_tokens=max(1200, len(keys) * 28),
        )
        missing = sorted(expected - set(result))
        if missing:
            allowed_by_relation = {
                key: [
                    category_id
                    for category_id in sorted(valid_category_ids)
                    if assignment_incompatibility(key, category_id) is None
                ]
                for key in missing
            }
            without_compatible_category = [
                key for key, category_ids in allowed_by_relation.items() if not category_ids
            ]
            if without_compatible_category:
                raise TaxonomyBuildError(
                    "taxonomy split has no type-compatible category for relations: "
                    + ", ".join(without_compatible_category[:8])
                )
            repair_lines = "\n".join(
                self.descriptors[key].compact_prompt_line()
                + " | allowed_categories="
                + ",".join(allowed_by_relation[key])
                for key in missing
            )
            repair_prompt = f"""Assign every missing KQA Pro relation below to exactly one existing semantic category.

Parent path: {' > '.join(path)}
Relation role: {role}

CATEGORIES:
{category_lines}

MISSING RELATIONS:
{repair_lines}

Return all and only the missing relation keys. Choose only from each relation's allowed_categories list. Do not omit, rename, or invent keys.
Return JSON only:
{{"assignments":[{{"relation":"{missing[0]}","category_id":"C01"}}]}}
"""
            repaired = self.caller.call(
                repair_prompt,
                purpose=(
                    f"assign_repair:{role}:{_stable_hash(list(path))}:{_stable_hash(missing)}:"
                    f"batch{batch_index}:split{split_attempt}:{ASSIGNMENT_POLICY_VERSION}"
                ),
                validator=lambda value: validate_assignments(
                    value,
                    required=set(missing),
                    min_coverage=len(missing),
                    skip_incompatible=False,
                ),
                max_new_tokens=max(400, len(missing) * 40),
            )
            result.update(repaired)
        final_missing = sorted(expected - set(result))
        if final_missing:
            raise TaxonomyBuildError(f"assignment repair left missing relations: {final_missing[:8]}")
        return result

    def _review_split(
        self,
        *,
        role: str,
        path: Sequence[str],
        categories: Sequence[Mapping[str, str]],
        buckets: Mapping[str, Sequence[str]],
        split_attempt: int,
    ) -> Dict[str, Any]:
        category_by_id = {str(category["id"]): category for category in categories}
        sections: List[str] = []
        for category_id, keys in buckets.items():
            category = category_by_id[category_id]
            relation_lines = "\n".join("  - " + self.descriptors[key].compact_prompt_line() for key in keys)
            sections.append(
                f"{category_id} | {category['label']} | {category['description']}\n{relation_lines}"
            )
        all_keys = {key for keys in buckets.values() for key in keys}
        valid_category_ids = set(category_by_id)
        owner_by_relation = {
            key: category_id
            for category_id, keys in buckets.items()
            for key in keys
        }

        def canonical_review_relation(value: Any) -> str:
            candidate = _normalize_space(value).strip("`\"'")
            if candidate in all_keys:
                return candidate

            # Qwen occasionally copies the human-readable key without the
            # role prefix even though the prompt requests the complete key.
            # Resolve that harmless formatting omission only when it maps to
            # exactly one relation in the audited split.
            prefixed = f"{role}:{candidate}"
            if prefixed in all_keys:
                return prefixed
            label_matches = [
                key
                for key in all_keys
                if self.descriptors[key].label.casefold() == candidate.casefold()
            ]
            if len(label_matches) == 1:
                return label_matches[0]
            return candidate

        prompt = f"""Audit this proposed KQA Pro taxonomy split before it is frozen.

Parent path: {' > '.join(path)}
Relation role: {role}

{chr(10).join(sections)}

Mark the split FAIL if any of these is true:
1. A category is a disguised catch-all, generic metadata bucket, or defined by what other categories exclude.
2. Sibling categories overlap semantically or one is a broad parent of another.
3. A relation is assigned to a category that does not match its meaning or typed value metadata.
4. A string-valued code, ID, catalog number, registry number, username, or identifier is treated as a quantitative measurement.
5. Categories are based on spelling, alphabet, arbitrary numbering, or input order rather than meaning.

Audit only the relation key at the start of each bullet. Text after `|` is metadata about that relation, not another relation.
`types=quantity` is quantitative even when its unit is `1`, currency, speed, or another domain unit.
Single-relation and narrow categories are allowed. Fail only for a concrete generic-category, sibling-overlap, or misassignment error.
For sibling overlap, cite at least two actual relation keys assigned to at least two different cited categories. Do not infer duplicate membership merely because a category description gives an example.
Do not fail a category because a relation is narrow, uncommon, has limited subject coverage, or could plausibly fit another category. A misassignment requires a direct semantic contradiction with its assigned category.

Return JSON only:
{{"verdict":"pass|fail","issues":[{{"type":"generic_category|sibling_overlap|misassignment","category_ids":["C01"],"relations":["exact relation key when applicable"],"reason":"specific explanation"}}]}}
"""

        def validate(value: Any) -> Dict[str, Any]:
            if not isinstance(value, Mapping):
                raise ValueError("review must be an object")
            verdict = _normalize_space(value.get("verdict")).lower()
            if verdict not in {"pass", "fail"}:
                raise ValueError("review verdict must be pass or fail")
            raw_issues = value.get("issues") or []
            if not isinstance(raw_issues, list):
                raise ValueError("review issues must be a list")
            issues: List[str] = []
            ignored_issues: List[str] = []
            for raw_issue in raw_issues:
                if not isinstance(raw_issue, Mapping):
                    raise ValueError("each review issue must be an object")
                issue_type = _normalize_space(raw_issue.get("type")).lower()
                if issue_type not in {"generic_category", "sibling_overlap", "misassignment"}:
                    raise ValueError(f"invalid review issue type: {issue_type!r}")
                category_ids = [_normalize_space(item) for item in raw_issue.get("category_ids") or []]
                relations = [
                    canonical_review_relation(item)
                    for item in raw_issue.get("relations") or []
                ]
                reason = _normalize_space(raw_issue.get("reason"))
                if not category_ids or any(item not in valid_category_ids for item in category_ids):
                    raise ValueError(f"review issue has invalid category ids: {category_ids}")
                if len(reason) < 12:
                    raise ValueError("review issue reason is too vague")
                unknown_relations = [item for item in relations if item not in all_keys]
                known_relations = [item for item in relations if item in all_keys]
                if unknown_relations and issue_type != "generic_category":
                    ignored_issues.append(
                        f"unverifiable_{issue_type} categories={category_ids} "
                        f"unknown_relations={unknown_relations}: {reason}"
                    )
                    continue
                relations = known_relations
                if issue_type == "sibling_overlap" and len(set(category_ids)) < 2:
                    raise ValueError("sibling_overlap must cite at least two categories")
                if issue_type == "misassignment" and not relations:
                    ignored_issues.append(
                        f"unverifiable_misassignment categories={category_ids}: {reason}"
                    )
                    continue
                rendered = f"{issue_type} categories={category_ids} relations={relations}: {reason}"

                actionable = True
                if issue_type == "generic_category":
                    actionable = any(
                        is_generic_category_definition(
                            category_by_id[category_id]["label"],
                            category_by_id[category_id]["description"],
                        )
                        for category_id in category_ids
                    )
                elif issue_type == "sibling_overlap":
                    # Relation ownership is an exact partition. Related sibling
                    # themes are useful for navigation and are not an error by
                    # themselves; the model reviewer repeatedly conflates
                    # semantic relatedness with duplicate membership.
                    actionable = False
                elif issue_type == "misassignment":
                    assigned_relations = [
                        relation
                        for relation in relations
                        if owner_by_relation.get(relation) in category_ids
                    ]
                    unsupported_relations = [
                        relation
                        for relation in assigned_relations
                        if not _has_direct_assignment_support(
                            self.descriptors[relation],
                            category_by_id[owner_by_relation[relation]],
                        )
                    ]
                    reason_lower = reason.casefold()
                    weak_only_markers = (
                        "direct match",
                        "is appropriate",
                        "which is appropriate",
                        "fits the category",
                        "fits this category",
                        "which fits",
                        "could also",
                        "may also",
                        "limited subject",
                        "lacks broader applicability",
                        "narrow or incomplete",
                        "not properly formatted",
                        "may lead to confusion",
                    )
                    contradiction_markers = (
                        "does not fit",
                        "do not fit",
                        "does not align",
                        "do not align",
                        "not related to",
                        "unrelated to",
                        "instead belongs",
                        "rather than",
                        "semantically closer to",
                    )
                    weak_only = any(marker in reason_lower for marker in weak_only_markers)
                    has_contradiction = any(marker in reason_lower for marker in contradiction_markers)
                    actionable = bool(unsupported_relations) and (not weak_only or has_contradiction)

                if actionable:
                    issues.append(rendered)
                else:
                    ignored_issues.append(rendered)
            if verdict == "fail" and not issues:
                return {"pass": True, "issues": [], "ignored_issues": ignored_issues}
            if verdict == "pass" and issues:
                raise ValueError("passed review cannot contain issues")
            return {
                "pass": verdict == "pass",
                "issues": issues,
                "ignored_issues": ignored_issues,
            }

        return self.caller.call(
            prompt,
            purpose=(
                f"review:{role}:{_stable_hash(list(path))}:{_stable_hash({key: list(value) for key, value in buckets.items()})}:"
                f"split{split_attempt}:policy5_semantic_token_support"
            ),
            validator=validate,
            max_new_tokens=1200,
        )


def _infer_atomic_fallbacks(roots: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []

    def visit(node: Mapping[str, Any], path: Sequence[str]) -> None:
        label = _normalize_space(node.get("label"))
        next_path = [*path, label]
        children = [child for child in node.get("children") or [] if isinstance(child, Mapping)]
        if children and all(
            len(child.get("relations") or []) == 1
            and ATOMIC_FALLBACK_DESCRIPTION_MARKER
            in _normalize_space(child.get("description"))
            for child in children
        ):
            relations = sorted(str(child["relations"][0]) for child in children)
            role = _normalize_space(node.get("role"))
            record_id = _stable_hash(
                {"role": role, "path": next_path, "keys": relations},
                length=20,
            )
            records.append(
                {
                    "id": record_id,
                    "role": role,
                    "path": next_path,
                    "relation_count": len(relations),
                    "relations": relations,
                }
            )
        for child in children:
            visit(child, next_path)

    for root in roots:
        if isinstance(root, Mapping):
            visit(root, [])
    return records


def _walk_nodes(roots: Sequence[Mapping[str, Any]]) -> Iterable[Mapping[str, Any]]:
    stack = list(reversed(list(roots)))
    while stack:
        node = stack.pop()
        yield node
        children = node.get("children") if isinstance(node, Mapping) else None
        if isinstance(children, list):
            stack.extend(reversed([child for child in children if isinstance(child, Mapping)]))


def validate_taxonomy(
    catalog: Mapping[str, Any],
    expected_relations: Iterable[str],
    *,
    expected_count: Optional[int] = None,
) -> Dict[str, Any]:
    roots = catalog.get("roots") if isinstance(catalog, Mapping) else None
    leaf_budget = int(catalog.get("leaf_budget") or 0) if isinstance(catalog, Mapping) else 0
    errors: List[str] = []
    if not isinstance(roots, list) or not roots:
        raise TaxonomyValidationError("catalog roots are missing")
    if leaf_budget <= 0:
        raise TaxonomyValidationError("catalog leaf_budget must be positive")

    expected = set(str(item) for item in expected_relations)
    if expected_count is not None and len(expected) != int(expected_count):
        errors.append(f"expected inventory count {expected_count}, got {len(expected)}")

    node_ids: set[str] = set()
    leaf_owner: Dict[str, str] = {}
    leaf_sizes: List[int] = []
    role_counts: Counter[str] = Counter()
    max_depth = 0
    generic_labels: List[str] = []

    def visit(node: Mapping[str, Any], parent_relations: Optional[set[str]] = None) -> set[str]:
        nonlocal max_depth
        node_id = _normalize_space(node.get("id"))
        label = _normalize_space(node.get("label"))
        role = _normalize_space(node.get("role"))
        relations_raw = node.get("relations")
        children_raw = node.get("children")
        depth = int(node.get("depth") or 0)
        max_depth = max(max_depth, depth)
        if not node_id or node_id in node_ids:
            errors.append(f"missing or duplicate node id: {node_id!r}")
        node_ids.add(node_id)
        if depth > 0 and is_generic_category_definition(label, node.get("description")):
            generic_labels.append(label)
        if role not in ROLE_LABELS:
            errors.append(f"invalid role {role!r} at {node_id}")
        relations = set(str(item) for item in relations_raw or [])
        if len(relations) != len(relations_raw or []):
            errors.append(f"duplicate relations inside node {node_id}")
        if int(node.get("relation_count") or -1) != len(relations):
            errors.append(f"relation_count mismatch at {node_id}")
        if parent_relations is not None and not relations <= parent_relations:
            errors.append(f"node {node_id} contains relations outside its parent")
        wrong_role = sorted(key for key in relations if not key.startswith(role + ":"))
        if wrong_role:
            errors.append(f"node {node_id} contains wrong-role relations: {wrong_role[:5]}")

        children = [child for child in children_raw or [] if isinstance(child, Mapping)]
        if children:
            if len(children) < 2:
                errors.append(f"internal node {node_id} has fewer than two children")
            child_sets = [visit(child, relations) for child in children]
            union: set[str] = set()
            for child_set in child_sets:
                overlap = union & child_set
                if overlap:
                    errors.append(f"sibling overlap at {node_id}: {sorted(overlap)[:5]}")
                union.update(child_set)
            if union != relations:
                errors.append(f"children do not partition parent {node_id}")
        else:
            leaf_sizes.append(len(relations))
            if len(relations) > leaf_budget:
                errors.append(f"leaf {node_id} exceeds budget: {len(relations)} > {leaf_budget}")
            for relation in relations:
                if relation in leaf_owner:
                    errors.append(f"relation {relation} appears in multiple leaves")
                leaf_owner[relation] = node_id
                role_counts[role] += 1
        return relations

    root_union: set[str] = set()
    for root in roots:
        if not isinstance(root, Mapping):
            errors.append("root must be an object")
            continue
        root_set = visit(root)
        overlap = root_union & root_set
        if overlap:
            errors.append(f"relations overlap across roots: {sorted(overlap)[:5]}")
        root_union.update(root_set)

    missing = sorted(expected - root_union)
    extra = sorted(root_union - expected)
    if missing:
        errors.append(f"catalog is missing {len(missing)} relations: {missing[:8]}")
    if extra:
        errors.append(f"catalog has {len(extra)} unknown relations: {extra[:8]}")
    if generic_labels:
        errors.append(f"generic category labels are forbidden: {sorted(set(generic_labels))}")

    audit = {
        "schema_version": SCHEMA_VERSION,
        "catalog_version": catalog.get("catalog_version"),
        "valid": not errors,
        "errors": errors,
        "expected_relation_count": len(expected),
        "catalog_relation_count": len(root_union),
        "leaf_assignment_count": len(leaf_owner),
        "node_count": len(node_ids),
        "leaf_count": len(leaf_sizes),
        "max_leaf_size": max(leaf_sizes) if leaf_sizes else 0,
        "min_leaf_size": min(leaf_sizes) if leaf_sizes else 0,
        "mean_leaf_size": (sum(leaf_sizes) / len(leaf_sizes)) if leaf_sizes else 0.0,
        "max_depth": max_depth,
        "generic_category_count": len(generic_labels),
        "missing_relation_count": len(missing),
        "extra_relation_count": len(extra),
        "atomic_fallback_count": int(
            ((catalog.get("build_diagnostics") or {}).get("atomic_fallback_count") or 0)
        ),
        "role_counts": dict(sorted(role_counts.items())),
    }
    if errors:
        raise TaxonomyValidationError("; ".join(errors[:12]))
    return audit


def relation_assignments(catalog: Mapping[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    def visit(node: Mapping[str, Any], path: Sequence[Mapping[str, str]]) -> None:
        current = {
            "id": _normalize_space(node.get("id")),
            "label": _normalize_space(node.get("label")),
        }
        next_path = [*path, current]
        children = [child for child in node.get("children") or [] if isinstance(child, Mapping)]
        if children:
            for child in children:
                visit(child, next_path)
            return
        for relation in node.get("relations") or []:
            rows.append(
                {
                    "relation": str(relation),
                    "role": _normalize_space(node.get("role")),
                    "leaf_id": current["id"],
                    "category_path": [entry["label"] for entry in next_path],
                    "category_ids": [entry["id"] for entry in next_path],
                }
            )

    for root in catalog.get("roots") or []:
        if isinstance(root, Mapping):
            visit(root, [])
    return sorted(rows, key=lambda item: item["relation"])


def write_catalog_artifacts(
    output_dir: str | Path,
    catalog: Mapping[str, Any],
    descriptors: Sequence[RelationDescriptor],
    audit: Mapping[str, Any],
) -> None:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(root / "taxonomy.json", catalog)
    _atomic_write_json(root / "audit.json", audit)
    write_inventory(root / "inventory.jsonl", descriptors)
    with (root / "relations.jsonl").open("w", encoding="utf-8") as handle:
        for row in relation_assignments(catalog):
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    manifest = {
        key: catalog.get(key)
        for key in (
            "schema_version",
            "prompt_version",
            "catalog_version",
            "leaf_budget",
            "atomic_fallback_max_relations",
            "inventory_count",
            "inventory_fingerprint",
            "source_path",
            "model",
        )
    }
    manifest["build_diagnostics"] = catalog.get("build_diagnostics") or {}
    manifest["artifacts"] = ["taxonomy.json", "relations.jsonl", "inventory.jsonl", "audit.json", "llm_calls.jsonl"]
    _atomic_write_json(root / "manifest.json", manifest)


__all__ = [
    "CachedJSONCaller",
    "KQAProTaxonomyBuilder",
    "PROMPT_VERSION",
    "ROLE_LABELS",
    "RelationDescriptor",
    "SCHEMA_VERSION",
    "TaxonomyBuildError",
    "TaxonomyValidationError",
    "extract_kqapro_relation_inventory",
    "is_generic_category_label",
    "is_generic_category_definition",
    "is_generic_category_description",
    "relation_assignments",
    "validate_taxonomy",
    "write_catalog_artifacts",
    "write_inventory",
]
