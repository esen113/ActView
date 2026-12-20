"""Freebase ontology-to-navigation path inputs, without graph execution.

The class or declaring type is the shared semantic source for a class and its
properties. Offline proposals and the runtime provider use this same mapping;
neither questions nor instance values belong to this module.
"""

from __future__ import annotations

from collections import defaultdict
import json
import re
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from tot.ontology.schema_taxonomy import SchemaPathPart, semantic_path_prefixes
from tot.protocol.catalog import SchemaEntry


FREEBASE_SCHEMA_TAXONOMY_ARTIFACT = Path(__file__).with_name("freebase_schema_taxonomy_v2.json")


def load_freebase_schema_taxonomy_artifact() -> Mapping:
    """Load the single reviewed navigation book, not an offline proposal.

    The provider caches its derived immutable taxonomy per backend instance.
    Keeping the source read here makes its identity part of that same build;
    no mutable assignment cache or runner-specific override is involved.
    """
    artifact = json.loads(FREEBASE_SCHEMA_TAXONOMY_ARTIFACT.read_text(encoding="utf-8"))
    if not isinstance(artifact, Mapping) or not str(artifact.get("provider_id") or "").strip():
        raise ValueError("freebase_schema_taxonomy_artifact_invalid")
    return artifact


def freebase_semantic_source(entry: SchemaEntry) -> str:
    if entry.semantic_source_id:
        return entry.semantic_source_id
    if entry.supports("class_select"):
        return entry.public_id
    # A multi-domain predicate has no unique declaring type. Use its own
    # public namespace, just as for a missing domain; never pick a domain or
    # duplicate the canonical entry under several competing category paths.
    return entry.domain_types[0] if len(entry.domain_types) == 1 else entry.public_id.rsplit(".", 1)[0]


def ontology_label(identifier: str) -> str:
    return identifier.replace("_", " ").replace(".", " / ")


def freebase_semantic_prefixes(
    entries: Iterable[SchemaEntry],
    type_parents: Mapping[str, Sequence[str]],
    artifact: Mapping,
) -> dict[str, tuple[SchemaPathPart, ...]]:
    """Bind a reviewed assignment book to every class/declaring-type source.

    Exact type assignments take precedence over namespace defaults. Otherwise
    a unique nearest substantive ancestor can supply a topic. Ambiguous or
    unassigned sources retain the artifact's original-namespace root, never
    an embedding's guessed topic. The same path binding serves every action.
    """
    assignments = semantic_path_prefixes(artifact)
    fallback = assignments.get("policy:original_namespace")
    if not fallback:
        raise ValueError("freebase_namespace_policy_missing")
    namespace_assignments, source_assignments = {}, {}
    for key, path in assignments.items():
        if key.startswith("namespace:") and key[len("namespace:"):]:
            namespace_assignments[key[len("namespace:"):]] = path
        elif key.startswith("source:") and key[len("source:"):]:
            source_assignments[key[len("source:"):]] = path
        elif key != "policy:original_namespace":
            raise ValueError(f"freebase_semantic_assignment_key_invalid:{key}")
    ignored_ids = set(artifact.get("ignored_ancestor_ids", ()))
    ignored_namespaces = set(artifact.get("ignored_ancestor_namespaces", ()))

    def direct(source):
        return source_assignments.get(source) or namespace_assignments.get(source.rsplit(".", 1)[0])

    output = {}
    for source in sorted({freebase_semantic_source(entry) for entry in entries}):
        path = direct(source)
        seen, pending = {source}, set(type_parents.get(source, ()))
        while path is None and pending:
            current = {
                parent for parent in pending if parent not in seen
                and parent not in ignored_ids
                and parent.rsplit(".", 1)[0] not in ignored_namespaces
            }
            seen.update(pending)
            candidates = {candidate for parent in current if (candidate := direct(parent))}
            if candidates:
                # Multiple inheritance is real ontology information, not a
                # reason to select the first parent in a dict or sorted list.
                path = next(iter(candidates)) if len(candidates) == 1 else fallback
                break
            pending = {ancestor for parent in current for ancestor in type_parents.get(parent, ()) if ancestor not in seen}
        output[source] = path or fallback
    return output


def freebase_schema_paths(
    entries: Iterable[SchemaEntry],
    type_parents: Mapping[str, Sequence[str]],
    *,
    prefixes: Mapping[str, Sequence[SchemaPathPart]] | None = None,
) -> dict[str, tuple[SchemaPathPart, ...]]:
    """Bind reviewed semantic prefixes to the existing ontology path.

    Supplying prefixes is all-or-nothing: a missing source cannot silently
    fall back to an unrelated category. With no artifact, this exposes only
    the original ontology paths, whose semantic quality needs separate audit.
    """
    entries = tuple(entries)
    labels = {entry.public_id: entry.label or ontology_label(entry.public_id.rsplit(".", 1)[-1])
              for entry in entries}
    paths = {}
    for entry in entries:
        source = freebase_semantic_source(entry)
        domain = source.rsplit(".", 1)[0]
        parts = []
        if prefixes is not None:
            if source not in prefixes or not prefixes[source]:
                raise ValueError(f"freebase_semantic_source_missing:{source}")
            parts.extend(prefixes[source])
        if entry.supports("identity_select") and re.fullmatch(r"[mg]\.[A-Za-z0-9_]+", source):
            # An opaque resource ID is not a meaningful ontology namespace.
            # Keep its proven topic (if any), then let the shared builder use
            # stable public-label ranges, as it does for other opaque IDs.
            paths[entry.public_id] = tuple(parts)
            continue
        parts.append(SchemaPathPart("domain:" + domain, ontology_label(domain)))
        if entry.supports("class_select"):
            ancestors, seen, current = [], {source}, source
            while True:
                candidates = sorted(
                    parent for parent in type_parents.get(current, ())
                    if parent not in seen and parent.rsplit(".", 1)[0] == domain
                )
                if not candidates:
                    break
                current = candidates[0]
                seen.add(current)
                ancestors.append(current)
            parts.extend(
                SchemaPathPart(value, labels.get(value, ontology_label(value.rsplit(".", 1)[-1])))
                for value in reversed(ancestors)
            )
        else:
            parts.append(SchemaPathPart("declaring:" + source, ontology_label(source.rsplit(".", 1)[-1])))
            if entry.value_types:
                parts.append(SchemaPathPart(
                    "datatype:" + "|".join(entry.value_types),
                    " / ".join(ontology_label(value) for value in entry.value_types),
                ))
        paths[entry.public_id] = tuple(parts)
    return paths


def freebase_semantic_subjects(
    entries: Iterable[SchemaEntry],
    type_parents: Mapping[str, Sequence[str]],
    *,
    property_examples: int = 8,
    context_policy: Mapping | None = None,
) -> tuple[dict, ...]:
    """Deterministic schema-only documents for OFFLINE semantic proposals.

    Examples here are property *names*, never property values. A source owns
    all its class/property entries, regardless of the number of graph nodes.
    """
    if property_examples < 0:
        raise ValueError("freebase_semantic_property_examples_invalid")
    context_policy = dict(context_policy or {})
    ignored_namespace_parts = set(context_policy.get("ignored_namespace_components", ()))
    ignored_parents = set(context_policy.get("ignored_parent_ids", ()))
    ignored_parent_namespaces = set(context_policy.get("ignored_parent_namespaces", ()))
    max_parents = int(context_policy.get("max_parent_examples", 4))
    namespace_topic_labels = set(context_policy.get("namespace_topic_labels", ()))
    max_namespace_examples = int(context_policy.get("max_namespace_examples", 8))
    if min(max_parents, max_namespace_examples) < 0:
        raise ValueError("freebase_semantic_parent_examples_invalid")
    by_source: dict[str, dict[str, SchemaEntry]] = defaultdict(dict)
    for entry in entries:
        source = freebase_semantic_source(entry)
        existing = by_source[source].get(entry.public_id)
        if existing is not None and existing != entry:
            raise ValueError(f"freebase_semantic_entry_conflict:{entry.public_id}")
        by_source[source][entry.public_id] = entry
    by_namespace: dict[str, list[str]] = defaultdict(list)
    for source in sorted(by_source):
        if source.rsplit(".", 1)[-1] not in namespace_topic_labels:
            by_namespace[source.rsplit(".", 1)[0]].append(source)
    subjects = []
    for source, members in sorted(by_source.items()):
        domain = source.rsplit(".", 1)[0]
        # base/user are storage namespaces, not semantic subject labels. A
        # user namespace also includes the author's handle, which is not a
        # topic. Public IDs themselves remain unchanged in the artifact.
        domain_parts = domain.split(".")
        if domain_parts[0] == "base":
            domain_parts = domain_parts[1:]
        elif domain_parts[0] == "user":
            domain_parts = domain_parts[2:]
        domain_label = " / ".join(
            ontology_label(part) for part in domain_parts if part not in ignored_namespace_parts
        )
        label = ontology_label(source.rsplit(".", 1)[-1])
        properties = sorted(
            key for key, entry in members.items() if not entry.supports("class_select")
        )
        # Evenly spaced schema-name examples avoid a first-letter-only bias.
        count = min(property_examples, len(properties))
        examples = [properties[index * len(properties) // count] for index in range(count)]
        parent_ids = tuple(sorted(set(type_parents.get(source, ()))))
        parent_examples = [
            parent for parent in parent_ids
            if parent not in ignored_parents
            and parent.rsplit(".", 1)[0] not in ignored_parent_namespaces
        ][:max_parents]
        # A generic domain Topic describes its namespace, not a person named
        # "topic". Its concrete schema peers provide useful public context.
        # This is NOT majority-vote assignment: specific classes in a mixed
        # namespace keep their own identity and no siblings' topic rights.
        namespace_sources = (
            by_namespace.get(domain, ())
            if source.rsplit(".", 1)[-1] in namespace_topic_labels else ()
        )
        namespace_count = min(max_namespace_examples, len(namespace_sources))
        namespace_examples = [
            namespace_sources[index * len(namespace_sources) // namespace_count]
            for index in range(namespace_count)
        ]
        # Encode subject words, not the vocabulary of this document format.
        # "Ontology types in this domain" describes every example equally,
        # but strongly attracts an embedding toward the ontology/schema topic.
        # Generic Topic labels add no identity beyond the original namespace;
        # retain them in structured metadata without pretending they mean a
        # person or a knowledge-representation subject.
        identity_parts = [] if source.rsplit(".", 1)[-1] in namespace_topic_labels else [label]
        if domain_label:
            identity_parts.append(domain_label)
        identity_parts.extend(ontology_label(parent) for parent in parent_examples)
        identity_parts.extend(
            ontology_label(key.rsplit(".", 1)[-1]) for key in namespace_examples
        )
        identity_text = "; ".join(dict.fromkeys(identity_parts or [label])) + "."
        text = identity_text
        if examples:
            text += " Properties: " + "; ".join(
                ontology_label(key.rsplit(".", 1)[-1]) for key in examples
            ) + "."
        subjects.append({
            "source_key": source,
            "label": label,
            "namespace": domain,
            "entry_ids": sorted(members),
            "parent_ids": list(parent_ids),
            "parent_examples": parent_examples,
            "property_examples": examples,
            "namespace_source_examples": namespace_examples,
            "identity_text": identity_text,
            "text": text,
        })
    return tuple(subjects)
