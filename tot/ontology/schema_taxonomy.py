"""Deterministic semantic schema tree construction, independent of episodes.

Providers supply ontology paths, never pages. This builder owns the fallback
from those paths to readable label ranges and finally bounded leaf pages.
"""

from __future__ import annotations

from collections import defaultdict
from bisect import bisect_right
from dataclasses import dataclass
import hashlib
import json
import math
from typing import Iterable, Mapping, Sequence

from tot.protocol.catalog import (
    SchemaCategory,
    SchemaEntry,
    SchemaInventory,
    SchemaNavigationPolicy,
    SchemaScope,
    SchemaTaxonomy,
)


@dataclass(frozen=True)
class SchemaPathPart:
    key: str
    label: str
    description: str = ""

    def __post_init__(self) -> None:
        if not str(self.key).strip() or not str(self.label).strip():
            raise ValueError("schema_path_part_empty")


def semantic_path_prefixes(artifact: Mapping[str, object]) -> dict[str, tuple[SchemaPathPart, ...]]:
    """Read frozen semantic assignments, without inferring labels at runtime.

    Providers bind source keys (ontology domains, concept roots, etc.) to their
    entries. This reader only validates one assignment tree; it never consults
    a question, an entity set, or a second navigation implementation.
    """
    if artifact.get("format_version") != 1:
        raise ValueError("schema_semantic_artifact_version_invalid")
    output: dict[str, tuple[SchemaPathPart, ...]] = {}
    seen: set[str] = set()
    leaf_paths: dict[str, tuple[SchemaPathPart, ...]] = {}

    def assign(sources: object, path: tuple[SchemaPathPart, ...]) -> None:
        full_key = path[-1].key
        keys = sources.split() if isinstance(sources, str) else sources
        if not isinstance(keys, list) or not keys:
            raise ValueError(f"schema_semantic_artifact_sources_invalid:{full_key}")
        for source in keys:
            if not isinstance(source, str) or not source.strip() or source != source.strip():
                raise ValueError(f"schema_semantic_artifact_source_invalid:{full_key}")
            if source in output:
                raise ValueError(f"schema_semantic_artifact_source_duplicate:{source}")
            output[source] = path

    def visit(groups: object, path: tuple[SchemaPathPart, ...]) -> None:
        if not isinstance(groups, list) or not groups:
            raise ValueError("schema_semantic_artifact_groups_invalid")
        for group in groups:
            if not isinstance(group, Mapping):
                raise ValueError("schema_semantic_artifact_group_invalid")
            key, label = str(group.get("key") or "").strip(), str(group.get("label") or "").strip()
            full_key = "/".join((*[part.key.rsplit("/", 1)[-1] for part in path], key))
            if not key or "/" in key or not label or full_key in seen:
                raise ValueError(f"schema_semantic_artifact_group_invalid:{full_key}")
            seen.add(full_key)
            if label.casefold() in {"other", "misc", "unknown", "general"}:
                raise ValueError(f"schema_semantic_artifact_uninformative_label:{full_key}")
            current = (*path, SchemaPathPart(full_key, label, str(group.get("description") or "")))
            children = group.get("children")
            sources = group.get("source_keys")
            if bool(children) == bool(sources):
                raise ValueError(f"schema_semantic_artifact_branch_invalid:{full_key}")
            if children:
                visit(children, current)
                continue
            leaf_paths[full_key] = current
            assign(sources, current)

    visit(artifact.get("groups"), ())
    # Semantic cut points reuse an existing named path. Providers decide how
    # their ontology inheritance uses these source keys; no extra tree exists.
    for extra in artifact.get("additional_assignments", ()) or ():
        if not isinstance(extra, Mapping) or extra.get("path_key") not in leaf_paths:
            raise ValueError("schema_semantic_artifact_assignment_path_invalid")
        assign(extra.get("source_keys"), leaf_paths[extra["path_key"]])
    return output


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _label(entry: SchemaEntry) -> str:
    return entry.label or entry.public_id.rsplit(".", 1)[-1].replace("_", " ")


def build_schema_taxonomy(
    entries: Iterable[SchemaEntry],
    *,
    paths: Mapping[str, Sequence[SchemaPathPart]],
    provider_id: str,
    namespace: str,
    policy: SchemaNavigationPolicy = SchemaNavigationPolicy(),
    source_digest: str = "",
    max_pages_per_leaf: int = 4,
    required_semantic_prefix_levels: int | Mapping[str, int] = 0,
) -> SchemaTaxonomy:
    """Build one tree per capability tuple, without duplicating schema owners.

    Semantic path parts are preferred whenever their fanout and remaining
    capacity fit. Otherwise adjacent public labels form balanced, explicit
    ranges; only terminal groups can paginate. IDs derive from frozen path and
    range boundaries, never a question, set projection, or input iteration order.

    ``max_pages_per_leaf`` is build policy recorded in the source digest. An
    impossible combination of size and budgets fails instead of emitting a
    hundreds-page leaf. Capability roots are virtual and do not consume depth.
    Reviewed semantic prefixes can be required: they may be compressed when
    unbranching, but cannot silently turn into alphabetical range menus.
    A per-entry mapping supports different explicit prefix lengths, such as
    two semantic levels beside one original-namespace navigation root.
    """

    if not namespace.strip() or max_pages_per_leaf <= 0:
        raise ValueError("schema_taxonomy_build_policy_invalid")
    canonical = SchemaInventory(
        scope=SchemaScope("catalog", "schema"),
        entries=tuple(entries),
        bindings=(),
    ).entries
    by_id = {entry.public_id: entry for entry in canonical}
    if isinstance(required_semantic_prefix_levels, Mapping):
        required_levels = dict(required_semantic_prefix_levels)
        if set(required_levels) != set(by_id):
            raise ValueError("schema_semantic_prefix_policy_coverage_invalid")
    elif isinstance(required_semantic_prefix_levels, int):
        required_levels = {key: required_semantic_prefix_levels for key in by_id}
    else:
        raise ValueError("schema_semantic_prefix_policy_invalid")
    if any(not isinstance(level, int) or isinstance(level, bool) or level < 0 for level in required_levels.values()):
        raise ValueError("schema_semantic_prefix_policy_invalid")
    unknown = sorted(set(paths) - set(by_id))
    if unknown:
        raise ValueError(f"schema_path_entry_unknown:{unknown[0]}")
    normalized_paths = {}
    for entry in canonical:
        parts = tuple(paths.get(entry.public_id) or ())
        if any(not isinstance(part, SchemaPathPart) for part in parts):
            raise ValueError(f"schema_path_part_invalid:{entry.public_id}")
        if len(parts) < required_levels[entry.public_id]:
            raise ValueError(f"schema_semantic_prefix_missing:{entry.public_id}")
        if not parts or parts[-1].key != entry.public_id:
            parts += (SchemaPathPart(entry.public_id, _label(entry)),)
        normalized_paths[entry.public_id] = parts

    categories: list[SchemaCategory] = []
    root_ids: list[str] = []
    branching = policy.max_children_per_category
    terminal_capacity = max(policy.leaf_entry_budget, policy.page_size * max_pages_per_leaf)

    def capacity(depth: int) -> int:
        return terminal_capacity * branching ** (policy.max_semantic_depth - depth)

    def build(
        ids: tuple[str, ...],
        remaining: Mapping[str, tuple[SchemaPathPart, ...]],
        category_id: str,
        label: str,
        description: str,
        parent_id: str,
        capabilities: tuple[str, ...],
        depth: int,
    ) -> None:
        common = dict(
            category_id=category_id,
            capabilities=capabilities,
            label=label,
            description=description,
            parent_id=parent_id,
        )
        if len(ids) <= policy.leaf_entry_budget:
            categories.append(SchemaCategory(**common, entry_ids=ids))
            return
        if len(ids) > capacity(depth):
            raise ValueError(f"schema_taxonomy_capacity_exceeded:{category_id}:{len(ids)}")
        if depth == policy.max_semantic_depth:
            # Reaching the page boundary must not bypass the protected-prefix
            # check below. A shared remaining prefix can be named on this
            # terminal category; differing topics need another semantic menu.
            pending_prefixes = {
                tuple(remaining[key][:max(
                    0, required_levels[key]
                    - (len(normalized_paths[key]) - len(remaining[key])),
                )])
                for key in ids
            }
            if len(pending_prefixes) != 1:
                raise ValueError(f"schema_semantic_prefix_depth_exceeded:{category_id}")
            pending_prefix = next(iter(pending_prefixes))
            if pending_prefix:
                label = " / ".join((label, *(part.label for part in pending_prefix)))
                common["label"] = label
            ordered = sorted(ids, key=lambda key: (_label(by_id[key]).casefold(), key))
            page_ids = []
            for offset in range(0, len(ordered), policy.page_size):
                index = offset // policy.page_size + 1
                page_id = f"{category_id}.p{index:02d}"
                page_ids.append(page_id)
                categories.append(
                    SchemaCategory(
                        category_id=page_id,
                        capabilities=capabilities,
                        label=f"{label} — page {index}",
                        parent_id=category_id,
                        entry_ids=tuple(ordered[offset : offset + policy.page_size]),
                        is_page=True,
                        page_index=index,
                    )
                )
            categories.append(SchemaCategory(**common, page_ids=tuple(page_ids)))
            return

        # Compress an unbranching ontology prefix, preserving its public name
        # in child labels instead of spending a menu turn on a sole option.
        work = {key: remaining[key] for key in ids}
        prefixes: list[str] = []
        while all(work[key] for key in ids):
            first = work[ids[0]][0]
            if any(work[key][0].key != first.key for key in ids):
                break
            if any(work[key][0] != first for key in ids):
                raise ValueError(f"schema_path_metadata_conflict:{first.key}")
            prefixes.append(first.label)
            work = {key: work[key][1:] for key in ids}
        groups: dict[str, list[str]] = defaultdict(list)
        parts_by_key: dict[str, SchemaPathPart] = {}
        for key in ids:
            # A class can both be selectable itself and parent other classes.
            # Its own terminal branch does not mix entry_ids with child_ids.
            part = work[key][0] if work[key] else SchemaPathPart(
                f"entry:{key}", _label(by_id[key]), "Exact schema entry"
            )
            previous = parts_by_key.get(part.key)
            if previous is not None and previous != part:
                raise ValueError(f"schema_path_metadata_conflict:{part.key}")
            parts_by_key[part.key] = part
            groups[part.key].append(key)
        child_specs = []
        if 1 < len(groups) <= branching and all(
            len(group) <= capacity(depth + 1) for group in groups.values()
        ):
            for key in sorted(groups, key=lambda item: (parts_by_key[item].label.casefold(), item)):
                part = parts_by_key[key]
                group_ids = tuple(groups[key])
                child_specs.append((
                    "semantic:" + key,
                    " / ".join((*prefixes, part.label)),
                    part.description,
                    group_ids,
                    {item: work[item][1:] if work[item] else () for item in group_ids},
                ))
        else:
            if any(
                len(normalized_paths[key]) - len(work[key]) < required_levels[key]
                for key in ids
            ):
                raise ValueError(
                    f"schema_semantic_prefix_capacity_exceeded:{category_id}:"
                    f"depth={depth}:groups={len(groups)}:"
                    f"largest_group={max(map(len, groups.values()))}:"
                    f"child_capacity={capacity(depth + 1)}"
                )
            # Ordering uses public semantic labels first and schema labels
            # second. QIDs/opaque IDs are only stable tie breakers, not labels.
            def sort_key(key: str) -> tuple:
                return tuple(part.label.casefold() for part in work[key]), _label(by_id[key]).casefold(), key

            ordered = sorted(ids, key=sort_key)
            child_count = min(branching, math.ceil(len(ids) / policy.leaf_entry_budget))
            child_capacity = capacity(depth + 1)
            # Treat each semantic group as an indivisible unit whenever the
            # remaining tree capacity permits. Equal labels are adjacent and
            # kept together too, so ordinary range boundaries do not overlap.
            units: list[list[str]] = []
            unit_labels: list[str] = []
            for key in ordered:
                group_label = work[key][0].label.casefold() if work[key] else _label(by_id[key]).casefold()
                if units and unit_labels[-1] == group_label:
                    units[-1].append(key)
                else:
                    units.append([key])
                    unit_labels.append(group_label)
            chunks = []
            for unit in units:
                pieces = math.ceil(len(unit) / child_capacity)
                width = math.ceil(len(unit) / pieces)
                chunks.extend(unit[offset : offset + width] for offset in range(0, len(unit), width))
            sums = [0]
            for chunk in chunks:
                sums.append(sums[-1] + len(chunk))
            suffix_bins = [0] * (len(chunks) + 1)
            for index in range(len(chunks) - 1, -1, -1):
                stop = bisect_right(sums, sums[index] + child_capacity) - 1
                suffix_bins[index] = 1 + suffix_bins[stop]
            partitions = []
            if suffix_bins[0] <= child_count:
                start = 0
                for bin_index in range(child_count):
                    if start == len(chunks):
                        break
                    slots_left = child_count - bin_index - 1
                    maximum = bisect_right(sums, sums[start] + child_capacity) - 1
                    target = (sums[-1] - sums[start]) / (slots_left + 1)
                    candidates = (
                        stop for stop in range(start + 1, maximum + 1)
                        if suffix_bins[stop] <= slots_left
                    )
                    stop = min(candidates, key=lambda stop: (abs(sums[stop] - sums[start] - target), stop))
                    partitions.append(tuple(key for chunk in chunks[start:stop] for key in chunk))
                    start = stop
            else:
                # Some combinations cannot fit intact groups (e.g. seven
                # half-capacity groups in six children). Split only here.
                width = math.ceil(len(ordered) / child_count)
                partitions = [tuple(ordered[offset : offset + width]) for offset in range(0, len(ordered), width)]
            for group_ids in partitions:
                first_id, last_id = group_ids[0], group_ids[-1]
                first_part = work[first_id][0] if work[first_id] else None
                last_part = work[last_id][0] if work[last_id] else None
                if (
                    first_part and last_part and first_part.key == last_part.key
                    and len(group_ids) == len(groups[first_part.key])
                ):
                    # A range partition that happens to contain exactly one
                    # whole semantic group is that group, not a range between
                    # its first/last fields. Consume its ontology component so
                    # later menus can expose declaring types directly.
                    child_specs.append((
                        "semantic:" + first_part.key,
                        " / ".join((*prefixes, first_part.label)),
                        first_part.description,
                        group_ids,
                        {key: work[key][1:] for key in group_ids},
                    ))
                    continue

                # Show only the shared semantic prefix and the first differing
                # level. For example "Film / Actor — Performance", not two
                # entire domain/type/datatype/field paths. Full endpoint paths
                # add prompt cost while obscuring which semantic axis to use.
                first_path, last_path = work[first_id], work[last_id]
                shared = 0
                while (
                    shared < min(len(first_path), len(last_path))
                    and first_path[shared].key == last_path[shared].key
                ):
                    shared += 1
                boundary_prefix = tuple(part.label for part in first_path[:shared])
                first_label = first_path[shared].label if shared < len(first_path) else _label(by_id[first_id])
                last_label = last_path[shared].label if shared < len(last_path) else _label(by_id[last_id])
                if first_id != last_id and first_label == last_label:
                    # Public labels can collide (e.g. two KQA concepts). Their
                    # public identifiers disambiguate the visible boundary;
                    # no hidden ordinal or hash is required to choose it.
                    first_label += f" [{first_id}]"
                    last_label += f" [{last_id}]"
                bounds = first_label if first_id == last_id else f"{first_label} — {last_label}"
                range_label = " / ".join((*boundary_prefix, bounds))
                child_specs.append((
                    f"range:{first_id}:{last_id}",
                    " / ".join((*prefixes, range_label)),
                    "Inclusive range in public ontology/schema label order",
                    group_ids,
                    {key: work[key] for key in group_ids},
                ))
        children = []
        for key, child_label, child_description, child_ids, child_paths in child_specs:
            # IDs stay compact even after several range splits. The semantic
            # identity is hashed, but labels/description are never hash labels.
            root_prefix = f"{namespace}.{'_'.join(capabilities)}"
            child_id = f"{root_prefix}.c_{_digest((category_id, key))[:16]}"
            children.append(child_id)
            build(
                child_ids, child_paths, child_id, child_label, child_description,
                category_id, capabilities, depth + 1,
            )
        categories.append(SchemaCategory(**common, child_ids=tuple(children)))

    capability_groups: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for entry in canonical:
        capability_groups[tuple(sorted(entry.capabilities))].append(entry.public_id)
    for capabilities, ids in sorted(capability_groups.items()):
        root_id = f"{namespace}.{'_'.join(capabilities)}"
        root_ids.append(root_id)
        build(
            tuple(ids), normalized_paths, root_id,
            " / ".join(capability.replace("_", " ") for capability in capabilities),
            "Schema capabilities", "", capabilities, 0,
        )
    return SchemaTaxonomy(
        provider_id=provider_id,
        entries=canonical,
        categories=tuple(categories),
        root_ids=tuple(root_ids),
        policy=policy,
        source_digest=_digest({
            "builder": "semantic_schema_paths_v3",
            "source_digest": source_digest,
            "max_pages_per_leaf": max_pages_per_leaf,
            **({"required_semantic_prefix_levels": required_semantic_prefix_levels}
               if required_semantic_prefix_levels else {}),
            "paths": {
                key: [[part.key, part.label, part.description] for part in value]
                for key, value in normalized_paths.items()
            },
        }),
    )


__all__ = ["SchemaPathPart", "build_schema_taxonomy", "semantic_path_prefixes"]
