"""Public category selectors; one owner for rendering, teachers and execution.

Resolution reads only the supplied pre-action evidence. Taxonomy metadata is
used when publishing a menu, never to search hidden entries during resolution.
"""
from __future__ import annotations

import copy
from collections import defaultdict
from collections.abc import Mapping

CATEGORY_REFERENCE_MODES = frozenset({"id", "label_v1"})


def label_key(value):
    return " ".join(str(value).split()).casefold()


def publish_category_labels(categories, taxonomy, *, scope_kind):
    """Publish unique choices, based on schema labels, never target/answer data."""
    rows = copy.deepcopy(list(categories))
    groups = defaultdict(list)
    for row in rows:
        category = taxonomy.category(row["category_id"])
        label = row.get("label") or "Unnamed category"
        if row.get("is_page"):
            parent = taxonomy.category(category.parent_id)
            label = f"{parent.label} / page {category.page_index}"
        if scope_kind == "fact_set":
            label = "facts / " + label
        row["selector"] = label
        groups[label_key(label)].append(row)
    for siblings in groups.values():
        if len(siblings) < 2:
            continue
        for row in siblings:
            category = taxonomy.category(row["category_id"])
            parent = taxonomy.category(category.parent_id)
            path = (parent.label + " / ") if parent else ""
            caps = "/".join(category.capabilities)
            row["selector"] = path + row["selector"] + f" [{caps}]"
    # Identical public semantics still denote distinct choices, not a union.
    # Stable ordering is independent of the question, counts and chosen target.
    seen = set()
    for row in sorted(rows, key=lambda item: item["category_id"]):
        base = row["selector"]
        selector, index = base, 1
        while label_key(selector) in seen:
            index += 1
            selector = f"{base} [choice {index}]"
        row["selector"] = selector
        seen.add(label_key(selector))
    return tuple(rows)


def display_category(category, *, named=False):
    return category.get("selector", category["category_id"]) if named else category["category_id"]


def public_category_display_names(surface):
    """Keep existing labels for public choices and their displayed cursors only."""
    names = surface.get("category_display_names") or {}
    if not isinstance(names, Mapping):
        raise ValueError("schema_category_display_names_invalid")
    visible = {row["category_id"] for row in surface.get("categories", ())}
    visible.update(surface.get("retired_category_ids", ()))
    for cursor in surface.get("page_cursors", ()):
        visible.update(cursor.get(key) for key in
                       ("parent_category_id", "current_page_id", "next_page_id"))
    return {identifier: label for identifier, label in names.items() if identifier in visible}


def _steps(action):
    if action.get("name") == "Expand":
        return [action.get("args") or {}]
    if action.get("name") == "ExpandSeq":
        return list((action.get("args") or {}).get("steps") or ())
    return []


def _targets(args, frontier):
    if args.get("catalog_scope"):
        return [[("catalog", str(args["catalog_scope"]))]]
    if args.get("from_set"):
        value = str(args["from_set"])
        return [[("entity_set", value), ("fact_set", value)]]
    values = args.get("node_ids", args.get("node_id", []))
    if isinstance(values, (str, int)):
        values = [values]
    # Match the existing ID executor: one target per normalized node, even
    # when the model repeats a node in the same Expand call.
    values = list(dict.fromkeys(str(value).strip() for value in values if str(value).strip()))
    if not values:
        raise ValueError("expand_missing_target")
    return [[("entity", str(value))] for value in values]


def _choices(scopes, frontier):
    for kind, identifier in scopes:
        surface = frontier.schema_frontiers.get(f"{kind}:{identifier}") or {}
        if surface.get("category_reference_mode") != "label_v1":
            continue
        for category in surface.get("categories", ()):
            cid = category["category_id"]
            source = frontier.schema_category_source(kind, identifier, cid)
            if source is not None and category.get("selector"):
                yield category, source


class CategoryReferenceError(ValueError):
    """An ordinary public menu rejection, distinct from corrupt provenance."""

    def __init__(self, code):
        self.code = code
        super().__init__(code)


def resolve_category_action(action, frontier):
    """Return the existing ID action and public resolution evidence, atomically."""
    if not any("category_labels" in step for step in _steps(action)):
        return copy.deepcopy(dict(action)), ()
    output, proof = [], []
    for step_index, args in enumerate(_steps(action)):
        if "category_labels" not in args:
            output.append(copy.deepcopy(args))
            continue
        for targets in _targets(args, frontier):
            choices = list(_choices(targets, frontier))
            ids = []
            for index, label in enumerate(args["category_labels"]):
                matches = [(category, source) for category, source in choices
                           if label_key(category["selector"]) == label_key(label)]
                if len(matches) != 1:
                    raise CategoryReferenceError("expand_category_label_ambiguous" if matches else "expand_category_label_not_visible")
                category, source = matches[0]
                ids.append(category["category_id"])
                path = (f"args.steps[{step_index}]" if action["name"] == "ExpandSeq" else "args")
                proof.append({"id": f"{path}.category_labels[{index}]@{source['scope']}",
                              "kind": "category_label", "value": label, "resolved": True,
                              "category_id": category["category_id"], "source": source})
            lowered = copy.deepcopy(args)
            lowered.pop("category_labels")
            lowered["category_ids"] = list(dict.fromkeys(ids))
            if targets[0][0] == "entity":
                lowered.pop("node_id", None)
                lowered["node_ids"] = [targets[0][1]]
            output.append(lowered)
    if action["name"] == "Expand" and len(output) == 1:
        return {"name": "Expand", "args": output[0]}, tuple(proof)
    return {"name": "ExpandSeq", "args": {"steps": output}}, tuple(proof)


def public_category_action(action, frontier):
    """Encode a teacher ID choice using the very same pre-action public menu."""
    result = copy.deepcopy(dict(action))
    for args in _steps(result):
        ids = args.get("category_ids", args.get("category_id"))
        if not ids:
            continue  # Named identity/type query, not menu navigation.
        if isinstance(ids, str):
            ids = [ids]
        targets = _targets(args, frontier)
        selected = []
        for scopes in targets:
            choices = list(_choices(scopes, frontier))
            labels = []
            for cid in ids:
                matching = [row["selector"] for row, _ in choices if row["category_id"] == cid]
                if len(matching) != 1:
                    # ID compatibility mode (or a hidden prerequisite): leave
                    # unchanged so the ordinary authorization rejects it.
                    return copy.deepcopy(dict(action))
                labels.append(matching[0])
            selected.append(labels)
        if any(labels != selected[0] for labels in selected):
            return copy.deepcopy(dict(action))
        args.pop("category_id", None)
        args.pop("category_ids", None)
        args["category_labels"] = selected[0]
    resolve_category_action(result, frontier)  # No target-only hidden mapping.
    return result


def category_resolution_matches(action, canonical, requirements):
    """Verify a recorded wire/ID correspondence, not grant fresh authority.

    Callers must also bind the successful receipt to its original pre-frame.
    Reuses the resolver over only the recorded resolution rows so scope/labels
    cannot be silently changed by a downstream alignment consumer.
    """
    from types import SimpleNamespace
    surfaces = {}
    for row in requirements or ():
        if row.get("kind") != "category_label" or row.get("resolved") is not True:
            continue
        scope = (row.get("source") or {}).get("scope")
        if not scope or not row.get("category_id"):
            return False
        surface = surfaces.setdefault(scope, {"category_reference_mode": "label_v1", "categories": []})
        category = {"category_id": row["category_id"], "selector": row["value"]}
        if not any(item["category_id"] == category["category_id"]
                   and label_key(item["selector"]) == label_key(category["selector"])
                   for item in surface["categories"]):
            surface["categories"].append(category)
    if not surfaces:
        return False
    recorded = SimpleNamespace(schema_frontiers=surfaces,
        schema_category_source=lambda kind, identifier, cid: {"scope": f"{kind}:{identifier}", "kind": "recorded_resolution"})
    try:
        resolved, _ = resolve_category_action(action, recorded)
    except ValueError:
        return False
    return resolved == canonical
