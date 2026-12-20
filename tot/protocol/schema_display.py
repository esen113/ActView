"""Schema-only rendering shared by entity, set and catalog observations.

The navigator has already chosen the public frontier. This renderer neither
looks up hidden schema nor changes category membership or page transitions.
"""
from __future__ import annotations

import json
from typing import Any, Mapping

from .catalog import SchemaFrontier, schema_presentation_group
from .category_references import display_category


def _category_ref(payload, identifier):
    if payload.get("category_reference_mode") == "label_v1":
        return (payload.get("category_display_names") or {}).get(identifier, identifier)
    return identifier


def _text(value: Any) -> str:
    return " ".join(str(value or "").split())


def _schema_group(capabilities: Any, *, scope_kind: str) -> str:
    caps = set(capabilities or ())
    if "identity_select" in caps:
        return "identities"
    if "class_select" in caps:
        return "classes"
    if "qualify" in caps:
        return "qualifiers"
    if "hop" in caps and caps <= {"hop", "project"}:
        return "relations"
    if "hop" in caps:
        return "mixed_schema"
    return "fields"


def render_schema_frontier(
    frontier: SchemaFrontier | Mapping[str, Any], *, public_scope_id: str = "",
    catalog_entry: bool = False,
) -> list[str]:
    """Render exactly the public payload, with no node values or oracle hints."""
    payload = frontier.to_runtime_dict() if isinstance(frontier, SchemaFrontier) else dict(frontier)
    if payload.get("presentation_style") == "compact_v1":
        scope = payload.get("scope") or {}
        if (catalog_entry and scope.get("kind") == "catalog" and not payload.get("entries")
                and not payload.get("page_cursors")
                and all(not category.get("is_page") for category in payload.get("categories", ()))):
            # A permanent public navigation entry, not a second current menu.
            # Expanded inventories live in the normal observation lifecycle.
            lines = ["Catalog entry: catalog:" + str(scope["id"])]
            for category in payload.get("categories", ()):
                ref = display_category(category, named=payload.get("category_reference_mode") == "label_v1")
                lines.append("  " + ref + (" | " + _literal(category.get("label", "")) if ref == category["category_id"] else ""))
            if not payload.get("categories"):
                lines.append("No public categories.")
            return lines
        return _render_compact_schema(payload, public_scope_id=public_scope_id)
    scope = payload.get("scope") or {}
    scope_kind = str(scope.get("kind") or "")
    scope_id = _text(public_scope_id or scope.get("id"))
    prefix = f"catalog:{scope_id}" if scope_kind == "catalog" else scope_id
    if scope_kind == "fact_set":
        prefix += " facts"
    groups: dict[str, list[str]] = {}

    def metadata(entry):
        result = {}
        value_types = [_text(item) for item in entry.get("value_types") or ()]
        if value_types:
            result["type"] = " | ".join(value_types)
        for key in ("directions", "unit_families", "units", "capabilities"):
            if entry.get(key):
                result[key] = "/".join(_text(item) for item in entry[key])
        return result

    entry_groups: dict[str, list[Mapping[str, Any]]] = {}
    for entry in payload.get("entries") or ():
        entry_groups.setdefault(_schema_group(entry.get("capabilities"), scope_kind=scope_kind), []).append(entry)
    common = {}
    shared_lines = []
    descriptions_by_label: dict[str, list[str]] = {}
    for category in payload.get("categories") or ():
        if not category.get("is_page"):
            descriptions_by_label.setdefault(_text(category.get("label")), []).append(_text(category.get("description")))
    shared_descriptions = {label: descriptions[0] for label, descriptions in descriptions_by_label.items()
                           if len(descriptions) > 1 and descriptions[0] and descriptions[0] != label
                           and len(set(descriptions)) == 1}
    for label, description in shared_descriptions.items():
        shared_lines.append(f"{prefix} categories labelled {json.dumps(label, ensure_ascii=False)}: {description}")
    for name, entries in entry_groups.items():
        if len(entries) < 2:
            continue
        first = metadata(entries[0])
        shared = {key: value for key, value in first.items()
                  if all(metadata(entry).get(key) == value for entry in entries[1:])}
        if shared:
            common[name] = shared
            shared_lines.append(f"{prefix} {name} defaults (all entries): "
                                + "; ".join(f"{key}={value}" for key, value in shared.items()))
    for category in payload.get("categories") or ():
        if category.get("is_page"):
            # Page IDs are executable only through the explicit cursor below.
            continue
        name = _schema_group(category.get("capabilities"), scope_kind=scope_kind)
        category_id = display_category(category, named=payload.get("category_reference_mode") == "label_v1")
        label = _text(category.get("label"))
        description = _text(category.get("description"))
        detail = f"; {description}" if description and description != label and label not in shared_descriptions else ""
        group_name = {"relations": "relation_groups", "fields": "field_groups",
                      "classes": "class_groups", "qualifiers": "qualifier_groups",
                      "mixed_schema": "schema_groups", "identities": "identity_groups"}[name]
        name = category_id if payload.get("category_reference_mode") == "label_v1" else f"{category_id} {label}"
        groups.setdefault(group_name, []).append(
            f"{name} ({int(category.get('entry_count') or 0)} schema entries{detail})"
        )
    for entry in payload.get("entries") or ():
        name = _schema_group(entry.get("capabilities"), scope_kind=scope_kind)
        entry_id = _text(entry.get("public_id"))
        details = [f"{key}={value}" for key, value in metadata(entry).items()
                   if key != "capabilities" and key not in common.get(name, {})]
        empty_directions = [binding["direction"] for binding in payload.get("bindings") or ()
                            if binding.get("entry_id") == entry_id and binding.get("availability") == "empty"]
        if empty_directions:
            details.append("proven_empty=" + "/".join(empty_directions) + " (complete scope)")
        label = _text(entry.get("label"))
        if label and label != entry_id:
            details.append("label=" + json.dumps(label, ensure_ascii=False))
        description = _text(entry.get("description"))
        if description and description != label:
            details.append("description=" + json.dumps(description, ensure_ascii=False))
        aliases = [_text(item) for item in entry.get("aliases") or () if _text(item) != label]
        if aliases:
            details.append("aliases=" + json.dumps(aliases, ensure_ascii=False))
        if "capabilities" not in common.get(name, {}):
            details.append("capabilities=" + "/".join(entry.get("capabilities") or ()))
        groups.setdefault(name, []).append(entry_id + (f" <{'; '.join(details)}>" if details else ""))
    lines = shared_lines + [f"{prefix} {name}=[{', '.join(items)}]" for name, items in groups.items()]
    for cursor in payload.get("page_cursors") or ():
        line = f"{prefix} category={_category_ref(payload, cursor['parent_category_id'])} current_page={_category_ref(payload, cursor['current_page_id'])}"
        if cursor.get("next_page_id"):
            line += f" next_page={_category_ref(payload, cursor['next_page_id'])}"
        else:
            line += " next_page=none"
        lines.append(line)
    return lines


def _literal(value: Any) -> str:
    """One readable line without normalizing a literal's actual contents."""
    return json.dumps(str(value), ensure_ascii=False)


def _render_compact_schema(payload: Mapping[str, Any], *, public_scope_id: str = "") -> list[str]:
    scope = payload.get("scope") or {}
    kind, scope_id = str(scope.get("kind") or ""), str(public_scope_id or scope.get("id") or "")
    scope_text = ("catalog:" + scope_id if kind == "catalog"
                  else scope_id + (" facts" if kind == "fact_set" else " entities" if kind == "entity_set" else " entity"))
    update = payload.get("kind") == "schema_update"
    lines = [("Schema update: " if update else "Schema scope: ") + scope_text]
    if not update:
        complete = "complete" if payload.get("inventory_complete") else "partial"
        mode = str(payload.get("inventory_mode") or "unspecified")
        lines.append(f"Inventory: {complete} | source={_literal(mode)}")
    titles = {"relations": "Relations", "features": "Features [entities]",
              "fact_features": "Features [facts; qualifiers]", "classes": "Classes",
              "identities": "Identity candidates" if scope_id == "identity_candidates" else "Identities"}
    by_group: dict[str, list[Mapping[str, Any]]] = {}
    binding_map: dict[str, list[Mapping[str, Any]]] = {}
    for binding in payload.get("bindings", ()):
        binding_map.setdefault(binding["entry_id"], []).append(binding)
    for entry in payload.get("entries", ()):
        group = (payload.get("entry_groups") or {}).get(entry["public_id"]) or schema_presentation_group(
            entry.get("capabilities", ()), scope_kind=kind, scope_id=str(scope.get("id") or ""),
        )
        by_group.setdefault(group, []).append(entry)
    counts = {item["name"]: item for item in payload.get("presentation_groups", ())}
    for group in dict.fromkeys((*counts, *by_group)):
        entries = by_group.get(group, [])
        metadata = counts.get(group, {})
        total = metadata.get("entry_count", len(entries))
        display = "fully shown" if metadata.get("display") == "full" else "public entries"
        lines.append(f"{titles.get(group, 'Schema')}: " + (
            f"{len(entries)} new/updated" if update else f"{total} unique IDs | {display}={len(entries)}"
        ))
        for entry in entries:
            identifier = entry["public_id"]
            label = str(entry.get("label") or "")
            lines.append("  " + identifier + (" | " + _literal(label) if label and label != identifier else ""))
            for binding in binding_map.get(identifier, ()):
                details = ["/".join(binding.get("capabilities", ()))]
                types = binding.get("value_types") or entry.get("value_types") or ()
                if types:
                    details.append("type=" + "/".join(types))
                units = binding.get("unit_families") or entry.get("unit_families") or ()
                if units:
                    details.append("unit_family=" + "/".join(units))
                if entry.get("units"):
                    details.append("units=" + "/".join(entry["units"]))
                if binding.get("availability") == "empty":
                    details.append("proven_empty (complete scope)")
                direction = binding.get("direction")
                lines.append("    " + (direction + ": " if direction else "") + " | ".join(details))
            aliases = [alias for alias in entry.get("aliases", ()) if alias != label and alias != identifier]
            if aliases:
                lines.append("    aliases=" + json.dumps(aliases, ensure_ascii=False))
            description = str(entry.get("description") or "")
            if description and description not in {label, identifier}:
                lines.append("    description=" + _literal(description))
    categories = [item for item in payload.get("categories", ()) if not item.get("is_page")]
    if categories:
        lines.append("Categories (Expand in this scope):")
        for category in categories:
            groups = category.get("presentation_groups", ())
            group_text = "/".join(titles.get(group, group) for group in groups)
            ref = display_category(category, named=payload.get("category_reference_mode") == "label_v1")
            lines.append("  " + (_literal(ref) if ref != category["category_id"] else ref + " | " + _literal(category.get("label", "")))
                         + f" | {category.get('entry_count', 0)} entries"
                         + (" | " + group_text if group_text else ""))
    for cursor in payload.get("page_cursors", ()):
        lines.append(f"Page: {_category_ref(payload, cursor['parent_category_id'])} | current={_category_ref(payload, cursor['current_page_id'])}")
        lines.append("Next page: " + (_category_ref(payload, cursor['next_page_id']) if cursor.get("next_page_id") else "none"))
    if update and payload.get("retired_category_ids"):
        lines.append("Replaced categories: " + ", ".join(_category_ref(payload, cid) for cid in payload["retired_category_ids"]))
    if len(lines) == (1 if update else 2):
        lines.append("No new disclosure." if update else "No public schema entries or categories.")
    return lines


def render_schema_frontier_reference(frontier: Mapping[str, Any], reference: Mapping[str, Any]) -> str:
    """Share a display only when two published surfaces have identical content.

    The caller must render the referenced surface in the same observation.
    Both scopes retain their original independent evidence and digests.
    """
    if any((item.get("scope") or {}).get("kind") not in {"entity", "entity_set"} for item in (frontier, reference)):
        return ""
    def content(item):
        return {**{key: item.get(key) for key in (
            "schema_version", "taxonomy_digest", "inventory_complete", "presentation_style",
            "inventory_mode", "entry_groups", "presentation_groups", "visible_category_ids",
            "visible_entry_ids", "direct_entry_ids", "categories", "bindings", "page_cursors", "next_page_ids")},
            "entries": [{key: value for key, value in entry.items() if key != "scope_kinds"}
                        for entry in item.get("entries") or ()]}
    if not frontier.get("taxonomy_digest") or content(frontier) != content(reference):
        return ""
    scope, other = frontier["scope"], reference["scope"]
    if not scope.get("id") or not other.get("id") or scope == other:
        return ""
    return (f"{scope['id']} schema: same displayed entries, capabilities and navigation choices as "
            f"{other['kind']} {other['id']} in this observation.")
