from __future__ import annotations

from typing import Any, Dict, List, Mapping, Tuple

from tot.protocol.actions import ActionSchemaError, action_registry
from tot.protocol.profiles import (
    RELATION_VISIBILITY_FEATURE_EVIDENCE,
    RELATION_VISIBILITY_NONE,
    RELATION_VISIBILITY_SCHEMA_FRONTIER,
    profile_registry,
)
from tot.protocol.results import (
    HANDLE_KINDS,
    normalize_typed_result,
    render_typed_observation,
    result_items_for_meta,
)

TYPED_ACTION_NAMES = frozenset(
    action_registry.names_for_capability("typed_actions")
)

# Compatibility name retained for callers.  Wire-action schema errors now have
# one implementation in tot.protocol.actions.
TypedActionError = ActionSchemaError


def action_set_refs(name: str, args: Mapping[str, Any]) -> List[Tuple[str, str]]:
    """Compatibility projection of ActionRegistry set references."""

    output: List[Tuple[str, str]] = []
    for reference in action_registry.set_references(name, args):
        path = reference.path.removeprefix("args.")
        arg_name = path.split(".", 1)[0].split("[", 1)[0]
        output.append((arg_name, str(reference.value)))
    return output


def remap_action_set_refs(
    name: str,
    args: Mapping[str, Any],
    resolver,
) -> Dict[str, Any]:
    """Translate set handles using the shared action schema."""

    return action_registry.remap_set_references(name, args, resolver)


def relation_keys_for_action(name: str, args: Mapping[str, Any]) -> List[str]:
    """Compatibility projection of ``ActionRegistry.schema_keys``."""

    return action_registry.schema_keys(name, args)


def relation_visibility_mode_for_action(
    name: str,
    args: Mapping[str, Any],
    *,
    backend: str = "",
    dataset: str = "",
) -> str:
    """Choose how an action must ground its schema-bearing arguments.

    Freebase Filter/OrderBy historically use executable feature probes for CWQ
    and WebQSP. GrailQA logical forms, however, treat those attributes as part
    of the graph-query schema and must reveal them through the same progressive
    relation frontier used by hops. KQA Pro and Wikidata typed actions also use
    their backend-provided schema frontier.
    """

    action_name = str(name or "").strip()
    relation_keys = relation_keys_for_action(action_name, args)
    if not relation_keys:
        return RELATION_VISIBILITY_NONE

    profile = (
        profile_registry.resolve(dataset, backend=backend)
        if str(dataset or "").strip()
        else profile_registry.resolve_unique_backend(backend)
    )
    return profile.relation_visibility_mode(
        action_name,
        attr=str(args.get("attr") or ""),
    )


def relation_visibility_requirements(
    name: str,
    args: Mapping[str, Any],
) -> List[Tuple[str, Tuple[str, ...]]]:
    """Bind every schema key to the handle whose frontier must reveal it.

    A typed action can consume several handles, so checking a relation against
    the union of all visible frontiers is too permissive.  The returned handle
    references are still display IDs (or already-remapped internal IDs); the
    caller owns ID resolution.
    """

    return [
        (requirement.entry_id, (requirement.scope_id,) if requirement.scope_id else ())
        for requirement in action_registry.schema_requirements(name, args)
        if requirement.scope_kind in {"entity_set", "fact_set"}
    ]


__all__ = [
    "HANDLE_KINDS",
    "RELATION_VISIBILITY_FEATURE_EVIDENCE",
    "RELATION_VISIBILITY_NONE",
    "RELATION_VISIBILITY_SCHEMA_FRONTIER",
    "TYPED_ACTION_NAMES",
    "TypedActionError",
    "action_set_refs",
    "normalize_typed_result",
    "relation_keys_for_action",
    "relation_visibility_mode_for_action",
    "relation_visibility_requirements",
    "remap_action_set_refs",
    "render_typed_observation",
    "result_items_for_meta",
]
