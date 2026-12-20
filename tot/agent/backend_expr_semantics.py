"""Shared backend expression predicate semantics.

This module intentionally has no backend dependencies. It keeps schema-level
predicate categories in one place so GraphAgent evidence logic and Freebase
backend compilation do not drift.
"""

BACKEND_EXPR_ID_ATTRS = {"id", "mid", "node_id"}

# Completeness budgets for explicit candidate scopes, not preview limits.
DEFAULT_FEATURE_READ_CANDIDATE_LIMIT = 1024
DEFAULT_FEATURE_READ_VALUE_ROW_LIMIT = 10000


def freebase_predicate_capabilities(*, literal: bool, direction: str = "forward") -> tuple[str, ...]:
    """Schema capabilities of the existing Freebase predicate executor.

    Resource-valued forward predicates support equality/inequality Filter, not
    scalar ordering. Reverse traversal alone does not authorize a forward
    Filter or projection. Supported Filter operators remain a compiler check.
    """

    if direction == "reverse" and not literal:
        return ("hop",)
    if direction != "forward":
        raise ValueError("freebase_schema_predicate_direction_invalid")
    return ("filter", "order", "project") if literal else ("filter", "hop", "project")


BACKEND_EXPR_OBJECT_FILTER_ATTRS = {
    "common.topic.notable_types",
    "government.government_position_held.basic_title",
    "type.object.type",
    "kg.object_profile.prominent_type",
}
