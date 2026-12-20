"""Compatibility imports for the shared literal protocol.

New code must import :mod:`tot.protocol.literals` directly.
"""

from tot.protocol.literals import (
    extract_numeric_literals,
    numeric_datatype_kind,
    numeric_tolerance,
    parse_numeric_decimal,
    temporal_calendar_comparison_expr,
    temporal_calendar_equality_expr,
    typed_numeric_equivalent,
)

__all__ = [
    "extract_numeric_literals",
    "numeric_datatype_kind",
    "numeric_tolerance",
    "parse_numeric_decimal",
    "temporal_calendar_comparison_expr",
    "temporal_calendar_equality_expr",
    "typed_numeric_equivalent",
]
