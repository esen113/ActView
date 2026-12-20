"""Compatibility imports for the shared ActView authorization contract.

New runtime, SFT, replay, and validation code must import
``tot.protocol.authorization`` directly.
"""

from tot.protocol.authorization import (
    AuthorizationResult,
    EvidenceFrontier,
    FILTER_GROUNDING_CONTRACT_VERSION,
    authorize,
    authorize_action,
    authorize_filter_grounding,
    extract_filter_requirements,
    grounding_atom,
    grounding_atoms,
    grounding_atoms_match,
    grounding_values_match,
    requirement_reference_tokens,
)

__all__ = [
    "AuthorizationResult",
    "EvidenceFrontier",
    "FILTER_GROUNDING_CONTRACT_VERSION",
    "authorize",
    "authorize_action",
    "authorize_filter_grounding",
    "extract_filter_requirements",
    "grounding_atom",
    "grounding_atoms",
    "grounding_atoms_match",
    "grounding_values_match",
    "requirement_reference_tokens",
]
