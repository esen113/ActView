"""Shared ActView protocol contracts.

This package owns wire-level semantics shared by runtime execution, clean SFT,
and validation.  It intentionally has no dependency on
agent orchestration, planners, SFT code, or graph backends.
"""

from .profiles import BenchmarkProfile, ProfileRegistry, profile_registry
from .episodes import EpisodeOutcome, canonical_source_qid, source_question

__all__ = [
    "BenchmarkProfile",
    "EpisodeOutcome",
    "ProfileRegistry",
    "canonical_source_qid",
    "profile_registry",
    "source_question",
]
