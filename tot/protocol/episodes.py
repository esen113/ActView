from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any, Mapping, Optional, Sequence, Tuple


EPISODE_CONTRACT_VERSION = "actview_episode_contract_v1"
SOURCE_IDENTITY_VERSION = "actview_source_identity_v1"

QUESTION_FIELDS: Tuple[str, ...] = (
    "question",
    "query",
    "q",
    "RawQuestion",
    "rawQuestion",
    "question_text",
    "utterance",
    "machine_question",
    "webqsp_question",
    "paraphrased_question",
    "NNQT_question",
)

QID_FIELDS: Tuple[str, ...] = (
    "ID",
    "id",
    "qid",
    "QuestionId",
    "question_id",
    "uid",
    "_id",
)


def source_question(row: Mapping[str, Any]) -> str:
    for field_name in QUESTION_FIELDS:
        value = row.get(field_name)
        if value is not None and str(value).strip():
            return str(value)
    return ""


def canonical_source_qid(
    row: Mapping[str, Any],
    *,
    question: Optional[str] = None,
    normalized_row: Optional[Mapping[str, Any]] = None,
) -> str:
    """Return the shared stable identity used by every dataset consumer."""

    for field_name in QID_FIELDS:
        value = row.get(field_name)
        if value is not None and str(value).strip():
            return str(value).strip()

    question_text = str(question if question is not None else source_question(row))
    slug = (
        "q_"
        + re.sub(r"[^a-z0-9]+", "_", question_text.lower()).strip("_")
    )[:48] or "q"
    basis = question_text
    identity_row = normalized_row if normalized_row is not None else row
    try:
        basis += "\n" + json.dumps(
            identity_row,
            ensure_ascii=False,
            sort_keys=True,
        )
    except Exception:
        pass
    digest = hashlib.md5(
        basis.encode("utf-8", errors="ignore")
    ).hexdigest()[:12]
    return f"{slug}__{digest}"


@dataclass(frozen=True)
class EpisodeOutcome:
    partition: str
    status: str
    reason: str = ""
    error_codes: Tuple[str, ...] = ()
    contract_version: str = EPISODE_CONTRACT_VERSION

    def __post_init__(self) -> None:
        if self.partition not in {"accepted", "rejected"}:
            raise ValueError(f"invalid episode partition: {self.partition}")
        if not str(self.status or "").strip():
            raise ValueError("episode status must be non-empty")

    @classmethod
    def accepted(cls, *, status: str = "kept") -> "EpisodeOutcome":
        return cls(partition="accepted", status=status)

    @classmethod
    def rejected(
        cls,
        *,
        status: str,
        reason: str = "",
        error_codes: Sequence[str] = (),
    ) -> "EpisodeOutcome":
        return cls(
            partition="rejected",
            status=status,
            reason=reason or status,
            error_codes=tuple(
                str(code) for code in error_codes if str(code).strip()
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "partition": self.partition,
            "status": self.status,
            "reason": self.reason,
            "error_codes": list(self.error_codes),
        }


def annotate_episode_record(
    record: Mapping[str, Any],
    outcome: EpisodeOutcome,
) -> dict[str, Any]:
    payload = copy.deepcopy(dict(record))
    payload["episode_outcome"] = outcome.to_dict()
    return payload
