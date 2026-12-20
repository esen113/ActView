from __future__ import annotations

import json
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .evidence import EvidenceFrontier, grounding_atom, grounding_values_match
from .literals import canonical_temporal, project_public_value


ANSWER_CONTRACT_VERSION = "actview_answer_v2"

_SET_HANDLE_RE = re.compile(r"^(?:B\d+/)?S\d+$", re.I)
_INTERNAL_HANDLE_RE = re.compile(r"^__auto_set_\d+$", re.I)
_ENTITY_ID_RE = re.compile(r"^(?:(?:m|g)\.[A-Za-z0-9_]+|(?:wd:)?Q\d+)$", re.I)
_ENTITY_LABEL_RE = re.compile(
    r"^(?P<label>.+?)\s*\((?P<identifier>(?:m|g)\.[A-Za-z0-9_]+|(?:wd:)?Q\d+)\)\s*$",
    re.I,
)


def project_temporal_answer(value: Any, datatype: Any = "") -> Optional[str]:
    """Project a temporal value using the public answer contract.

    Freebase commonly serializes date-valued answers as midnight xsd:dateTime
    literals. The public answer remains a date in that case, while genuine
    non-midnight timestamps retain datetime precision.
    """

    temporal = canonical_temporal(value, datatype)
    if temporal is None:
        return None
    if temporal.precision == "datetime":
        date_part, _, time_part = temporal.lexical.partition("T")
        if re.fullmatch(r"00:00(?::00(?:\.0+)?)?", time_part):
            return date_part
        return f"{temporal.lexical}{temporal.timezone}".casefold()
    if temporal.precision == "year":
        try:
            return str(int(temporal.lexical))
        except ValueError:
            pass
    return temporal.lexical


def _source_key(source: Mapping[str, Any], scope: str) -> Tuple[str, str, str]:
    return (
        str(source.get("observation_id") or ""),
        str(source.get("typed_result_index") or ""),
        str(scope or ""),
    )


def _render_mapping(value: Mapping[str, Any]) -> Optional[str]:
    raw = value.get("value")
    value_type = str(value.get("type") or "").strip().lower()
    if raw is None:
        return None
    if value_type == "quantity" or "unit" in value:
        unit = str(value.get("unit") or "1").strip()
        return str(raw).strip() if unit in {"", "1"} else f"{raw} {unit}".strip()
    return str(raw).strip()


def answer_atoms(value: Any) -> Tuple[str, ...]:
    """Decode structured answers without guessing that commas are separators."""

    if value is None:
        return ()
    if isinstance(value, Mapping):
        rendered = _render_mapping(value)
        if rendered:
            return (rendered,)
        output: List[str] = []
        for key in sorted(value):
            output.extend(answer_atoms(value[key]))
        return tuple(output)
    if isinstance(value, (list, tuple, set, frozenset)):
        output: List[str] = []
        for item in value:
            output.extend(answer_atoms(item))
        return tuple(output)

    text = str(value).strip()
    if not text:
        return ()
    if text[:1] in {"[", "{"}:
        try:
            parsed = json.loads(text)
        except (TypeError, ValueError, json.JSONDecodeError):
            parsed = None
        if parsed is not None and parsed != text:
            return answer_atoms(parsed)
    return (text,)


@dataclass(frozen=True)
class AnswerDecision:
    allowed: bool
    reason: str
    atoms: Tuple[str, ...] = ()
    sources: Tuple[Optional[Mapping[str, Any]], ...] = ()
    representation: str = "structured"
    contract_version: str = ANSWER_CONTRACT_VERSION

    def requirements(self) -> Tuple[Mapping[str, Any], ...]:
        if self.representation == "empty_projection":
            source = self.sources[0] if self.sources else None
            return ({
                "id": "args.final answer", "kind": "answer", "value": [],
                "allowed_sources": ["observation"],
                "resolved": isinstance(source, Mapping),
                "source": dict(source) if isinstance(source, Mapping) else None,
            },)
        rows: List[Mapping[str, Any]] = []
        for index, atom in enumerate(self.atoms):
            source = self.sources[index] if index < len(self.sources) else None
            resolved = isinstance(source, Mapping)
            rows.append(
                {
                    "id": f"args.final answer[{index}]",
                    "kind": "answer",
                    "value": atom,
                    "allowed_sources": ["observation"],
                    "resolved": resolved,
                    "source": dict(source) if resolved else None,
                }
            )
        return tuple(rows)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allowed": self.allowed,
            "valid": self.allowed,
            "reason": self.reason,
            "answer_atoms": list(self.atoms),
            "answer_sources": [
                dict(item) if isinstance(item, Mapping) else None
                for item in self.sources
            ],
            "representation": self.representation,
            "requirements": [dict(item) for item in self.requirements()],
            "requirements_complete": self.allowed,
            "contract_version": self.contract_version,
            "uses_backend_probe": False,
            "uses_gold_plan": False,
        }


class AnswerContract:
    """Authorize Finish answers from the public observation frontier only."""

    @staticmethod
    def encode(values: Any) -> Any:
        """Return the canonical public Finish representation.

        A scalar stays scalar for compatibility. Multiple answers remain a
        structured list so commas inside names are never reinterpreted as
        separators by another consumer.
        """

        atoms = tuple(dict.fromkeys(answer_atoms(values)))
        if not atoms:
            if isinstance(values, (list, tuple, set, frozenset)) and not values:
                return []
            return ""
        if len(atoms) == 1:
            return atoms[0]
        return list(atoms)

    @classmethod
    def from_public_reads(cls, frontier: EvidenceFrontier,
                          references: Sequence[Tuple[str, Optional[str]]]) -> Any:
        """Build a complete answer from specified, currently visible receipts.

        Selecting a scope is an offline plan binding, never a hidden backend
        read. With no explicit field the scope must have exactly one read.
        """
        if not references:
            raise ValueError("final_projection_source_missing")
        values = []
        for scope, field_name in references:
            if not field_name:
                fields = list(frontier.feature_reads.get(scope, {}))
                if len(fields) != 1:
                    raise ValueError("final_projection_read_ambiguous_or_missing")
                field_name = fields[0]
            read = frontier.resolve_feature_read(scope, field_name)
            if read is None or not read["complete"]:
                raise ValueError("final_projection_not_public_or_incomplete")
            for row in read["values"]:
                value = cls.render_public_value({"value": row["value"], "type": row["datatype"],
                    **({"unit": row["unit"]} if "unit" in row else {})})
                if not value:
                    raise ValueError("final_projection_value_unrenderable")
                values.append(value)
        answer = cls.encode(values)
        decision = cls.authorize(answer, frontier)
        if not decision.allowed:
            raise ValueError(decision.reason)
        return answer

    @classmethod
    def from_public_handle(cls, frontier: EvidenceFrontier, scope: str,
                           handle: Mapping[str, Any]) -> Any:
        """Render an executed typed result only when its own public values suffice."""
        if str(handle.get("handle_kind") or handle.get("kind") or "") not in {
            "scalar", "boolean", "count", "value_set", "predicate_set",
        }:
            raise ValueError("final_typed_result_required")
        # Scalar value is displayed independently from an item preview; old
        # metadata may mark its zero-item preview limited even for a full value.
        if "value" not in handle and (handle.get("limited") or handle.get("members_limited")
                                      or handle.get("size_exact") is False):
            raise ValueError("final_typed_result_incomplete")
        # No label lookup or new backend read: authorization must bind every
        # answer to this output scope, not an older result with the same value.
        answer = cls.encode(cls.values_from_handle(handle))
        scoped = EvidenceFrontier(sets=frontier.sets, property_types=frontier.property_types,
            values={scope: frontier.values.get(scope, {})},
            feature_reads={scope: frontier.feature_reads.get(scope, {})})
        decision = cls.authorize(answer, scoped)
        if not decision.allowed or any(
            not source or source.get("scope") != scope for source in decision.sources
        ):
            raise ValueError("final_typed_result_not_public")
        return answer

    @staticmethod
    def render_public_value(
        value: Any,
        *,
        label_resolver: Optional[Callable[[str], Any]] = None,
        boolean_style: str = "yes_no",
    ) -> str:
        """Render one typed value without importing or querying a backend."""

        projected = project_public_value(
            value,
            label_resolver=label_resolver,
            boolean_style=boolean_style,
        )
        if projected.entity_labels:
            return next(iter(projected.entity_labels.values()))
        text = projected.display_values[0] if projected.display_values else ""
        for prefix in ("rel:", "attr:", "qual:"):
            if text.startswith(prefix) and text[len(prefix) :].strip():
                return text[len(prefix) :].strip()
        return text

    @classmethod
    def values_from_handle(
        cls,
        handle: Mapping[str, Any],
        *,
        label_resolver: Optional[Callable[[str], Any]] = None,
        boolean_style: str = "yes_no",
    ) -> List[str]:
        """Extract canonical public answer values from one typed handle."""

        if not isinstance(handle, Mapping):
            return []
        raw_values: Sequence[Any]
        if "value" in handle:
            raw_values = [handle.get("value")]
        else:
            raw_values = list(
                handle.get("items")
                or handle.get("typed_items")
                or handle.get("members")
                or []
            )
        rendered = (
            cls.render_public_value(
                value,
                label_resolver=label_resolver,
                boolean_style=boolean_style,
            )
            for value in raw_values
        )
        return list(dict.fromkeys(text for text in rendered if text))

    @staticmethod
    def temporal_values_from_frontier(
        frontier: EvidenceFrontier,
        *,
        set_id: Any,
        field_name: Any,
    ) -> List[str]:
        """Return temporal values exactly as exposed by a set observation."""

        scope = f"set:{str(set_id or '').strip()}"
        field = str(field_name or "").strip()
        if not field:
            return []
        atom_map = ((frontier.values.get(scope) or {}).get(field) or {})
        values = [
            str(value).strip()
            for value in atom_map
            if str(value).strip() and canonical_temporal(value) is not None
        ]
        return list(dict.fromkeys(values))

    @staticmethod
    def _candidate_rows(
        frontier: EvidenceFrontier,
    ) -> Tuple[List[Tuple[str, Dict[str, Any]]], Dict[Tuple[str, str, str], Dict[str, List[Tuple[str, Dict[str, Any]]]]]]:
        rows: List[Tuple[str, Dict[str, Any]]] = []
        grouped: Dict[
            Tuple[str, str, str],
            Dict[str, List[Tuple[str, Dict[str, Any]]]],
        ] = {}
        for scope, field_map in frontier.values.items():
            for field_name, atom_map in field_map.items():
                for raw_value, raw_source in atom_map.items():
                    source = dict(raw_source or {})
                    source.setdefault("kind", "observation")
                    source.update({"scope": str(scope), "field": str(field_name)})
                    value = str(raw_value).strip()
                    if not value:
                        continue
                    rows.append((value, source))
                    group = grouped.setdefault(_source_key(source, str(scope)), {})
                    group.setdefault(str(field_name).casefold(), []).append((value, source))

        # Prefix removal is a public rendering rule used by KQA Pro answers.
        for value, source in list(rows):
            for prefix in ("rel:", "attr:", "qual:"):
                if value.startswith(prefix) and value[len(prefix) :].strip():
                    rows.append(
                        (
                            value[len(prefix) :].strip(),
                            {**source, "equivalence": "public_prefix_rendering"},
                        )
                    )

        # Preserve typed quantity grouping instead of flattening value and unit
        # into unrelated evidence atoms.
        for group in grouped.values():
            values = group.get("value") or []
            units = group.get("unit") or []
            for raw_value, source in values:
                for raw_unit, _unit_source in units:
                    if raw_unit.strip() and raw_unit.strip() != "1":
                        rows.append(
                            (
                                f"{raw_value} {raw_unit}",
                                {**source, "equivalence": "typed_quantity_rendering"},
                            )
                        )
        return rows, grouped

    @staticmethod
    def _datatype_for(frontier: EvidenceFrontier, field_name: str) -> str:
        record = frontier.property_types.get(str(field_name)) or {}
        return str(record.get("value") or "") if isinstance(record, Mapping) else ""

    @classmethod
    def _resolve_atom(
        cls,
        atom: str,
        frontier: EvidenceFrontier,
        rows: Sequence[Tuple[str, Mapping[str, Any]]],
    ) -> Optional[Dict[str, Any]]:
        text = str(atom or "").strip()
        unwrapped = text
        while len(unwrapped) >= 2 and unwrapped[0] == unwrapped[-1] and unwrapped[0] in {'`', '"'}:
            unwrapped = unwrapped[1:-1].strip()
        if not text or _SET_HANDLE_RE.fullmatch(unwrapped) or _INTERNAL_HANDLE_RE.fullmatch(unwrapped):
            return None

        label_match = _ENTITY_LABEL_RE.fullmatch(text)
        if label_match:
            label_source = cls._resolve_atom(label_match.group("label"), frontier, rows)
            id_source = cls._resolve_atom(label_match.group("identifier"), frontier, rows)
            if label_source is not None and id_source is not None:
                return {
                    **label_source,
                    "equivalence": "public_label_with_identifier",
                }

        for observed, raw_source in rows:
            source = dict(raw_source or {})
            datatype = cls._datatype_for(frontier, str(source.get("field") or ""))
            if grounding_values_match(
                grounding_atom(text), grounding_atom(observed), datatype
            ):
                if _ENTITY_ID_RE.fullmatch(unwrapped):
                    field_name = grounding_atom(source.get("field"))
                    if field_name not in {
                        "name",
                        "type.object.name",
                        "fb:type.object.name",
                        "label",
                        "answer",
                        "value",
                    }:
                        continue
                source.setdefault("kind", "observation")
                return source

        if _ENTITY_ID_RE.fullmatch(text):
            entity_source = frontier.entities.get(text)
            if (
                isinstance(entity_source, Mapping)
                and text in frontier.unlabeled_entities
            ):
                return {
                    **dict(entity_source),
                    "kind": "observation",
                    "equivalence": "visible_unlabeled_entity",
                }

        lowered = grounding_atom(text)
        if lowered in {"yes", "true", "no", "false"}:
            truthy = lowered in {"yes", "true"}
            for observed, raw_source in rows:
                source = dict(raw_source or {})
                result_kind = str(source.get("result_kind") or "").casefold()
                if result_kind == "boolean":
                    observed_atom = grounding_atom(observed)
                    if observed_atom not in {"yes", "true", "1", "no", "false", "0"}:
                        continue
                    observed_truthy = observed_atom in {"yes", "true", "1"}
                    if observed_truthy == truthy:
                        return {
                            **source,
                            "kind": "observation",
                            "equivalence": "boolean_public_rendering",
                        }
                    continue
                if result_kind != "count":
                    continue
                try:
                    count = Decimal(str(observed).replace(",", ""))
                except (InvalidOperation, ValueError):
                    continue
                if bool(count > 0) == truthy:
                    return {
                        **source,
                        "kind": "observation",
                        "equivalence": "boolean_from_count",
                    }
        # Try the public value before treating paired quotes as presentation.
        # Unpaired edge quotes/backticks can be part of a real KB name.
        if unwrapped != text:
            return cls._resolve_atom(unwrapped, frontier, rows)
        return None

    @staticmethod
    def _legacy_split(text: str) -> Tuple[str, ...]:
        # Exact scalar matching is always attempted first, so a visible name
        # such as "Washington, D.C." remains one answer.
        if any(separator in text for separator in (" | ", ";", "\n")):
            pieces = re.split(r"\s*(?:\||;|\n)\s*", text)
        elif "," in text:
            pieces = re.split(r"\s*,\s*", text)
        else:
            return ()
        return tuple(piece.strip() for piece in pieces if piece.strip())

    @classmethod
    def authorize(
        cls,
        answer: Any,
        frontier: EvidenceFrontier,
    ) -> AnswerDecision:
        atoms = answer_atoms(answer)
        if not atoms:
            # [] is an explicit result, unlike missing/blank or malformed
            # values that merely flatten to no atoms. Only an actual complete
            # public read can support it; schema visibility or an empty preview
            # is not evidence that the answer projection is empty.
            if isinstance(answer, list) and not answer:
                for scope, fields in sorted(frontier.feature_reads.items()):
                    kind, _, identifier = str(scope).partition(":")
                    if not ((kind == "set" and identifier in frontier.sets)
                            or (kind == "entity" and identifier in frontier.entities)):
                        continue
                    for field_name in sorted(fields):
                        try:
                            read = frontier.resolve_feature_read(scope, field_name)
                        except (TypeError, ValueError):
                            continue
                        if read is None or not read["complete"] or read["values"]:
                            continue
                        # The frontier owner admits only public reads. Source
                        # annotations are deliberately absent from attested
                        # frontiers and their authority digest; requiring an
                        # observation ID here would disagree with independent
                        # authorization of the exact same complete receipt.
                        source = read.get("source")
                        source = dict(source) if isinstance(source, Mapping) else {}
                        return AnswerDecision(True, "", (), ({
                            **source, "kind": "observation", "scope": scope, "field": str(field_name),
                            "equivalence": "complete_empty_feature_read",
                        },), "empty_projection")
            return AnswerDecision(False, "finish_empty_answer")

        rows, _groups = cls._candidate_rows(frontier)
        sources: List[Optional[Mapping[str, Any]]] = []
        unresolved: List[str] = []
        for atom in atoms:
            source = cls._resolve_atom(atom, frontier, rows)
            if source is None:
                unresolved.append(atom)
                sources.append(None)
            else:
                sources.append(source)
        if not unresolved:
            return AnswerDecision(True, "", atoms, tuple(sources), "structured")

        if any(_SET_HANDLE_RE.fullmatch(atom) or _INTERNAL_HANDLE_RE.fullmatch(atom) for atom in atoms):
            reason = "finish_internal_set_handle"
        elif any(_ENTITY_ID_RE.fullmatch(atom) for atom in unresolved):
            reason = "finish_raw_identifier"
        else:
            reason = "finish_answer_not_visible"
        return AnswerDecision(False, reason, atoms, tuple(sources), "structured")

    @classmethod
    def authorize_legacy(
        cls,
        answer: Any,
        frontier: EvidenceFrontier,
    ) -> AnswerDecision:
        """Authorize delimiter-joined answers only during artifact migration."""

        decision = cls.authorize(answer, frontier)
        if decision.allowed:
            return decision
        atoms = answer_atoms(answer)
        if len(atoms) != 1:
            return decision
        split_atoms = cls._legacy_split(atoms[0])
        if len(split_atoms) <= 1:
            return decision
        split_decision = cls.authorize(list(split_atoms), frontier)
        if not split_decision.allowed:
            return decision
        return AnswerDecision(
            True,
            "",
            split_decision.atoms,
            split_decision.sources,
            "legacy_delimited",
        )


answer_contract = AnswerContract()


__all__ = [
    "ANSWER_CONTRACT_VERSION",
    "AnswerContract",
    "AnswerDecision",
    "answer_atoms",
    "answer_contract",
    "project_temporal_answer",
]
