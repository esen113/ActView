from __future__ import annotations

import copy
import hashlib
import json
import re
from collections import defaultdict, deque
from datetime import date
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from tot.protocol.literals import canonical_quantity, canonical_url
from tot.agent.backend_expr_semantics import (
    DEFAULT_FEATURE_READ_CANDIDATE_LIMIT,
    DEFAULT_FEATURE_READ_VALUE_ROW_LIMIT,
)
from tot.utils.immutable_json import freeze_json


_TYPED_ACTIONS = {
    "PathHop",
    "Project",
    "MatchFact",
    "Compare",
    "Derive",
    "Join",
    "Aggregate",
}


def _dedupe(values: Iterable[Any]) -> List[Any]:
    out: List[Any] = []
    seen: Set[str] = set()
    for value in values or []:
        marker = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        if marker in seen:
            continue
        seen.add(marker)
        out.append(copy.deepcopy(value))
    return out


def _norm_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def _relation_key(value: Any) -> str:
    text = _norm_text(value)
    if not text:
        return ""
    if text.startswith(("rel:", "attr:", "qual:", "pred:")):
        return text
    return f"rel:{text}"


def _attribute_key(value: Any) -> str:
    text = _norm_text(value)
    if not text:
        return ""
    return text if text.startswith("attr:") else f"attr:{text}"


def _qualifier_key(value: Any) -> str:
    text = _norm_text(value)
    if not text:
        return ""
    return text if text.startswith("qual:") else f"qual:{text}"


def _raw_key(value: Any) -> str:
    text = _norm_text(value)
    return text.split(":", 1)[1] if ":" in text else text


class _NodeIndexProxy:
    def __init__(self, owner: "KQAProGraphFuncs") -> None:
        self.owner = owner

    def __contains__(self, node_id: Any) -> bool:
        return self.owner._is_node_id(node_id)

    def __getitem__(self, node_id: Any) -> Dict[str, Any]:
        value = self.get(node_id)
        if value is None:
            raise KeyError(node_id)
        return value

    def get(self, node_id: Any, default: Any = None) -> Any:
        node_id = self.owner.canonical_id(node_id)
        if not self.owner._is_node_id(node_id):
            return default
        return self.owner._get_node_data(node_id)


class KQAProGraphFuncs:
    """Exact executor for KQA Pro's frozen JSON knowledge base.

    The public surface follows the existing GraphAgent graph-function contract,
    while typed actions preserve KQA Pro's matched-fact provenance.  Qualifier
    filters therefore operate on the fact selected by the preceding relation or
    attribute action instead of scanning unrelated facts on the same entity.
    """

    def __init__(
        self,
        kb_path: Optional[str] = None,
        *,
        kb_data: Optional[Mapping[str, Any]] = None,
        feature_read_candidate_limit: int = DEFAULT_FEATURE_READ_CANDIDATE_LIMIT,
        feature_read_value_row_limit: int = DEFAULT_FEATURE_READ_VALUE_ROW_LIMIT,
    ) -> None:
        self._feature_read_candidate_limit = max(1, int(feature_read_candidate_limit))
        self._feature_read_value_row_limit = max(1, int(feature_read_value_row_limit))
        if kb_data is None:
            if not kb_path:
                raise ValueError("kqapro_kb_path_required")
            path = Path(kb_path)
            with path.open("r", encoding="utf-8") as handle:
                kb_data = json.load(handle)
        data = copy.deepcopy(dict(kb_data or {}))
        self.concepts: Dict[str, Dict[str, Any]] = dict(data.get("concepts") or {})
        self.entities: Dict[str, Dict[str, Any]] = dict(data.get("entities") or {})
        if not self.concepts or not self.entities:
            raise ValueError("kqapro_kb_invalid")

        for info in list(self.concepts.values()) + list(self.entities.values()):
            info["name"] = _norm_text(info.get("name"))

        self.graph_index = _NodeIndexProxy(self)
        self.rel_types: List[str] = []
        self.reverse_map: Dict[str, str] = {}
        self._node_cache: Dict[str, Dict[str, Any]] = {}
        self._ancestor_cache: Dict[str, List[str]] = {}
        self._facts: Dict[str, Dict[str, Any]] = {}
        self._relation_facts: Dict[str, List[str]] = defaultdict(list)
        self._attribute_facts: Dict[str, List[str]] = defaultdict(list)
        self._name_to_ids: Dict[str, List[str]] = defaultdict(list)
        self._name_lower_to_ids: Dict[str, List[str]] = defaultdict(list)
        self._concept_to_entities: Dict[str, Set[str]] = defaultdict(set)
        self._key_types: Dict[str, str] = {}
        self._frozen_relation_inventory_cache: Optional[List[str]] = None
        self._reciprocal_relation_keys: Optional[frozenset[str]] = None
        self._schema_member_facts: Dict[str, Tuple[Dict[str, Any], ...]] = {}
        self._schema_fact_shapes: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

        # GraphAgent capability flags. KQA Pro uses a frozen semantic taxonomy
        # for set surfaces, and exact programs legitimately retain empty
        # branches as negative evidence before Count/Join operations.
        self.hierarchical_set_relation_surface = True
        self.empty_results_are_valid_evidence = True
        self.empty_results_are_valid_alignment = True
        self.allow_unexposed_empty_schema_probes = False

        for node_id, info in list(self.entities.items()) + list(self.concepts.items()):
            name = _norm_text(info.get("name"))
            if name:
                self._name_to_ids[name].append(node_id)
                self._name_lower_to_ids[name.casefold()].append(node_id)

        self._build_fact_index()
        for entity_id in self.entities:
            for concept_id in self._all_concepts(entity_id):
                self._concept_to_entities[concept_id].add(entity_id)

    # ------------------------------------------------------------------
    # Existing GraphAgent graph-function surface
    # ------------------------------------------------------------------
    @staticmethod
    def canonical_id(value: Any) -> str:
        text = str(value or "").strip().strip("<>")
        if text.startswith(("kqa:", "wd:")) and re.fullmatch(r"(?:kqa|wd):Q\d+", text):
            return text.split(":", 1)[1]
        return text

    def _is_node_id(self, value: Any) -> bool:
        node_id = self.canonical_id(value)
        return node_id in self.entities or node_id in self.concepts

    def label_for(self, node_id: Any) -> str:
        node_id = self.canonical_id(node_id)
        info = self.entities.get(node_id) or self.concepts.get(node_id) or {}
        return _norm_text(info.get("name"))

    def get_preferred_name(self, node_id: Any) -> str:
        return self.label_for(node_id)

    def local_identity_metadata(self, node_id: Any) -> Dict[str, Any]:
        """Identity already in the immutable KB; no feature or fact scan.

        Presentation must not depend on an auxiliary planner warming caches.
        Keep local identity lookup distinct from remote metadata hydration.
        """
        return {"label": self.label_for(node_id), "node_type": self.get_type(node_id)}

    def retrieval_result_expr(self, members: Iterable[str], receipt: Mapping[str, Any]) -> Mapping[str, Any]:
        """Retain the complete retrieved scope in the existing snapshot format."""
        items = sorted({self.canonical_id(member) for member in members})
        if any(not self._is_node_id(member) for member in items):
            raise ValueError("retrieval_result_unknown_member")
        expression = self._snapshot({"kind": "entity_set", "items": items, "item_facts": {}})
        expression["retrieval_scope"] = {key: receipt[key] for key in ("candidate_digest", "source") if key in receipt}
        return freeze_json(expression)

    def schema_facts_for_member(self, node_id: str) -> Tuple[Dict[str, Any], ...]:
        """Cache schema-only facts of the immutable KB, never their values.

        The schema provider still owns normalization and capability projection.
        Entity scopes exclude qualifiers; selected fact scopes use the original
        fact index so their qualifier witnesses remain unchanged.
        """
        node_id = self.canonical_id(node_id)
        cache = self.__dict__.setdefault("_schema_member_facts", {})
        shapes = self.__dict__.setdefault("_schema_fact_shapes", {})
        cached = cache.get(node_id)
        if cached is None:
            rows = []
            for fact_id in (*self._attribute_facts.get(node_id, ()), *self._relation_facts.get(node_id, ())):
                fact = self._facts[fact_id]
                metadata = fact.get("value") or {}
                shape = (fact["kind"], fact["key"], fact.get("direction", ""),
                         metadata.get("type", ""), metadata.get("unit", ""))
                row = shapes.get(shape)
                if row is not None:
                    rows.append(row)
                    continue
                row = {"kind": fact["kind"], "key": fact["key"]}
                if fact["kind"] == "attribute":
                    row["value"] = {key: metadata[key] for key in ("type", "unit") if key in metadata}
                else:
                    row["direction"] = fact.get("direction", "")
                row = shapes[shape] = freeze_json(row)
                rows.append(row)
            cached = cache[node_id] = tuple(rows)
        return cached

    def backend_expr_membership(self, expr: Mapping[str, Any], expected_ids: Iterable[str]) -> Dict[str, Any]:
        """Check held-out IDs against a full scope without changing its members."""
        result = self._eval_expr(expr)
        if result.get("kind") != "entity_set":
            raise ValueError("retrieval_membership_requires_entity_set")
        expected = {self.canonical_id(value) for value in expected_ids}
        return {"status": "ok", "complete": True,
                "matched_ids": sorted(expected.intersection(result.get("items") or ()))}

    def schema_facts_for_members(self, members: Iterable[str]) -> Tuple[Mapping[str, Any], ...]:
        """Union immutable schema signatures, without revisiting every fact."""
        member_signatures = self.__dict__.setdefault("_schema_member_signatures", {})
        signatures = self.__dict__.setdefault("_schema_signatures", {})
        selected = set()
        for member in members:
            shape_ids = member_signatures.get(member)
            if shape_ids is None:
                rows = self.schema_facts_for_member(member)
                shape_ids = member_signatures[member] = frozenset(id(row) for row in rows)
                signatures.update((id(row), row) for row in rows)
            selected.update(shape_ids)
        return tuple(signatures[identifier] for identifier in selected)

    def _node_info(self, node_id: Any) -> Dict[str, Any]:
        node_id = self.canonical_id(node_id)
        return self.entities.get(node_id) or self.concepts.get(node_id) or {}

    def _direct_concepts(self, node_id: str) -> List[str]:
        return list((self._node_info(node_id).get("instanceOf") or []))

    def _all_concepts(self, node_id: str) -> List[str]:
        node_id = self.canonical_id(node_id)
        if node_id in self._ancestor_cache:
            return list(self._ancestor_cache[node_id])
        out: List[str] = []
        seen: Set[str] = set()
        queue: deque[str] = deque(self._direct_concepts(node_id))
        while queue:
            concept_id = queue.popleft()
            if concept_id in seen:
                continue
            seen.add(concept_id)
            out.append(concept_id)
            queue.extend(self._direct_concepts(concept_id))
        self._ancestor_cache[node_id] = list(out)
        return out

    def get_type(self, node_id: Any) -> List[str]:
        node_id = self.canonical_id(node_id)
        return self._direct_concepts(node_id)

    def property_value_type(self, key: Any) -> str:
        """Return the frozen KB datatype for one public relation/field key."""
        if _norm_text(key) in {"pred:instance_of", "node_type", "type"}:
            return "entity_reference"
        if _norm_text(key) in {"pred:name", "name", "type.object.name", "fb:type.object.name"}:
            return "string"
        return str(self._key_types.get(_raw_key(key)) or "").strip().lower()

    def list_relations(self, node_id: Any) -> List[str]:
        node_id = self.canonical_id(node_id)
        if not self._is_node_id(node_id):
            return []
        keys: Set[str] = {"pred:name", "pred:instance_of"}
        for fact_id in self._relation_facts.get(node_id, []):
            fact = self._facts[fact_id]
            keys.add(_relation_key(fact["key"]))
            keys.update(_qualifier_key(key) for key in fact.get("qualifiers") or {})
        for fact_id in self._attribute_facts.get(node_id, []):
            fact = self._facts[fact_id]
            keys.add(_attribute_key(fact["key"]))
            keys.update(_qualifier_key(key) for key in fact.get("qualifiers") or {})
        return sorted(key for key in keys if key)

    def list_relations_with_counts(self, node_id: Any) -> Dict[str, int]:
        counts: Dict[str, int] = defaultdict(int)
        for key in self.list_relations(node_id):
            counts[key] += 1
        return dict(counts)

    def list_features(self, node_id: Any) -> List[str]:
        node_id = self.canonical_id(node_id)
        if not self._is_node_id(node_id):
            return []
        return ["name", "node_type", "pred:name", "pred:instance_of"]

    def get_feature(self, node_id: Any, attr: Any) -> Any:
        node_id = self.canonical_id(node_id)
        attr_text = _norm_text(attr)
        if not self._is_node_id(node_id):
            return None
        if attr_text in {"name", "pred:name", "type.object.name", "fb:type.object.name"}:
            return self.label_for(node_id)
        if attr_text in {"node_type", "type", "pred:instance_of"}:
            return self.get_type(node_id)
        raw = _raw_key(attr_text)
        values = [
            copy.deepcopy(self._facts[fact_id]["value"])
            for fact_id in self._attribute_facts.get(node_id, [])
            if self._facts[fact_id]["key"] == raw
        ]
        return values

    def _get_node_data(self, node_id: Any) -> Dict[str, Any]:
        node_id = self.canonical_id(node_id)
        if node_id in self._node_cache:
            return copy.deepcopy(self._node_cache[node_id])
        info = self._node_info(node_id)
        if not info:
            return {}
        neighbors: Dict[str, List[str]] = defaultdict(list)
        for fact_id in self._relation_facts.get(node_id, []):
            fact = self._facts[fact_id]
            neighbors[_relation_key(fact["key"])].append(fact["other"])
        data = {
            "features": {
                "name": self.label_for(node_id),
                "node_type": self.get_type(node_id),
                "pred:name": self.label_for(node_id),
                "pred:instance_of": self.get_type(node_id),
            },
            "neighbors": {key: _dedupe(values) for key, values in neighbors.items()},
        }
        self._node_cache[node_id] = copy.deepcopy(data)
        return data

    def hop_k(self, ids: Sequence[str], rel: str, k: int = 1, reverse: bool = False) -> Set[str]:
        raw_rel = _raw_key(rel)
        direction = "backward" if reverse else "forward"
        current = {self.canonical_id(value) for value in ids if self._is_node_id(value)}
        for _ in range(max(1, int(k or 1))):
            nxt: Set[str] = set()
            for node_id in current:
                for fact_id in self._relation_facts.get(node_id, []):
                    fact = self._facts[fact_id]
                    if fact["key"] == raw_rel and fact["direction"] == direction:
                        nxt.add(fact["other"])
            current = nxt
            if not current:
                break
        return current

    def retrieve(self, value: Any) -> Set[str]:
        node_id = self.canonical_id(value)
        if self._is_node_id(node_id):
            return {node_id}
        name = _norm_text(value)
        return set(self._name_to_ids.get(name) or self._name_lower_to_ids.get(name.casefold()) or [])

    # ------------------------------------------------------------------
    # Exact backend expressions used by old and typed actions
    # ------------------------------------------------------------------
    def _build_fact_index(self) -> None:
        inverse_concept_facts: List[Dict[str, Any]] = []
        for owner, info in self.entities.items():
            for index, raw in enumerate(info.get("attributes") or []):
                fact_id = f"a:{owner}:{index}"
                value = self._normalize_value(raw.get("value") or {})
                qualifiers = self._normalize_qualifiers(raw.get("qualifiers") or {})
                fact = {
                    "id": fact_id,
                    "kind": "attribute",
                    "head": owner,
                    "key": _norm_text(raw.get("key")),
                    "value": value,
                    "qualifiers": qualifiers,
                }
                self._facts[fact_id] = fact
                self._attribute_facts[owner].append(fact_id)
                if fact["key"] and value.get("type"):
                    self._key_types.setdefault(fact["key"], str(value["type"]))
                for key, values in qualifiers.items():
                    if values:
                        self._key_types.setdefault(key, str(values[0].get("type") or ""))
            for index, raw in enumerate(info.get("relations") or []):
                fact_id = f"r:{owner}:{index}"
                qualifiers = self._normalize_qualifiers(raw.get("qualifiers") or {})
                fact = {
                    "id": fact_id,
                    "kind": "relation",
                    "head": owner,
                    "key": _norm_text(raw.get("predicate")),
                    "other": self.canonical_id(raw.get("object")),
                    "direction": _norm_text(raw.get("direction")) or "forward",
                    "qualifiers": qualifiers,
                }
                self._facts[fact_id] = fact
                self._relation_facts[owner].append(fact_id)
                if fact["other"] in self.concepts:
                    inverse_concept_facts.append(
                        {
                            "id": f"ri:{owner}:{index}",
                            "kind": "relation",
                            "head": fact["other"],
                            "key": fact["key"],
                            "other": owner,
                            "direction": "backward" if fact["direction"] == "forward" else "forward",
                            "qualifiers": copy.deepcopy(qualifiers),
                        }
                    )
                for key, values in qualifiers.items():
                    if values:
                        self._key_types.setdefault(key, str(values[0].get("type") or ""))
        for fact in inverse_concept_facts:
            self._facts[fact["id"]] = fact
            self._relation_facts[fact["head"]].append(fact["id"])

    @staticmethod
    def _normalize_value(raw: Mapping[str, Any]) -> Dict[str, Any]:
        typ = str(raw.get("type") or "string").strip().lower()
        value = raw.get("value")
        if typ == "quantity":
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    pass
            return {"type": typ, "value": value, "unit": str(raw.get("unit") or "1")}
        if typ == "year":
            try:
                value = int(value)
            except (TypeError, ValueError):
                pass
            return {"type": typ, "value": value}
        if typ == "date":
            text = str(value or "").replace("/", "-")
            match = re.match(r"^(-?\d+)-(\d+)-(\d+)$", text)
            if match:
                year, month, day = (int(part) for part in match.groups())
                year_text = f"{year:04d}" if year >= 0 else f"-{abs(year):04d}"
                text = f"{year_text}-{month:02d}-{day:02d}"
            return {"type": typ, "value": text}
        return {"type": "string", "value": str(value or "")}

    def _normalize_qualifiers(self, raw: Mapping[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
        return {
            _norm_text(key): [self._normalize_value(value or {}) for value in (values or [])]
            for key, values in (raw or {}).items()
            if _norm_text(key)
        }

    def _parse_input_value(self, value: Any, typ: Optional[str] = None, key: Optional[str] = None) -> Dict[str, Any]:
        if isinstance(value, Mapping) and value.get("type"):
            return self._normalize_value(value)
        typ = str(typ or self._key_types.get(_raw_key(key), "string") or "string").lower()
        raw_text = str(value or "")
        text = _norm_text(value)
        if typ == "quantity":
            match = re.match(r"^([-+]?\d+(?:\.\d+)?)\s*(.*)$", text)
            if not match:
                return {"type": typ, "value": text, "unit": "1"}
            return {
                "type": typ,
                "value": float(match.group(1)),
                "unit": match.group(2).strip() or "1",
            }
        if typ in {"year", "date"}:
            if re.fullmatch(r"-?\d+", text):
                return {"type": "year", "value": int(text)}
            return {"type": "date", "value": text.replace("/", "-")}
        return {"type": "string", "value": raw_text}

    @staticmethod
    def _date_parts(value: Mapping[str, Any]) -> Optional[Tuple[int, int, int]]:
        typ = str(value.get("type") or "")
        raw = value.get("value")
        if typ == "year":
            try:
                return int(raw), 0, 0
            except (TypeError, ValueError):
                return None
        if typ != "date":
            return None
        match = re.match(r"^(-?\d+)[/-](\d+)[/-](\d+)$", str(raw or ""))
        if not match:
            return None
        return tuple(int(part) for part in match.groups())

    def _compare_values(self, left: Mapping[str, Any], right: Mapping[str, Any], op: str, *, unit_policy: str = "convert") -> bool:
        op = str(op or "=").strip()
        op = "=" if op == "==" else op
        lt = str(left.get("type") or "")
        rt = str(right.get("type") or "")
        if lt == "quantity" or rt == "quantity":
            if lt != rt:
                return False
            # An explicit stored-unit condition is conjunctive, including !=.
            # Do not normalize aliases here: it is equality of source unit
            # identifiers, not physical equivalence after unit conversion.
            if unit_policy == "same_unit" and str(left.get("unit") or "1") != str(right.get("unit") or "1"):
                return False
            try:
                left_dimension, lv, _ = canonical_quantity(left)
                right_dimension, rv, _ = canonical_quantity(right)
            except ValueError:
                return False
            if left_dimension != right_dimension:
                return False
        elif lt in {"year", "date"} and rt in {"year", "date"}:
            lp, rp = self._date_parts(left), self._date_parts(right)
            if lp is None or rp is None:
                return False
            if op in {"=", "!="}:
                # KQA Pro treats the right-hand value as the comparison
                # constraint.  A target year contains every date in that
                # year, whereas a target date requires an exact date match.
                equal = lp[0] == rp[0] if rt == "year" else lt == "date" and lp == rp
                return equal if op == "=" else not equal
            # Ordering between a year and a date is defined on their years;
            # month/day participate only when both operands are dates.
            lv, rv = (lp, rp) if lt == rt == "date" else (lp[0], rp[0])
        elif lt == rt == "string":
            lv, rv = str(left.get("value") or ""), str(right.get("value") or "")
            left_url = canonical_url(lv)
            right_url = canonical_url(rv)
            if left_url and right_url:
                lv, rv = left_url, right_url
        else:
            return False
        if op == "=":
            return lv == rv
        if op == "!=":
            return lv != rv
        if op == "<":
            return lv < rv
        if op == ">":
            return lv > rv
        if op == "<=":
            return lv <= rv
        if op == ">=":
            return lv >= rv
        return False

    def _eval_expr(self, expr: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
        expr = dict(expr or {})
        op = str(expr.get("op") or "").lower()
        if op == "ids":
            ids = [self.canonical_id(value) for value in (expr.get("ids") or [])]
            return {"kind": "entity_set", "items": [value for value in _dedupe(ids) if self._is_node_id(value)], "item_facts": {}}
        if op == "all":
            return {"kind": "entity_set", "items": list(self.entities), "item_facts": {}}
        if op == "class":
            raw = str(expr.get("type") or "")
            concept_ids = self._concept_reference_ids(raw)
            items: Set[str] = set()
            for concept_id in concept_ids:
                items.update(self._concept_to_entities.get(concept_id) or set())
            return {"kind": "entity_set", "items": sorted(items), "item_facts": {}}
        if op == "snapshot":
            return {
                "kind": str(expr.get("kind") or "entity_set"),
                "items": copy.deepcopy(list(expr.get("items") or [])),
                "item_facts": copy.deepcopy(dict(expr.get("item_facts") or {})),
                "ordered": bool(expr.get("ordered")),
                "sort_values": copy.deepcopy(dict(expr.get("sort_values") or {})),
            }
        if op == "hop":
            source_expr = expr.get("src_expr")
            if not isinstance(source_expr, Mapping):
                source_expr = {"op": "ids", "ids": expr.get("src_ids") or expr.get("ids") or []}
            source = self._eval_expr(source_expr)
            if source.get("kind") != "entity_set":
                raise ValueError("kqapro_hop_requires_entity_set")
            relation = expr.get("rel")
            if not _norm_text(relation):
                raise ValueError("kqapro_hop_relation_missing")
            direction = "backward" if bool(expr.get("reverse")) else "forward"
            for _ in range(max(1, int(expr.get("k") or 1))):
                # MatchFact owns relation matching and the final edge witnesses;
                # qualifier reads must keep those facts after a primitive Hop.
                source = self._match_fact(
                    {"scope": "relation", "key": relation, "direction": direction, "output": "other"},
                    {"by_arg": {"from_set": {"backend_expr": self._snapshot(source)}}},
                )
                source["items"] = sorted(source.get("items") or [])
                if not source["items"]:
                    break
            return source
        if op in {"filter", "orderby", "topk"}:
            source = self._eval_expr(expr.get("input"))
            args = {
                "attr": expr.get("attr"),
                "op": expr.get("filter_op") or expr.get("comparison") or "=",
                "value": expr.get("value"),
                "value_type": expr.get("value_type"),
                "dir": expr.get("dir"),
                "k": expr.get("k"),
                "include_ties": expr.get("include_ties"),
            }
            return self._apply_setop_results(op, args, [source])
        if op in {"union", "intersect", "diff"}:
            inputs = [
                self._eval_expr(value)
                for value in (expr.get("inputs") or [])
                if isinstance(value, Mapping)
            ]
            return self._apply_setop_results(op, {}, inputs)
        raise ValueError(f"kqapro_backend_expr_unsupported:{op or 'missing'}")

    @staticmethod
    def _snapshot(result: Mapping[str, Any]) -> Dict[str, Any]:
        return {
            "op": "snapshot",
            "kind": str(result.get("kind") or "entity_set"),
            "items": copy.deepcopy(list(result.get("items") or [])),
            "item_facts": copy.deepcopy(dict(result.get("item_facts") or {})),
            "ordered": bool(result.get("ordered")),
            "sort_values": copy.deepcopy(dict(result.get("sort_values") or {})),
        }

    def materialize_backend_expr(self, expr: Mapping[str, Any], sample_limit: Optional[int] = None) -> Dict[str, Any]:
        result = self._eval_expr(expr)
        items = list(result.get("items") or [])
        limit = len(items) if sample_limit is None else max(0, int(sample_limit))
        return {
            "status": "ok" if items else "empty",
            "members": copy.deepcopy(items[:limit]),
            "exact_size": len(items),
            "members_limited": len(items) > limit,
            "backend_expr": self._snapshot(result),
        }

    def count_backend_expr(self, expr: Mapping[str, Any]) -> Dict[str, Any]:
        result = self._eval_expr(expr)
        return {"status": "ok", "value": len(result.get("items") or [])}

    def complete_result_snapshot(self, expr: Mapping[str, Any]) -> Dict[str, Any]:
        """Full denotation, including fact witnesses, for offline equivalence."""
        return self._snapshot(self._eval_expr(expr))

    def read_feature_values(
        self,
        backend_expr: Mapping[str, Any],
        attr: Any,
        *,
        member_ids_complete: bool,
        candidate_limit: Optional[int] = None,
        value_row_limit: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Read a complete bounded public scope, retaining typed values/units.

        No expression evaluation or candidate sampling takes place here. The
        same receipt contract serves online NodeFeature and offline synthesis.
        """
        attr_text = _norm_text(attr)
        expr = dict(backend_expr) if isinstance(backend_expr, Mapping) else {}
        digest = hashlib.sha256(json.dumps(expr, sort_keys=True, default=str).encode()).hexdigest()

        def incomplete(reason: str, status: str = "incomplete") -> Dict[str, Any]:
            return {"status": status, "complete": False, "values": [], "records": [],
                    "reason": reason, "backend_expression_digest": digest}

        if expr.get("op") != "ids":
            return incomplete("feature_read_requires_bounded_candidates", "unsupported")
        if not member_ids_complete:
            return incomplete("feature_read_candidates_incomplete")
        ids = sorted(set(self.canonical_id(value) for value in expr.get("ids") or ()))
        candidate_budget = self._feature_read_candidate_limit if candidate_limit is None else max(0, int(candidate_limit))
        row_budget = self._feature_read_value_row_limit if value_row_limit is None else max(0, int(value_row_limit))
        if len(ids) > candidate_budget:
            return incomplete("feature_read_candidate_budget_exceeded")
        records = []
        typed_values = {}
        for identifier in ids:
            if identifier in self._facts:
                fact = self._facts[identifier]
                if attr_text.startswith("qual:"):
                    raw_values = (fact.get("qualifiers") or {}).get(_raw_key(attr_text)) or []
                elif attr_text == "value":
                    raw_values = [fact["value"]] if "value" in fact else []
                elif attr_text.startswith("attr:"):
                    raw_values = [fact["value"]] if _raw_key(attr_text) == fact.get("key") and "value" in fact else []
                elif attr_text.startswith("rel:"):
                    raw_values = [{"type": "entity_reference", "value": fact["other"]}] if (
                        fact.get("kind") == "relation" and _raw_key(attr_text) == fact.get("key") and fact.get("other")
                    ) else []
                else:
                    return incomplete("feature_read_fact_field_unsupported", "unsupported")
            elif self._is_node_id(identifier):
                raw_values = self.get_feature(identifier, attr_text)
            else:
                return incomplete("feature_read_source_missing", "failed")
            values = list(raw_values) if isinstance(raw_values, (list, tuple, set)) else [] if raw_values is None or raw_values == "" else [raw_values]
            if not values:
                records.append({"id": identifier, "present": False})
            for raw in values:
                if isinstance(raw, Mapping):
                    row = {"value": copy.deepcopy(raw.get("value")), "datatype": str(raw.get("type") or "")}
                    if raw.get("unit") is not None:
                        row["unit"] = str(raw["unit"])
                else:
                    row = {"value": copy.deepcopy(raw), "datatype": self.property_value_type(attr_text) or "string"}
                records.append({"id": identifier, "present": True, **row})
                marker = json.dumps(row, sort_keys=True, ensure_ascii=False, default=str)
                typed_values[marker] = row
            if len(records) > row_budget:
                return incomplete("feature_read_value_budget_exceeded")
        values = [typed_values[marker] for marker in sorted(typed_values)]
        return {"status": "ok" if values else "empty", "complete": True,
                "values": values, "records": records, "reason": "",
                "backend_expression_digest": digest}

    def aggregate_feature_values(
        self,
        input_expr: Mapping[str, Any],
        attr: Any,
    ) -> Dict[str, Any]:
        """Aggregate one public field over the complete immutable handle.

        An exact empty input is a successful empty observation, not an action
        error. Result/handle registration remains owned by ResultContract.
        """

        attr_text = _norm_text(attr)
        if not isinstance(input_expr, Mapping):
            return {
                "status": "unsupported",
                "attr": attr_text,
                "values": [],
                "distinct_count": 0,
                "reason": "feature_values_missing_input_expr",
            }
        try:
            source = self._eval_expr(input_expr)
        except ValueError as exc:
            return {
                "status": "unsupported",
                "attr": attr_text,
                "values": [],
                "distinct_count": 0,
                "backend_expr": copy.deepcopy(dict(input_expr)),
                "reason": str(exc),
            }

        frequencies: Dict[str, int] = defaultdict(int)
        for entity_id in source.get("items") or []:
            raw_values = self.get_feature(entity_id, attr_text)
            values = (
                list(raw_values)
                if isinstance(raw_values, (list, tuple, set))
                else []
                if raw_values is None or raw_values == ""
                else [raw_values]
            )
            for value in values:
                marker = json.dumps(
                    value,
                    ensure_ascii=False,
                    sort_keys=True,
                    default=str,
                )
                frequencies[marker] += 1

        rows = [
            {"value": json.loads(marker), "frequency": frequencies[marker]}
            for marker in sorted(frequencies)
        ]
        return {
            "status": "ok" if rows else "empty",
            "attr": attr_text,
            "values": rows,
            "distinct_count": len(rows),
            "backend_expr": copy.deepcopy(dict(input_expr)),
        }

    def execute_setop_expr(
        self,
        name: str,
        args: Mapping[str, Any],
        input_exprs: Sequence[Mapping[str, Any]],
        sample_limit: Optional[int] = None,
    ) -> Dict[str, Any]:
        name = str(name or "").lower()
        values = [self._eval_expr(expr) for expr in input_exprs or []]
        if not values:
            return {"status": "failed", "reason": "missing_input_expr", "members": []}
        try:
            result = self._apply_setop_results(name, args, values)
        except ValueError as exc:
            return {"status": "unsupported", "reason": str(exc), "members": []}
        semantic_expr = self._setop_backend_expr(name, args, input_exprs)
        items = list(result.get("items") or [])
        limit = len(items) if sample_limit is None else max(0, int(sample_limit))
        return {
            "status": "ok" if items else "empty",
            "members": copy.deepcopy(items[:limit]),
            "exact_size": len(items),
            "members_limited": len(items) > limit,
            "backend_expr": semantic_expr,
        }

    @staticmethod
    def _setop_backend_expr(
        name: str,
        args: Mapping[str, Any],
        input_exprs: Sequence[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        name = str(name or "").lower()
        inputs = [copy.deepcopy(dict(expr)) for expr in input_exprs]
        if name == "filter":
            return {
                "op": "filter",
                "input": inputs[0],
                "attr": args.get("attr"),
                "filter_op": args.get("op"),
                "value": copy.deepcopy(args.get("value")),
                "value_type": args.get("value_type"),
            }
        if name in {"orderby", "order_by"}:
            return {
                "op": "orderby",
                "input": inputs[0],
                "attr": args.get("attr"),
                "dir": str(args.get("dir") or "ASC").upper(),
            }
        if name == "topk":
            return {
                "op": "topk",
                "input": inputs[0],
                "k": max(0, int(args.get("k", 1) or 1)),
                "include_ties": bool(args.get("include_ties")),
            }
        if name in {"union", "intersect", "diff"}:
            return {"op": name, "inputs": inputs}
        raise ValueError(f"unsupported_setop:{name}")

    def _apply_setop_results(
        self,
        name: str,
        args: Mapping[str, Any],
        values: Sequence[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        if not values:
            raise ValueError("missing_input_expr")
        name = str(name or "").lower()
        result = copy.deepcopy(dict(values[0]))
        if name == "filter":
            result = self._filter_result(result, args)
        elif name in {"orderby", "order_by"}:
            result = self._order_result(result, args)
        elif name == "topk":
            k = max(0, int(args.get("k", 1) or 1))
            items = list(result.get("items") or [])
            if bool(args.get("include_ties")) and k and len(items) > k:
                sort_values = result.get("sort_values") or {}
                boundary = sort_values.get(items[k - 1])
                selected = [item for item in items if sort_values.get(item) == boundary or items.index(item) < k]
                result["items"] = selected
            else:
                result["items"] = items[:k]
            result["item_facts"] = {key: value for key, value in (result.get("item_facts") or {}).items() if key in result["items"]}
        elif name in {"union", "intersect", "diff"}:
            item_lists = [list(value.get("items") or []) for value in values]
            if name == "union":
                items = _dedupe(item for seq in item_lists for item in seq)
            elif name == "intersect":
                keep = set(item_lists[0])
                for seq in item_lists[1:]:
                    keep.intersection_update(seq)
                items = [item for item in item_lists[0] if item in keep]
            else:
                remove = set(item for seq in item_lists[1:] for item in seq)
                items = [item for item in item_lists[0] if item not in remove]
            facts: Dict[str, List[str]] = defaultdict(list)
            for value in values:
                for item, fact_ids in (value.get("item_facts") or {}).items():
                    if item in items:
                        facts[item].extend(fact_ids)
            result = {"kind": values[0].get("kind") or "entity_set", "items": items, "item_facts": {key: _dedupe(value) for key, value in facts.items()}}
        else:
            raise ValueError(f"unsupported_setop:{name}")
        return result

    # GraphAgent checks for the public action method before dispatching to
    # execute_setop_expr. These fallbacks keep the adapter compatible with
    # that contract when an action is evaluated over a small materialized set.
    def Filter(self, items: Iterable[str], attr: str, op: str, value: Any) -> Set[str]:
        result = self.execute_setop_expr(
            "Filter",
            {"attr": attr, "op": op, "value": value},
            [{"op": "ids", "ids": list(items)}],
        )
        return set(result.get("members") or [])

    def OrderBy(
        self,
        items: Iterable[str],
        attr: str,
        direction: str = "ASC",
    ) -> List[str]:
        result = self.execute_setop_expr(
            "OrderBy",
            {"attr": attr, "dir": direction},
            [{"op": "ids", "ids": list(items)}],
        )
        return list(result.get("members") or [])

    @staticmethod
    def TopK(items: Iterable[str], k: int) -> List[str]:
        return list(items)[: max(0, int(k))]

    @staticmethod
    def Union(a: Iterable[str], b: Iterable[str]) -> Set[str]:
        return set(a).union(b)

    @staticmethod
    def Intersect(a: Iterable[str], b: Iterable[str]) -> Set[str]:
        return set(a).intersection(b)

    @staticmethod
    def Diff(a: Iterable[str], b: Iterable[str]) -> Set[str]:
        return set(a).difference(b)

    def _concept_reference_ids(self, raw):
        if isinstance(raw, list):
            identifiers = [self.canonical_id(value) for value in raw]
            if any(value not in self.concepts for value in identifiers):
                raise ValueError("class_reference_invalid")
            return identifiers
        identifier = self.canonical_id(raw)
        return [identifier] if identifier in self.concepts else [
            value for value in self._name_to_ids.get(_norm_text(raw), ()) if value in self.concepts]

    def public_named_reference_page(self, name, *, kind, field="", cardinality="one", after_id="", limit=32):
        from tot.protocol.identity import identity_token
        if kind not in {"identities", "classes"} or type(limit) is not int or limit <= 0:
            raise ValueError("named_reference_query_invalid")
        records = self.concepts if kind == "classes" else {**self.concepts, **self.entities}
        # Frozen KB: complete native-name index, not the current candidate set.
        lookup = (self._name_to_ids.get(_norm_text(name), ()) if cardinality == "name_set"
                  else self._name_lower_to_ids.get(identity_token(name), ()))
        ids = sorted(identifier for identifier in lookup
                     if identifier in records and identifier > after_id)
        selected = ids[:limit]
        candidates = [{"public_id": identifier, "label": records[identifier]["name"], "aliases": [],
                       "types": list(records[identifier].get("instanceOf") or ()),
                       "source_digest": "kqapro_frozen_native_name"} for identifier in selected]
        return {"complete": True, "candidates": candidates, "has_more": len(ids) > limit,
                "next_after": selected[-1] if len(ids) > limit else ""}

    def _filter_result(self, source: Mapping[str, Any], args: Mapping[str, Any]) -> Dict[str, Any]:
        attr = _norm_text(args.get("attr"))
        op = str(args.get("op") or "=")
        items = list(source.get("items") or [])
        if attr == "pred:instance_of":
            raw = args.get("value")
            concept_ids = self._concept_reference_ids(raw)
            accepted = set()
            for concept_id in concept_ids:
                accepted.update(self._concept_to_entities.get(concept_id) or set())
            selected = [item for item in items if item in accepted]
            return {"kind": "entity_set", "items": selected, "item_facts": {}}
        key = _raw_key(attr)
        if attr.startswith("rel:") and args.get("value_type") in {"entity_name", "entity_reference"}:
            from tot.protocol.identity import normalize_resource_name
            if op not in {"=", "==", "!=", "<>"}:
                raise ValueError("object_filter_op_unsupported")
            named = args.get("value_type") == "entity_name"
            value = normalize_resource_name(args["value"]) if named else str(args["value"])
            if not value:
                raise ValueError("object_filter_value_missing")
            selected, facts = [], {}
            for entity_id in items:
                matches = []
                for fact_id in self._relation_facts.get(str(entity_id), []):
                    fact = self._facts[fact_id]
                    if fact["key"] != key or fact["direction"] != "forward":
                        continue
                    other = str(fact["other"])
                    names = self._public_identity_names(self.entities.get(other) or self.concepts.get(other) or {})
                    if (value in {normalize_resource_name(name) for name in names} if named else value == other):
                        matches.append(fact_id)
                if bool(matches) == (op in {"=", "=="}):
                    selected.append(entity_id)
                    # Equality exposes the matching facts only; inequality
                    # preserves the input facts, never invents an edge witness.
                    facts[str(entity_id)] = matches if matches else list((source.get("item_facts") or {}).get(str(entity_id), []))
            return {"kind": "entity_set", "items": selected, "item_facts": facts}
        target = self._parse_input_value(args.get("value"), args.get("value_type"), key)
        selected: List[str] = []
        facts: Dict[str, List[str]] = defaultdict(list)
        for entity_id in items:
            for fact_id in self._attribute_facts.get(str(entity_id), []):
                fact = self._facts[fact_id]
                if fact["key"] == key and self._compare_values(fact["value"], target, op):
                    selected.append(str(entity_id))
                    facts[str(entity_id)].append(fact_id)
        selected = _dedupe(selected)
        return {"kind": "entity_set", "items": selected, "item_facts": dict(facts)}

    def _order_result(self, source: Mapping[str, Any], args: Mapping[str, Any]) -> Dict[str, Any]:
        key = _raw_key(args.get("attr"))
        direction = str(args.get("dir") or "ASC").upper()
        candidates: List[Tuple[str, Dict[str, Any]]] = []
        for entity_id in source.get("items") or []:
            matches = [
                self._facts[fact_id]["value"]
                for fact_id in self._attribute_facts.get(str(entity_id), [])
                if self._facts[fact_id]["key"] == key
            ]
            if matches:
                candidates.append((str(entity_id), matches[-1]))

        prepared: List[Tuple[str, Dict[str, Any], str, Any]] = []
        quantity_units: Set[str] = set()
        for entity_id, value in candidates:
            typ = value.get("type")
            if typ == "quantity":
                dimension, normalized, unit = canonical_quantity(value)
                quantity_units.add(unit)
                prepared.append((entity_id, value, dimension, normalized))
            elif typ in {"year", "date"}:
                date_value = self._date_parts(value)
                if date_value is None:
                    raise ValueError(f"invalid_order_value:{key}:{value.get('value')}")
                prepared.append((entity_id, value, "time", date_value))
            else:
                prepared.append((entity_id, value, f"type:{typ or 'string'}", str(value.get("value") or "")))

        dimensions = {item[2] for item in prepared}
        if len(dimensions) > 1:
            units = ",".join(sorted(quantity_units))
            detail = units or ",".join(sorted(dimensions))
            raise ValueError(f"mixed_unit_order_unsupported:{key}:{detail}")

        prepared.sort(key=lambda item: item[3], reverse=direction == "DESC")
        items = [item[0] for item in prepared]
        sort_values = {
            entity_id: json.dumps(
                {"dimension": dimension, "value": normalized},
                sort_keys=True,
                default=str,
            )
            for entity_id, _raw_value, dimension, normalized in prepared
        }
        return {
            "kind": "entity_set",
            "items": items,
            "item_facts": copy.deepcopy(dict(source.get("item_facts") or {})),
            "ordered": True,
            "sort_values": sort_values,
        }

    # ------------------------------------------------------------------
    # Typed action execution
    # ------------------------------------------------------------------
    def supports_typed_action(self, name: str) -> bool:
        return str(name or "") in _TYPED_ACTIONS

    def _handle_result(self, input_handles: Mapping[str, Any], arg_name: str) -> Dict[str, Any]:
        meta = ((input_handles.get("by_arg") or {}).get(arg_name))
        if isinstance(meta, list):
            meta = meta[0] if meta else None
        if not isinstance(meta, Mapping):
            raise ValueError(f"missing_handle:{arg_name}")
        expr = meta.get("backend_expr")
        if isinstance(expr, Mapping):
            return self._eval_expr(expr)
        return {"kind": str(meta.get("handle_kind") or "entity_set"), "items": list(meta.get("members") or []), "item_facts": {}}

    def _typed_payload(self, result: Mapping[str, Any], sample_limit: int, *, provenance: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        items = list(result.get("items") or [])
        limit = max(0, int(sample_limit))
        return {
            "status": "ok" if items else "empty",
            "kind": str(result.get("kind") or "entity_set"),
            "items": copy.deepcopy(items[:limit]),
            "exact_size": len(items),
            "size_exact": True,
            "limited": len(items) > limit,
            "backend_expr": self._snapshot(result),
            "schema": copy.deepcopy(result.get("schema") or []),
            "provenance": copy.deepcopy(dict(provenance or {})),
        }

    def execute_typed_action(
        self,
        name: str,
        args: Mapping[str, Any],
        *,
        input_handles: Mapping[str, Any],
        sample_limit: int = 64,
    ) -> Dict[str, Any]:
        if name == "MatchFact":
            result = self._match_fact(args, input_handles)
            return self._typed_payload(result, sample_limit, provenance={"matched_fact_count": len(result.get("matched_facts") or [])})
        if name == "Project":
            result = self._project(args, input_handles)
            return self._typed_payload(result, sample_limit, provenance={"projection": args.get("field") or args.get("source")})
        if name == "Compare":
            source = self._handle_result(input_handles, "from_set")
            values = list(source.get("items") or [])
            target = self._parse_input_value(args.get("value"), args.get("value_type"), args.get("key"))
            mode = str(args.get("mode") or "any").lower()
            decisions = [self._compare_values(value, target, str(args.get("op") or "="),
                                             unit_policy=str(args.get("unit_policy") or "convert"))
                         for value in values if isinstance(value, Mapping)]
            value = all(decisions) if mode == "all" and decisions else any(decisions)
            return {
                "status": "ok",
                "kind": "boolean",
                "value": value,
                "exact_size": 1,
                "backend_expr": {"op": "snapshot", "kind": "boolean", "items": [value]},
                "provenance": {"compared_values": len(decisions)},
            }
        if name == "Aggregate":
            source = self._handle_result(input_handles, "from_set")
            return self._aggregate(args, source)
        if name == "PathHop":
            source = self._handle_result(input_handles, "from_set")
            current = list(source.get("items") or [])
            path = args.get("path") or []
            path_items = path.get("items") if isinstance(path, Mapping) else path
            if not isinstance(path_items, (list, tuple)):
                path_items = [path_items]
            for item in path_items:
                spec = item if isinstance(item, Mapping) else {"rel": item}
                current = sorted(self.hop_k(current, spec.get("rel") or spec.get("relation"), 1, bool(spec.get("reverse"))))
            result = {"kind": "entity_set", "items": current, "item_facts": {}}
            return self._typed_payload(result, sample_limit, provenance={"path_length": len(path_items)})
        if name == "Join":
            return self._join(args, input_handles, sample_limit)
        if name == "Derive":
            return self._derive(args, input_handles)
        return {"status": "unsupported", "kind": "value_set", "reason": f"unsupported_typed_action:{name}"}

    def schema_action_is_exact_empty(
        self,
        name: str,
        args: Mapping[str, Any],
        *,
        input_handles: Mapping[str, Any],
    ) -> bool:
        """Return whether an unexposed schema-key probe is provably empty.

        This narrow capability preserves KQA Pro's negative branches without
        making the global schema catalog visible on every handle. It must not
        bypass relation revelation for a non-empty result.
        """

        action_name = str(name or "").strip()
        try:
            if action_name == "MatchFact":
                result = self.execute_typed_action(
                    action_name,
                    args,
                    input_handles=input_handles,
                    sample_limit=1,
                )
            elif action_name == "Filter":
                source_meta = (input_handles.get("by_arg") or {}).get("from_set")
                if isinstance(source_meta, list):
                    source_meta = source_meta[0] if source_meta else None
                if not isinstance(source_meta, Mapping):
                    return False
                source_expr = source_meta.get("backend_expr")
                if not isinstance(source_expr, Mapping):
                    return False
                result = self.execute_setop_expr(
                    "Filter",
                    args,
                    [source_expr],
                    sample_limit=1,
                )
            else:
                return False
        except Exception:
            return False
        try:
            exact_size = int(result.get("exact_size"))
        except (TypeError, ValueError):
            return False
        return str(result.get("status") or "").lower() == "empty" and exact_size == 0

    def relation_has_reciprocal_membership(self, key: Any) -> bool:
        """Certify edge membership symmetry once per immutable loaded KB.

        Planning may reverse a count-only join, but only for keys whose entire
        index has matching opposite edges. Qualifier/fact identity is expressly
        not certified here. No question, set selection or graph query is used.
        """
        if self._reciprocal_relation_keys is None:
            edges = {(fact["head"], fact["key"], fact["other"], fact["direction"])
                     for fact in self._facts.values() if fact.get("kind") == "relation"}
            keys = {edge[1] for edge in edges}
            invalid = set()
            for head, relation, tail, direction in edges:
                inverse = {"forward": "backward", "backward": "forward"}.get(direction)
                if inverse is None or (tail, relation, head, inverse) not in edges:
                    invalid.add(relation)
            self._reciprocal_relation_keys = frozenset(keys - invalid)
        return _raw_key(key) in self._reciprocal_relation_keys

    def _match_fact(self, args: Mapping[str, Any], input_handles: Mapping[str, Any]) -> Dict[str, Any]:
        scope = str(args.get("scope") or args.get("kind") or "relation").lower()
        output = str(args.get("output") or ("other" if scope == "relation" else "head")).lower()
        source = self._handle_result(input_handles, "from_set") if (input_handles.get("by_arg") or {}).get("from_set") else None
        head = self._handle_result(input_handles, "head_set") if (input_handles.get("by_arg") or {}).get("head_set") else source
        tail = self._handle_result(input_handles, "tail_set") if (input_handles.get("by_arg") or {}).get("tail_set") else None
        key = _raw_key(args.get("key") or args.get("relation") or args.get("attr"))
        op = str(args.get("op") or "=")
        unit_policy = str(args.get("unit_policy") or "convert")
        target = None
        if "value" in args:
            target = self._parse_input_value(args.get("value"), args.get("value_type"), key)
        matched: List[str] = []
        out_items: List[Any] = []
        out_facts: Dict[str, List[str]] = defaultdict(list)

        if scope in {"qualifier", "qual"}:
            if source is None:
                raise ValueError("qualifier_match_requires_from_set")
            qualifier_key = _raw_key(args.get("qualifier_key") or args.get("key"))
            target = self._parse_input_value(args.get("value"), args.get("value_type"), qualifier_key)
            for item in source.get("items") or []:
                fact_ids = list((source.get("item_facts") or {}).get(str(item)) or [])
                if source.get("kind") == "fact_set":
                    fact_ids = [str(item)]
                for fact_id in fact_ids:
                    fact = self._facts.get(fact_id) or {}
                    values = (fact.get("qualifiers") or {}).get(qualifier_key) or []
                    if any(self._compare_values(value, target, op, unit_policy=unit_policy) for value in values):
                        matched.append(fact_id)
                        projected = fact_id if output == "fact" else (fact.get("head") if output == "head" else item)
                        out_items.append(projected)
                        out_facts[str(projected)].append(fact_id)
        elif scope in {"attribute", "attr"}:
            if head is None:
                raise ValueError("attribute_match_requires_from_set")
            for entity_id in head.get("items") or []:
                for fact_id in self._attribute_facts.get(str(entity_id), []):
                    fact = self._facts[fact_id]
                    if key and fact["key"] != key:
                        continue
                    if target is not None and not self._compare_values(fact["value"], target, op, unit_policy=unit_policy):
                        continue
                    matched.append(fact_id)
                    projected = fact_id if output == "fact" else fact["head"]
                    out_items.append(projected)
                    out_facts[str(projected)].append(fact_id)
        else:
            if head is None:
                raise ValueError("relation_match_requires_source")
            direction = str(args.get("direction") or "forward").lower()
            tail_ids = set(str(value) for value in (tail.get("items") or [])) if tail else None
            for entity_id in head.get("items") or []:
                for fact_id in self._relation_facts.get(str(entity_id), []):
                    fact = self._facts[fact_id]
                    if key and key != "*" and fact["key"] != key:
                        continue
                    if direction and fact["direction"] != direction:
                        continue
                    if tail_ids is not None and str(fact["other"]) not in tail_ids:
                        continue
                    matched.append(fact_id)
                    if output == "fact":
                        projected = fact_id
                    elif output == "head":
                        projected = fact["head"]
                    elif output == "current":
                        projected = item
                    else:
                        projected = fact["other"]
                    out_items.append(projected)
                    out_facts[str(projected)].append(fact_id)
        kind = "fact_set" if output == "fact" else "entity_set"
        return {
            "kind": kind,
            "items": _dedupe(out_items),
            "item_facts": {key: _dedupe(value) for key, value in out_facts.items()},
            "matched_facts": _dedupe(matched),
        }

    def _project(self, args: Mapping[str, Any], input_handles: Mapping[str, Any]) -> Dict[str, Any]:
        source_name = str(args.get("source") or "")
        if source_name == "all_entities":
            return {"kind": "entity_set", "items": list(self.entities), "item_facts": {}}
        if source_name == "named_entities":
            name = _norm_text(args.get("name"))
            items = list(self._name_to_ids.get(name) or self._name_lower_to_ids.get(name.casefold()) or [])
            return {"kind": "entity_set", "items": _dedupe(items), "item_facts": {}}
        field = _norm_text(args.get("field") or "name").lower()
        # Schema disclosure resolves name aliases to this canonical field.
        # Keep the legacy selector without stripping other key namespaces.
        if field == "pred:name":
            field = "name"
        if field not in {"name", "head", "tail", "other", "value", "predicate", "qualifier"}:
            raise ValueError(f"unsupported_project_field:{field}")
        source = self._handle_result(input_handles, "from_set")
        qualifier_key = _raw_key(args.get("qualifier_key"))
        selection = str(args.get("selection") or "all").lower()
        out: List[Any] = []
        if field == "name":
            source_items = list(source.get("items") or [])
            if selection == "first":
                source_items = source_items[:1]
            elif selection == "last":
                source_items = source_items[-1:]
            out = [self.label_for(item) for item in source_items]
            kind = "value_set"
        else:
            fact_ids = [str(item) for item in source.get("items") or []]
            # Qualifier queries in the official executor skip matching facts
            # that do not carry the requested qualifier, then select the
            # first qualifier value. Applying selection to fact_ids first
            # would incorrectly stop at an unqualified duplicate fact.
            select_projected = field == "qualifier" and selection in {"first", "last"}
            if selection == "first" and not select_projected:
                fact_ids = fact_ids[:1]
            elif selection == "last" and not select_projected:
                fact_ids = fact_ids[-1:]
            for fact_id in fact_ids:
                fact = self._facts.get(fact_id) or {}
                if field == "head":
                    out.append(fact.get("head"))
                elif field in {"tail", "other"}:
                    out.append(fact.get("other"))
                elif field == "value":
                    out.append(copy.deepcopy(fact.get("value")))
                elif field == "predicate":
                    out.append(fact.get("key"))
                elif field == "qualifier":
                    out.extend(copy.deepcopy((fact.get("qualifiers") or {}).get(qualifier_key) or []))
            if select_projected and out:
                out = out[:1] if selection == "first" else out[-1:]
            kind = "entity_set" if field in {"head", "tail", "other"} else ("predicate_set" if field == "predicate" else "value_set")
        return {"kind": kind, "items": _dedupe(value for value in out if value is not None and value != ""), "item_facts": {}}

    def _aggregate(self, args: Mapping[str, Any], source: Mapping[str, Any]) -> Dict[str, Any]:
        fn = str(args.get("op") or args.get("function") or "count").lower()
        items = list(source.get("items") or [])
        if fn in {"count", "count_distinct"}:
            value = len(_dedupe(items)) if fn == "count_distinct" else len(items)
        else:
            numeric = [item.get("value") for item in items if isinstance(item, Mapping) and item.get("type") == "quantity"]
            if not numeric:
                return {"status": "empty", "kind": "scalar", "value": None, "exact_size": 0}
            if fn == "sum":
                value = sum(numeric)
            elif fn == "avg":
                value = sum(numeric) / len(numeric)
            elif fn == "min":
                value = min(numeric)
            elif fn == "max":
                value = max(numeric)
            else:
                return {"status": "unsupported", "kind": "scalar", "reason": f"unsupported_aggregate:{fn}"}
        return {
            "status": "ok",
            "kind": "scalar",
            "value": value,
            "exact_size": 1,
            "backend_expr": {"op": "snapshot", "kind": "scalar", "items": [value]},
            "provenance": {"input_size": len(items), "aggregate": fn},
        }

    def _join(self, args: Mapping[str, Any], input_handles: Mapping[str, Any], sample_limit: int) -> Dict[str, Any]:
        left = self._handle_result(input_handles, "left_set")
        right = self._handle_result(input_handles, "right_set")
        left_key = str(args.get("left_key") or "id")
        right_key = str(args.get("right_key") or left_key)
        right_index: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
        for row in right.get("items") or []:
            if isinstance(row, Mapping):
                right_index[json.dumps(row.get(right_key), sort_keys=True, default=str)].append(row)
        rows = []
        for left_row in left.get("items") or []:
            if not isinstance(left_row, Mapping):
                continue
            marker = json.dumps(left_row.get(left_key), sort_keys=True, default=str)
            for right_row in right_index.get(marker, []):
                rows.append({**left_row, **right_row})
        result = {"kind": "binding_table", "items": _dedupe(rows), "item_facts": {}, "schema": sorted({key for row in rows for key in row})}
        return self._typed_payload(result, sample_limit, provenance={"join": [left_key, right_key]})

    def _derive(self, args: Mapping[str, Any], input_handles: Mapping[str, Any]) -> Dict[str, Any]:
        source = self._handle_result(input_handles, "from_set")
        operation = str(args.get("op") or "identity").lower()
        values = list(source.get("items") or [])
        if operation == "identity":
            out = values
        elif operation == "year":
            out = [{"type": "year", "value": (self._date_parts(value) or (None,))[0]} for value in values if isinstance(value, Mapping) and self._date_parts(value)]
        else:
            return {"status": "unsupported", "kind": "value_set", "reason": f"unsupported_derive:{operation}"}
        result = {"kind": "value_set", "items": _dedupe(out), "item_facts": {}}
        return self._typed_payload(result, max(1, len(out)), provenance={"derive": operation})

    def relation_inventory_for_backend_expr(self, expr: Mapping[str, Any]) -> Dict[str, Any]:
        result = self._eval_expr(expr)
        relations: Set[str] = set()
        if result.get("kind") == "entity_set":
            for node_id in result.get("items") or []:
                relations.update(self.list_relations(node_id))
            for fact_ids in (result.get("item_facts") or {}).values():
                for fact_id in fact_ids:
                    fact = self._facts.get(str(fact_id)) or {}
                    relations.update(_qualifier_key(key) for key in (fact.get("qualifiers") or {}))
        elif result.get("kind") == "fact_set":
            for fact_id in result.get("items") or []:
                fact = self._facts.get(str(fact_id)) or {}
                relations.update(_qualifier_key(key) for key in (fact.get("qualifiers") or {}))
        return {
            "relations": sorted(key for key in relations if key),
            "source": "kqapro_exact_backend_expr",
            "member_count": len(result.get("items") or []),
            "result_kind": str(result.get("kind") or ""),
        }

    @staticmethod
    def _public_identity_names(info):
        aliases = info.get("aliases") or ()
        if not isinstance(aliases, (list, tuple)):
            aliases = ()
        return (_norm_text(info.get("name")), *sorted({name for name in aliases if isinstance(name, str) and name.strip()}))

    def _public_identity_index(self):
        """One normalized native name/alias index for the immutable KB."""
        from tot.protocol.identity import identity_token

        cached = getattr(self, "_public_identity_index_cache", None)
        if cached is None:
            cached = {}
            for identifier, info in (*self.entities.items(), *self.concepts.items()):
                for name in self._public_identity_names(info):
                    if isinstance(name, str) and identity_token(name):
                        cached.setdefault(identity_token(name), set()).add(identifier)
            cached = {name: tuple(sorted(ids)) for name, ids in cached.items()}
            self._public_identity_index_cache = cached
        return cached

    def public_identity_proposals(self, question: str):
        from tot.protocol.identity import IdentityProposalIndex
        index = getattr(self, "_identity_proposal_index", None)
        if index is None:
            index = IdentityProposalIndex(name for table in (self.entities, self.concepts) for info in table.values() for name in self._public_identity_names(info))
            self._identity_proposal_index = index
        return index.propose(question)

    def public_identity_candidate_page(self, native_names, *, limit: int, after_id: str = "") -> Dict[str, Any]:
        import hashlib
        import json
        from tot.protocol.identity import identity_token

        if type(limit) is not int or limit <= 0:
            raise ValueError("identity_candidate_limit_invalid")
        tokens = {identity_token(name) for name in native_names}
        index = self._public_identity_index()
        ids = sorted({identifier for name in tokens for identifier in index.get(name, ()) if identifier > after_id})
        candidates = []
        for identifier in ids[:limit]:
            info = self.entities.get(identifier) or self.concepts[identifier]
            label, *aliases = self._public_identity_names(info)
            record = {"public_id": identifier, "label": label, "aliases": aliases,
                      "types": sorted(info.get("instanceOf") or ()),
                      "node_kind": "entity" if identifier in self.entities else "concept",
                      "canonical_name_count": len(set(self._name_lower_to_ids.get(label.casefold()) or ())),
                      "matched_names": sorted(name for name in (label, *aliases) if identity_token(name) in tokens)}
            candidates.append({**record, "name_lookup_complete": False,
                               "source_digest": hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()})
        self.complete_public_identity_names(candidates)
        return {"complete": True, "candidates": candidates, "has_more": len(ids) > limit,
                "next_after": ids[limit - 1] if len(ids) > limit else ""}

    def complete_public_identity_names(self, candidates):
        """Attest complete canonical-name sets only from actually disclosed IDs."""
        from tot.protocol.identity import disclosed_identity_candidates
        for row, public in zip(candidates, disclosed_identity_candidates(candidates)):
            row["name_lookup_complete"] = public["name_lookup_complete"]

    def public_identity_candidates(self, question: str, *, limit: int) -> Dict[str, Any]:
        from tot.protocol.identity import question_identity_names, select_identity_candidate_page

        if type(limit) is not int or limit <= 0:
            raise ValueError("identity_candidate_limit_invalid")
        mentions = question_identity_names(question) & self._public_identity_index().keys()
        pages, records = [], {}
        for mention in sorted(mentions):
            page = self.public_identity_candidate_page([mention], limit=limit)
            for row in page["candidates"]:
                previous = records.get(row["public_id"])
                if previous:
                    row = {**row, "matched_names": sorted(set(previous["matched_names"]) | set(row["matched_names"]))}
                records[row["public_id"]] = row
            pages.append({"mention": mention, "native_names": [mention],
                          "candidate_ids": [row["public_id"] for row in page["candidates"]],
                          "has_more": page["has_more"], "next_after": page["next_after"]})
        selected = select_identity_candidate_page({page["mention"]: page["candidate_ids"] for page in pages}, limit=limit)
        candidates = [records[identifier] for identifier in selected]
        self.complete_public_identity_names(candidates)
        return {"complete": True, "candidates": candidates, "groups": pages,
                "source": "kb_native_name_alias_lookup", "selection_policy": "independent_phrase_pages",
                "has_more": any(page["has_more"] for page in pages) or len(records) > len(selected)}

    def frozen_relation_inventory(self) -> List[str]:
        """Return every role-qualified key present in the frozen KQA Pro KB."""
        if self._frozen_relation_inventory_cache is not None:
            return list(self._frozen_relation_inventory_cache)

        relations: Set[str] = {"pred:name", "pred:instance_of"}
        for fact in self._facts.values():
            kind = str(fact.get("kind") or "")
            key = str(fact.get("key") or "").strip()
            if key:
                if kind == "relation":
                    relations.add(_relation_key(key))
                elif kind == "attribute":
                    relations.add(_attribute_key(key))
            relations.update(
                _qualifier_key(qualifier)
                for qualifier in (fact.get("qualifiers") or {})
                if str(qualifier or "").strip()
            )
        self._frozen_relation_inventory_cache = sorted(relations)
        return list(self._frozen_relation_inventory_cache)

    def relation_surface_inventory_for_backend_expr(
        self,
        expr: Mapping[str, Any],
    ) -> Dict[str, Any]:
        """Return the exact relation inventory for the represented denotation.

        GraphAgent applies the shared relation-count threshold to this inventory:
        small surfaces are shown directly, while large surfaces are projected onto
        the frozen KQA Pro taxonomy and revealed progressively.
        """
        return self.relation_inventory_for_backend_expr(expr)


class KQAProRetriever:
    def __init__(self, gfunc: KQAProGraphFuncs) -> None:
        self.gfunc = gfunc

    def search_and_filter(
        self,
        keyword: str,
        k: int = 3,
        min_score: float = 0.0,
        question: str = "",
    ) -> List[Tuple[float, Dict[str, Any]]]:
        text = _norm_text(keyword)
        node_id = self.gfunc.canonical_id(text)
        if self.gfunc._is_node_id(node_id):
            return [(1.0, {"id": node_id, "name": self.gfunc.label_for(node_id)})]
        exact = list(self.gfunc._name_to_ids.get(text) or self.gfunc._name_lower_to_ids.get(text.casefold()) or [])
        return [
            (1.0, {"id": value, "name": self.gfunc.label_for(value)})
            for value in exact[: max(1, int(k or 1))]
        ]


__all__ = ["KQAProGraphFuncs", "KQAProRetriever"]
