# -*- coding: utf-8 -*-
"""GrailQA graph_query -> linear GraphAgent plan lowering.

This module is intentionally lightweight and Freebase-specific.  It uses the
structured GrailQA graph_query annotation as the source of truth instead of
trying to recover the same structure from SPARQL text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple


_LITERAL_ANSWER_TYPES = frozenset(
    {
        "type.boolean",
        "type.datetime",
        "type.float",
        "type.int",
        "type.rawstring",
        "type.text",
        "type.uri",
    }
)


@dataclass(frozen=True)
class _BoundSet:
    """A materialized graph node plus the constrained bindings used to build it."""

    set_id: str
    bindings: Dict[int, str] = field(default_factory=dict)
    binding_paths: Dict[int, List[str]] = field(default_factory=dict)
    compared_pairs: frozenset = frozenset()


def _clean_literal(value: Any) -> Any:
    text = str(value or "").strip()
    datatype = ""
    if "^^" in text:
        text, datatype = text.split("^^", 1)
        text = text.strip()
    if text.startswith('"') and text.endswith('"') and len(text) >= 2:
        text = text[1:-1]
    if any(token in datatype.casefold() for token in ("date", "time", "year")):
        from tot.protocol.literals import canonical_temporal

        temporal = canonical_temporal(text, datatype)
        if temporal is not None:
            return temporal.lexical + temporal.timezone
    if re.fullmatch(r"[-+]?\d+", text or ""):
        try:
            return int(text)
        except Exception:
            return text
    if re.fullmatch(r"[-+]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)", text or ""):
        try:
            return float(text)
        except Exception:
            return text
    return text


def _grailqa_function(raw: Dict[str, Any], root_node: Dict[str, Any]) -> str:
    fn = str(raw.get("function") or root_node.get("function") or "").strip().lower()
    if fn and fn != "none":
        return fn
    sexpr = str(raw.get("s_expression") or "")
    m = re.match(r"\s*\(\s*(COUNT|ARGMAX|ARGMIN)\b", sexpr, flags=re.I)
    return m.group(1).lower() if m else "none"


def _node_type_id(node: Dict[str, Any]) -> str:
    return str(node.get("class") or node.get("id") or "").strip()


def _literal_value_type(node: Dict[str, Any]) -> str:
    from tot.protocol.literals import temporal_rdf_datatype

    raw = str(node.get("id") or "")
    return (temporal_rdf_datatype(raw.split("^^", 1)[1]) if "^^" in raw else "") or _node_type_id(node)


def _is_literal_answer_type(type_id: Any) -> bool:
    return str(type_id or "").strip() in _LITERAL_ANSWER_TYPES


def _literal_filter_op(node: Dict[str, Any]) -> str:
    op = str(node.get("function") or "none").strip().lower()
    return op if op in {">", ">=", "<", "<="} else "=="


def _has_explicit_node_inequality(raw: Dict[str, Any], left_nid: int, right_nid: int) -> bool:
    """Return whether official SPARQL explicitly requires two nodes to differ."""
    sparql = str(raw.get("sparql_query") or raw.get("sparql") or "")
    if not sparql:
        return False
    left = re.escape(f"?x{int(left_nid)}") + r"(?!\w)"
    right = re.escape(f"?x{int(right_nid)}") + r"(?!\w)"
    return bool(
        re.search(rf"{left}\s*!=\s*{right}", sparql, flags=re.I)
        or re.search(rf"{right}\s*!=\s*{left}", sparql, flags=re.I)
    )


def compile_graph_query(
    *,
    raw: Dict[str, Any],
    question: str = "",
    qid: str = "",
) -> Tuple[Dict[str, Any], Any]:
    """Compile a GrailQA row with graph_query into a GraphAgent plan bundle."""

    gq = raw.get("graph_query")
    if not isinstance(gq, dict):
        raise ValueError("grailqa_missing_graph_query")
    nodes_raw = gq.get("nodes") or []
    edges_raw = gq.get("edges") or []
    if not isinstance(nodes_raw, list) or not isinstance(edges_raw, list):
        raise ValueError("grailqa_bad_graph_query")

    nodes: Dict[int, Dict[str, Any]] = {}
    for node in nodes_raw:
        if not isinstance(node, dict):
            continue
        try:
            nid = int(node.get("nid"))
        except Exception:
            continue
        nodes[nid] = node

    edges: List[Dict[str, Any]] = []
    for idx, edge in enumerate(edges_raw):
        if not isinstance(edge, dict):
            continue
        try:
            start = int(edge.get("start"))
            end = int(edge.get("end"))
        except Exception:
            continue
        rel = str(edge.get("relation") or "").strip()
        if not rel:
            continue
        e = dict(edge)
        e["_idx"] = idx
        e["start"] = start
        e["end"] = end
        e["relation"] = rel
        edges.append(e)

    if not nodes:
        raise ValueError("grailqa_no_nodes")

    root = None
    for node in nodes.values():
        if int(node.get("question_node") or 0) == 1:
            root = node
            break
    if root is None:
        for node in nodes.values():
            if str(node.get("node_type") or "").lower() == "class":
                root = node
                break
    if root is None:
        raise ValueError("grailqa_no_answer_root")

    root_id = int(root.get("nid"))
    root_fn = _grailqa_function(raw, root)
    sort_literal_nids = {
        int(node.get("nid"))
        for node in nodes.values()
        if str(node.get("node_type") or "").lower() == "literal"
        and str(node.get("function") or "").strip().lower() in {"argmax", "argmin"}
    }
    sort_edge_ids = {
        int(edge.get("_idx"))
        for edge in edges
        if int(edge.get("start")) in sort_literal_nids or int(edge.get("end")) in sort_literal_nids
    }

    linear: List[Dict[str, Any]] = []
    resolved_entities: Dict[str, str] = {}
    constraint_records: List[Dict[str, Any]] = []
    uid_counter = 0
    set_counter = 0
    built: Dict[Tuple[int, Tuple[int, ...]], _BoundSet] = {}
    entity_sets: Dict[int, str] = {}
    class_sets: Dict[str, str] = {}
    set_types: Dict[str, str] = {}
    variable_inequalities = [
        (left, right) for left in sorted(nodes) for right in sorted(nodes) if left < right
        and all(str(nodes[nid].get("node_type") or "").lower() == "class" for nid in (left, right))
        and _has_explicit_node_inequality(raw, left, right)
    ]

    def new_uid() -> str:
        nonlocal uid_counter
        uid = f"g{uid_counter}"
        uid_counter += 1
        return uid

    def new_set() -> str:
        nonlocal set_counter
        sid = f"S{set_counter}"
        set_counter += 1
        return sid

    def record_set_type(set_id: str, type_id: Any) -> str:
        normalized = str(type_id or "").strip()
        if normalized:
            set_types[set_id] = normalized
        return normalized

    def add_classset(node: Dict[str, Any]) -> str:
        type_id = _node_type_id(node)
        if not type_id:
            raise ValueError("class_node_missing_type")
        type_key = re.sub(r"^(?:ns:|fb:)", "", type_id).strip()
        if type_key in class_sets:
            return class_sets[type_key]
        label = str(node.get("friendly_name") or node.get("name") or "").strip()
        sid = new_set()
        record_set_type(sid, type_id)
        linear.append(
            {
                "uid": new_uid(),
                "kind": "classset",
                "produces": sid,
                "classset": {"type": type_id, "label": label},
                "class_label": label,
                "produces_type": type_id,
            }
        )
        class_sets[type_key] = sid
        return sid

    def add_retrieve(node: Dict[str, Any]) -> str:
        try:
            node_nid = int(node.get("nid"))
        except Exception:
            node_nid = -1
        if node_nid in entity_sets:
            return entity_sets[node_nid]
        mid = str(node.get("id") or "").strip()
        if not mid.startswith(("m.", "g.")):
            raise ValueError("entity_node_missing_mid")
        sid = new_set()
        produces_type = record_set_type(sid, _node_type_id(node))
        linear.append(
            {
                "uid": new_uid(),
                "kind": "retrieve",
                "produces": sid,
                "retrieve": {"anchor_id": mid},
                "produces_type": produces_type,
            }
        )
        label = str(node.get("friendly_name") or "").strip()
        if label:
            resolved_entities[mid] = label
        if node_nid >= 0:
            entity_sets[node_nid] = sid
        return sid

    def add_hop(from_set: str, rel: str, reverse: bool, produces_type: str = "") -> str:
        sid = new_set()
        produces_type = record_set_type(sid, produces_type)
        linear.append(
            {
                "uid": new_uid(),
                "kind": "hop",
                "requires": [from_set],
                "produces": sid,
                "hop": {
                    "bind_from": from_set,
                    "rel": rel,
                    "reverse": bool(reverse),
                    "k": 1,
                },
                "produces_type": produces_type,
            }
        )
        return sid

    def add_intersect(left: str, right: str) -> str:
        sid = new_set()
        # GrailQA constructs the answer set on the left and intersects it with
        # compatible constraints on the right. Preserve that declared type so
        # later Filter/OrderBy actions retain the inherited schema frontier.
        produces_type = record_set_type(sid, set_types.get(left) or set_types.get(right))
        linear.append(
            {
                "uid": new_uid(),
                "kind": "intersect",
                "requires": [left, right],
                "produces": sid,
                "intersect": {"sets": [left, right]},
                "produces_type": produces_type,
            }
        )
        return sid

    def add_diff(left: str, right: str, *, owner_nid: int, anchor_nid: int) -> str:
        sid = new_set()
        uid = new_uid()
        owner_var = f"?x{owner_nid}"
        produces_type = record_set_type(sid, set_types.get(left))
        linear.append(
            {
                "uid": uid,
                "kind": "diff",
                "requires": [left, right],
                "produces": sid,
                "diff": {"sets": [left, right]},
                "produces_type": produces_type,
                "bound_var": owner_var,
            }
        )
        # Keep the source singleton lowering unchanged. The shared retrieval
        # adapter needs this attestation to compare the corresponding witness
        # when the entity root becomes a complete candidate set.
        constraint_records.append({
            "source_filter_id": f"grailqa_neq_{owner_nid}_{anchor_nid}",
            "owner_var": owner_var,
            "predicate": "id",
            "operator": "!=",
            "value": nodes[anchor_nid]["id"],
            "wrapper": None,
            "status": "lowered",
            "source_text": f"{owner_var} != ?x{anchor_nid}",
            "lowering_kind": "answer_anchor_inequality",
            "lowered_plan_step": uid,
            "reason": "source_entity_anchor_guard",
        })
        return sid

    def add_filter(
        from_set: str,
        rel: str,
        value: Any,
        op: str = "==",
        value_type: str = "",
    ) -> str:
        sid = new_set()
        produces_type = record_set_type(sid, set_types.get(from_set))
        linear.append(
            {
                "uid": new_uid(),
                "kind": "filter",
                "requires": [from_set],
                "produces": sid,
                "filter": {
                    "from_set": from_set,
                    "attr": rel,
                    "op": op,
                    "value": value,
                    "value_type": value_type,
                },
                "produces_type": produces_type,
            }
        )
        return sid

    def incident(nid: int) -> List[Dict[str, Any]]:
        return [e for e in edges if int(e.get("start")) == nid or int(e.get("end")) == nid]

    def build_node(
        nid: int,
        blocked: Optional[set[int]] = None,
        stack: Optional[set[int]] = None,
    ) -> _BoundSet:
        blocked = set(blocked or set())
        stack = set(stack or set())
        key = (nid, tuple(sorted(blocked)))
        if key in built:
            return built[key]
        if nid in stack:
            raise ValueError("grailqa_cycle")
        node = nodes[nid]
        ntype = str(node.get("node_type") or "").strip().lower()
        if ntype == "entity":
            sid = add_retrieve(node)
            result = _BoundSet(sid, {nid: sid}, {nid: [sid]})
            built[key] = result
            return result
        if ntype != "class":
            raise ValueError(f"unsupported_grailqa_node:{ntype}")

        node_type_id = _node_type_id(node)
        literal_answer = _is_literal_answer_type(node_type_id)
        # Primitive Freebase ranges are literals, not entities carrying a
        # type.object.type edge.  Their values must be generated by an incident
        # relation instead of starting from an impossible ClassSet(type.int).
        current: Optional[str] = None if literal_answer else add_classset(node)
        bindings: Dict[int, str] = {}
        binding_paths: Dict[int, List[str]] = {}
        compared_pairs = set()
        next_stack = set(stack)
        next_stack.add(nid)
        for edge in incident(nid):
            edge_idx = int(edge.get("_idx"))
            if edge_idx in blocked or edge_idx in sort_edge_ids:
                continue
            start = int(edge.get("start"))
            end = int(edge.get("end"))
            rel = str(edge.get("relation") or "").strip()
            other_nid = end if start == nid else start
            other = nodes.get(other_nid)
            if not other:
                continue
            other_type = str(other.get("node_type") or "").strip().lower()
            if other_type == "literal":
                if start == nid:
                    current = add_filter(
                        current,
                        rel,
                        _clean_literal(other.get("id")),
                        _literal_filter_op(other),
                        _literal_value_type(other),
                    )
                    binding_paths = {key: [current, *path] for key, path in binding_paths.items()}
                else:
                    raise ValueError("unsupported_literal_incoming_constraint")
                continue
            if other_type == "entity":
                other_set = add_retrieve(other)
                if start == nid:
                    compatible = add_hop(other_set, rel, True, produces_type=node_type_id)
                else:
                    compatible = add_hop(other_set, rel, False, produces_type=node_type_id)
                current = compatible if current is None else add_intersect(current, compatible)
                binding_paths = {key: [current, *path] for key, path in binding_paths.items()}
                binding_paths[other_nid] = ([current] if current == compatible else [current, compatible]) + [other_set]
                bindings[other_nid] = other_set
                continue
            if other_type == "class":
                other_result = build_node(other_nid, blocked | {edge_idx}, next_stack)
                other_set = other_result.set_id
                if start == nid:
                    compatible = add_hop(other_set, rel, True, produces_type=node_type_id)
                else:
                    compatible = add_hop(other_set, rel, False, produces_type=node_type_id)
                current = compatible if current is None else add_intersect(current, compatible)
                binding_paths = {key: [current, *path] for key, path in binding_paths.items()}
                prefix = [current] if current == compatible else [current, compatible]
                binding_paths.update({key: prefix + path for key, path in other_result.binding_paths.items()})
                compared_pairs.update(other_result.compared_pairs)
                bindings.update(other_result.bindings)
                continue
            raise ValueError(f"unsupported_grailqa_node:{other_type}")
        if current is None:
            raise ValueError("literal_answer_root_without_generator")

        # GrailQA emits pairwise inequality clauses.  An inequality must be
        # applied to the binding it names before that binding is projected to
        # its parent; subtracting the entity from the final answer set is not
        # equivalent.  Type-disjoint pairs need no runtime action.
        node_type_key = _node_type_id(node)
        for entity_nid, entity_node in sorted(nodes.items()):
            # Preserve the existing answer-root lowering below.  This local
            # pass exists for non-root bindings whose inequality would be lost
            # after projection to their parent.
            if nid == root_id:
                continue
            if str(entity_node.get("node_type") or "").strip().lower() != "entity":
                continue
            if _node_type_id(entity_node) != node_type_key:
                continue
            if not _has_explicit_node_inequality(raw, nid, entity_nid):
                continue
            entity_set = add_retrieve(entity_node)
            current = add_diff(current, entity_set, owner_nid=nid, anchor_nid=entity_nid)
            binding_paths = {key: [current, *path] for key, path in binding_paths.items()}
            bindings[entity_nid] = entity_set

        bindings[nid] = current
        binding_paths[nid] = [current]
        # Compare at the first subtree containing both variables. The public
        # paths identify exact dependency occurrences, including repeated use
        # of a shared ClassSet; the executor never sees graph-query node IDs.
        for pair in variable_inequalities:
            if pair in compared_pairs or not all(key in binding_paths for key in pair):
                continue
            left_path, right_path = (binding_paths[key] for key in pair)
            sid = new_set()
            produces_type = record_set_type(sid, set_types.get(current))
            linear.append({"uid": new_uid(), "kind": "compare", "produces": sid,
                           "requires": list(dict.fromkeys([current, *left_path, *right_path])),
                           "compare": {"from_set": current, "left_path": left_path,
                                       "right_path": right_path, "mode": "same_path", "op": "!="},
                           "produces_type": produces_type})
            binding_paths = {key: [sid, *path] for key, path in binding_paths.items()}
            current = sid
            bindings[nid] = current
            binding_paths[nid] = [current]
            compared_pairs.add(pair)
        result = _BoundSet(current, bindings, binding_paths, frozenset(compared_pairs))
        built[key] = result
        return result

    def find_sort_path() -> Optional[List[Dict[str, Any]]]:
        if root_fn not in {"argmax", "argmin"}:
            return None
        if not sort_literal_nids:
            return None
        target = min(sort_literal_nids)
        queue: List[Tuple[int, List[Dict[str, Any]]]] = [(root_id, [])]
        seen = {root_id}
        while queue:
            cur_nid, path = queue.pop(0)
            if cur_nid == target:
                return path
            for edge in incident(cur_nid):
                other = int(edge.get("end")) if int(edge.get("start")) == cur_nid else int(edge.get("start"))
                if other in seen:
                    continue
                seen.add(other)
                queue.append((other, path + [edge]))
        return None

    root_result = build_node(root_id)
    if set(variable_inequalities) - root_result.compared_pairs:
        raise ValueError("unlowered_correlated_node_inequality")
    root_set = root_result.set_id
    for entity_nid, entity_node in sorted(nodes.items()):
        if str(entity_node.get("node_type") or "").strip().lower() != "entity":
            continue
        if not _has_explicit_node_inequality(raw, root_id, entity_nid):
            continue
        root_set = add_diff(root_set, add_retrieve(entity_node), owner_nid=root_id, anchor_nid=entity_nid)
    final_set = root_set
    sort_path = find_sort_path()
    if root_fn in {"argmax", "argmin"}:
        if not sort_path:
            raise ValueError("unsupported_grailqa_arg_sort_path")
        direction = "DESC" if root_fn == "argmax" else "ASC"
        current_set = final_set
        current_nid = root_id
        traversed: List[Tuple[str, bool]] = []
        sort_prefix = sort_path[:-1]
        sort_prefix_ids = {int(edge.get("_idx")) for edge in sort_prefix}
        root_has_side_constraints = any(
            int(edge.get("_idx")) not in sort_edge_ids | sort_prefix_ids
            for edge in incident(root_id)
        )
        bound_sort_nid = root_id
        for edge in sort_prefix:
            start = int(edge.get("start"))
            end = int(edge.get("end"))
            if bound_sort_nid == start:
                bound_sort_nid = end
            elif bound_sort_nid == end:
                bound_sort_nid = start
            else:
                raise ValueError("disconnected_grailqa_arg_sort_path")
        bound_sort_set = root_result.bindings.get(bound_sort_nid)
        bound_sort_has_side_constraints = any(
            int(edge.get("_idx")) not in sort_edge_ids | sort_prefix_ids
            for edge in incident(bound_sort_nid)
        )

        # If every non-ranking constraint lives on the child side, that child
        # binding is already the exact ranking domain.  Re-hopping from an
        # unconstrained root only duplicates work and expands the prompt.
        # A bare child ClassSet is not exact because ClassSet is a bounded
        # materialization; it must be reached from the root instead.
        use_bound_sort_set = bool(
            bound_sort_set
            and bound_sort_has_side_constraints
            and not root_has_side_constraints
            and not variable_inequalities
        )
        for edge in sort_prefix:
            start = int(edge.get("start"))
            end = int(edge.get("end"))
            if current_nid == start:
                next_nid = end
                reverse = False
            elif current_nid == end:
                next_nid = start
                reverse = True
            else:
                raise ValueError("disconnected_grailqa_arg_sort_path")
            rel = str(edge.get("relation") or "").strip()
            traversed.append((rel, reverse))
            current_nid = next_nid
            if use_bound_sort_set:
                continue
            hopped = add_hop(
                current_set,
                rel,
                reverse,
                produces_type=_node_type_id(nodes.get(next_nid) or {}),
            )
            side_constraints = any(
                int(candidate.get("_idx")) not in sort_edge_ids | sort_prefix_ids
                for candidate in incident(next_nid)
            )
            bound_set = root_result.bindings.get(next_nid)
            current_set = (
                add_intersect(hopped, bound_set)
                if side_constraints and bound_set and bound_set != hopped
                else hopped
            )

        if use_bound_sort_set:
            current_set = str(bound_sort_set)

        value_edge = sort_path[-1]
        if int(value_edge.get("start")) != current_nid:
            raise ValueError("unsupported_incoming_grailqa_arg_value")
        value_rel = str(value_edge.get("relation") or "").strip()
        sorted_set = new_set()
        sorted_type = record_set_type(sorted_set, set_types.get(current_set))
        linear.append(
            {
                "uid": new_uid(),
                "kind": "sort",
                "requires": [current_set],
                "produces": sorted_set,
                "sort": {
                    "from_set": current_set,
                    "attr": value_rel,
                    "dir": direction,
                    "value_type": _node_type_id(nodes.get(min(sort_literal_nids)) or {}),
                },
                "produces_type": sorted_type,
            }
        )
        top_set = new_set()
        top_type = record_set_type(top_set, set_types.get(sorted_set))
        linear.append(
            {
                "uid": new_uid(),
                "kind": "topk",
                "requires": [sorted_set],
                "produces": top_set,
                "topk": {"from_set": sorted_set, "k": 1, "include_ties": True},
                "produces_type": top_type,
            }
        )
        final_set = top_set
        for rel, forward_reverse in reversed(traversed):
            final_set = add_hop(final_set, rel, not forward_reverse)
        if traversed:
            final_set = add_intersect(root_set, final_set)

    root_is_literal_answer = _is_literal_answer_type(_node_type_id(root))
    if root_fn == "count":
        linear.append(
            {
                "uid": new_uid(),
                "kind": "count",
                "requires": [final_set],
                "produces": "Ans",
                "count": {"from_set": final_set},
            }
        )
    elif not root_is_literal_answer:
        linear.append(
            {
                "uid": new_uid(),
                "kind": "node_feature_scan",
                "requires": [final_set],
                "produces": "Ans",
                "node_feature_scan": {"from_set": final_set, "attr": "name"},
            }
        )

    plan_lines: List[str] = []
    for step in linear:
        kind = str(step.get("kind") or "")
        produces = step.get("produces")
        if kind == "classset":
            plan_lines.append(f"{produces} = ClassSet({(step.get('classset') or {}).get('type')})")
        elif kind == "retrieve":
            plan_lines.append(f"{produces} = Retrieve({(step.get('retrieve') or {}).get('anchor_id')})")
        elif kind == "hop":
            cfg = step.get("hop") or {}
            op = "ReverseHop" if cfg.get("reverse") else "ForwardHop"
            plan_lines.append(f"{produces} = {op}({cfg.get('bind_from')}, {cfg.get('rel')})")
        elif kind == "filter":
            cfg = step.get("filter") or {}
            plan_lines.append(
                f"{produces} = Filter({cfg.get('from_set')}, {cfg.get('attr')} "
                f"{cfg.get('op') or '=='} {cfg.get('value')})"
            )
        elif kind in {"intersect", "union", "diff"}:
            plan_lines.append(f"{produces} = {kind.title()}({', '.join(step.get('requires') or [])})")
        elif kind == "sort":
            cfg = step.get("sort") or {}
            plan_lines.append(f"{produces} = OrderBy({cfg.get('from_set')}, {cfg.get('attr')}, {cfg.get('dir')})")
        elif kind == "topk":
            cfg = step.get("topk") or {}
            ties = ", include_ties=True" if cfg.get("include_ties") else ""
            plan_lines.append(f"{produces} = TopK({cfg.get('from_set')}, {cfg.get('k')}{ties})")
        elif kind == "count":
            cfg = step.get("count") or {}
            plan_lines.append(f"Ans = Count({cfg.get('from_set')})")
        elif kind == "node_feature_scan":
            cfg = step.get("node_feature_scan") or {}
            plan_lines.append(f"Ans = NodeFeature({cfg.get('from_set')}, {cfg.get('attr')})")

    classes: List[Dict[str, str]] = []
    seen_classes: set[str] = set()
    for step in linear:
        if str(step.get("kind") or "").lower() not in {"classset", "class_set", "class"}:
            continue
        cfg = step.get("classset") or step.get("class_set") or step.get("class") or {}
        if not isinstance(cfg, dict):
            cfg = {}
        type_id = str(cfg.get("type") or step.get("type") or "").strip()
        if not type_id or type_id in seen_classes:
            continue
        label = str(cfg.get("label") or step.get("class_label") or "").strip()
        classes.append({"type": type_id, "label": label})
        seen_classes.add(type_id)

    bundle = {
        "linear": linear,
        "planner_source": "grailqa_graph_query",
        "resolved_entities": resolved_entities,
        "plan_text": "\n".join(plan_lines),
        "native_plan_text": str(raw.get("s_expression") or ""),
        "gated_reasons": [],
        "subgraph": {"anchors": sorted(resolved_entities.keys()), "classes": classes},
        "answer_agg": "count" if root_fn == "count" else None,
        "answer_agg_var": "Ans" if root_fn == "count" else None,
        "constraint_records": constraint_records,
        "constraint_coverage": 1.0,
    }
    pipeline_output = SimpleNamespace(
        stage_linear_steps=linear,
        plan_text=bundle["plan_text"],
        L2_native_plan_text=bundle["native_plan_text"],
        gated_reasons=[],
        answer_agg=bundle["answer_agg"],
        answer_agg_var=bundle["answer_agg_var"],
        constraint_records=constraint_records,
        constraint_coverage=bundle["constraint_coverage"],
    )
    return bundle, pipeline_output
