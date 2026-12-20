from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from .linear_plan_generator import convert_minimal_to_stage_steps
from .sparql_algebra import parse_query as parse_sparql_algebra
from .sql2linear_pipeline import PipelineOutput, Step


WD_TERM_RE = r"(?:\?[A-Za-z0-9_]+|wd:Q\d+|wds:[A-Za-z0-9_$\-]+|\".*?\"(?:@[A-Za-z\-]+|\^\^xsd:[A-Za-z:]+)?)"
TRIPLE_RE = re.compile(
    rf"(?P<s>{WD_TERM_RE})\s+"
    rf"(?P<p>(?:wdt|p|ps|pq):P\d+|rdfs:label)\s+"
    rf"(?P<o>{WD_TERM_RE})\s*\.?",
    re.I | re.S,
)


@dataclass
class WikidataAST:
    triples: List[Tuple[str, str, str]] = field(default_factory=list)
    paths: List[Tuple[str, Dict[str, Any], str]] = field(default_factory=list)
    filters: List[str] = field(default_factory=list)
    select_vars: List[str] = field(default_factory=list)
    distinct: bool = False
    ask: bool = False
    count_var: Optional[str] = None
    order: Optional[Tuple[str, str]] = None
    limit: Optional[int] = None
    offset: int = 0
    count_distinct: bool = False
    union_branches: List[List[Tuple[str, str, str]]] = field(default_factory=list)
    filter_irs: List[Dict[str, Any]] = field(default_factory=list)
    operators: List[str] = field(default_factory=list)
    repairs: List[str] = field(default_factory=list)
    algebra_ir: Dict[str, Any] = field(default_factory=dict)
    gated_reasons: List[str] = field(default_factory=list)
    raw_body: str = ""


def _clean_sparql(sparql: str) -> str:
    s = str(sparql or "")
    s = re.sub(r"PREFIX\s+\w*:\s*<[^>]+>\s*", "", s, flags=re.I)
    # LC-QuAD2 often includes SERVICE wikibase:label blocks; labels are runtime features.
    s = re.sub(r"SERVICE\s+wikibase:label\s*\{[^{}]*\}", "", s, flags=re.I | re.S)
    return s.strip()


def _extract_where_body(sparql: str) -> str:
    m = re.search(r"\bWHERE\b", sparql, flags=re.I)
    if not m:
        m = re.search(r"\bASK\b", sparql, flags=re.I)
    start = sparql.find("{", m.end() if m else 0)
    if start < 0:
        return ""
    depth = 0
    out: List[str] = []
    for ch in sparql[start:]:
        if ch == "{":
            depth += 1
            if depth == 1:
                continue
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        if depth >= 1:
            out.append(ch)
    return "".join(out)


def _strip_literal(value: str) -> Optional[str]:
    m = re.match(r'^"(.*?)"(?:@[A-Za-z\-]+|\^\^xsd:[A-Za-z:]+)?$', str(value or ""), flags=re.S)
    return m.group(1) if m else None


def _is_var(x: Any) -> bool:
    return isinstance(x, str) and x.startswith("?")


def _is_entity(x: Any) -> bool:
    return isinstance(x, str) and bool(re.match(r"^wd:Q\d+$", x))


def _parse_sparql_regex(sparql: str) -> WikidataAST:
    s = _clean_sparql(sparql)
    ast = WikidataAST()
    ast.ask = bool(re.search(r"^\s*ASK\b", s, flags=re.I))
    sel = re.search(r"\bSELECT\s+(DISTINCT\s+)?(.*?)(?:\bWHERE\b|\{)", s, flags=re.I | re.S)
    if sel:
        ast.distinct = bool(sel.group(1))
        sel_text = sel.group(2)
        cnt = re.search(r"COUNT\s*\(\s*(\?[A-Za-z0-9_]+|\*)\s*\)", sel_text, flags=re.I)
        if cnt:
            ast.count_var = cnt.group(1)
        ast.select_vars = re.findall(r"\?[A-Za-z0-9_]+", sel_text)
    body = _extract_where_body(s)
    ast.raw_body = body
    for m in TRIPLE_RE.finditer(body):
        ast.triples.append((m.group("s"), m.group("p"), m.group("o")))
    for f in re.finditer(r"FILTER\s*\((.*?)\)", body, flags=re.I | re.S):
        ast.filters.append(f.group(1).strip())
    for m in re.finditer(r"YEAR\s*\(\s*(\?\w+)\s*\).*?['\"]?([12][0-9]{3})['\"]?", body, flags=re.I | re.S):
        ast.filters.append(f"YEAR({m.group(1)}) = {m.group(2)}")
    for m in re.finditer(
        r"CONTAINS\s*\(\s*lcase\s*\(\s*(\?\w+)\s*\)\s*,\s*['\"]([^'\"]+)['\"]\s*\)",
        body,
        flags=re.I | re.S,
    ):
        ast.filters.append(f"CONTAINS(lcase({m.group(1)}), \"{m.group(2)}\")")
    m_order = re.search(r"ORDER\s+BY\s+(ASC|DESC)?\s*\(?\s*(?:xsd:\w+\s*\()?\s*(\?[A-Za-z0-9_]+)", s, flags=re.I)
    if m_order:
        ast.order = ((m_order.group(1) or "ASC").upper(), m_order.group(2))
    m_lim = re.search(r"\bLIMIT\s+(\d+)", s, flags=re.I)
    if m_lim:
        ast.limit = int(m_lim.group(1))
    if re.search(r"\bUNION\b", body, flags=re.I):
        ast.gated_reasons.append("unsupported_wikidata_union")
    if re.search(r"[+*?]\s*[/.|]", body):
        ast.gated_reasons.append("unsupported_wikidata_property_path")
    return ast


def _parse_sparql(sparql: str) -> WikidataAST:
    parsed = parse_sparql_algebra(sparql or "")
    ast = WikidataAST(
        triples=list(parsed.triples),
        paths=copy.deepcopy(parsed.paths),
        select_vars=list(parsed.select_vars),
        distinct=bool(parsed.distinct),
        ask=bool(parsed.ask),
        count_var=parsed.count_var,
        order=copy.deepcopy(parsed.order),
        limit=parsed.limit,
        offset=int(parsed.offset or 0),
        count_distinct=bool(parsed.count_distinct),
        union_branches=copy.deepcopy(parsed.union_branches),
        filter_irs=copy.deepcopy(parsed.filter_irs),
        operators=list(parsed.operators),
        repairs=list(parsed.repairs),
        algebra_ir=copy.deepcopy(parsed.algebra_ir),
        gated_reasons=list(parsed.gated_reasons),
        raw_body=_extract_where_body(parsed.normalized_query),
    )
    # Existing filter lowerings remain intentionally narrow, but now operate
    # over triples recovered from the standard parser rather than regex BGPs.
    for match in re.finditer(r"FILTER\s*\((.*?)\)", ast.raw_body, flags=re.I | re.S):
        ast.filters.append(match.group(1).strip())
    for match in re.finditer(
        r"YEAR\s*\(\s*(\?\w+)\s*\).*?['\"]?([12][0-9]{3})['\"]?",
        ast.raw_body,
        flags=re.I | re.S,
    ):
        ast.filters.append(f"YEAR({match.group(1)}) = {match.group(2)}")
    for match in re.finditer(
        r"CONTAINS\s*\(\s*lcase\s*\(\s*(\?\w+)\s*\)\s*,\s*['\"]([^'\"]+)['\"]\s*\)",
        ast.raw_body,
        flags=re.I | re.S,
    ):
        ast.filters.append(
            f'CONTAINS(lcase({match.group(1)}), "{match.group(2)}")'
        )
    return ast


def _new_sid(counter: Dict[str, int]) -> str:
    i = int(counter.get("i", 0))
    counter["i"] = i + 1
    return f"S{i}"


def _target_var(ast: WikidataAST) -> Optional[str]:
    if ast.count_var and ast.count_var != "*":
        return ast.count_var
    for v in ast.select_vars:
        if not v.lower().endswith("_label"):
            return v
    return None


def _render_visible_text(steps: Sequence[Step], *, question: str = "") -> str:
    lines = [f"Q: {(question or '').strip()}", "Plan"]
    for idx, st in enumerate(steps):
        op = st.op.upper()
        args = st.args or {}
        if op == "CLASSSET":
            text = f"ClassSet({args.get('type')})"
        elif op == "RETRIEVE":
            text = f"RetrieveNode({args.get('mid')})"
        elif op == "HOP":
            label = "ReverseHop" if str(args.get("direction") or "fwd").lower() == "rev" else "ForwardHop"
            text = f"{label}({args.get('pred')})"
        elif op == "FILTER":
            text = f"Filter({args.get('attr')}, {args.get('op')}, {args.get('value')})"
        elif op == "ORDER_BY":
            text = f"OrderBy({args.get('attr')}, {args.get('dir')})"
        elif op == "TOPK":
            text = f"TopK({args.get('k')})"
        elif op == "COUNT":
            text = "Count()"
        elif op == "NODE_FEATURE":
            text = f"NodeFeature({args.get('attr')})"
        elif op == "PATH_HOP":
            text = f"PathHop({json.dumps(args.get('path'), ensure_ascii=False)})"
        elif op == "MATCH_FACT":
            text = f"MatchFact({args.get('key') or args.get('rel')})"
        elif op == "PROJECT":
            text = f"Project({args.get('relation')})"
        elif op == "AGGREGATE":
            text = f"Aggregate({args.get('op')})"
        else:
            text = f"{op}({args})"
        if st.produces:
            text += f" -> {st.produces}"
        lines.append(f"{idx}. {text}")
    return "\n".join(lines) + "\n"


def _normalize_steps(steps: Sequence[Step]) -> List[Dict[str, Any]]:
    out = []
    for i, st in enumerate(steps):
        rec = st.to_minimal()
        rec["uid"] = rec.get("uid") or f"s{i}"
        out.append(rec)
    return out


def _find_year_filters(filters: Sequence[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for f in filters:
        m = re.search(r"YEAR\s*\(\s*(\?\w+)\s*\).*?([12][0-9]{3})", f, flags=re.I | re.S)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def _find_label_contains_filters(filters: Sequence[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for f in filters:
        m = re.search(
            r"CONTAINS\s*\(\s*lcase\s*\(\s*(\?\w+)\s*\)\s*,\s*['\"]([^'\"]+)['\"]\s*\)",
            f,
            flags=re.I | re.S,
        )
        if m:
            out[m.group(1)] = m.group(2)
    return out


def _find_var_comparisons(filters: Sequence[str]) -> Dict[str, Tuple[str, str]]:
    out: Dict[str, Tuple[str, str]] = {}
    for f in filters:
        m = re.search(r"(\?\w+)\s*(=|!=|<=|>=|<|>)\s*['\"]?([^'\"\s)]+)", f, flags=re.I | re.S)
        if not m:
            continue
        op = "==" if m.group(2) == "=" else m.group(2)
        out[m.group(1)] = (op, m.group(3))
    return out


def _literal_value(term: Any) -> Any:
    text = str(term or "").strip()
    match = re.match(r'^("(?:\\.|[^"\\])*")(?:(?:@[^\s]+)|(?:\^\^\S+))?$', text, flags=re.S)
    if match:
        try:
            return json.loads(match.group(1))
        except Exception:
            return match.group(1)[1:-1]
    return text


def _filter_var(expr: Any) -> Optional[str]:
    if isinstance(expr, str) and _is_var(expr):
        return expr
    if not isinstance(expr, dict):
        return None
    op = str(expr.get("op") or "")
    args = expr.get("args") or {}
    if op in {"Builtin_STR", "Builtin_LCASE", "Builtin_UCASE", "Builtin_YEAR", "Builtin_LANG"}:
        return _filter_var(args.get("arg"))
    return None


def _lower_filter_ir(expr: Any) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Lower one RDFLib filter expression into explicit, checkable specs."""

    if not isinstance(expr, dict):
        return [], ["unsupported_sparql_filter_expression:unknown"]
    name = str(expr.get("op") or "")
    args = expr.get("args") or {}

    if name == "ConditionalAndExpression":
        children = [args.get("expr")] + list(args.get("other") or [])
        specs: List[Dict[str, Any]] = []
        reasons: List[str] = []
        for child in children:
            child_specs, child_reasons = _lower_filter_ir(child)
            specs.extend(child_specs)
            reasons.extend(child_reasons)
        return specs, reasons

    if name == "ConditionalOrExpression":
        children = [args.get("expr")] + list(args.get("other") or [])
        alternatives: List[Dict[str, Any]] = []
        for child in children:
            child_specs, child_reasons = _lower_filter_ir(child)
            if child_reasons or len(child_specs) != 1:
                return [], ["unsupported_sparql_filter_expression:ConditionalOrExpression"]
            alternatives.append(child_specs[0])
        variables = {str(spec.get("var") or "") for spec in alternatives}
        operators = {str(spec.get("op") or "") for spec in alternatives}
        if len(variables) == 1 and operators == {"icontains"}:
            return [{
                "kind": "value",
                "var": next(iter(variables)),
                "op": "icontains_any",
                "value": [spec.get("value") for spec in alternatives],
            }], []
        return [], ["unsupported_sparql_filter_expression:ConditionalOrExpression"]

    if name == "RelationalExpression":
        left = args.get("expr")
        right = args.get("other")
        op = "==" if str(args.get("op") or "=") == "=" else str(args.get("op") or "")
        if isinstance(left, dict) and str(left.get("op") or "") == "Builtin_YEAR":
            variable = _filter_var(left)
            if variable and op in {"==", "!=", "<", ">", "<=", ">="}:
                return [{"kind": "value", "var": variable, "op": f"year{op}", "value": _literal_value(right)}], []
            return [], ["unsupported_sparql_filter_expression:year_comparison"]
        left_var = _filter_var(left)
        right_var = _filter_var(right)
        if left_var and right_var:
            return [{"kind": "var_compare", "left": left_var, "op": op, "right": right_var}], []
        if left_var:
            return [{"kind": "comparison", "var": left_var, "op": op, "value": _literal_value(right)}], []
        return [], ["unsupported_sparql_filter_expression:relational"]

    if name == "Builtin_CONTAINS":
        variable = _filter_var(args.get("arg1"))
        if variable:
            return [{"kind": "value", "var": variable, "op": "icontains", "value": _literal_value(args.get("arg2"))}], []
        return [], ["unsupported_sparql_filter_expression:contains"]

    if name == "Builtin_REGEX":
        variable = _filter_var(args.get("text"))
        if variable:
            return [{"kind": "value", "var": variable, "op": "regex", "value": _literal_value(args.get("pattern"))}], []
        return [], ["unsupported_sparql_filter_expression:regex"]

    if name == "Builtin_LANGMATCHES":
        variable = _filter_var(args.get("arg1"))
        language = str(_literal_value(args.get("arg2")) or "").lower()
        if variable and language in {"en", "*"}:
            return [{"kind": "language", "var": variable, "value": language}], []
        return [], ["unsupported_sparql_filter_expression:language"]

    return [], [f"unsupported_sparql_filter_expression:{name or 'unknown'}"]


def _filter_specs(ast: WikidataAST) -> Tuple[List[Dict[str, Any]], List[str]]:
    if ast.filter_irs:
        specs: List[Dict[str, Any]] = []
        reasons: List[str] = []
        for expr in ast.filter_irs:
            lowered, gated = _lower_filter_ir(expr)
            specs.extend(lowered)
            reasons.extend(gated)
        return specs, list(dict.fromkeys(reasons))

    # Compatibility for direct WikidataAST construction in unit tests.
    specs = []
    year_filters = _find_year_filters(ast.filters)
    contains_filters = _find_label_contains_filters(ast.filters)
    comparisons = _find_var_comparisons(ast.filters)
    for variable, value in year_filters.items():
        specs.append({"kind": "value", "var": variable, "op": "year==", "value": value})
    for variable, value in contains_filters.items():
        specs.append({"kind": "value", "var": variable, "op": "icontains", "value": value})
    for variable, (op, value) in comparisons.items():
        if variable not in year_filters:
            specs.append({"kind": "comparison", "var": variable, "op": op, "value": value})
    return specs, []


def _property_datatype(rel: str, property_info_resolver: Optional[Callable[[str], Dict[str, Any]]] = None) -> str:
    if property_info_resolver is None:
        return ""
    try:
        info = property_info_resolver(rel)
    except Exception:
        info = None
    if not isinstance(info, dict):
        return ""
    return str(info.get("datatype") or info.get("propertyType") or "").strip()


def _relation_returns_node(rel: str, property_info_resolver: Optional[Callable[[str], Dict[str, Any]]] = None) -> bool:
    rel_s = str(rel or "").strip()
    if rel_s.startswith("p:"):
        return True
    datatype = _property_datatype(rel_s, property_info_resolver)
    if not datatype:
        # Unknown is treated conservatively as graph-valued; endpoint execution
        # will surface no_such_neighbor if the property is actually literal.
        return True
    norm = re.sub(r"[^a-z]", "", datatype.lower())
    return norm in {"wikibaseitem", "wikibaseproperty"}


def _remap_step_refs(value: Any, mapping: Dict[str, str]) -> Any:
    if isinstance(value, str):
        return mapping.get(value, value)
    if isinstance(value, list):
        return [_remap_step_refs(item, mapping) for item in value]
    if isinstance(value, tuple):
        return tuple(_remap_step_refs(item, mapping) for item in value)
    if isinstance(value, dict):
        return {key: _remap_step_refs(item, mapping) for key, item in value.items()}
    return copy.deepcopy(value)


def _build_simple_union_plan(
    ast: WikidataAST,
    *,
    property_info_resolver: Optional[Callable[[str], Dict[str, Any]]] = None,
) -> Tuple[List[Step], List[str]]:
    if ast.ask or ast.count_var is not None or ast.order or ast.offset:
        return [], ["unsupported_wikidata_union_modifiers"]
    branch_triples = [triple for branch in ast.union_branches for triple in branch]
    branch_set = set(branch_triples)
    common = [triple for triple in ast.triples if triple not in branch_set]
    if not ast.union_branches:
        return [], ["unsupported_sparql_complex_union"]

    merged: List[Step] = []
    signature_to_output: Dict[str, str] = {}
    branch_outputs: List[str] = []
    next_id = 0

    for branch in ast.union_branches:
        branch_ast = copy.deepcopy(ast)
        branch_ast.triples = list(common) + list(branch)
        branch_ast.union_branches = []
        branch_ast.gated_reasons = []
        branch_steps, branch_gated = build_visible_plan(
            branch_ast,
            property_info_resolver=property_info_resolver,
        )
        if branch_gated:
            return [], [f"unsupported_wikidata_union_branch:{reason}" for reason in branch_gated]
        if not branch_steps or branch_steps[-1].op.upper() != "NODE_FEATURE":
            return [], ["unsupported_wikidata_union_non_entity_target"]
        terminal = branch_steps.pop()
        local_target = str((terminal.requires or [""])[-1])
        mapping: Dict[str, str] = {}

        for step in branch_steps:
            args = _remap_step_refs(step.args or {}, mapping)
            requires = [mapping.get(str(value), str(value)) for value in step.requires or []]
            signature = json.dumps(
                {"op": step.op.upper(), "args": args, "requires": requires},
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            )
            output = signature_to_output.get(signature)
            if output is None:
                output = f"S{next_id}"
                next_id += 1
                merged.append(
                    Step(
                        op=step.op,
                        args=args,
                        produces=output,
                        requires=requires,
                        uid=f"s{len(merged)}",
                        produces_type=step.produces_type,
                    )
                )
                signature_to_output[signature] = output
            if step.produces:
                mapping[str(step.produces)] = output
        target = mapping.get(local_target)
        if not target:
            return [], ["unsupported_wikidata_union_target_unbound"]
        branch_outputs.append(target)

    union_output = f"S{next_id}"
    merged.append(
        Step(
            op="UNION",
            args={"sets": branch_outputs},
            produces=union_output,
            requires=branch_outputs,
            uid=f"s{len(merged)}",
        )
    )
    merged.append(
        Step(
            op="NODE_FEATURE",
            args={"attr": "name", "scope": "to", "from_set": union_output},
            produces="Ans",
            requires=[union_output],
            uid=f"s{len(merged)}",
        )
    )
    return merged, []


def _build_ask_plan(
    ast: WikidataAST,
    counter: Dict[str, int],
    *,
    property_info_resolver: Optional[Callable[[str], Dict[str, Any]]] = None,
) -> Tuple[List[Step], List[str]]:
    filter_specs, filter_gates = _filter_specs(ast)
    if filter_gates:
        return [], filter_gates

    var_comparisons = [spec for spec in filter_specs if spec.get("kind") == "var_compare"]
    if var_comparisons:
        if len(var_comparisons) != 1 or len(ast.triples) != 2 or ast.paths:
            return [], ["unsupported_wikidata_ask_variable_comparison_shape"]
        spec = var_comparisons[0]
        bindings: Dict[str, Tuple[str, str]] = {}
        for s, p, o in ast.triples:
            if not (_is_entity(s) and _is_var(o)):
                return [], ["unsupported_wikidata_ask_variable_comparison_shape"]
            bindings[o] = (s, p)
        left_binding = bindings.get(str(spec.get("left") or ""))
        right_binding = bindings.get(str(spec.get("right") or ""))
        if not left_binding or not right_binding:
            return [], ["unsupported_wikidata_ask_variable_comparison_shape"]
        steps: List[Step] = []
        value_handles: List[str] = []
        for mid, relation in (left_binding, right_binding):
            owner_sid = _new_sid(counter)
            steps.append(Step(op="RETRIEVE", args={"mid": mid}, produces=owner_sid, requires=[], uid=f"s{len(steps)}"))
            value_sid = _new_sid(counter)
            steps.append(
                Step(
                    op="PROJECT",
                    args={"from_set": owner_sid, "relation": relation},
                    produces=value_sid,
                    requires=[owner_sid],
                    uid=f"s{len(steps)}",
                )
            )
            value_handles.append(value_sid)
        steps.append(
            Step(
                op="COMPARE",
                args={
                    "left_set": value_handles[0],
                    "right_set": value_handles[1],
                    "op": spec.get("op"),
                    "output": "boolean",
                },
                produces="Ans",
                requires=value_handles,
                uid=f"s{len(steps)}",
            )
        )
        return steps, []

    variables = {
        term
        for triple in ast.triples
        for term in (triple[0], triple[2])
        if _is_var(term)
    }
    variables.update(
        term
        for path in ast.paths
        for term in (path[0], path[2])
        if _is_var(term)
    )

    if not variables:
        if len(ast.paths) == 1 and not ast.triples:
            s, path, o = ast.paths[0]
            if not (_is_entity(s) and _is_entity(o)):
                return [], ["unsupported_wikidata_ask_ground_path"]
            s0, s1, s2 = (_new_sid(counter), _new_sid(counter), _new_sid(counter))
            return [
                Step(op="RETRIEVE", args={"mid": s}, produces=s0, requires=[], uid="s0"),
                Step(op="PATH_HOP", args={"from_set": s0, "path": copy.deepcopy(path)}, produces=s1, requires=[s0], uid="s1"),
                Step(op="FILTER", args={"from_set": s1, "attr": "id", "op": "==", "value": o}, produces=s2, requires=[s1], uid="s2"),
                Step(op="COUNT", args={"from_set": s2}, produces=None, requires=[s2], uid="s3"),
            ], []
        if len(ast.triples) == 1 and not ast.paths:
            s, p, o = ast.triples[0]
            if not _is_entity(s):
                return [], ["unsupported_wikidata_ask_ground_pattern"]
            value = o if _is_entity(o) else _strip_literal(o)
            if value is None:
                return [], ["unsupported_wikidata_ask_ground_pattern"]
            s0, s1 = _new_sid(counter), _new_sid(counter)
            return [
                Step(op="RETRIEVE", args={"mid": s}, produces=s0, requires=[], uid="s0"),
                Step(op="FILTER", args={"from_set": s0, "attr": p, "op": "==", "value": value}, produces=s1, requires=[s0], uid="s1"),
                Step(op="COUNT", args={"from_set": s1}, produces=None, requires=[s1], uid="s2"),
            ], []
        return [], ["unsupported_wikidata_ask_ground_pattern"]

    value_vars = {
        str(spec.get("var") or "")
        for spec in filter_specs
        if spec.get("kind") in {"value", "language"}
    }
    entity_candidates: List[str] = []
    for s, p, o in ast.triples:
        if _is_var(s) and s not in value_vars and s not in entity_candidates:
            entity_candidates.append(s)
        if (
            _is_var(o)
            and o not in value_vars
            and p != "rdfs:label"
            and _relation_returns_node(p, property_info_resolver)
            and o not in entity_candidates
        ):
            entity_candidates.append(o)
    for s, _path, o in ast.paths:
        for term in (s, o):
            if _is_var(term) and term not in entity_candidates:
                entity_candidates.append(term)

    if not entity_candidates:
        # An anchored existential literal property can be checked without
        # materializing its value into the visible context.
        if len(ast.triples) == 1:
            s, p, o = ast.triples[0]
            if _is_entity(s) and _is_var(o):
                s0, s1 = _new_sid(counter), _new_sid(counter)
                return [
                    Step(op="RETRIEVE", args={"mid": s}, produces=s0, requires=[], uid="s0"),
                    Step(op="FILTER", args={"from_set": s0, "attr": p, "op": "exists", "value": None}, produces=s1, requires=[s0], uid="s1"),
                    Step(op="COUNT", args={"from_set": s1}, produces=None, requires=[s1], uid="s2"),
                ], []
        return [], ["unsupported_wikidata_ask_no_entity_binding"]

    clone = copy.deepcopy(ast)
    clone.ask = False
    clone.select_vars = [entity_candidates[0]]
    clone.count_var = entity_candidates[0]
    clone.count_distinct = True
    plan, gated = build_visible_plan(clone, property_info_resolver=property_info_resolver)
    if gated:
        return plan, gated
    if plan and plan[-1].op.upper() == "COUNT":
        plan.pop()
    produced = {
        str(step.produces)
        for step in plan
        if step.produces and str(step.produces) != "Ans"
    }
    referenced = {
        str(ref)
        for step in plan
        for ref in (step.requires or [])
        if ref
    }
    sinks = sorted(produced - referenced, key=lambda value: (int(value[1:]) if value.startswith("S") and value[1:].isdigit() else 10**9, value))
    if not sinks:
        return plan, ["unsupported_wikidata_ask_no_result_handle"]
    if len(sinks) == 1:
        plan.append(
            Step(
                op="COUNT",
                args={"from_set": sinks[0]},
                produces=None,
                requires=[sinks[0]],
                uid=f"s{len(plan)}",
            )
        )
    else:
        plan.append(
            Step(
                op="AGGREGATE",
                args={"input_sets": sinks, "op": "all_nonempty"},
                produces="Ans",
                requires=sinks,
                uid=f"s{len(plan)}",
            )
        )
    return plan, []


def build_visible_plan(
    ast: WikidataAST,
    *,
    property_info_resolver: Optional[Callable[[str], Dict[str, Any]]] = None,
) -> Tuple[List[Step], List[str]]:
    gated = list(ast.gated_reasons)
    if gated:
        return [], gated
    if ast.union_branches:
        return _build_simple_union_plan(
            ast,
            property_info_resolver=property_info_resolver,
        )
    triples = list(ast.triples)
    paths = list(ast.paths)
    if not triples and not paths:
        return [], ["unsupported_wikidata_empty_where"]
    if ast.ask:
        return _build_ask_plan(ast, {"i": 0}, property_info_resolver=property_info_resolver)

    target = _target_var(ast)
    if not target:
        return [], ["unsupported_wikidata_missing_target_var"]
    if ast.offset:
        return [], ["unsupported_wikidata_offset"]
    answer_vars = [v for v in ast.select_vars if not str(v).lower().endswith("_label")]
    if ast.count_var is None and len(dict.fromkeys(answer_vars)) > 1:
        return [], ["unsupported_wikidata_multi_select"]

    filter_specs, filter_gates = _filter_specs(ast)
    if filter_gates:
        return [], filter_gates
    value_specs_by_var: Dict[str, List[Dict[str, Any]]] = {}
    direct_specs_by_var: Dict[str, List[Dict[str, Any]]] = {}
    var_compare_specs: List[Dict[str, Any]] = []
    language_vars: Set[str] = set()
    object_vars = {o for _s, _p, o in triples if _is_var(o)}
    for spec in filter_specs:
        kind = str(spec.get("kind") or "")
        variable = str(spec.get("var") or "")
        if kind == "var_compare":
            var_compare_specs.append(spec)
        elif kind == "language":
            language_vars.add(variable)
        elif kind == "comparison" and _is_entity(spec.get("value")):
            direct_specs_by_var.setdefault(variable, []).append(spec)
        elif variable in object_vars:
            value_specs_by_var.setdefault(variable, []).append(spec)
        elif variable:
            direct_specs_by_var.setdefault(variable, []).append(spec)
    value_filter_vars = set(value_specs_by_var)
    if ast.order:
        value_filter_vars.add(ast.order[1])
    literal_object_counts: Dict[str, int] = {}
    for _s, relation, o in triples:
        if _is_var(o) and not _relation_returns_node(relation, property_info_resolver):
            literal_object_counts[o] = literal_object_counts.get(o, 0) + 1
    shared_literal_vars = {
        variable for variable, count in literal_object_counts.items() if count > 1
    }

    counter = {"i": 0}
    steps: List[Step] = []
    var_alias: Dict[str, str] = {}
    entity_alias: Dict[str, str] = {}
    consumed: Set[int] = set()
    terminal_answer_produced = False
    value_bindings: Dict[str, Tuple[str, str]] = {}
    value_var_alias: Dict[str, str] = {}
    constrained_vars: Set[str] = set()

    def add_step(op: str, args: Dict[str, Any], produces: Optional[str], requires: List[str]) -> str:
        step = Step(op=op, args=args, produces=produces, requires=requires, uid=f"s{len(steps)}")
        steps.append(step)
        return produces or ""

    def ensure_entity_alias(mid: str) -> str:
        if mid in entity_alias:
            return entity_alias[mid]
        alias = _new_sid(counter)
        add_step("RETRIEVE", {"mid": mid}, alias, [])
        entity_alias[mid] = alias
        return alias

    def bind_var(variable: str, candidate: str) -> str:
        current = var_alias.get(variable)
        if not current:
            var_alias[variable] = candidate
            return candidate
        if current == candidate:
            return current
        merged = _new_sid(counter)
        add_step(
            "INTERSECT",
            {"sets": [current, candidate]},
            merged,
            [current, candidate],
        )
        var_alias[variable] = merged
        constrained_vars.add(variable)
        return merged

    def invert_path(path: Dict[str, Any]) -> Dict[str, Any]:
        op = str((path or {}).get("op") or "rel").strip().lower()
        if op == "inv":
            item = path.get("item")
            return copy.deepcopy(item) if isinstance(item, dict) else copy.deepcopy(path)
        if op == "seq":
            items = [item for item in (path.get("items") or []) if isinstance(item, dict)]
            return {"op": "seq", "items": [invert_path(item) for item in reversed(items)]}
        if op == "alt":
            items = [item for item in (path.get("items") or []) if isinstance(item, dict)]
            return {"op": "alt", "items": [invert_path(item) for item in items]}
        if op == "mod":
            item = path.get("item")
            return {
                "op": "mod",
                "item": invert_path(item) if isinstance(item, dict) else copy.deepcopy(item),
                "mod": path.get("mod"),
            }
        return {"op": "inv", "item": copy.deepcopy(path)}

    def emit_path(
        source_alias: str,
        path: Dict[str, Any],
        *,
        output_var: Optional[str] = None,
    ) -> str:
        """Lower a path while preserving ActView visibility at intermediates.

        Sequence paths create one immutable handle per segment, allowing the
        next relation to be revealed from the actual intermediate set.  Atomic
        PathHop remains for alternatives and transitive modifiers.
        """

        nonlocal terminal_answer_produced
        op = str((path or {}).get("op") or "rel").strip().lower()
        if op == "inv" and isinstance(path.get("item"), dict):
            item = path.get("item") or {}
            if str(item.get("op") or "rel").strip().lower() != "rel":
                return emit_path(source_alias, invert_path(item), output_var=output_var)
            relation = item.get("rel") or item.get("relation")
            out_alias = _new_sid(counter)
            add_step(
                "HOP",
                {"pred": relation, "direction": "rev", "from_set": source_alias},
                out_alias,
                [source_alias],
            )
            return out_alias
        if op == "seq":
            items = [item for item in (path.get("items") or []) if isinstance(item, dict)]
            if not items:
                return source_alias
            current = source_alias
            for index, item in enumerate(items):
                current = emit_path(
                    current,
                    item,
                    output_var=(output_var if index == len(items) - 1 else None),
                )
            return current
        if op == "rel":
            relation = path.get("rel") or path.get("relation")
            if (
                output_var == target
                and relation
                and not _relation_returns_node(str(relation), property_info_resolver)
            ):
                add_step(
                    "PROJECT",
                    {"from_set": source_alias, "relation": relation},
                    "Ans",
                    [source_alias],
                )
                value_var_alias[output_var] = "Ans"
                terminal_answer_produced = True
                return "Ans"
            out_alias = _new_sid(counter)
            add_step(
                "HOP",
                {"pred": relation, "direction": "fwd", "from_set": source_alias},
                out_alias,
                [source_alias],
            )
            return out_alias

        out_alias = _new_sid(counter)
        add_step(
            "PATH_HOP",
            {"from_set": source_alias, "path": copy.deepcopy(path)},
            out_alias,
            [source_alias],
        )
        return out_alias

    def variable_path(start: str, destination: str) -> Optional[List[Tuple[str, str, str]]]:
        if start == destination:
            return []
        adjacency: Dict[str, List[Tuple[str, str, str]]] = {}
        for left, relation, right in triples:
            if not (_is_var(left) and _is_var(right)) or relation == "rdfs:label":
                continue
            if not _relation_returns_node(relation, property_info_resolver):
                continue
            adjacency.setdefault(left, []).append((right, relation, "fwd"))
            adjacency.setdefault(right, []).append((left, relation, "rev"))
        queue: List[Tuple[str, List[Tuple[str, str, str]]]] = [(start, [])]
        seen = {start}
        while queue:
            current, path = queue.pop(0)
            for nxt, relation, direction in adjacency.get(current, []):
                if nxt in seen:
                    continue
                next_path = path + [(nxt, relation, direction)]
                if nxt == destination:
                    return next_path
                seen.add(nxt)
                queue.append((nxt, next_path))
        return None

    def propagate_constraints_to_target() -> Optional[str]:
        destination = target
        if target in value_bindings:
            destination = value_bindings[target][0]
        elif target not in var_alias:
            # A selected literal is represented by its owning entity handle
            # until the final Project.  Discover that owner before ORDER BY has
            # populated value_bindings so connected constraints can already be
            # propagated to the correct denotation.
            for owner, relation, value_var in triples:
                if (
                    value_var == target
                    and _is_var(owner)
                    and not _relation_returns_node(relation, property_info_resolver)
                ):
                    destination = owner
                    break
        pending = [variable for variable in sorted(constrained_vars) if variable != destination]
        constrained_vars.clear()
        for variable in pending:
            source_alias = var_alias.get(variable)
            path = variable_path(variable, destination)
            if not source_alias:
                return f"unsupported_wikidata_constraint_unbound:{variable}"
            if path is None:
                # A disconnected BGP component is an existential condition,
                # not a reason to discard it.  Its sink is attached to the
                # selected denotation below with Join(require_nonempty).
                continue
            candidate = source_alias
            for _next_var, relation, direction in path:
                out_alias = _new_sid(counter)
                add_step(
                    "HOP",
                    {"pred": relation, "direction": direction, "from_set": candidate},
                    out_alias,
                    [candidate],
                )
                candidate = out_alias
            bind_var(destination, candidate)
        return None

    non_type_incoming: Dict[str, int] = {}
    non_type_subject: Dict[str, int] = {}
    for s, p, o in triples:
        if p == "rdfs:label":
            continue
        if p == "wdt:P31" and _is_entity(o):
            continue
        if _is_var(o):
            non_type_incoming[o] = non_type_incoming.get(o, 0) + 1
        if _is_var(s):
            non_type_subject[s] = non_type_subject.get(s, 0) + 1

    # Class roots. A P31 triple is a root only when the variable is not produced
    # by another graph edge. Otherwise it remains a normal type Filter after the
    # owner variable is bound.
    for idx, (s, p, o) in enumerate(triples):
        if _is_var(s) and p == "wdt:P31" and _is_entity(o):
            if non_type_incoming.get(s, 0) > 0 and non_type_subject.get(s, 0) == 0:
                continue
            alias = _new_sid(counter)
            add_step("CLASSSET", {"type": o}, alias, [])
            bind_var(s, alias)
            consumed.add(idx)

    # Resolve paths before ordinary triples so a path-bound intermediate can
    # participate in later reverse hops and intersections.
    path_changed = True
    while path_changed:
        path_changed = False
        remaining_paths: List[Tuple[str, Dict[str, Any], str]] = []
        for s, path, o in paths:
            if _is_entity(s) and _is_var(o):
                src_alias = ensure_entity_alias(s)
                out_alias = emit_path(src_alias, path, output_var=o)
                if out_alias != "Ans":
                    bind_var(o, out_alias)
                path_changed = True
            elif _is_var(s) and s in var_alias and _is_var(o):
                out_alias = emit_path(var_alias[s], path, output_var=o)
                if out_alias != "Ans":
                    bind_var(o, out_alias)
                path_changed = True
            elif _is_var(s) and _is_entity(o):
                src_alias = ensure_entity_alias(o)
                out_alias = emit_path(
                    src_alias,
                    invert_path(path),
                    output_var=s,
                )
                bind_var(s, out_alias)
                path_changed = True
            else:
                remaining_paths.append((s, path, o))
        paths = remaining_paths
        if not path_changed:
            break
    if paths:
        return steps, ["unsupported_wikidata_path_unbound"]

    # Anchored constants and iterative joins.
    changed = True
    while changed:
        changed = False
        for idx, (s, p, o) in enumerate(triples):
            if idx in consumed or (p == "rdfs:label" and _is_var(o)):
                continue
            lit = _strip_literal(o)
            if _is_entity(s) and _is_entity(o):
                src_alias = ensure_entity_alias(s)
                out_alias = _new_sid(counter)
                add_step(
                    "FILTER",
                    {"from_set": src_alias, "attr": p, "op": "==", "value": o},
                    out_alias,
                    [src_alias],
                )
                entity_alias[s] = out_alias
                consumed.add(idx)
                changed = True
            elif _is_entity(s) and lit is not None:
                src_alias = ensure_entity_alias(s)
                out_alias = _new_sid(counter)
                add_step(
                    "FILTER",
                    {"from_set": src_alias, "attr": p, "op": "==", "value": lit},
                    out_alias,
                    [src_alias],
                )
                entity_alias[s] = out_alias
                consumed.add(idx)
                changed = True
            elif _is_entity(s) and _is_var(o) and o not in value_filter_vars and o not in shared_literal_vars:
                src_alias = ensure_entity_alias(s)
                if _relation_returns_node(p, property_info_resolver):
                    out_alias = _new_sid(counter)
                    add_step("HOP", {"pred": p, "direction": "fwd", "from_set": src_alias}, out_alias, [src_alias])
                    bind_var(o, out_alias)
                elif o == target:
                    value_bindings[o] = (s, p)
                else:
                    out_alias = _new_sid(counter)
                    add_step("FILTER", {"from_set": src_alias, "attr": p, "op": "exists", "value": None}, out_alias, [src_alias])
                    entity_alias[s] = out_alias
                consumed.add(idx)
                changed = True

            elif _is_var(s) and s in var_alias and _is_var(o) and o in var_alias:
                output_var = o if target == o else s
                output_side = "tail" if output_var == o else "head"
                out_alias = _new_sid(counter)
                add_step(
                    "MATCH_FACT",
                    {
                        "head_set": var_alias[s],
                        "tail_set": var_alias[o],
                        "scope": "relation",
                        "key": p,
                        "output": output_side,
                    },
                    out_alias,
                    [var_alias[s], var_alias[o]],
                )
                var_alias[output_var] = out_alias
                consumed.add(idx)
                changed = True
            elif (
                _is_var(s)
                and s in var_alias
                and _is_var(o)
                and o not in value_filter_vars
                and o not in shared_literal_vars
            ):
                if _relation_returns_node(p, property_info_resolver):
                    out_alias = _new_sid(counter)
                    add_step("HOP", {"pred": p, "direction": "fwd", "from_set": var_alias[s]}, out_alias, [var_alias[s]])
                    bind_var(o, out_alias)
                elif o == target:
                    value_bindings[o] = (s, p)
                else:
                    out_alias = _new_sid(counter)
                    add_step("FILTER", {"from_set": var_alias[s], "attr": p, "op": "exists", "value": None}, out_alias, [var_alias[s]])
                    var_alias[s] = out_alias
                    constrained_vars.add(s)
                consumed.add(idx)
                changed = True
            elif _is_var(s) and s in var_alias and _is_entity(o):
                out_alias = _new_sid(counter)
                add_step("FILTER", {"from_set": var_alias[s], "attr": p, "op": "==", "value": o}, out_alias, [var_alias[s]])
                var_alias[s] = out_alias
                constrained_vars.add(s)
                consumed.add(idx)
                changed = True
            elif _is_var(s) and s in var_alias and lit is not None:
                out_alias = _new_sid(counter)
                add_step("FILTER", {"from_set": var_alias[s], "attr": p, "op": "==", "value": lit}, out_alias, [var_alias[s]])
                var_alias[s] = out_alias
                constrained_vars.add(s)
                consumed.add(idx)
                changed = True
            elif _is_var(s) and s not in var_alias and _is_var(o) and o in var_alias:
                out_alias = _new_sid(counter)
                add_step(
                    "HOP",
                    {"pred": p, "direction": "rev", "from_set": var_alias[o]},
                    out_alias,
                    [var_alias[o]],
                )
                bind_var(s, out_alias)
                consumed.add(idx)
                changed = True
            elif _is_var(s) and _is_entity(o) and s not in var_alias:
                src_alias = ensure_entity_alias(o)
                out_alias = _new_sid(counter)
                add_step("HOP", {"pred": p, "direction": "rev", "from_set": src_alias}, out_alias, [src_alias])
                bind_var(s, out_alias)
                consumed.add(idx)
                changed = True

    # Shared literal variables encode equality joins (for example, two entities
    # with the same date). Project one side and match the other owner against
    # that exact backend value set.
    literal_occurrences: Dict[str, List[Tuple[int, str, str]]] = {}
    for idx, (s, p, o) in enumerate(triples):
        if (
            idx not in consumed
            and _is_var(o)
            and o not in value_filter_vars
            and not _relation_returns_node(p, property_info_resolver)
        ):
            literal_occurrences.setdefault(o, []).append((idx, s, p))
    for variable, occurrences in literal_occurrences.items():
        if len(occurrences) < 2:
            continue
        ordered = sorted(
            occurrences,
            key=lambda item: (
                0 if _is_entity(item[1]) else 1,
                0 if item[1] != target else 1,
                item[0],
            ),
        )
        source_idx, source_owner, source_relation = ordered[0]
        if _is_entity(source_owner):
            source_handle = ensure_entity_alias(source_owner)
        else:
            source_handle = var_alias.get(source_owner)
        if not source_handle:
            continue
        value_handle = _new_sid(counter)
        add_step(
            "PROJECT",
            {"from_set": source_handle, "relation": source_relation},
            value_handle,
            [source_handle],
        )
        value_var_alias[variable] = value_handle
        consumed.add(source_idx)
        for idx, owner, relation in ordered[1:]:
            if _is_entity(owner):
                owner_handle = ensure_entity_alias(owner)
            else:
                owner_handle = var_alias.get(owner)
            if not owner_handle:
                continue
            matched = _new_sid(counter)
            add_step(
                "MATCH_FACT",
                {
                    "head_set": owner_handle,
                    "tail_set": value_handle,
                    "scope": "value",
                    "key": relation,
                    "output": "head",
                },
                matched,
                [owner_handle, value_handle],
            )
            if _is_var(owner):
                var_alias[owner] = matched
                constrained_vars.add(owner)
            else:
                entity_alias[owner] = matched
            consumed.add(idx)

    # Filters on value variables, e.g. ?stmt pq:P580 ?x FILTER(YEAR(?x)=1994).
    for idx, (s, p, o) in enumerate(triples):
        if idx in consumed:
            continue
        if not (_is_var(s) and s in var_alias and _is_var(o)):
            continue
        specs = list(value_specs_by_var.get(o) or [])
        if not specs and o in language_vars:
            specs = [{"kind": "language", "var": o, "op": "lang", "value": "en"}]
        if not specs:
            continue
        for spec in specs:
            op = str(spec.get("op") or "")
            value = spec.get("value")
            if str(spec.get("kind") or "") == "language":
                op = "lang"
            out_alias = _new_sid(counter)
            add_step(
                "FILTER",
                {"from_set": var_alias[s], "attr": p, "op": op, "value": value},
                out_alias,
                [var_alias[s]],
            )
            var_alias[s] = out_alias
        value_bindings[o] = (s, p)
        constrained_vars.add(s)
        consumed.add(idx)

    # Filters directly constraining an entity variable, such as ?x != wd:Q1.
    for variable, specs in direct_specs_by_var.items():
        if variable not in var_alias:
            return steps, [f"unsupported_wikidata_filter_var_unbound:{variable}"]
        for spec in specs:
            value = spec.get("value")
            if not _is_entity(value):
                return steps, [f"unsupported_wikidata_entity_filter_value:{variable}"]
            out_alias = _new_sid(counter)
            add_step(
                "FILTER",
                {
                    "from_set": var_alias[variable],
                    "attr": "id",
                    "op": spec.get("op") or "==",
                    "value": value,
                },
                out_alias,
                [var_alias[variable]],
            )
            var_alias[variable] = out_alias
            constrained_vars.add(variable)

    # Continue joins that were delayed until qualifier/label filters were attached.
    changed = True
    while changed:
        changed = False
        for idx, (s, p, o) in enumerate(triples):
            if idx in consumed or (p == "rdfs:label" and _is_var(o)):
                continue
            if _is_var(s) and s in var_alias and _is_var(o) and o in var_alias:
                output_var = o if target == o else s
                output_side = "tail" if output_var == o else "head"
                out_alias = _new_sid(counter)
                add_step(
                    "MATCH_FACT",
                    {
                        "head_set": var_alias[s],
                        "tail_set": var_alias[o],
                        "scope": "relation",
                        "key": p,
                        "output": output_side,
                    },
                    out_alias,
                    [var_alias[s], var_alias[o]],
                )
                var_alias[output_var] = out_alias
                consumed.add(idx)
                changed = True
            elif _is_var(s) and s in var_alias and _is_var(o) and o not in value_filter_vars and o not in shared_literal_vars:
                if _relation_returns_node(p, property_info_resolver):
                    out_alias = _new_sid(counter)
                    add_step("HOP", {"pred": p, "direction": "fwd", "from_set": var_alias[s]}, out_alias, [var_alias[s]])
                    bind_var(o, out_alias)
                elif o == target:
                    value_bindings[o] = (s, p)
                else:
                    out_alias = _new_sid(counter)
                    add_step("FILTER", {"from_set": var_alias[s], "attr": p, "op": "exists", "value": None}, out_alias, [var_alias[s]])
                    var_alias[s] = out_alias
                consumed.add(idx)
                changed = True
            elif _is_var(s) and s not in var_alias and _is_var(o) and o in var_alias:
                out_alias = _new_sid(counter)
                add_step(
                    "HOP",
                    {"pred": p, "direction": "rev", "from_set": var_alias[o]},
                    out_alias,
                    [var_alias[o]],
                )
                bind_var(s, out_alias)
                consumed.add(idx)
                changed = True

    propagation_error = propagate_constraints_to_target()
    if propagation_error:
        return steps, [propagation_error]

    # ORDER BY over an attribute variable.
    if ast.order:
        direction, order_var = ast.order
        for idx, (s, p, o) in enumerate(triples):
            if o == order_var and _is_var(s) and s in var_alias:
                out_alias = _new_sid(counter)
                add_step("ORDER_BY", {"from_set": var_alias[s], "attr": p, "dir": direction}, out_alias, [var_alias[s]])
                var_alias[s] = out_alias
                constrained_vars.add(s)
                value_bindings[order_var] = (s, p)
                consumed.add(idx)
                break
        if ast.limit is not None:
            order_owner = None
            for s, _p, o in triples:
                if o == order_var and s in var_alias:
                    order_owner = s
                    break
            if order_owner and order_owner in var_alias:
                out_alias = _new_sid(counter)
                add_step("TOPK", {"from_set": var_alias[order_owner], "k": ast.limit}, out_alias, [var_alias[order_owner]])
                var_alias[order_owner] = out_alias
                constrained_vars.add(order_owner)

        propagation_error = propagate_constraints_to_target()
        if propagation_error:
            return steps, [propagation_error]

    # A selected literal is projected only after owner-side filtering/ranking.
    if not terminal_answer_produced and target in value_bindings:
        owner, relation = value_bindings[target]
        owner_handle = var_alias.get(owner) or entity_alias.get(owner)
        if owner_handle:
            add_step(
                "PROJECT",
                {"from_set": owner_handle, "relation": relation},
                "Ans",
                [owner_handle],
            )
            terminal_answer_produced = True

    if ast.limit is not None and not ast.order:
        if terminal_answer_produced:
            return steps, ["unsupported_wikidata_limit_over_literal_projection"]
        if target in var_alias:
            out_alias = _new_sid(counter)
            add_step(
                "TOPK",
                {"from_set": var_alias[target], "k": ast.limit},
                out_alias,
                [var_alias[target]],
            )
            var_alias[target] = out_alias

    if var_compare_specs:
        return steps, ["unsupported_wikidata_variable_comparison"]

    remaining = [
        (idx, triple)
        for idx, triple in enumerate(triples)
        if idx not in consumed
    ]
    if remaining:
        idx, (s, p, o) = remaining[0]
        return steps, [f"unsupported_wikidata_unconsumed_pattern:{idx}:{s}:{p}:{o}"]

    if target in var_alias:
        final_handle = var_alias[target]
        produced_handles = {
            str(step.produces)
            for step in steps
            if step.produces and str(step.produces) != "Ans"
        }
        referenced_handles = {
            str(ref)
            for step in steps
            for ref in (step.requires or [])
            if ref
        }
        independent_sinks = sorted(
            produced_handles - referenced_handles - {str(final_handle)},
            key=lambda value: (
                int(value[1:]) if value.startswith("S") and value[1:].isdigit() else 10**9,
                value,
            ),
        )
        if independent_sinks:
            joined = _new_sid(counter)
            add_step(
                "JOIN",
                {
                    "left_set": final_handle,
                    "input_sets": independent_sinks,
                    "mode": "require_nonempty",
                },
                joined,
                [final_handle] + independent_sinks,
            )
            var_alias[target] = joined

    if ast.count_var is not None:
        count_source = target if target != "*" else next(iter(var_alias), "")
        if count_source not in var_alias:
            return steps, ["unsupported_wikidata_count_source_unbound"]
        add_step("COUNT", {"from_set": var_alias[count_source]}, None, [var_alias[count_source]])
        return steps, []

    if terminal_answer_produced:
        return steps, []

    if target not in var_alias:
        return steps, ["unsupported_wikidata_target_unbound"]
    add_step("NODE_FEATURE", {"attr": "name", "scope": "to", "from_set": var_alias[target]}, "Ans", [var_alias[target]])
    return steps, []


def compile_query(
    *,
    sparql: str,
    question: str = "",
    label_resolver: Optional[Callable[[str], Optional[str]]] = None,
    property_info_resolver: Optional[Callable[[str], Dict[str, Any]]] = None,
    **_: Any,
) -> PipelineOutput:
    ast = _parse_sparql(sparql or "")
    steps, gated = build_visible_plan(ast, property_info_resolver=property_info_resolver)
    struct_steps = _normalize_steps(steps)
    stage_steps = convert_minimal_to_stage_steps(struct_steps)
    visible_text = _render_visible_text(steps, question=question)
    if gated:
        visible_text = f"(gated: {', '.join(gated)})\n" + visible_text
    return PipelineOutput(
        L1_ast=ast,
        L2_native_steps=[],
        L2_native_plan_text=(sparql or "").strip(),
        L3b_visible_steps=list(steps),
        L3b_visible_struct_steps=struct_steps,
        stage_linear_steps=stage_steps,
        plan_text=visible_text,
        gated_reasons=list(gated),
        answer_agg=("bool" if ast.ask else ("count" if ast.count_var is not None else None)),
        answer_agg_var=ast.count_var,
    )


__all__ = ["compile_query", "build_visible_plan", "WikidataAST"]
