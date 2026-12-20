from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


STANDARD_PREFIXES = {
    "wd": "http://www.wikidata.org/entity/",
    "wds": "http://www.wikidata.org/entity/statement/",
    "wdt": "http://www.wikidata.org/prop/direct/",
    "p": "http://www.wikidata.org/prop/",
    "ps": "http://www.wikidata.org/prop/statement/",
    "pq": "http://www.wikidata.org/prop/qualifier/",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "schema": "http://schema.org/",
    "wikibase": "http://wikiba.se/ontology#",
    "bd": "http://www.bigdata.com/rdf#",
}


@dataclass
class ParsedSparql:
    normalized_query: str
    triples: List[Tuple[str, str, str]] = field(default_factory=list)
    paths: List[Tuple[str, Dict[str, Any], str]] = field(default_factory=list)
    select_vars: List[str] = field(default_factory=list)
    distinct: bool = False
    ask: bool = False
    count_var: Optional[str] = None
    count_distinct: bool = False
    order: Optional[Tuple[str, str]] = None
    limit: Optional[int] = None
    offset: int = 0
    operators: List[str] = field(default_factory=list)
    repairs: List[str] = field(default_factory=list)
    gated_reasons: List[str] = field(default_factory=list)
    algebra_ir: Dict[str, Any] = field(default_factory=dict)
    union_branches: List[List[Tuple[str, str, str]]] = field(default_factory=list)
    filter_irs: List[Dict[str, Any]] = field(default_factory=list)


def normalize_query(query: str) -> Tuple[str, List[str]]:
    text = str(query or "").strip()
    repairs: List[str] = []

    # QALD train 202 contains one spelling of the same blank node as both
    # ``_:a`` and ``:a``. An empty-prefix token without a declared empty
    # prefix is unambiguously repaired to the blank-node spelling.
    if not re.search(r"(?im)^\s*PREFIX\s*:\s*<", text):
        repaired = re.sub(r"(?<![\w_]):([A-Za-z][\w-]*)", r"_:\1", text)
        if repaired != text:
            text = repaired
            repairs.append("empty_prefix_name_to_blank_node")

    repaired = re.sub(r"\bwd:(\d+)\b", r"wd:Q\1", text)
    if repaired != text:
        text = repaired
        repairs.append("wikidata_entity_missing_q_prefix")

    declared = {
        str(name or "").lower()
        for name in re.findall(r"(?im)^\s*PREFIX\s+([A-Za-z][\w-]*):", text)
    }
    used = {
        name.lower()
        for name in re.findall(r"(?<![\w?])([A-Za-z][\w-]*):[A-Za-z_]", text)
    }
    missing = [name for name in STANDARD_PREFIXES if name in used and name not in declared]
    if missing:
        prefix_text = "\n".join(
            f"PREFIX {name}: <{STANDARD_PREFIXES[name]}>" for name in missing
        )
        text = prefix_text + "\n" + text
        repairs.extend(f"inject_prefix:{name}" for name in missing)
    return text, repairs


def _canonical_uri(value: Any) -> str:
    text = str(value or "")
    for prefix, namespace in sorted(
        STANDARD_PREFIXES.items(), key=lambda item: len(item[1]), reverse=True
    ):
        if text.startswith(namespace):
            return f"{prefix}:{text[len(namespace):]}"
    return text


def _term(value: Any) -> str:
    try:
        from rdflib import BNode, Literal, URIRef, Variable
    except Exception as exc:  # pragma: no cover - dependency error path
        raise RuntimeError("rdflib_required_for_sparql_algebra") from exc

    if isinstance(value, Variable):
        return f"?{value}"
    if isinstance(value, URIRef):
        return _canonical_uri(value)
    if isinstance(value, BNode):
        # SPARQL blank-node labels have existential-variable semantics inside
        # one basic graph pattern. Represent them as stable internal variables
        # so joins through statement/CVT nodes remain visible to the compiler.
        safe = re.sub(r"[^A-Za-z0-9_]", "_", str(value))
        return f"?__bnode_{safe}"
    if isinstance(value, Literal):
        lexical = json.dumps(str(value), ensure_ascii=False)
        if value.language:
            return f"{lexical}@{value.language}"
        if value.datatype:
            return f"{lexical}^^{_canonical_uri(value.datatype)}"
        return lexical
    return str(value)


def _path(value: Any) -> Dict[str, Any]:
    from rdflib import URIRef
    from rdflib.paths import AlternativePath, InvPath, MulPath, SequencePath

    if isinstance(value, URIRef):
        return {"op": "rel", "rel": _canonical_uri(value)}
    if isinstance(value, SequencePath):
        return {"op": "seq", "items": [_path(item) for item in value.args]}
    if isinstance(value, AlternativePath):
        return {"op": "alt", "items": [_path(item) for item in value.args]}
    if isinstance(value, InvPath):
        return {"op": "inv", "item": _path(value.arg)}
    if isinstance(value, MulPath):
        return {"op": "mod", "item": _path(value.path), "mod": str(value.mod)}
    raise ValueError(f"unsupported_sparql_path:{type(value).__name__}")


def _walk(value: Any) -> Iterable[Any]:
    try:
        from rdflib.plugins.sparql.parserutils import CompValue
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("rdflib_required_for_sparql_algebra") from exc
    if isinstance(value, CompValue):
        yield value
        for child in value.values():
            yield from _walk(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _walk(child)


def _expression_ir(value: Any) -> Any:
    try:
        from rdflib import Literal, URIRef, Variable
        from rdflib.plugins.sparql.parserutils import CompValue
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("rdflib_required_for_sparql_algebra") from exc
    if isinstance(value, (Variable, URIRef, Literal)):
        return _term(value)
    if isinstance(value, CompValue):
        return {
            "op": value.name,
            "args": {
                str(key): _expression_ir(child)
                for key, child in value.items()
                if str(key) != "_vars"
            },
        }
    if isinstance(value, (list, tuple)):
        return [_expression_ir(child) for child in value]
    if isinstance(value, set):
        return sorted(_expression_ir(child) for child in value)
    return value


def _algebra_ir(value: Any) -> Any:
    return _expression_ir(value)


def _union_branch_triples(node: Any) -> List[List[Tuple[str, str, str]]]:
    """Return flat BGP branches only; complex branches remain explicitly gated."""

    try:
        from rdflib import URIRef
        from rdflib.plugins.sparql.parserutils import CompValue
    except Exception:  # pragma: no cover
        return []
    if not isinstance(node, CompValue) or node.name != "Union":
        return []
    branches: List[List[Tuple[str, str, str]]] = []
    for key in ("p1", "p2"):
        child = node.get(key)
        child_nodes = list(_walk(child))
        if any(part.name not in {"BGP"} for part in child_nodes):
            return []
        triples: List[Tuple[str, str, str]] = []
        for part in child_nodes:
            for s, p, o in part.get("triples") or []:
                if not isinstance(p, URIRef):
                    return []
                triples.append((_term(s), _term(p), _term(o)))
        branches.append(triples)
    return branches


def parse_query(query: str) -> ParsedSparql:
    normalized, repairs = normalize_query(query)
    parsed = ParsedSparql(normalized_query=normalized, repairs=repairs)
    try:
        from rdflib import URIRef, Variable
        from rdflib.paths import Path
        from rdflib.plugins.sparql.processor import prepareQuery
    except Exception:
        parsed.gated_reasons.append("sparql_algebra_dependency_missing:rdflib")
        return parsed

    try:
        root = prepareQuery(normalized).algebra
    except Exception as exc:
        parsed.gated_reasons.append(f"sparql_parse_failed:{type(exc).__name__}")
        return parsed

    nodes = list(_walk(root))
    parsed.operators = sorted({node.name for node in nodes})
    parsed.ask = getattr(root, "name", "") == "AskQuery"
    parsed.algebra_ir = _algebra_ir(root)

    projection = list(root.get("PV") or []) if hasattr(root, "get") else []
    parsed.select_vars = [f"?{value}" for value in projection if isinstance(value, Variable)]
    parsed.distinct = any(node.name == "Distinct" for node in nodes)

    for node in nodes:
        if node.name == "BGP":
            for s, p, o in node.get("triples") or []:
                if isinstance(p, URIRef):
                    parsed.triples.append((_term(s), _term(p), _term(o)))
                elif isinstance(p, Path):
                    try:
                        parsed.paths.append((_term(s), _path(p), _term(o)))
                    except ValueError as exc:
                        parsed.gated_reasons.append(str(exc))
                elif isinstance(p, Variable):
                    parsed.gated_reasons.append("unsupported_sparql_variable_predicate")
                else:
                    parsed.gated_reasons.append(
                        f"unsupported_sparql_predicate:{type(p).__name__}"
                    )
        elif node.name == "Aggregate_Count" and parsed.count_var is None:
            counted = node.get("vars")
            parsed.count_var = "*" if counted is None else _term(counted)
            parsed.count_distinct = bool(node.get("distinct"))
        elif node.name == "OrderBy" and parsed.order is None:
            conditions = list(node.get("expr") or [])
            if conditions:
                condition = conditions[0]
                expr = condition.get("expr") if hasattr(condition, "get") else None
                if isinstance(expr, Variable):
                    parsed.order = (
                        str(condition.get("order") or "ASC").upper(),
                        f"?{expr}",
                    )
                else:
                    parsed.gated_reasons.append("unsupported_sparql_order_expression")
        elif node.name == "Slice":
            parsed.offset = int(node.get("start") or 0)
            length = node.get("length")
            parsed.limit = int(length) if length is not None else None
        elif node.name == "Union" and not parsed.union_branches:
            parsed.union_branches = _union_branch_triples(node)
            if not parsed.union_branches:
                parsed.gated_reasons.append("unsupported_sparql_complex_union")
        elif node.name == "Filter":
            expr = node.get("expr")
            if expr is not None:
                parsed.filter_irs.append(_expression_ir(expr))

    # Extend is also emitted for aggregate aliases. Any other Extend is BIND.
    aggregate_aliases = {
        str(node.get("res"))
        for node in nodes
        if node.name.startswith("Aggregate_") and node.get("res") is not None
    }
    for node in nodes:
        if node.name != "Extend":
            continue
        expr = node.get("expr")
        if isinstance(expr, Variable) and str(expr) in aggregate_aliases:
            continue
        parsed.gated_reasons.append("unsupported_sparql_bind_expression")

    unsupported_operators: Set[str] = {
        "Minus",
        "Builtin_NOTEXISTS",
        "Builtin_EXISTS",
        "Aggregate_Sample",
        "Aggregate_Sum",
        "Aggregate_Avg",
        "Aggregate_Min",
        "Aggregate_Max",
        "GroupGraphPatternSub",
        "TriplesBlock",
    }
    for name in sorted(set(parsed.operators).intersection(unsupported_operators)):
        parsed.gated_reasons.append(f"unsupported_sparql_operator:{name}")
    if "values" in parsed.operators:
        parsed.gated_reasons.append("unsupported_sparql_values")
    if (
        "ToMultiSet" in parsed.operators
        and "values" not in parsed.operators
        and "Union" not in parsed.operators
    ):
        parsed.gated_reasons.append("unsupported_sparql_subquery")

    parsed.gated_reasons = list(dict.fromkeys(parsed.gated_reasons))
    parsed.triples = list(dict.fromkeys(parsed.triples))
    return parsed


__all__ = ["ParsedSparql", "parse_query", "normalize_query"]
