"""Related interval compilation and local RDF denotation regressions.

The optional RDF test engine is a test-only dependency. Explicit acceptance
runs use rdflib 7.1.4 from an isolated /tmp target, never a live Freebase DB.
"""

from __future__ import annotations

import re

import pytest

from tot.agent.fb_graph_funcs import FBGraphFuncs


def _args(*, references=("m.left", "m.right"), missing_policy="exclude", ops=("<=", ">=")):
    return {
        "attr": "overlap", "op": "",
        "value": ("candidate.interval.start", "candidate.interval.end", "reference_interval", "reference_interval"),
        "dynamic_bounds": {"reference_set": "Sreference", "start_attr": "reference.interval.start", "end_attr": "reference.interval.end"},
        "reference_expr": {"op": "ids", "ids": list(references)},
        "missing_policy": missing_policy, "overlap_ops": ops,
    }


def _compiler():
    backend = FBGraphFuncs.__new__(FBGraphFuncs)
    backend.property_range_map = {}
    backend.reverse_map = {}
    backend.queries = []

    def forbidden(*args, **kwargs):
        raise AssertionError("interval compilation may not privately read or aggregate values")

    backend.get_feature = forbidden
    backend.aggregate_feature_values = forbidden
    backend.read_feature_values = forbidden
    backend._sparql_rows = forbidden
    return backend


@pytest.fixture
def rdf_backend():
    rdflib = pytest.importorskip("rdflib", reason="local SPARQL acceptance uses an isolated rdflib test target")
    backend = _compiler()
    store = rdflib.Graph()
    ns = rdflib.Namespace("http://rdf.freebase.com/ns/")

    def add(identifier, start, end, *, role="candidate"):
        store.add((ns[identifier], ns["type.object.type"], ns[role + ".interval"]))
        for name, value in (("start", start), ("end", end)):
            if value is not None:
                store.add((ns[identifier], ns[f"{role}.interval.{name}"], rdflib.Literal(value, datatype=rdflib.XSD.date)))

    def select(query):
        backend.queries.append(query)
        return [tuple(str(value) for value in row) for row in store.query(query)]

    backend._sparql_rows = select
    return backend, add


def test_related_interval_composes_one_reference_binding_without_value_reads():
    backend = _compiler()
    args = _args()
    result = backend.compose_setop_expr("Filter", args, [{"op": "class", "type": "candidate.interval"}])
    assert result["status"] == "deferred"
    expr = result["backend_expr"]
    assert expr["dynamic_bounds"] == args["dynamic_bounds"]
    assert expr["reference_expr"] == args["reference_expr"]
    args["reference_expr"]["ids"].clear()
    assert expr["reference_expr"]["ids"] == ["m.left", "m.right"]
    where = backend._backend_expr_where(expr)
    assert where.count("FILTER EXISTS") == 1
    subject_start = re.search(r"(\?\w+) fb:reference.interval.start", where).group(1)
    subject_end = re.search(r"(\?\w+) fb:reference.interval.end", where).group(1)
    assert subject_start == subject_end
    assert f"VALUES {subject_start} {{ fb:m.left fb:m.right }}" in where
    assert not any(token in where.upper() for token in ("MIN(", "MAX(", "GROUP BY", "SELECT", "LIMIT", "OPTIONAL"))
    assert backend.queries == []


@pytest.mark.parametrize("change, reason", [
    ({"reference_expr": None}, "overlap_reference_expr_missing"),
    ({"reference_expr": {"op": "ids", "ids": ["m.sample"], "members_limited": True}}, "overlap_reference_candidates_incomplete"),
    ({"dynamic_bounds": None}, "overlap_reference_bounds_invalid"),
    ({"dynamic_bounds": {"start_attr": "reference.interval.start", "end_attr": "reference.interval.end"}}, "overlap_reference_source_missing"),
    ({"value": ("candidate.interval.start", "candidate.interval.end", "2000", "2010")}, "overlap_reference_bounds_invalid"),
    ({"overlap_ops": (">", "<")}, "overlap_comparison_ops_invalid"),
    ({"attr": "candidate.interval.start"}, "filter_dynamic_bounds_requires_overlap"),
])
def test_invalid_or_incomplete_reference_cannot_compile_a_partial_interval(change, reason):
    backend = _compiler()
    result = backend.compose_setop_expr("Filter", {**_args(), **change}, [{"op": "class", "type": "candidate.interval"}])
    assert result["status"] == "unsupported" and result["reason"] == reason
    assert backend.queries == []


def test_local_sparql_keeps_separated_intervals_separate(rdf_backend):
    backend, add = rdf_backend
    add("m.left", "2000-01-01", "2002-01-01", role="reference")
    add("m.right", "2008-01-01", "2010-01-01", role="reference")
    add("m.gap", "2004-01-01", "2006-01-01")
    add("m.inside", "2001-01-01", "2001-06-01")
    add("m.cross", "1999-01-01", "2009-01-01")
    result = backend.execute_setop_expr("Filter", _args(), [{"op": "class", "type": "candidate.interval"}])
    assert result["status"] == "ok", result
    assert result["members"] == ["m.cross", "m.inside"]
    assert "m.gap" not in result["members"]
    assert len(backend.queries) == 1


def test_local_sparql_cannot_pair_endpoints_from_different_reference_nodes(rdf_backend):
    backend, add = rdf_backend
    add("m.left", "2000-01-01", None, role="reference")
    add("m.right", None, "2010-01-01", role="reference")
    add("m.gap", "2004-01-01", "2006-01-01")
    result = backend.execute_setop_expr("Filter", _args(), [{"op": "class", "type": "candidate.interval"}])
    assert result["status"] == "empty" and result["members"] == []


def test_local_sparql_public_anchor_and_complete_reference_expression_agree(rdf_backend):
    backend, add = rdf_backend
    add("m.left", "2000-01-01", "2002-01-01", role="reference")
    add("m.right", "2008-01-01", "2010-01-01", role="reference")
    add("m.early", "2001-01-01", "2001-06-01")
    add("m.late", "2009-01-01", "2009-06-01")
    anchored = _args(references=("m.right",))
    anchored["dynamic_bounds"].pop("reference_set")
    anchored["dynamic_bounds"]["anchor_id"] = "m.right"
    selected = _args()
    selected["reference_expr"] = {
        "op": "intersect", "inputs": [
            {"op": "class", "type": "reference.interval"},
            {"op": "ids", "ids": ["m.right"]},
        ],
    }
    for args in (anchored, selected):
        result = backend.execute_setop_expr("Filter", args, [{"op": "class", "type": "candidate.interval"}])
        assert result["members"] == ["m.late"], result
    assert len(backend.queries) == 2


@pytest.mark.parametrize("ops, expected", [
    (("<=", ">="), ["m.inside", "m.touch_end", "m.touch_start"]),
    (("<", ">"), ["m.inside"]),
])
def test_local_sparql_preserves_inclusive_and_strict_boundary_semantics(rdf_backend, ops, expected):
    backend, add = rdf_backend
    add("m.left", "2000-01-01", "2010-01-01", role="reference")
    add("m.inside", "2001-01-01", "2002-01-01")
    add("m.touch_start", "1990-01-01", "2000-01-01")
    add("m.touch_end", "2010-01-01", "2011-01-01")
    result = backend.execute_setop_expr("Filter", _args(references=("m.left",), ops=ops), [{"op": "class", "type": "candidate.interval"}])
    assert result["members"] == expected, result


@pytest.mark.parametrize("policy, expected", [
    ("exclude", ["m.closed"]),
    ("include", ["m.closed", "m.open_end", "m.open_start", "m.unknown"]),
    (None, ["m.closed", "m.open_end", "m.open_start", "m.unknown"]),
])
def test_local_sparql_preserves_candidate_missing_and_open_endpoint_policy(rdf_backend, policy, expected):
    backend, add = rdf_backend
    add("m.left", "2000-01-01", "2010-01-01", role="reference")
    add("m.closed", "2004-01-01", "2006-01-01")
    add("m.open_start", None, "2006-01-01")
    add("m.open_end", "2004-01-01", None)
    add("m.unknown", None, None)
    result = backend.execute_setop_expr("Filter", _args(references=("m.left",), missing_policy=policy), [{"op": "class", "type": "candidate.interval"}])
    assert result["members"] == expected, result


@pytest.mark.parametrize("policy, expected", [("exclude", []), ("include", ["m.inside"])])
def test_local_sparql_reference_open_end_is_explicitly_policy_controlled(rdf_backend, policy, expected):
    backend, add = rdf_backend
    add("m.left", "2000-01-01", None, role="reference")
    add("m.inside", "2004-01-01", "2006-01-01")
    add("m.before", "1990-01-01", "1995-01-01")
    result = backend.execute_setop_expr("Filter", _args(references=("m.left",), missing_policy=policy), [{"op": "class", "type": "candidate.interval"}])
    assert result["members"] == expected, result


def test_local_sparql_empty_reference_scope_is_exact_empty(rdf_backend):
    backend, add = rdf_backend
    add("m.candidate", "2004-01-01", "2006-01-01")
    result = backend.execute_setop_expr("Filter", _args(references=()), [{"op": "class", "type": "candidate.interval"}])
    assert result["status"] == "empty" and result["members"] == []
    assert result["members_limited"] is False


def test_local_sparql_dynamic_class_filter_defers_until_anchored_intersect(rdf_backend):
    backend, add = rdf_backend
    add("m.left", "2000-01-01", "2002-01-01", role="reference")
    add("m.right", "2008-01-01", "2010-01-01", role="reference")
    add("m.keep", "2001-01-01", "2001-06-01")
    add("m.unanchored", "2001-01-01", "2001-06-01")
    add("m.gap", "2004-01-01", "2006-01-01")
    source = backend.compose_setop_expr("ClassSet", {"type": "candidate.interval"}, [])
    filtered = backend.compose_setop_expr("Filter", _args(), [source["backend_expr"]])
    assert source["status"] == filtered["status"] == "deferred"
    assert backend.queries == []
    result = backend.execute_setop_expr("Intersect", {}, [filtered["backend_expr"], {"op": "ids", "ids": ["m.keep", "m.gap"]}])
    assert result["members"] == ["m.keep"], result
    assert len(backend.queries) == 1
    query = backend.queries[0]
    assert "fb:type.object.type fb:candidate.interval" in query
    assert "FILTER EXISTS" in query
    assert "VALUES ?x { fb:m.keep fb:m.gap }" in query
