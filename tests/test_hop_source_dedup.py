"""Chained Hop source deduplication preserves set denotation and ordering."""
import re

import pytest

from tot.agent.fb_graph_funcs import FBGraphFuncs, PREFIX


@pytest.fixture
def graph():
    rdf = pytest.importorskip("rdflib")
    store = rdf.Graph()
    ns = rdf.Namespace("http://rdf.freebase.com/ns/")
    triples = [
        ("m.a", "test.kind", "m.anchor"),
        ("m.b", "test.kind", "m.anchor"),
        ("m.a", "test.place", "m.hub"),
        ("m.b", "test.place", "m.hub"),
        ("m.c", "test.place", "m.hub"),
        ("m.a", "test.place", "m.second"),
        ("m.d", "test.place", "m.second"),
        ("m.hub", "test.contains", "m.a"),
        ("m.hub", "test.contains", "m.inverse_only"),
    ]
    for subject, predicate, target in triples:
        store.add((ns[subject], ns[predicate], ns[target]))
    backend = FBGraphFuncs.__new__(FBGraphFuncs)
    backend.reverse_map = {"test.place": "test.contains", "test.contains": "test.place"}
    return backend, store, ns, triples


def _chain(strict=False, source_topk=False):
    source = {"op": "hop", "src_expr": {"op": "ids", "ids": ["m.anchor"]},
              "rel": "test.kind", "reverse": True, "k": 1, "strict_direction": strict}
    if source_topk:
        source = {"op": "topk", "input": source, "k": 1}
    for reverse in (False, True):
        source = {"op": "hop", "src_expr": source, "rel": "test.place",
                  "reverse": reverse, "k": 1, "strict_direction": strict}
    return source


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("source_topk", [False, True])
@pytest.mark.parametrize("operation", ["hop", "intersect", "union", "diff"])
def test_chained_hop_dedup_keeps_complete_sources_nested_topk_and_sorted_members(
    graph, strict, source_topk, operation,
):
    backend, store, ns, triples = graph

    def reference_hop(nodes, relation, reverse):
        inverse = None if strict else backend.reverse_map.get(relation)
        found = set()
        for subject, predicate, target in triples:
            if predicate == relation:
                if (target if reverse else subject) in nodes:
                    found.add(subject if reverse else target)
            if inverse and predicate == inverse:
                if (subject if reverse else target) in nodes:
                    found.add(target if reverse else subject)
        return found

    members = reference_hop({"m.anchor"}, "test.kind", True)
    if source_topk:
        members = set(sorted(members)[:1])
    members = reference_hop(members, "test.place", False)
    members = reference_hop(members, "test.place", True)
    expr = _chain(strict, source_topk)
    other = {"m.a", "m.z"}
    if operation != "hop":
        expr = {"op": operation, "inputs": [expr, {"op": "ids", "ids": sorted(other)}]}
        members = {"intersect": members & other, "union": members | other,
                   "diff": members - other}[operation]
    where = backend._backend_expr_where(expr)
    assert re.search(r"SELECT DISTINCT \?__be_hop_\d+ WHERE", where)
    # The only inner limit belongs to an explicitly requested TopK.
    assert len(re.findall(r"\bLIMIT\b", where)) == int(source_topk)
    for limit in (None, 2):
        query = PREFIX + "SELECT DISTINCT ?x WHERE { " + where + " } ORDER BY ASC(STR(?x))"
        if limit is not None:
            query += f" LIMIT {limit}"
        actual = [str(row[0]).removeprefix(str(ns)) for row in store.query(query)]
        assert actual == sorted(members)[:limit]


def test_one_hop_from_anchor_keeps_its_original_query_shape(graph):
    backend, _, _, _ = graph
    expr = {"op": "hop", "src_expr": {"op": "ids", "ids": ["m.a"]},
            "rel": "test.place", "reverse": False}
    where = backend._backend_expr_where(expr)
    assert "SELECT" not in where and "LIMIT" not in where
    assert "UNION" in where


def test_preview_limit_does_not_replace_the_expression_used_by_later_intersect(graph):
    backend, store, _, _ = graph
    backend._sparql_rows = lambda query: [tuple(row) for row in store.query(query)]
    expr = _chain()
    preview = backend.materialize_backend_expr(expr, sample_limit=2)
    assert preview["status"] == "ok"
    assert preview["members"] == ["m.a", "m.b"]
    assert preview["members_limited"]
    assert preview["backend_expr"] == expr
    combined = {"op": "intersect", "inputs": [preview["backend_expr"],
                                               {"op": "ids", "ids": ["m.d"]}]}
    result = backend.materialize_backend_expr(combined, sample_limit=2)
    assert result["members"] == ["m.d"]  # Outside the two-member preview.
    assert not result["members_limited"]
