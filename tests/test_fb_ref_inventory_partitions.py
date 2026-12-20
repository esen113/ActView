"""A complete tree requires every immutable retrieval membership partition."""
from __future__ import annotations

import pytest

from tot.agent.fb_graph_funcs import FBGraphFuncs, NS
from tot.agent.virtuoso_retrieval_membership import VirtuosoRetrievalMembership


def _backend(pages, rows, *, row_limit=10000):
    graph = FBGraphFuncs.__new__(FBGraphFuncs)
    graph.property_domain_map = {}
    graph.property_range_map = {}
    graph.reverse_map = {"test.parent": "test.child"}
    graph._schema_inventory_row_limit = row_limit
    graph.queries = []
    graph.range_reads = 0
    graph._backend_expr_where = lambda *a, **k: pytest.fail("atomic scopes use the one membership pattern owner")
    graph.materialize_backend_expr = lambda *a, **k: pytest.fail("tree must not enumerate members")
    store = VirtuosoRetrievalMembership.__new__(VirtuosoRetrievalMembership)
    store._setup = lambda: None
    store._stored_count = lambda reference: len(pages)

    def ranges(expression):
        graph.range_reads += 1
        yield from pages

    store.iter_member_ranges = ranges
    graph._retrieval_membership = lambda: store

    def query(text):
        graph.queries.append(text)
        index = (len(graph.queries) - 1) % len(rows)
        result = rows[index]
        if isinstance(result, Exception):
            raise result
        return result

    graph._sparql_rows = query
    expression = {"op": "retrieval_ref", "ref": "a" * 64, "size": len(pages)}
    return graph, store, expression


def _pages(count=2):
    return [
        {"lower_exclusive": None if index == 0 else NS + f"m.{index}",
         "upper_inclusive": NS + f"m.{index + 1}", "count": 1}
        for index in range(count)
    ]


def test_atomic_inventory_unions_all_metadata_without_returning_member_values():
    graph, store, expression = _backend(_pages(), [
        [(NS + "test.parent", "relation", "forward", ""),
         (NS + "test.age", "field", "forward", "integer")],
        [(NS + "test.tail_only", "relation", "reverse", ""),
         (NS + "test.age", "field", "forward", "integer")],
    ])
    result = graph.catalog_inventory_for_backend_expr(expression)
    assert result["complete"] and result["query_count"] == 2
    assert result["relations"] == ["test.age", "test.child", "test.parent", "test.tail_only"]
    assert len(result["bindings"]) == 4
    for index, query in enumerate(graph.queries):
        assert query.startswith('DEFINE sql:select-option "order, loop"\n')
        assert query.count("QUAD MAP <http://www.openlinksw.com/schemas/virtrdf#DefaultQuadMap>") == 2
        assert query.count(f'FILTER(STRSTARTS(STR(?p), "{NS}"))') == 2
        assert query.count("SELECT DISTINCT ?x WHERE") == 2
        assert 'bif:iri_to_id(STR(?__be_retrieval_member_1), 0)' in query
        assert NS + f"m.{index + 1}" in query
        assert "VALUES ?x" not in query and "ORDER BY" not in query
        assert "STR(?__catalog_value)" not in query
        assert query.endswith("LIMIT 10000")
    result["bindings"].clear()
    again = graph.catalog_inventory_for_backend_expr(dict(reversed(list(expression.items()))))
    assert len(again["bindings"]) == 4
    assert len(graph.queries) == 2 and graph.range_reads == 1


def test_partition_eof_failure_never_queries_or_caches_a_prefix():
    graph, store, expression = _backend(_pages(), [[]])

    def failed_proof(_expression):
        yield _pages()[0]
        raise RuntimeError("membership_partition_count_mismatch")

    store.iter_member_ranges = failed_proof
    for _ in range(2):
        result = graph.catalog_inventory_for_backend_expr(expression)
        assert not result["complete"] and result["status"] == "failed"
        assert "membership_partition_count_mismatch" in result["reason"]
        assert result["query_count"] == 0
    assert graph.queries == [] and graph._catalog_inventory_expr_cache == {}


@pytest.mark.parametrize("failure,expected", [
    (TimeoutError("partition deadline"), "incomplete"),
    (RuntimeError("transport unavailable"), "failed"),
    ([(NS + "test.broken", "field", "forward", "")], "incomplete"),
])
def test_failed_later_partition_retains_only_positive_evidence_and_is_not_cached(failure, expected):
    graph, store, expression = _backend(_pages(), [
        [(NS + "test.first", "relation", "forward", "")], failure,
    ])
    for _ in range(2):
        result = graph.catalog_inventory_for_backend_expr(expression)
        assert result["status"] == expected and not result["complete"]
        assert result["relations"] == ["test.first"]
    assert len(graph.queries) == 4 and graph.range_reads == 2
    assert graph._catalog_inventory_expr_cache == {}


def test_partition_row_budget_remains_per_scope_and_never_trims_the_source_set():
    graph, store, expression = _backend(_pages(3), [
        [(NS + "test.a", "relation", "forward", "")],
        [(NS + "test.b", "relation", "forward", "")],
        [(NS + "test.c", "relation", "forward", "")],
    ], row_limit=2)
    result = graph.catalog_inventory_for_backend_expr(expression)
    assert result["complete"] and result["query_count"] == 3
    assert result["relations"] == ["test.a", "test.b", "test.c"]
    assert all(query.endswith("LIMIT 2") for query in graph.queries)
    assert expression["size"] == 3


def test_one_partition_at_row_limit_stays_partial_and_is_not_cached():
    graph, store, expression = _backend(_pages(), [
        [(NS + "test.a", "relation", "forward", "")],
        [(NS + "test.b", "relation", "forward", ""), (NS + "test.c", "relation", "forward", "")],
    ], row_limit=2)
    result = graph.catalog_inventory_for_backend_expr(expression)
    assert result["status"] == "limited" and result["limited"] and not result["complete"]
    assert result["relations"] == ["test.a", "test.b", "test.c"]
    assert graph._catalog_inventory_expr_cache == {}


def test_empty_verified_retrieval_scope_needs_no_metadata_queries():
    graph, store, expression = _backend([], [[]])
    result = graph.catalog_inventory_for_backend_expr(expression)
    assert result["status"] == "empty" and result["complete"]
    assert result["query_count"] == 0 and graph.queries == []
