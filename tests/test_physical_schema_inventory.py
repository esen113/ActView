"""Offline dictionary discovery does not create runtime schema authority."""
from copy import deepcopy

import pytest

from tot.agent.fb_graph_funcs import FBGraphFuncs, NS


def graph(rows, limit=10, scan_limit=20):
    result = FBGraphFuncs.__new__(FBGraphFuncs)
    result.roles = {"test.declared"}
    result.property_range_map = {"test.declared": "type.int"}
    result._schema_inventory_row_limit = limit
    result._schema_physical_predicate_scan_row_limit = scan_limit
    result.queries = []

    def query(text):
        result.queries.append(text)
        if isinstance(rows, Exception):
            raise rows
        return rows

    result._sparql_rows = query
    return result


def test_complete_dictionary_is_sorted_without_inferring_type_or_activating_ids():
    rows = [(NS + "test.undeclared",), (NS + "test.declared",),
            (NS + "test.undeclared",), ("urn:external:predicate",)]
    backend = graph(rows)
    before = deepcopy((backend.roles, backend.property_range_map))
    first = backend.schema_physical_predicate_inventory()
    second = graph(list(reversed(rows))).schema_physical_predicate_inventory()
    assert first == second
    assert first["complete"]
    assert first["predicates"] == ["test.declared", "test.undeclared"]
    assert first["excluded_namespace_count"] == 1
    assert first["coverage"] == "default_dataset_freebase_predicate_ids"
    assert first["snapshot_consistency"] == "not_transaction_verified"
    assert len(first["query_digest"]) == 64
    assert (backend.roles, backend.property_range_map) == before
    assert not hasattr(backend, "_schema_navigator_instance")
    query = backend.queries[0]
    assert "SELECT DISTINCT ?property WHERE" in query and "LIMIT 21" in query
    assert first["scan_row_count"] == 4 and first["scan_row_limit"] == 20
    assert "?subject ?property ?object" in query
    for forbidden in ("type.property", "ORDER BY", "REGEX", "REPLACE", "DATATYPE", "COUNT(", "FILTER", "STR("):
        assert forbidden not in query


def test_empty_dictionary_is_complete_but_missing_response_is_not():
    assert graph([]).schema_physical_predicate_inventory()["predicates"] == []
    with pytest.raises(ValueError, match="response_invalid"):
        graph(None).schema_physical_predicate_inventory()


def test_query_reads_declared_and_undeclared_predicates_but_not_values():
    from rdflib import Graph, Literal, Namespace

    store = Graph()
    ns = Namespace(NS)
    store.add((ns["test.declared"], ns["type.object.type"], ns["type.property"]))
    store.add((ns["m.a"], ns["test.declared"], Literal(7)))
    store.add((ns["m.b"], ns["test.undeclared"], Literal("private instance value")))
    backend = graph([])
    backend._sparql_rows = lambda text: [tuple(str(cell) for cell in row) for row in store.query(text)]
    result = backend.schema_physical_predicate_inventory()
    assert result["predicates"] == ["test.declared", "test.undeclared", "type.object.type"]
    assert "private instance value" not in repr(result)
    assert "m.a" not in repr(result) and "m.b" not in repr(result)


def test_overflow_never_returns_the_first_arbitrary_members():
    with pytest.raises(ValueError, match="inventory_overflow"):
        graph([(NS + "test.a",), (NS + "test.b",)], limit=1).schema_physical_predicate_inventory()


def test_out_of_scope_predicates_do_not_consume_dictionary_budget():
    from rdflib import Graph, Literal, Namespace, URIRef

    store = Graph()
    ns = Namespace(NS)
    store.add((ns["m.subject"], ns["test.p"], Literal("private")))
    for index in range(3):
        store.add((ns["m.subject"], URIRef(f"http://rdf.freebase.com/key/test/{index}"), Literal("private")))
    backend = graph([], limit=1)
    backend._sparql_rows = lambda query: [tuple(str(cell) for cell in row) for row in store.query(query)]
    result = backend.schema_physical_predicate_inventory()
    assert result["complete"]
    assert result["predicates"] == ["test.p"]
    assert result["excluded_namespace_count"] == 3
    assert result["scan_row_count"] == 4


def test_scan_overflow_rejects_even_when_freebase_subset_fits():
    rows = [(NS + "test.a",), ("urn:external:p",)]
    with pytest.raises(ValueError, match="scan_overflow"):
        graph(rows, limit=10, scan_limit=1).schema_physical_predicate_inventory()


def test_invalid_scan_budget_does_not_query():
    backend = graph([], scan_limit=0)
    with pytest.raises(ValueError, match="budget_invalid"):
        backend.schema_physical_predicate_inventory()
    assert backend.queries == []


@pytest.mark.parametrize("rows", [[(None,)], [("test.not_an_absolute_iri",)],
                                 [(NS + "test.a", "leaked value")]])
def test_malformed_response_is_rejected(rows):
    with pytest.raises(ValueError, match="identifier_invalid"):
        graph(rows).schema_physical_predicate_inventory()


def test_transport_failure_is_not_empty_or_cached_and_bad_budget_does_not_query():
    backend = graph(RuntimeError("S1TAT deadline exceeded"))
    for _ in range(2):
        with pytest.raises(RuntimeError, match="S1TAT"):
            backend.schema_physical_predicate_inventory()
    assert len(backend.queries) == 2
    backend = graph([], limit=0)
    with pytest.raises(ValueError, match="budget_invalid"):
        backend.schema_physical_predicate_inventory()
    assert backend.queries == []
