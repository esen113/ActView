"""Unknown-type expression schema fallback, using only local RDF/receipts."""

from __future__ import annotations

import copy

import pytest

from tot.agent.catalog_provider import freebase_schema_inventory, scoped_backend_catalog_view
from tot.agent.fb_graph_funcs import FBGraphFuncs
from tot.protocol.catalog import SchemaScope
from tot.protocol.profiles import profile_registry


AGE = "test.item.age"
LINK = "test.seed.link"


def _graph(rows=(), *, row_limit=10000):
    graph = FBGraphFuncs.__new__(FBGraphFuncs)
    graph.property_domain_map = {AGE: "test.item", LINK: "test.seed"}
    graph.property_range_map = {AGE: "type.int"}
    graph.roles = {AGE, LINK}
    graph.type_parents = {}
    graph.reverse_map = {}
    graph._schema_inventory_row_limit = row_limit
    graph._schema_inventory_batch_size = 2
    graph.queries = []

    def select(query):
        graph.queries.append(query)
        return rows(query) if callable(rows) else list(rows)

    graph._sparql_rows = select
    graph.materialize_backend_expr = lambda *a, **k: pytest.fail("inventory must not pre-materialize members")
    graph.materialize_bounded_candidates = lambda *a, **k: pytest.fail("inventory must not read candidate IDs")
    graph.read_feature_values = lambda *a, **k: pytest.fail("inventory must not read field values")
    return graph


def _hop():
    return {"op": "hop", "src_expr": {"op": "ids", "ids": ["m.seed"]}, "rel": LINK}


def _inventory(graph, expr, **kwargs):
    return freebase_schema_inventory(
        graph, scope=SchemaScope("entity_set", "S0"), backend_expr=expr, **kwargs,
    )


@pytest.fixture
def local_graph():
    rdf = pytest.importorskip("rdflib", reason="existing isolated local RDF test target")
    store = rdf.Graph()
    fb = rdf.Namespace("http://rdf.freebase.com/ns/")
    for member, age, member_type in (("m.a", 42, "test.item"), ("m.b", 12, "test.other"), ("m.c", 42, "test.other")):
        store.add((fb["m.seed"], fb[LINK], fb[member]))
        store.add((fb[member], fb[AGE], rdf.Literal(age)))
        store.add((fb[member], fb["type.object.type"], fb[member_type]))
        store.add((fb[member], fb["test.unique." + member[-1]], rdf.Literal(member, lang="en")))
    store.add((fb["m.seed"], fb["test.seed.private"], rdf.Literal("not in the result scope")))
    store.add((fb["m.owner"], fb["test.owner.member"], fb["m.a"]))
    return _graph(lambda query: list(store.query(query)))


def test_unknown_hop_queries_complete_denotation_once_not_sample_ids_or_values(local_graph):
    graph = local_graph
    assert graph._backend_expr_output_type(_hop()) is None
    inventory = _inventory(graph, _hop(), member_ids=["m.a"], member_ids_complete=False)
    assert inventory.complete and inventory.mode == "backend_expr_exact_inventory"
    entries = set(inventory.reachable_entry_ids)
    assert {"test.unique.a", "test.unique.b", "test.unique.c", AGE} <= entries
    assert "test.seed.private" not in entries
    bindings = {(binding.entry_id, binding.direction): binding for binding in inventory.bindings}
    assert bindings[("test.owner.member", "reverse")].capabilities == ("hop",)
    assert bindings[(AGE, "forward")].value_types == ("type.int",)
    assert len(graph.queries) == 1
    query = graph.queries[0]
    assert "SELECT DISTINCT ?p ?__catalog_kind ?__catalog_direction ?__catalog_datatype WHERE" in query
    assert "VALUES ?x { fb:m.a" not in query
    assert "fb:test.seed.link" in query and "fb:m.seed" in query
    for forbidden in ("COUNT(", "ORDER BY", "REGEX(", "REPLACE(", "xsd:double(", "STR(?__catalog_value)"):
        assert forbidden not in query
    assert query.endswith("LIMIT 10000")


def test_unknown_expression_completion_is_cached_by_digest_and_isolation(local_graph):
    graph = local_graph
    expr = _hop()
    first = graph.catalog_inventory_for_backend_expr(expr)
    assert first["complete"] and first["query_count"] == 1
    assert len(first["backend_expression_digest"]) == 64
    assert first["timeout_policy"] == "backend_transport_deadline"
    expected = copy.deepcopy(first)
    first["bindings"].clear()
    reordered = dict(reversed(list(expr.items())))
    assert graph.catalog_inventory_for_backend_expr(reordered) == expected
    assert len(graph.queries) == 1
    different = dict(expr, reverse=True)
    # Its known reverse domain must not reuse the unknown forward cache.
    rejected = graph.catalog_inventory_for_backend_expr(different)
    assert rejected["reason"] == "schema_inventory_known_type_uses_ontology"
    assert len(graph.queries) == 1


def test_heterogeneous_union_filter_uses_existing_native_expression_compiler(local_graph):
    expr = {
        "op": "filter", "input": {"op": "union", "inputs": [
            {"op": "class", "type": "test.item"}, {"op": "class", "type": "test.other"},
        ]}, "attr": AGE, "filter_op": ">", "value": 20,
    }
    inventory = _inventory(local_graph, expr)
    assert inventory.complete
    assert {"test.unique.a", "test.unique.c"} <= set(inventory.reachable_entry_ids)
    assert "test.unique.b" not in inventory.reachable_entry_ids
    assert len(local_graph.queries) == 1
    assert "UNION" in local_graph.queries[0]
    assert "REGEX(" not in local_graph.queries[0] and "xsd:double(" not in local_graph.queries[0]


@pytest.mark.parametrize("ties", [False, True])
def test_unknown_explicit_typed_topk_keeps_membership_order_and_ties(local_graph, ties):
    expr = {"op": "topk", "k": 1, "include_ties": ties, "input": {
        "op": "orderby", "input": _hop(), "attr": AGE, "dir": "DESC",
    }}
    inventory = _inventory(local_graph, expr)
    assert inventory.complete
    assert "test.unique.a" in inventory.reachable_entry_ids
    assert ("test.unique.c" in inventory.reachable_entry_ids) == ties
    assert "test.unique.b" not in inventory.reachable_entry_ids
    assert len(local_graph.queries) == 1
    query = local_graph.queries[0]
    assert "MAX(" in query and "isNumeric(" in query
    assert "REGEX(" not in query and "xsd:double(" not in query
    if not ties:
        assert "ORDER BY" in query and "LIMIT 1 }" in query


def test_bare_order_does_not_add_sort_but_lexical_topk_is_not_silently_erased(local_graph):
    order = {"op": "orderby", "input": _hop(), "attr": AGE, "dir": "DESC", "numeric_storage": "lexical"}
    inventory = _inventory(local_graph, order)
    assert inventory.complete and "test.unique.b" in inventory.reachable_entry_ids
    assert "ORDER BY" not in local_graph.queries[0]
    result = local_graph.catalog_inventory_for_backend_expr({"op": "topk", "input": order, "k": 1})
    assert result["status"] == "unsupported" and not result["complete"]
    assert result["reason"] == "numeric_order_requires_bounded_candidates"
    assert len(local_graph.queries) == 1


@pytest.mark.parametrize("expr", [
    {"op": "class", "type": "test.item"},
    {"op": "filter", "input": {"op": "class", "type": "test.item"}, "attr": AGE, "value": 20},
    {"op": "hop", "src_ids": ["m.item"], "rel": LINK, "reverse": True},
    {"op": "hop", "src_ids": ["m.item"], "rel": AGE},
    {"op": "topk", "k": 1, "input": {"op": "class", "type": "test.item"}},
    {"op": "intersect", "inputs": [{"op": "class", "type": "test.item"}, _hop()]},
    {"op": "union", "inputs": [{"op": "class", "type": "test.item"}, {"op": "class", "type": "test.item"}]},
    {"op": "diff", "inputs": [{"op": "class", "type": "test.item"}, _hop()]},
])
def test_known_structural_types_never_compile_or_query_full_expression(expr):
    graph = _graph()
    graph._backend_expr_where = lambda *args: pytest.fail("known type must use ontology")
    inventory = _inventory(graph, expr)
    assert not inventory.complete and inventory.mode == "type_lineage_candidates"
    rejected = graph.catalog_inventory_for_backend_expr(expr)
    assert rejected["reason"] == "schema_inventory_known_type_uses_ontology"
    assert graph.queries == []


def test_complete_members_take_priority_over_unknown_expression(local_graph):
    inventory = _inventory(local_graph, _hop(), member_ids=["m.a"], member_ids_complete=True)
    assert inventory.complete and inventory.mode == "complete_members_directional"
    assert "test.unique.a" in inventory.reachable_entry_ids
    assert "test.unique.b" not in inventory.reachable_entry_ids
    assert len(local_graph.queries) == 1
    assert "VALUES ?x { fb:m.a }" in local_graph.queries[0]
    assert "fb:m.seed" not in local_graph.queries[0]


@pytest.mark.parametrize("expr", [
    {"op": "unknown"},
    {"op": "topk", "input": _hop(), "k": -1},
    {"op": "ids", "ids": ["m.1 } ?x ?p ?secret . {"]},
])
def test_unsupported_expressions_never_issue_inventory_queries(expr):
    graph = _graph()
    result = graph.catalog_inventory_for_backend_expr(expr)
    assert result["status"] == "unsupported" and not result["complete"]
    assert graph.queries == []


@pytest.mark.parametrize("nested", [False, True])
def test_incomplete_source_ids_are_not_accepted_as_a_full_expression(nested):
    expr = {"op": "ids", "ids": ["m.a"], "members_limited": True}
    if nested:
        expr = dict(_hop(), src_expr=expr)
    graph = _graph()
    result = graph.catalog_inventory_for_backend_expr(expr)
    assert result["status"] == "incomplete" and not result["complete"]
    assert result["reason"] == "schema_inventory_input_incomplete"
    assert graph.queries == []


def test_row_limit_keeps_positive_bindings_without_completeness_or_cache():
    graph = _graph([(AGE, "field", "forward", "integer")], row_limit=1)
    for _ in range(2):
        inventory = _inventory(graph, _hop(), member_ids=["m.sample"])
        assert not inventory.complete and inventory.mode == "backend_expr_schema_limited"
        assert inventory.reachable_entry_ids == (AGE,)
    assert len(graph.queries) == 2


@pytest.mark.parametrize("row_limit", [0, -1])
def test_invalid_metadata_budget_does_not_compile_or_query(row_limit):
    graph = _graph(row_limit=row_limit)
    result = graph.catalog_inventory_for_backend_expr(_hop())
    assert result["status"] == "unsupported" and not result["complete"]
    assert result["reason"] == "schema_inventory_budget_invalid"
    assert graph.queries == []


def test_timeout_is_incomplete_not_successful_empty_and_not_cached():
    def timeout(_):
        raise TimeoutError("bounded transport expired")

    graph = _graph(timeout)
    for _ in range(2):
        result = graph.catalog_inventory_for_backend_expr(_hop())
        assert result["status"] == "incomplete" and not result["complete"]
        assert result["reason"].startswith("schema_inventory_timeout:")
        assert result["query_count"] == 1 and len(result["query_digests"]) == 1
    assert len(graph.queries) == 2


def test_legacy_provider_shares_known_type_query_selection():
    graph = _graph()
    graph.catalog_inventory_for_backend_expr = lambda *args: pytest.fail("known type must not request full inventory")
    graph.properties_by_domain = {"test.item": [AGE]}
    graph.properties_by_range = {}
    view = scoped_backend_catalog_view(
        backend="freebase_sparql", gfunc=graph, profile=profile_registry.resolve("CWQ"),
        set_id="S0", backend_expr={"op": "class", "type": "test.item"},
    )
    assert AGE in view.reachable_public_ids
    assert graph.queries == []
