"""Directional schema queries use only bounded, explicit IDs and metadata."""

import pytest

from tot.agent.catalog_provider import freebase_schema_inventory, freebase_schema_taxonomy
from tot.agent.fb_graph_funcs import FBGraphFuncs, NS
from tot.agent.virtuoso_retrieval_membership import VirtuosoRetrievalMembership
from tot.protocol.catalog import SchemaNavigator, SchemaScope, SchemaView


def graph_with_rows(rows, *, batch_size=128, row_limit=10000):
    graph = FBGraphFuncs.__new__(FBGraphFuncs)
    graph.property_domain_map = {"people.person.age": "people.person"}
    graph.property_range_map = {"people.person.age": "type.int"}
    graph.roles = set(graph.property_domain_map)
    graph.type_parents = {}
    graph.reverse_map = {"people.person.parents": "people.person.children", "people.person.children": "people.person.parents"}
    graph._schema_inventory_batch_size = batch_size
    graph._schema_inventory_row_limit = row_limit
    graph.queries = []
    graph._backend_expr_where = lambda *args: pytest.fail("schema navigation must not compile a denotation")

    def query(text):
        graph.queries.append(text)
        return rows(text) if callable(rows) else rows

    graph._sparql_rows = query
    return graph


def test_schema_query_has_forward_reverse_datatypes_and_logical_inverse_bindings():
    graph = graph_with_rows([
        ("http://rdf.freebase.com/ns/people.person.age", "field", "forward", "http://www.w3.org/2001/XMLSchema#integer"),
        ("http://rdf.freebase.com/ns/people.person.parents", "relation", "reverse", ""),
    ])
    result = graph.catalog_inventory_for_backend_expr({"op": "ids", "ids": ["m.person"]})
    assert result["complete"] and result["status"] == "ok"
    bindings = {(binding["entry_id"], binding["direction"]): binding for binding in result["bindings"]}
    assert bindings[("people.person.parents", "reverse")]["capabilities"] == ["hop"]
    assert bindings[("people.person.children", "forward")]["capabilities"] == ["filter", "hop", "project"]
    assert bindings[("people.person.age", "forward")]["value_types"] == ["http://www.w3.org/2001/XMLSchema#integer"]
    assert result["query_count"] == len(result["query_digests"]) == 1
    assert len(result["backend_expression_digest"]) == 64
    assert result["predicate_scope"] == "public_freebase_native_predicates"
    assert result["predicate_namespace"] == NS
    query = graph.queries[0]
    assert "?__catalog_source ?p ?x" in query
    assert "DATATYPE(?__catalog_value)" in query
    assert "LANG(?__catalog_value)" in query
    assert "BIND(" not in query
    assert query.count("SELECT ?p") == 2
    assert query.count(f'FILTER(STRSTARTS(STR(?p), "{NS}"))') == 2
    assert "VALUES ?x { fb:m.person }" in query
    assert query.split("WHERE", 1)[0].strip().endswith("?__catalog_datatype")
    for forbidden in ("ORDER BY", "COUNT(", "REPLACE(", "REGEX(", "STR(?__catalog_value)"):
        assert forbidden not in query


def test_schema_query_batches_explicit_ids_and_merges_duplicate_bindings():
    graph = graph_with_rows([("people.person.age", "field", "forward", "integer")], batch_size=2)
    result = graph.catalog_inventory_for_backend_expr({"op": "ids", "ids": ["m.3", "m.1", "m.2", "m.1"]})
    assert result["complete"]
    assert result["query_count"] == 2
    assert len(result["bindings"]) == 1
    assert "fb:m.1 fb:m.2" in graph.queries[0]
    assert "fb:m.3" not in graph.queries[0]
    assert "fb:m.3" in graph.queries[1]
    again = graph.catalog_inventory_for_backend_expr({"op": "ids", "ids": ["m.2", "m.1", "m.3"]})
    assert again == result
    assert len(graph.queries) == 2


def test_schema_query_forward_relation_exposes_reverse_logical_inverse():
    graph = graph_with_rows([("people.person.parents", "relation", "forward", "")])
    result = graph.catalog_inventory_for_backend_expr({"op": "ids", "ids": ["m.1"]})
    assert result["complete"]
    assert ("people.person.children", "reverse") in {
        (binding["entry_id"], binding["direction"]) for binding in result["bindings"]
    }


def test_schema_query_row_limit_retains_only_positive_incomplete_evidence_and_is_not_cached():
    graph = graph_with_rows([
        ("people.person.age", "field", "forward", "integer"),
        ("people.person.parents", "relation", "reverse", ""),
    ], row_limit=2)
    result = graph.catalog_inventory_for_backend_expr({"op": "ids", "ids": ["m.1"]})
    assert result["status"] == "limited" and not result["complete"]
    assert result["bindings"]
    graph.catalog_inventory_for_backend_expr({"op": "ids", "ids": ["m.1"]})
    assert len(graph.queries) == 2


def test_schema_query_partial_batch_failure_is_not_cached_or_claimed_complete():
    def rows(query):
        if "fb:m.2" in query:
            raise RuntimeError("Connect failed")
        return [("people.person.age", "field", "forward", "integer")]

    graph = graph_with_rows(rows, batch_size=1)
    result = graph.catalog_inventory_for_backend_expr({"op": "ids", "ids": ["m.1", "m.2"]})
    assert result["status"] == "failed" and not result["complete"]
    assert result["reason"] == "Connect failed"
    assert result["bindings"]
    assert result["query_count"] == 2
    graph.catalog_inventory_for_backend_expr({"op": "ids", "ids": ["m.1", "m.2"]})
    assert len(graph.queries) == 4


def test_schema_query_rejects_malformed_metadata_rows():
    graph = graph_with_rows([("people.person.age", "field")])
    result = graph.catalog_inventory_for_backend_expr({"op": "ids", "ids": ["m.1"]})
    assert result["status"] == "incomplete" and not result["complete"]


def test_schema_query_rejects_non_executable_predicate_rows_without_caching():
    graph = graph_with_rows([(NS + "example.invalid/predicate", "relation", "forward", "")])
    for _ in range(2):
        result = graph.catalog_inventory_for_backend_expr({"op": "ids", "ids": ["m.person"]})
        assert not result["complete"] and result["bindings"] == []
        assert result["reason"] == "schema_inventory_predicate_invalid"
    assert len(graph.queries) == 2


@pytest.mark.parametrize("expr", [
    {"op": "class", "type": "people.person"},
    {"op": "filter", "input": {"op": "class", "type": "people.person"}},
    {"op": "ids", "ids": ["m.1 } ?x ?p ?secret . {"]},
])
def test_schema_query_never_scans_large_denotation_or_interpolates_invalid_ids(expr):
    graph = graph_with_rows([])
    result = graph.catalog_inventory_for_backend_expr(expr)
    assert result["status"] == "unsupported" and not result["complete"]
    assert graph.queries == []


def test_schema_query_empty_complete_members_need_no_backend():
    graph = graph_with_rows([])
    result = graph.catalog_inventory_for_backend_expr({"op": "ids", "ids": []})
    assert result["status"] == "empty" and result["complete"]
    assert graph.queries == []


@pytest.mark.parametrize("operation", ["retrieval_ref", " Retrieval_Ref "])
def test_native_retrieval_ids_are_confined_to_metadata_compilation(operation):
    graph = graph_with_rows([("people.person.age", "field", "forward", "integer")])
    graph._backend_expr_where = FBGraphFuncs._backend_expr_where.__get__(graph)
    store = VirtuosoRetrievalMembership.__new__(VirtuosoRetrievalMembership)
    store._setup = lambda: None
    store._stored_count = lambda reference: 2
    store.iter_member_ranges = lambda expression: iter([
        {"lower_exclusive": None, "upper_inclusive": NS + "m.z", "count": 2},
    ])
    graph._retrieval_membership = lambda: store
    reference = {"op": operation, "ref": "a" * 64, "size": 2}
    expression = {"op": "union", "inputs": [reference, {"op": "ids", "ids": ["m.other"]}]}

    result = graph.catalog_inventory_for_backend_expr(reference)
    assert result["complete"]
    assert "bif:iri_to_id(STR(?__be_retrieval_member_1), 0)" in graph.queries[0]
    graph.catalog_inventory_for_backend_expr(expression)
    assert "bif:iri_to_id" not in graph.queries[1]
    assert "BIND(IRI(STR(?__be_retrieval_member_1)) AS ?x)" in graph.queries[1]
    public_pattern = graph._backend_expr_where(expression)
    assert "BIND(IRI(STR(?__be_retrieval_member_1)) AS ?x)" in public_pattern
    assert "bif:iri_to_id" not in public_pattern


def test_private_hop_uses_an_internal_join_id_without_changing_public_or_sibling_algebra():
    graph = graph_with_rows([])
    graph._backend_expr_where = FBGraphFuncs._backend_expr_where.__get__(graph)
    store = VirtuosoRetrievalMembership.__new__(VirtuosoRetrievalMembership)
    store._setup = lambda: None
    store._stored_count = lambda reference: 2
    graph._retrieval_membership = lambda: store
    reference = {"op": "retrieval_ref", "ref": "a" * 64, "size": 2}
    public = {"op": "hop", "src_expr": {"op": "ids", "ids": ["m.a"]},
              "rel": "example.edge", "reverse": True, "strict_direction": True}
    # The provided-root query remains byte-identical, including variable names.
    assert graph._backend_expr_where(public) == (
        "{ VALUES ?__be_hop_1 { fb:m.a } . } ?x fb:example.edge ?__be_hop_1 ."
    )
    private = dict(public, src_expr=reference)
    compiled = graph._backend_expr_where({"op": "union", "inputs": [private, public]})
    assert "BIND(IRI(STR(?__be_retrieval_member_2)) AS ?__be_hop_1)" in compiled
    assert "BIND(bif:iri_to_id(STR(?__be_hop_1), 0) AS ?__be_hop_id_3)" in compiled
    assert "?x fb:example.edge ?__be_hop_id_3" in compiled
    assert compiled.count("bif:iri_to_id") == 1  # No dependency leaks into the sibling.
    assert "?x fb:example.edge ?__be_hop_4" in compiled


def test_provider_adapts_both_directions_and_keeps_declared_datatypes():
    graph = graph_with_rows([
        ("people.person.age", "field", "forward", "http://www.w3.org/2001/XMLSchema#integer"),
        ("people.person.parents", "relation", "reverse", ""),
    ])
    inventory = freebase_schema_inventory(graph, scope=SchemaScope("entity", "m.person"))
    assert inventory.complete
    bindings = {(binding.entry_id, binding.direction): binding for binding in inventory.bindings}
    assert bindings[("people.person.age", "forward")].value_types == ("type.int",)
    assert bindings[("people.person.parents", "reverse")].capabilities == ("hop",)
    assert bindings[("people.person.children", "forward")].capabilities == ("filter", "hop", "project")


def test_provider_partial_member_read_does_not_inherit_complete_flag():
    graph = graph_with_rows([("people.person.age", "field", "forward", "integer")])
    inventory = freebase_schema_inventory(
        graph, scope=SchemaScope("entity_set", "S0"), member_ids=["m.person"], member_ids_complete=False,
    )
    assert not inventory.complete
    assert inventory.bindings
    assert inventory.mode == "partial_members_additive"


@pytest.mark.parametrize("entity_type", ["astronomy.star", "example.unrelated_type"])
def test_deferred_class_filter_inherits_declared_object_schema_without_reading_members(entity_type):
    graph = graph_with_rows([])
    graph.property_domain_map = {
        "example.measure": entity_type,
        "type.object.name": "type.object",
        "type.object.type": "type.object",
        "type.object.timestamp": "type.object",
        "example.unrelated_field": "example.different_type",
    }
    graph.property_range_map = {
        "example.measure": "type.float", "type.object.name": "type.text",
        "type.object.type": "type.type", "type.object.timestamp": "type.datetime",
        "example.unrelated_field": "type.text",
    }
    graph.roles = set(graph.property_domain_map)
    # Real fb_types has these topic parents but no common.topic -> type.object.
    graph.type_parents = {entity_type: ["common.topic"]}
    expr = {
        "op": "filter", "input": {"op": "class", "type": entity_type},
        "attr": "example.measure", "filter_op": "==", "value": 306.0,
    }
    inventory = freebase_schema_inventory(
        graph, scope=SchemaScope("entity_set", "Sfiltered"), backend_expr=expr,
    )
    assert not inventory.complete and graph.queries == []
    assert inventory.mode == "type_lineage_candidates"
    forward = {binding.entry_id for binding in inventory.bindings if binding.direction == "forward"}
    assert {"type.object.name", "type.object.type", "type.object.timestamp", "example.measure"} <= forward
    assert "example.unrelated_field" not in forward
    taxonomy = freebase_schema_taxonomy(graph)
    canonical_name = taxonomy.entry("type.object.name")
    assert canonical_name is not None and canonical_name.matches_public_reference("name")
    assert "project" in next(binding.capabilities for binding in inventory.bindings if binding.entry_id == canonical_name.public_id)


def test_object_root_schema_is_never_invented_or_attached_to_literal_outputs():
    graph = graph_with_rows([])
    assert "type.object" not in graph._schema_type_lineage("example.entity")
    graph.property_domain_map["type.object.name"] = "type.object"
    graph.property_range_map["type.object.name"] = "type.text"
    assert graph._schema_type_lineage("type.text") == ["type.text"]
    assert graph._schema_type_lineage("type.int") == ["type.int"]
    assert graph._schema_type_lineage("http://www.w3.org/2001/XMLSchema#string") == ["http://www.w3.org/2001/XMLSchema#string"]
    inventory = freebase_schema_inventory(
        graph, scope=SchemaScope("entity_set", "Sliteral"), backend_expr={"op": "class", "type": "type.text"},
    )
    assert "type.object.name" not in {binding.entry_id for binding in inventory.bindings}
    assert graph.queries == []


def test_local_sparql_deferred_class_filter_discloses_name_before_terminal_read():
    rdf = pytest.importorskip("rdflib")
    store = rdf.Graph()
    ns = rdf.Namespace("http://rdf.freebase.com/ns/")
    graph = graph_with_rows([])
    graph._backend_expr_where = FBGraphFuncs._backend_expr_where.__get__(graph)
    graph.property_domain_map = {f"example.entity.field_{i}": "example.entity" for i in range(32)}
    graph.property_domain_map["type.object.name"] = "type.object"
    graph.property_range_map = {key: "type.float" for key in graph.property_domain_map}
    graph.property_range_map["type.object.name"] = "type.text"
    graph.type_parents = {"example.entity": ["common.topic"]}
    graph.roles = set(graph.property_domain_map)
    for member, score in (("m.keep", 306.0), ("m.exclude", 1.0)):
        store.add((ns[member], ns["type.object.type"], ns["example.entity"]))
        store.add((ns[member], ns["example.entity.field_0"], rdf.Literal(score)))
        store.add((ns[member], ns["type.object.name"], rdf.Literal(member, lang="en")))

    def select(query):
        graph.queries.append(query)
        return list(store.query(query))

    graph._sparql_rows = select
    class_result = graph.compose_setop_expr("ClassSet", {"type": "example.entity"}, [])
    filtered = graph.compose_setop_expr(
        "Filter", {"attr": "example.entity.field_0", "op": "==", "value": 306.0},
        [class_result["backend_expr"]],
    )
    assert class_result["status"] == filtered["status"] == "deferred"
    inventory = freebase_schema_inventory(
        graph, scope=SchemaScope("entity_set", "Sfiltered"), backend_expr=filtered["backend_expr"],
    )
    taxonomy = freebase_schema_taxonomy(graph)
    view = SchemaView(
        "Sfiltered", taxonomy.digest, inventory.reachable_entry_ids,
        bindings=inventory.bindings, inventory_complete=inventory.complete,
    )
    navigator = SchemaNavigator(taxonomy)
    state = navigator.initial_state(view)
    expanded = 0
    for _ in range(12):
        decision = navigator.next_disclosure(view, state, "name", "project")
        assert decision.ok, decision.reason
        if decision.status == "ready":
            break
        transition = navigator.apply_expand(view, state, decision.category_id)
        assert transition.ok
        state = transition.state
        expanded += 1
    else:
        pytest.fail("name must be reachable through displayed schema categories")
    assert expanded > 0 and graph.queries == []
    assert "type.object.name" in navigator.frontier(view, state).visible_entry_ids
    candidates = graph.materialize_bounded_candidates(filtered["backend_expr"])
    assert candidates["complete"] and candidates["members"] == ["m.keep"]
    result = graph.read_feature_values(
        {"op": "ids", "ids": candidates["members"]}, "name", member_ids_complete=candidates["complete"],
    )
    assert result["complete"] and result["values"] == [{"value": "m.keep", "datatype": str(rdf.RDF.langString)}]
    assert len(graph.queries) == 2


def test_schema_union_subqueries_execute_language_literals_and_both_directions():
    rdf = pytest.importorskip("rdflib")
    dataset = rdf.Graph()
    fb = rdf.Namespace("http://rdf.freebase.com/ns/")
    dataset.add((fb["m.person"], fb["type.object.name"], rdf.Literal("A person", lang="en")))
    dataset.add((fb["m.person"], fb["people.person.age"], rdf.Literal(42)))
    dataset.add((fb["m.person"], fb["people.person.parents"], fb["m.parent"]))
    dataset.add((fb["m.child"], fb["people.person.parents"], fb["m.person"]))
    graph = graph_with_rows(lambda query: list(dataset.query(query)))
    result = graph.catalog_inventory_for_backend_expr({"op": "ids", "ids": ["m.person"]})
    assert result["status"] == "ok" and result["complete"]
    bindings = {(binding["entry_id"], binding["direction"]): binding for binding in result["bindings"]}
    assert bindings[("type.object.name", "forward")]["value_types"] == [str(rdf.RDF.langString)]
    assert bindings[("people.person.age", "forward")]["value_types"] == [str(rdf.XSD.integer)]
    assert bindings[("people.person.parents", "forward")]["capabilities"] == ["filter", "hop", "project"]
    assert bindings[("people.person.parents", "reverse")]["capabilities"] == ["hop"]
    assert result["query_count"] == 1


def test_public_predicate_scope_precedes_limit_and_retains_unknown_native_predicates():
    rdf = pytest.importorskip("rdflib")
    dataset = rdf.Graph()
    fb = rdf.Namespace(NS)
    person, other = fb["m.person"], fb["m.other"]
    unknown = "example.undeclared_predicate"
    dataset.add((person, fb["people.person.age"], rdf.Literal(42)))
    dataset.add((other, fb[unknown], person))
    # These would exceed the metadata limit in either direction if selected.
    external = [rdf.RDF.type, *(rdf.URIRef(f"http://rdf.freebase.com/key/test/{i}") for i in range(12))]
    for predicate in external:
        dataset.add((person, predicate, other))
        dataset.add((other, predicate, person))
    graph = graph_with_rows(lambda query: list(dataset.query(query)), row_limit=3)
    result = graph.catalog_inventory_for_backend_expr({"op": "ids", "ids": ["m.person"]})
    assert result["complete"] and not result["limited"]
    assert result["relations"] == [unknown, "people.person.age"]
    assert {(binding["entry_id"], binding["direction"]) for binding in result["bindings"]} == {
        ("people.person.age", "forward"), (unknown, "reverse"),
    }
    inventory = freebase_schema_inventory(graph, scope=SchemaScope("entity", "m.person"))
    taxonomy = freebase_schema_taxonomy(graph)
    assert inventory.complete and unknown in inventory.reachable_entry_ids
    assert taxonomy.entry(unknown) is None
    # A namespace filter must not silently hide an actual taxonomy gap.
    with pytest.raises(ValueError, match="schema_view_entry_unknown:" + unknown):
        SchemaNavigator(taxonomy).initial_state(inventory.schema_view(taxonomy.digest))
