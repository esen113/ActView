"""Offline declaration pages must never become partial runtime schema."""
import copy

import pytest

from tot.agent.fb_graph_funcs import FBGraphFuncs, NS


def _graph(subjects, declarations=(), *, row_limit=10):
    graph = FBGraphFuncs.__new__(FBGraphFuncs)
    graph._schema_inventory_batch_size = 2
    graph._schema_inventory_row_limit = row_limit
    graph.roles = {"existing.property"}
    graph.queries = []

    def query(text):
        graph.queries.append(text)
        result = subjects if "SELECT DISTINCT ?property WHERE" in text else declarations
        if isinstance(result, Exception):
            raise result
        return result

    graph._sparql_rows = query
    return graph


def test_complete_page_preserves_missing_and_multiple_declarations_without_runtime_mutation():
    graph = _graph([(NS + "a.property",), (NS + "b.property",), (NS + "c.property",)], [
        (NS + "a.property", NS + "type.property.schema", NS + "a.type", "iri"),
        (NS + "a.property", NS + "type.property.expected_type", NS + "type.float", "iri"),
        (NS + "a.property", NS + "type.property.expected_type", NS + "type.int", "iri"),
    ])
    original_roles = copy.deepcopy(graph.roles)
    page = graph.schema_property_declarations_page()
    assert page["complete"] and page["has_more"] and page["next_cursor"] == "b.property"
    assert page["properties"] == [
        {"public_id": "a.property", "domain_types": ["a.type"],
         "range_types": ["type.float", "type.int"], "reverse_properties": []},
        {"public_id": "b.property", "domain_types": [], "range_types": [], "reverse_properties": []},
    ]
    assert graph.roles == original_roles
    assert "ORDER BY STR(?property) LIMIT 3" in graph.queries[0]
    assert "fb:type.object.type fb:type.property" in graph.queries[0]
    assert "fb:c.property" not in graph.queries[1]  # Lookahead isn't exported yet.
    assert "LIMIT 11" in graph.queries[1] and "VALUES ?property" in graph.queries[1]
    assert not any(word in " ".join(graph.queries) for word in ("OFFSET", "REGEX", "REPLACE", "COUNT"))
    assert "fb:type.object.name" in graph.queries[1]


@pytest.mark.parametrize("subjects", [[], [(NS + "c.property",)]])
def test_terminal_page_and_keyset_cursor(subjects):
    graph = _graph(subjects)
    page = graph.schema_property_declarations_page(after_id="b.property")
    assert page["complete"] and not page["has_more"] and page["next_cursor"] is None
    assert "STR(?property) > STR(fb:b.property)" in graph.queries[0]
    assert len(graph.queries) == (2 if subjects else 1)


@pytest.mark.parametrize("subjects", [None, [(NS + "b.property",), (NS + "a.property",)],
    [(NS + "a.property",), (NS + "a.property",)], [("a.property",)], [(NS + "a.property", "extra")]])
def test_malformed_or_unordered_page_cannot_advance_cursor(subjects):
    graph = _graph(subjects)
    with pytest.raises(ValueError):
        graph.schema_property_declarations_page()
    assert len(graph.queries) == 1


@pytest.mark.parametrize("declarations", [None, [(NS + "outside", NS + "type.property.schema", NS + "a.type", "iri")],
    [(NS + "a.property", NS + "unrequested.predicate", NS + "a.type", "iri")],
    [(NS + "a.property", NS + "type.property.schema", "literal", "non_iri")],
    [(NS + "a.property", NS + "type.property.schema", NS + "a.type", "non_iri")],
    [(NS + "a.property",)]])
def test_malformed_metadata_never_returns_partial_success(declarations):
    graph = _graph([(NS + "a.property",)], declarations)
    with pytest.raises(ValueError):
        graph.schema_property_declarations_page()


def test_metadata_overflow_and_transport_errors_do_not_return_a_cursor():
    graph = _graph([(NS + "a.property",)], [
        (NS + "a.property", NS + "type.property.schema", NS + "a.type", "iri"),
        (NS + "a.property", NS + "type.property.expected_type", NS + "type.float", "iri"),
    ], row_limit=1)
    with pytest.raises(ValueError, match="metadata_overflow"):
        graph.schema_property_declarations_page()
    for subjects, metadata in [(TimeoutError("incomplete"), []), ([(NS + "a.property",)], TimeoutError("incomplete"))]:
        graph = _graph(subjects, metadata)
        with pytest.raises(TimeoutError, match="incomplete"):
            graph.schema_property_declarations_page()


def test_bad_cursor_rejected_before_transport():
    graph = _graph([])
    with pytest.raises(ValueError):
        graph.schema_property_declarations_page(after_id='bad } UNION {')
    assert graph.queries == []


def test_public_names_and_aliases_are_schema_metadata_not_instance_values():
    graph = _graph([(NS + "example.rooms",)], [
        (NS + "example.rooms", NS + "type.property.expected_type", NS + "type.int", "iri"),
        (NS + "example.rooms", NS + "type.object.name", "Guest Rooms", "non_iri"),
        (NS + "example.rooms", NS + "common.topic.alias", "Room count", "non_iri"),
        (NS + "example.rooms", NS + "common.topic.description", "  Public\n schema prose. ", "non_iri"),
    ])
    record, = graph.schema_property_declarations_page()["properties"]
    assert record["label"] == "Guest Rooms"
    assert record["aliases"] == ["Room count"]
    assert record["description"] == "Public schema prose."
    assert record["range_types"] == ["type.int"]
    assert 'LANGMATCHES(LANG(?target), "en")' in graph.queries[1]
    assert "VALUES ?property { fb:example.rooms }" in graph.queries[1]


def test_public_text_overflow_and_nonliteral_text_fail_closed():
    graph = _graph([(NS + "example.rooms",)], [
        (NS + "example.rooms", NS + "type.object.name", NS + "unexpected.entity", "iri"),
    ])
    with pytest.raises(ValueError, match="text_invalid"):
        graph.schema_property_declarations_page()


def test_description_cut_at_whitespace_remains_loader_canonical():
    from tot.ontology.freebase_schema import FreebasePropertyDeclaration

    graph = _graph([(NS + "example.rooms",)], [
        (NS + "example.rooms", NS + "common.topic.description", "x" * 319 + " more text", "non_iri"),
    ])
    record, = graph.schema_property_declarations_page()["properties"]
    assert record["description"] == "x" * 319
    FreebasePropertyDeclaration.from_dict(record)


@pytest.mark.parametrize("identifier,term", [
    ("example.item", "fb:example.item"), ("m.abc", "fb:m.abc"),
    ("example.$0026_technology", "<" + NS + "example.$0026_technology>"),
    ("example.trailing.", "<" + NS + "example.trailing.>"),
    ("-example", "<" + NS + "-example>"),
])
def test_resource_and_relation_share_safe_iri_serialization(identifier, term):
    assert FBGraphFuncs._fb_resource_term("ns:" + identifier) == term
    assert FBGraphFuncs._rel_term(identifier) == term
    if identifier.startswith("m."):
        assert FBGraphFuncs._fb_term(identifier) == term


def test_dollar_encoded_ids_work_as_cursor_and_values_without_changing_rdf_identity():
    identifier = "example.$0026_technology"
    graph = _graph([(NS + identifier,)], [])
    page = graph.schema_property_declarations_page(after_id="example.$0025")
    assert page["properties"][0]["public_id"] == identifier
    assert "STR(<" + NS + "example.$0025>)" in graph.queries[0]
    assert "VALUES ?property { <" + NS + identifier + "> }" in graph.queries[1]
    assert FBGraphFuncs._fb_term("m.$0026") == "<" + NS + "m.$0026>"


@pytest.mark.parametrize("value", ['example.> } UNION {', 'example.name"', "example.space here", "example/backslash\\"])
def test_full_iri_fallback_does_not_accept_injection(value):
    with pytest.raises(ValueError):
        FBGraphFuncs._fb_resource_term("ns:" + value)
    with pytest.raises(ValueError):
        FBGraphFuncs._rel_term(value)
