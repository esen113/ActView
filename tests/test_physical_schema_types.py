"""Offline type index reads metadata, never graph values or inferred numbers."""
import pytest

from tot.agent.fb_graph_funcs import FBGraphFuncs, NS


def graph(rows, *, limit=20):
    backend = FBGraphFuncs.__new__(FBGraphFuncs)
    backend._schema_inventory_batch_size = 4
    backend._schema_inventory_row_limit = limit
    backend.calls = []
    backend._schema_physical_literal_datatypes = lambda identifier, limit: ([], "a" * 64)
    def query(text):
        backend.calls.append(text)
        if isinstance(rows, Exception):
            raise rows
        return rows
    backend._sparql_rows = query
    return backend


def test_real_rdf_metadata_retains_multi_types_mixed_predicates_and_no_values():
    from rdflib import Graph, Literal, Namespace
    from rdflib.namespace import XSD
    ns = Namespace(NS)
    rdf = Graph()
    for typename in ("test.person", "test.author"):
        rdf.add((ns["m.private_subject"], ns["type.object.type"], ns[typename]))
    rdf.add((ns["m.private_object"], ns["type.object.type"], ns["test.work"]))
    for value in (ns["m.private_object"], Literal("6100"), Literal(7), Literal("secret", lang="en")):
        rdf.add((ns["m.private_subject"], ns["test.mixed"], value))
    backend = graph([])
    backend._sparql_rows = lambda text: [tuple(str(cell) for cell in row) for row in rdf.query(text)]
    def literal_types(identifier, limit):
        return sorted({str(value.datatype or XSD.string) if not value.language
                       else "http://www.w3.org/1999/02/22-rdf-syntax-ns#langString"
                       for value in rdf.objects(None, ns[identifier]) if isinstance(value, Literal)}), "a" * 64
    backend._schema_physical_literal_datatypes = literal_types
    receipt = backend.schema_physical_predicate_types(["test.mixed", "test.no_occurrence"])
    assert receipt["complete"]
    mixed, empty = receipt["predicates"]
    assert mixed == {"public_id": "test.mixed", "subject_types": ["test.author", "test.person"],
        "object_types": ["test.work"], "resource_objects": True, "literal_datatypes": sorted([
            str(XSD.string), str(XSD.integer), "http://www.w3.org/1999/02/22-rdf-syntax-ns#langString",
        ])}
    assert empty == {"public_id": "test.no_occurrence", "subject_types": [],
                     "object_types": [], "literal_datatypes": [], "resource_objects": False}
    assert "secret" not in repr(receipt) and "6100" not in repr(receipt)
    assert "m.private" not in repr(receipt)
    assert "type.int" not in repr(receipt)  # Occurrence is not a declaration.
    assert receipt["snapshot_consistency"] == "not_transaction_verified"
    # Single-predicate semijoins must retain exactly the same complete types
    # as the ordinary multi-predicate join, including mixed literal/IRI data.
    assert backend.schema_physical_predicate_types(["test.mixed"])["predicates"] == [mixed]
    assert backend.schema_physical_predicate_types(["test.no_occurrence"])["predicates"] == [empty]


def test_scoped_query_no_sort_or_conversion_and_deterministic_output():
    rows = [(NS + "test.p", "subject_type", NS + "test.z"),
            (NS + "test.p", "subject_type", NS + "test.a"),
            (NS + "test.p", "subject_type", "urn:external:type")]
    backend = graph(rows)
    first = backend.schema_physical_predicate_types(["test.p"])
    assert first == graph(list(reversed(rows))).schema_physical_predicate_types(["test.p"])
    assert first["excluded_entity_type_rows"] == 1
    assert first["predicates"][0]["subject_types"] == ["test.a", "test.z"]
    query, = backend.calls
    assert query.count("VALUES ?property") == 3 and "LIMIT 21" in query
    # Actual Virtuoso compilation fails on the flat UNION of these BINDs;
    # explicit metadata-only subqueries preserve independent variable scopes.
    assert query.count("SELECT DISTINCT ?property ?kind ?target") == 4
    assert query.count("LIMIT") == 1  # No dimension may be independently cut.
    for forbidden in ("ORDER BY", "REGEX", "REPLACE", "COUNT(", "xsd:double("):
        assert forbidden not in query


@pytest.mark.parametrize("rows,reason", [
    (None, "response_invalid"),
    ([(NS + "test.other", "subject_type", NS + "test.type")], "scope_mismatch"),
    ([(NS + "test.p", "value", "secret")], "response_invalid"),
    ([(NS + "test.p", "literal_datatype", "not a URI")], "target_invalid"),
    ([(NS + "test.p", "subject_type", None)], "response_invalid"),
])
def test_bad_response_never_yields_a_partial_index(rows, reason):
    with pytest.raises(ValueError, match=reason):
        graph(rows).schema_physical_predicate_types(["test.p"])


def test_overflow_transport_failure_and_invalid_scope_do_not_publish():
    rows = [(NS + "test.p", "subject_type", NS + "test.a"),
            (NS + "test.p", "subject_type", NS + "test.b")]
    with pytest.raises(ValueError, match="overflow"):
        graph(rows, limit=1).schema_physical_predicate_types(["test.p"])
    with pytest.raises(TimeoutError):
        graph(TimeoutError()).schema_physical_predicate_types(["test.p"])
    backend = graph([])
    for scope in ([], "test.p", ["test.p"] * 5, [NS + "test.p"], [None]):
        with pytest.raises(ValueError, match="scope_invalid"):
            backend.schema_physical_predicate_types(scope)
    assert backend.calls == []
    receipt = backend.schema_physical_predicate_types(["test.p"])
    assert receipt["complete"] and receipt["predicates"][0]["subject_types"] == []


def test_http_timeout_uses_exporter_timeout_contract_without_hiding_cause():
    from requests import Timeout

    failure = Timeout("metadata request timed out")
    with pytest.raises(TimeoutError) as caught:
        graph(failure).schema_physical_predicate_types(["test.p"])
    assert caught.value.__cause__ is failure


def test_connection_failure_is_not_misclassified_as_a_splittable_timeout():
    from requests import ConnectionError

    failure = ConnectionError("backend unavailable")
    with pytest.raises(ConnectionError) as caught:
        graph(failure).schema_physical_predicate_types(["test.p"])
    assert caught.value is failure


def test_absent_optional_http_transport_does_not_convert_other_errors(monkeypatch):
    import tot.agent.fb_graph_funcs as module

    monkeypatch.setattr(module, "_HTTPTimeout", Exception)
    failure = ValueError("invalid metadata response")
    with pytest.raises(ValueError) as caught:
        graph(failure).schema_physical_predicate_types(["test.p"])
    assert caught.value is failure
