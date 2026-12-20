"""Complete keyset partitions and unchanged default membership patterns."""
from __future__ import annotations

import json

import pytest

from tot.agent.virtuoso_retrieval_membership import (
    DEFAULT_MAP_IRI, GRAPH_IRI, MAP_IRI, MEMBER_IRI, MEMBER_TABLE, RESULT_PREFIX,
    VirtuosoRetrievalMembership,
)


REF = "a" * 64


class _Cursor:
    def __init__(self, pages):
        self.pages = iter(pages)
        self.queries = []
        self.closed = False

    def execute(self, query, *parameters):
        self.queries.append((query, parameters))
        self.row = next(self.pages)
        if isinstance(self.row, Exception):
            raise self.row

    def fetchone(self):
        return self.row

    def close(self):
        self.closed = True


class _Connection:
    def __init__(self, pages):
        self.page_cursor = _Cursor(pages)

    def cursor(self):
        return self.page_cursor


def _store(pages=(), *, size=3):
    connection = _Connection(pages)
    store = VirtuosoRetrievalMembership(connection)
    store._ready = True
    store._stored_count = lambda ref: size
    return store, connection.page_cursor, {"op": "retrieval_ref", "ref": REF, "size": size}


def test_ranges_cover_every_member_once_and_confirm_eof_after_the_published_count():
    store, cursor, expression = _store([("urn:b", 2), ("urn:z", 1), (None, 0)])
    ranges = tuple(store.iter_member_ranges(expression, batch_size=2))
    assert ranges == (
        {"lower_exclusive": None, "upper_inclusive": "urn:b", "count": 2},
        {"lower_exclusive": "urn:b", "upper_inclusive": "urn:z", "count": 1},
    )
    members = ["urn:A", "urn:b", "urn:z"]
    selected = [member for page in ranges for member in members
                if (page["lower_exclusive"] is None or page["lower_exclusive"] < member)
                and member <= page["upper_inclusive"]]
    assert selected == members and sum(page["count"] for page in ranges) == expression["size"]
    assert len(cursor.queries) == 3 and cursor.closed
    assert [parameters for _, parameters in cursor.queries] == [(REF,), (REF, "urn:b"), (REF, "urn:z")]
    first, second, eof = [query for query, _ in cursor.queries]
    assert f"SELECT TOP 2 MEMBER_URI FROM {MEMBER_TABLE}" in first
    assert first.startswith("SELECT MAX(page.MEMBER_URI), COUNT(*) FROM (")
    assert "MEMBER_URI > ?" not in first
    assert "MEMBER_URI > ? ORDER BY MEMBER_URI" in second
    assert second == eof
    assert expression == {"op": "retrieval_ref", "ref": REF, "size": 3}


def test_empty_published_scope_still_requires_a_complete_empty_page():
    store, cursor, expression = _store([(None, 0)], size=0)
    assert tuple(store.iter_member_ranges(expression)) == ()
    assert len(cursor.queries) == 1 and cursor.closed


@pytest.mark.parametrize("pages,error", [
    ([(None, 0)], "count_mismatch"),
    ([("urn:b", 2), (None, 0)], "count_mismatch"),
    ([("urn:b", 2), ("urn:z", 2)], "count_mismatch"),
    ([("urn:b", 2), ("urn:b", 1)], "boundary_invalid"),
    ([("urn:b", 2), ("urn:a", 1)], "boundary_invalid"),
    ([(None, 1)], "boundary_invalid"),
    ([("", 1)], "boundary_invalid"),
    ([(123, 1)], "boundary_invalid"),
    ([("urn:b", 0)], "page_invalid"),
    ([(None, -1)], "page_invalid"),
    ([("urn:b", 3)], "page_invalid"),
    ([("urn:b", True)], "page_invalid"),
    ([("urn:b", "2")], "page_invalid"),
    ([("urn:b", 1.5)], "page_invalid"),
    ([None], "page_invalid"),
    ([()], "page_invalid"),
    ([("urn:b", 1, "extra")], "page_invalid"),
])
def test_bad_pages_cannot_complete_a_scope_or_cache_a_partial_prefix(pages, error):
    store, cursor, expression = _store(pages)
    with pytest.raises(RuntimeError, match="retrieval_membership_range_" + error):
        tuple(store.iter_member_ranges(expression, batch_size=2))
    assert cursor.closed


def test_an_extra_page_after_reaching_the_expected_count_is_not_ignored():
    store, cursor, expression = _store([("urn:b", 2), ("urn:c", 1)], size=2)
    iterator = store.iter_member_ranges(expression, batch_size=2)
    assert next(iterator)["count"] == 2
    with pytest.raises(RuntimeError, match="count_mismatch"):
        next(iterator)
    assert len(cursor.queries) == 2 and cursor.closed


def test_late_database_failure_propagates_and_closes_the_cursor():
    error = TimeoutError("range_query_timeout")
    store, cursor, expression = _store([("urn:b", 2), error])
    iterator = store.iter_member_ranges(expression, batch_size=2)
    assert next(iterator)["count"] == 2
    with pytest.raises(TimeoutError, match="range_query_timeout"):
        next(iterator)
    assert cursor.closed


def test_abandoning_iteration_closes_resources_without_asserting_complete_coverage():
    store, cursor, expression = _store([("urn:b", 2), ("urn:z", 1), (None, 0)])
    iterator = store.iter_member_ranges(expression, batch_size=2)
    assert next(iterator)["count"] == 2
    iterator.close()
    assert cursor.closed and len(cursor.queries) == 1


@pytest.mark.parametrize("batch_size", [0, -1, True, 1.5, "2"])
def test_invalid_batch_budget_never_issues_a_range_query(batch_size):
    store, cursor, expression = _store()
    with pytest.raises(ValueError, match="range_batch_size_invalid"):
        tuple(store.iter_member_ranges(expression, batch_size=batch_size))
    assert cursor.queries == []


@pytest.mark.parametrize("expression", [None, {}, {"ref": "not-a-ref", "size": 3},
                                         {"ref": REF, "size": -1}, {"ref": REF, "size": True}])
def test_pattern_and_ranges_share_reference_validation(expression):
    store, cursor, _ = _store()
    with pytest.raises(ValueError, match="reference_invalid"):
        store.pattern(expression, "?x", "?member")
    with pytest.raises(ValueError, match="reference_invalid"):
        tuple(store.iter_member_ranges(expression))
    assert cursor.queries == []


@pytest.mark.parametrize("stored_count", [None, 2])
def test_pattern_and_ranges_reject_an_unpublished_or_mismatched_reference(stored_count):
    store, cursor, expression = _store()
    store._stored_count = lambda ref: stored_count
    with pytest.raises(ValueError, match="reference_unavailable"):
        store.pattern(expression, "?x", "?member")
    with pytest.raises(ValueError, match="reference_unavailable"):
        tuple(store.iter_member_ranges(expression))
    assert cursor.queries == []


@pytest.mark.parametrize("metadata_only,iri", [
    (False, "IRI(STR(?member))"), (True, "bif:iri_to_id(STR(?member), 0)"),
])
def test_default_pattern_is_byte_compatible(metadata_only, iri):
    store, _, expression = _store()
    expected = (f"QUAD MAP <{MAP_IRI}> {{ GRAPH <{GRAPH_IRI}> {{ "
                f"<{RESULT_PREFIX}{REF}> <{MEMBER_IRI}> ?member . }} }} BIND({iri} AS ?x)")
    assert store.pattern(expression, "?x", "?member", metadata_only=metadata_only) == expected
    assert store.pattern(expression, "?x", "?member", metadata_only=metadata_only,
                         member_range=None) == expected
    assert DEFAULT_MAP_IRI == "http://www.openlinksw.com/schemas/virtrdf#DefaultQuadMap"


@pytest.mark.parametrize("lower", [None, 'urn:a"\\'])
def test_range_filter_uses_the_same_literal_variable_before_iri_conversion(lower):
    store, _, expression = _store()
    upper = 'urn:z"\\'
    page = {"lower_exclusive": lower, "upper_inclusive": upper, "count": 2}
    query = store.pattern(expression, "?x", "?member", metadata_only=True, member_range=page)
    bounds = f"STR(?member) <= {json.dumps(upper)}"
    if lower is not None:
        bounds = f"STR(?member) > {json.dumps(lower)} && " + bounds
    assert f"FILTER({bounds}) BIND(bif:iri_to_id(STR(?member), 0) AS ?x)" in query
    assert query.index("FILTER(") < query.index("BIND(")
    assert expression == {"op": "retrieval_ref", "ref": REF, "size": 3}


@pytest.mark.parametrize("typed_string", [False, True])
def test_emitted_lexical_ranges_cover_adjacent_pages_once_without_changing_case(typed_string):
    rdf = pytest.importorskip("rdflib")
    members = ["urn:g.0", "urn:m.0", "urn:m.10", "urn:m.2", "urn:m.A", "urn:m.Z",
               "urn:m._", "urn:m.a", "urn:m.z"]
    store, _, expression = _store(size=len(members))
    values = " ".join(rdf.Literal(member, datatype=rdf.XSD.string if typed_string else None).n3()
                      for member in members)
    selected = []
    for lower, upper, expected in ((None, members[2], members[:3]),
                                   (members[2], members[5], members[3:6]),
                                   (members[5], members[-1], members[6:])):
        page = {"lower_exclusive": lower, "upper_inclusive": upper, "count": len(expected)}
        pattern = store.pattern(expression, "?x", "?member", member_range=page)
        # Execute the actual emitted FILTER over the private map's literal
        # values; QUAD MAP syntax and SQL index planning remain integration work.
        boundary = pattern.split(" FILTER(", 1)[1].split(") BIND(", 1)[0]
        query = "SELECT ?member WHERE { VALUES ?member { " + values + " } FILTER(" + boundary + ") }"
        actual = sorted(str(row[0]) for row in rdf.Graph().query(query))
        assert actual == expected and len(actual) == page["count"]
        selected.extend(actual)
    assert selected == members and len(selected) == len(set(selected))


@pytest.mark.parametrize("page", [
    {}, {"upper_inclusive": "urn:b", "count": 1},
    {"lower_exclusive": None, "upper_inclusive": None, "count": 1},
    {"lower_exclusive": "", "upper_inclusive": "urn:b", "count": 1},
    {"lower_exclusive": "urn:b", "upper_inclusive": "urn:b", "count": 1},
    {"lower_exclusive": "urn:z", "upper_inclusive": "urn:b", "count": 1},
    {"lower_exclusive": None, "upper_inclusive": "urn:b", "count": 0},
    {"lower_exclusive": None, "upper_inclusive": "urn:b", "count": 4},
    {"lower_exclusive": None, "upper_inclusive": "urn:b", "count": True},
])
def test_pattern_rejects_invalid_range_metadata(page):
    store, _, expression = _store()
    with pytest.raises(ValueError, match="range_invalid"):
        store.pattern(expression, "?x", "?member", member_range=page)
