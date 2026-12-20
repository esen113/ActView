"""Native numeric sorting and bounded lexical fallback; no live database."""

from __future__ import annotations

from decimal import Decimal

import pytest

from tot.agent.fb_graph_funcs import FBGraphFuncs


FIELD = "test.item.score"


def _backend(datatype="type.int"):
    backend = FBGraphFuncs.__new__(FBGraphFuncs)
    backend.property_range_map = {FIELD: datatype} if datatype else {}
    backend.reverse_map = {}
    backend._feature_read_candidate_limit = 10
    backend._feature_read_value_row_limit = 30
    backend._profile_emit = lambda *args, **kwargs: None
    backend.queries = []
    backend._sparql_rows = lambda query: backend.queries.append(query) or []
    return backend


def _order(*, direction="DESC", source=None, **metadata):
    return {
        "op": "orderby", "input": source if source is not None else {"op": "class", "type": "test.item"},
        "attr": FIELD, "dir": direction, **metadata,
    }


def _topk(order, k=1, *, ties=False):
    return {"op": "topk", "input": order, "k": k, "include_ties": ties}


def _assert_native(query):
    assert "isNumeric(" in query
    assert not any(token in query for token in ("REGEX(", "REPLACE(", "xsd:double(", "1e308"))


@pytest.mark.parametrize("datatype", ["type.int", "type.float"])
@pytest.mark.parametrize("direction", ["ASC", "DESC"])
@pytest.mark.parametrize("ties", [False, True])
def test_typed_numeric_sort_and_extreme_compile_without_lexical_casts(datatype, direction, ties):
    backend = _backend(datatype)
    expr = _topk(_order(direction=direction), ties=ties)
    where = backend._backend_expr_where(expr)
    _assert_native(where)
    assert ("MIN(" if direction == "ASC" else "MAX(") in where
    assert backend.queries == []
    deferred = backend.compose_orderby_expr(expr["input"]["input"], attr=FIELD, direction=direction)
    assert deferred["status"] == "deferred" and backend.queries == []
    assert deferred["backend_expr"]["value_type"] == datatype


@pytest.fixture
def rdf_backend():
    rdflib = pytest.importorskip("rdflib", reason="use the existing isolated local RDF test target")

    def make(datatype="type.int"):
        backend = _backend(datatype)
        store = rdflib.Graph()
        ns = rdflib.Namespace("http://rdf.freebase.com/ns/")

        def add(identifier, *values):
            store.add((ns[identifier], ns["type.object.type"], ns["test.item"]))
            for value in values:
                literal = value if isinstance(value, (rdflib.Literal, rdflib.URIRef)) else rdflib.Literal(value)
                store.add((ns[identifier], ns[FIELD], literal))

        def select(query):
            backend.queries.append(query)
            return [tuple(str(value) if value is not None else None for value in row) for row in store.query(query)]

        backend._sparql_rows = select
        return backend, add

    return make


@pytest.mark.parametrize("direction,expected", [
    ("ASC", ["m.low", "m.multi", "m.tie", "m.huge", "m.bad", "m.nan", "m.none"]),
    ("DESC", ["m.huge", "m.multi", "m.tie", "m.low", "m.bad", "m.nan", "m.none"]),
])
def test_local_native_sort_preserves_large_integers_multivalues_and_missing_last(rdf_backend, direction, expected):
    backend, add = rdf_backend()
    add("m.low", -(10 ** 310))
    add("m.huge", 10 ** 310)
    add("m.multi", 1, 20)
    add("m.tie", 20)
    add("m.bad", "10,000")
    add("m.nan", float("nan"))
    add("m.none")
    result = backend.materialize_backend_expr(_order(direction=direction), sample_limit=10)
    assert result["status"] == "ok", result
    assert result["members"] == expected
    assert not result["members_limited"]
    _assert_native(backend.queries[0])
    selected = backend.materialize_backend_expr(_topk(_order(direction=direction), 2))
    assert selected["members"] == expected[:2]


@pytest.mark.parametrize("datatype,values", [
    ("type.int", [9007199254740993, 9007199254740993, 9007199254740992]),
    ("type.float", [1.5, 1.5, 1.25]),
    ("http://www.w3.org/2001/XMLSchema#decimal", [Decimal("1.0000000000000001"), Decimal("1.0000000000000001"), Decimal("1")]),
])
def test_local_native_ties_use_exact_numeric_values_in_materialized_and_composed_paths(rdf_backend, datatype, values):
    backend, add = rdf_backend(datatype)
    for identifier, value in zip(("m.a", "m.b", "m.c"), values):
        add(identifier, value)
    add("m.a", -10)
    add("m.missing")
    expr = _topk(_order(), ties=True)
    result = backend.materialize_backend_expr(expr, sample_limit=10)
    assert result["status"] == "ok" and result["members"] == ["m.a", "m.b"], result
    assert len(backend.queries) == 1  # Native extreme binding never leaves the query.
    for query in backend.queries:
        _assert_native(query)
    where = backend._backend_expr_where(expr)
    composed = backend._sparql_rows(
        "PREFIX fb: <http://rdf.freebase.com/ns/> PREFIX xsd: <http://www.w3.org/2001/XMLSchema#> "
        + f"SELECT DISTINCT ?x WHERE {{ {where} }}"
    )
    assert {row[0].rsplit("/", 1)[-1] for row in composed} == {"m.a", "m.b"}


@pytest.mark.parametrize("direction", ["ASC", "DESC"])
def test_float_ties_never_roundtrip_extreme_through_client(direction):
    backend = _backend("type.float")

    def query(text):
        backend.queries.append(text)
        # A transport cannot safely reconstruct this RDF float from a Python
        # scalar. Demand the shared composed aggregate join, not a second
        # equality query against a stringified MIN/MAX result.
        assert "SELECT DISTINCT ?x" in text
        assert ("MIN(" if direction == "ASC" else "MAX(") in text
        assert "?__be_tie_best_" in text
        assert "1.679999947547" not in text
        return [("http://rdf.freebase.com/ns/m.a",), ("http://rdf.freebase.com/ns/m.b",)]

    backend._sparql_rows = query
    result = backend.materialize_backend_expr(_topk(_order(direction=direction), ties=True), sample_limit=1)
    assert len(backend.queries) == 1
    assert result["members"] == ["m.a"]
    assert result["members_limited"] is True


def test_local_typed_order_overflow_is_not_reported_as_complete_topk(rdf_backend):
    backend, add = rdf_backend()
    for index in range(4):
        add(f"m.item{index}", index)
    result = backend.materialize_backend_expr(_topk(_order(), 4), sample_limit=2)
    assert result["members_limited"] is True
    assert result["members"] == ["m.item3", "m.item2"]


@pytest.mark.parametrize("direction,expected", [
    ("ASC", ["m.percent", "m.multi", "m.equal", "m.bad", "m.none"]),
    ("DESC", ["m.equal", "m.multi", "m.percent", "m.bad", "m.none"]),
])
def test_local_lexical_order_uses_complete_bounded_reads_and_decimal_normalization(rdf_backend, direction, expected):
    backend, add = rdf_backend("")
    add("m.multi", "1,200", "1e3")
    add("m.equal", "1200.0")
    add("m.percent", "125%")
    add("m.bad", "not numeric")
    add("m.none")
    result = backend.materialize_backend_expr(_order(direction=direction), sample_limit=10)
    assert result["status"] == "ok" and result["complete"], result
    assert result["members"] == expected
    assert result["debug"]["strategy"] == "bounded_numeric_order"
    assert result["debug"]["query_count"] == 2
    assert "SELECT DISTINCT ?x" in backend.queries[0]
    assert backend.queries[0].endswith("LIMIT 11")
    assert "VALUES ?x" in backend.queries[1]
    assert backend.queries[1].endswith("LIMIT 31")
    assert not any(token in query for query in backend.queries for token in (
        "ORDER BY", "REGEX(", "REPLACE(", "xsd:double(", "MIN(", "MAX(",
    ))
    tied = backend.materialize_backend_expr(_topk(_order(), ties=True))
    assert tied["members"] == ["m.equal", "m.multi"]


def test_local_shared_reader_preserves_sparse_and_nonliteral_members_with_multivalues(rdf_backend):
    rdflib = pytest.importorskip("rdflib")
    backend, add = rdf_backend("")
    add("m.present", "", "12")
    add("m.missing")
    add("m.resource", rdflib.URIRef("http://rdf.freebase.com/ns/m.object"))
    source = {"op": "ids", "ids": ["m.present", "m.missing", "m.resource"]}
    receipt = backend.read_feature_values(source, FIELD, member_ids_complete=True)
    assert receipt["complete"], receipt
    assert len(receipt["records"]) == 4
    assert {record["id"] for record in receipt["records"]} == set(source["ids"])
    assert {record["id"] for record in receipt["records"] if not record["present"]} == {"m.missing", "m.resource"}
    assert {value["value"] for value in receipt["values"]} == {"", "12"}
    ordered = backend.materialize_backend_expr(_order(source=source))
    assert ordered["complete"] and ordered["members"] == ["m.present", "m.missing", "m.resource"]


def test_lexical_complete_missing_rows_sort_last_and_missing_transport_rows_fail_closed():
    backend = _backend("")
    source = {"op": "ids", "ids": ["m.present", "m.missing", "m.invalid"]}
    rows = [
        ("m.present", "12", "http://www.w3.org/2001/XMLSchema#string", "1"),
        ("m.missing", "", "", "0"),
        ("m.invalid", "not numeric", "http://www.w3.org/2001/XMLSchema#string", "1"),
    ]
    backend._sparql_rows = lambda query: backend.queries.append(query) or list(rows)
    result = backend.materialize_backend_expr(_order(source=source))
    assert result["complete"] and result["members"] == ["m.present", "m.invalid", "m.missing"]
    # Transport must attest every requested member, including a missing field.
    # A VALUES/OPTIONAL engine that drops the absent row cannot supply proof.
    rows.pop(1)
    incomplete = backend.materialize_backend_expr(_order(source=source))
    assert not incomplete["complete"] and incomplete["members"] == []
    assert incomplete["reason"] == "feature_read_member_coverage_incomplete"


def test_explicit_lexical_storage_is_preserved_and_does_not_change_typed_default(rdf_backend):
    backend, add = rdf_backend("type.float")
    add("m.a", "1,200")
    source = {"op": "ids", "ids": ["m.a"]}
    compiled = backend.compose_setop_expr(
        "OrderBy", {"attr": FIELD, "dir": "DESC", "numeric_storage": "lexical"}, [source],
    )
    assert compiled["status"] == "deferred" and backend.queries == []
    assert compiled["backend_expr"]["numeric_storage"] == "lexical"
    result = backend.materialize_backend_expr(_topk(compiled["backend_expr"], ties=True))
    assert result["members"] == ["m.a"] and result["complete"]
    assert len(backend.queries) == 1 and "VALUES ?x" in backend.queries[0]
    typed = backend.materialize_backend_expr(_topk(_order(source=source), ties=True))
    assert typed["status"] == "empty" and typed["members"] == []


def test_unknown_numeric_topk_cannot_compile_a_global_lexical_query():
    backend = _backend("")
    expr = _topk(_order(), ties=True)
    with pytest.raises(ValueError, match="numeric_order_requires_bounded_candidates"):
        backend._backend_expr_where(expr)
    assert backend.queries == []


@pytest.mark.parametrize("source,reason", [
    ({"op": "ids", "ids": ["m.a"], "members_limited": True}, "feature_read_candidates_incomplete"),
    ({"op": "ids", "ids": ["m.a", "m.b", "m.c"]}, "feature_read_candidate_budget_exceeded"),
])
def test_lexical_order_rejects_partial_and_oversized_ids_before_any_query(source, reason):
    backend = _backend("")
    backend._feature_read_candidate_limit = 2
    result = backend.materialize_backend_expr(_order(source=source))
    assert result["reason"] == reason
    assert result["members"] == [] and not result["complete"] and result["members_limited"]
    assert backend.queries == []


@pytest.mark.parametrize("source", [{"op": "ids"}, {"op": "ids", "ids": None}, {"op": "ids", "ids": "m.a"}])
def test_lexical_order_invalid_ids_are_not_a_complete_empty_scope(source):
    backend = _backend("")
    result = backend.materialize_backend_expr(_order(source=source))
    assert result["status"] == "unsupported" and not result["complete"]
    assert result["reason"] == "numeric_order_input_ids_invalid"
    assert backend.queries == []


def test_lexical_order_complete_empty_scope_needs_no_query():
    backend = _backend("")
    result = backend.materialize_backend_expr(_order(source={"op": "ids", "ids": []}))
    assert result["status"] == "empty" and result["complete"] and result["members"] == []
    assert backend.queries == []


def test_local_lexical_topk_visits_overflow_pages_before_selecting(rdf_backend):
    backend, add = rdf_backend("")
    backend._feature_read_candidate_limit = 2
    for index, identifier in enumerate(("m.a", "m.b", "m.c")):
        add(identifier, str(index + 10))
    result = backend.materialize_backend_expr(_topk(_order()))
    assert result["members"] == ["m.c"] and result["complete"], result
    assert result["debug"]["candidate_count"] == 3
    assert result["debug"]["candidates_complete"] is True
    assert any("VALUES ?x" in query for query in backend.queries)


def test_local_lexical_value_row_overflow_discards_all_results(rdf_backend):
    backend, add = rdf_backend("")
    backend._feature_read_value_row_limit = 1
    add("m.a", "12", "13")
    result = backend.materialize_backend_expr(_order(source={"op": "ids", "ids": ["m.a"]}))
    assert result["reason"] == "feature_read_value_budget_exceeded"
    assert result["members"] == [] and not result["complete"]
    assert len(backend.queries) == 1


def test_local_lexical_tie_output_overflow_does_not_publish_partial_winners(rdf_backend):
    backend, add = rdf_backend("")
    for identifier in ("m.a", "m.b", "m.c"):
        add(identifier, "12")
    result = backend.materialize_backend_expr(_topk(_order(), ties=True), sample_limit=2)
    assert result["reason"] == "numeric_order_result_budget_exceeded"
    assert result["members"] == [] and not result["complete"] and result["members_limited"]


@pytest.mark.parametrize("source", [{"op": "ids", "ids": ["m.a"]}, {"op": "class", "type": "test.item"}])
def test_lexical_order_backend_failure_never_becomes_empty_or_partial_order(source):
    backend = _backend("")

    def fail(query):
        backend.queries.append(query)
        raise RuntimeError("test transport failed")

    backend._sparql_rows = fail
    result = backend.materialize_backend_expr(_order(source=source))
    assert result["status"] == "failed" and not result["complete"]
    assert result["members"] == [] and result["members_limited"]
    assert len(backend.queries) == 1


@pytest.mark.parametrize("direction", ["ASC", "DESC"])
@pytest.mark.parametrize("datatype", ["type.int", "type.datetime", "type.text"])
def test_compound_and_ids_order_match_with_missing_multivalues_and_topk(rdf_backend, direction, datatype):
    import datetime
    backend, add = rdf_backend(datatype)
    def value(number):
        if datatype == "type.datetime":
            return datetime.datetime(2000 + number, 1, 1, tzinfo=datetime.timezone.utc)
        return str(number) if datatype == "type.text" else number
    add("m.a", value(2))
    add("m.b", value(1), value(4))
    add("m.c", value(3))
    add("m.none")
    ids = {"op": "ids", "ids": ["m.a", "m.b", "m.c", "m.none"]}
    compound = {"op": "intersect", "inputs": [
        {"op": "union", "inputs": [ids, {"op": "ids", "ids": ["m.b"]}]},
        {"op": "class", "type": "test.item"}]}
    expected = ["m.b", "m.a", "m.c", "m.none"] if direction == "ASC" else ["m.b", "m.c", "m.a", "m.none"]
    for source in (ids, compound):
        ordered = backend.materialize_backend_expr(_order(direction=direction, source=source))
        assert ordered["members"] == expected, ordered
        expr = _topk(_order(direction=direction, source=source), 2)
        materialized = backend.materialize_backend_expr(expr)
        assert materialized["members"] == expected[:2], materialized
        where = backend._backend_expr_where(expr)
        rows = backend._sparql_rows("PREFIX fb: <http://rdf.freebase.com/ns/> PREFIX xsd: <http://www.w3.org/2001/XMLSchema#> "
            + f"SELECT DISTINCT ?x WHERE {{ {where} }}")
        assert {row[0].rsplit("/", 1)[-1] for row in rows} == set(expected[:2])
