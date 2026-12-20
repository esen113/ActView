"""Terminal bounded ID receipts, not previews or field-value probes."""

from __future__ import annotations

import pytest

from tot.agent.fb_graph_funcs import FBGraphFuncs


def _backend(rows=()):
    backend = FBGraphFuncs.__new__(FBGraphFuncs)
    backend.property_range_map = {"test.entity.score": "type.int"}
    backend.reverse_map = {}
    backend.queries = []
    backend._feature_read_candidate_limit = 2
    backend._sparql_rows = lambda query: backend.queries.append(query) or list(rows)
    backend.get_feature = lambda *args: pytest.fail("candidate materialization must not read values")
    return backend


def _filtered_expr():
    return {
        "op": "filter", "input": {"op": "class", "type": "test.entity"},
        "attr": "test.entity.score", "filter_op": ">", "value": 10,
    }


def test_complete_candidate_receipt_does_not_sort_globally_or_project_values():
    backend = _backend([("m.z",), ("m.a",)])
    result = backend.materialize_bounded_candidates(_filtered_expr())
    assert result["status"] == "ok" and result["complete"]
    assert result["members"] == ["m.a", "m.z"]
    assert result["exact_size"] == 2 and not result["members_limited"]
    assert result["backend_expr"] == _filtered_expr()
    assert len(result["backend_expression_digest"]) == 64
    assert result["debug"]["query_count"] == 1
    assert len(result["debug"]["query_digest"]) == 64
    query = backend.queries[0]
    assert "SELECT DISTINCT ?x WHERE" in query and query.endswith("LIMIT 3")
    assert "fb:type.object.type fb:test.entity" in query
    assert "fb:test.entity.score" in query and "isNumeric(" in query
    assert not any(token in query for token in ("ORDER BY", "SELECT ?value", "COUNT(", "REGEX(", "REPLACE("))


def test_unordered_transport_changes_neither_complete_members_nor_query_digest():
    first = _backend([("m.z",), ("m.a",)]).materialize_bounded_candidates(_filtered_expr())
    second = _backend([("m.a",), ("m.z",)]).materialize_bounded_candidates(_filtered_expr())
    assert first == second


def test_odbc_driver_rows_normalize_at_transport_before_strict_candidate_validation():
    from types import SimpleNamespace

    class DriverRow:
        """DB-API positional row, deliberately neither list nor tuple."""

        def __init__(self, *cells):
            self.cells = cells

        def __len__(self):
            return len(self.cells)

        def __getitem__(self, index):
            return self.cells[index]

    backend = _backend()
    driver_rows = [DriverRow("http://rdf.freebase.com/ns/m.member")]
    backend._cur = SimpleNamespace(
        execute=lambda query: backend.queries.append(query),
        fetchall=lambda: driver_rows,
    )
    backend._http = None
    backend.sparql_url = None
    backend._sparql_rows = FBGraphFuncs._sparql_rows.__get__(backend)
    result = backend.materialize_bounded_candidates(_filtered_expr())
    assert result["complete"] and result["members"] == ["m.member"]
    assert len(backend.queries) == 1
    # Normalization must not hide an incorrect SELECT shape or bad IDs.
    for invalid in (DriverRow(), DriverRow("m.member", "unexpected column"), DriverRow(None)):
        driver_rows[:] = [invalid]
        rejected = backend.materialize_bounded_candidates(_filtered_expr())
        assert not rejected["complete"] and rejected["members"] == []
        assert rejected["reason"] == "candidate_materialization_row_invalid"
    driver_rows[:] = [DriverRow("not-a-resource")]
    rejected = backend.materialize_bounded_candidates(_filtered_expr())
    assert not rejected["complete"] and rejected["reason"] == "candidate_materialization_id_invalid"


def test_overflow_discards_every_partial_id_including_debug():
    backend = _backend([("m.partial_a",), ("m.partial_b",), ("m.partial_c",)])
    result = backend.materialize_bounded_candidates(_filtered_expr())
    assert result["status"] == "incomplete" and not result["complete"]
    assert result["reason"] == "candidate_materialization_budget_exceeded"
    assert result["members"] == [] and result["exact_size"] is None
    assert result["members_limited"] is True
    assert "m.partial" not in str(result)
    assert backend.queries[0].endswith("LIMIT 3")


@pytest.mark.parametrize("rows, reason", [
    ([("m.valid",), ()], "candidate_materialization_row_invalid"),
    ([("m.valid",), ("m.extra", "field_value")], "candidate_materialization_row_invalid"),
    ([("m.valid",), ("literal-not-an-id",)], "candidate_materialization_id_invalid"),
])
def test_invalid_transport_rows_cannot_be_silently_dropped(rows, reason):
    result = _backend(rows).materialize_bounded_candidates(_filtered_expr())
    assert not result["complete"] and result["members"] == []
    assert result["reason"] == reason


def test_backend_failure_returns_digest_but_no_candidates():
    backend = _backend()

    def fail(query):
        backend.queries.append(query)
        raise RuntimeError("fixture_connection_failed")

    backend._sparql_rows = fail
    result = backend.materialize_bounded_candidates(_filtered_expr())
    assert result["status"] == "failed" and result["members"] == []
    assert not result["complete"]
    assert result["reason"] == "candidate_materialization_backend_failed"
    assert len(result["debug"]["query_digest"]) == 64


def test_empty_result_has_complete_receipt_and_no_false_overflow():
    backend = _backend()
    result = backend.materialize_bounded_candidates(_filtered_expr())
    assert result["status"] == "empty" and result["complete"]
    assert result["members"] == [] and result["exact_size"] == 0
    assert result["debug"]["query_count"] == 1


@pytest.mark.parametrize("expression", [
    {"op": "ids", "ids": []},
    {"op": "topk", "input": {"op": "class", "type": "test.entity"}, "k": 0},
])
def test_proved_empty_expression_needs_no_transport_query(expression):
    backend = _backend()
    result = backend.materialize_bounded_candidates(expression)
    assert result["status"] == "empty" and result["complete"]
    assert result["debug"]["query_count"] == 0 and backend.queries == []


@pytest.mark.parametrize("ids", [[], (), set()])
def test_expression_compiler_preserves_explicit_complete_empty_denotation(ids):
    assert _backend()._backend_expr_where({"op": "ids", "ids": ids}) == "FILTER(1 = 0)"


@pytest.mark.parametrize("expression", [
    {"op": "ids"},
    {"op": "ids", "ids": None},
    {"op": "ids", "ids": [None]},
    {"op": "ids", "ids": ""},
    {"op": "ids", "ids": [], "members_limited": True},
])
def test_expression_compiler_does_not_turn_missing_invalid_or_partial_ids_into_empty(expression):
    with pytest.raises(ValueError):
        _backend()._backend_expr_where(expression)


def test_explicit_preview_and_unknown_numeric_compilation_fail_closed():
    backend = _backend()
    partial = backend.materialize_bounded_candidates({"op": "ids", "ids": ["m.preview"], "members_limited": True})
    assert partial["reason"] == "candidate_materialization_input_incomplete"
    assert not partial["complete"] and partial["members"] == []
    nested = _filtered_expr()
    nested["input"] = {"op": "ids", "ids": ["m.preview"], "members_limited": True}
    rejected = backend.materialize_bounded_candidates(nested)
    assert rejected["reason"] == "candidate_materialization_input_incomplete"
    assert not rejected["complete"] and rejected["members"] == []
    expression = _filtered_expr()
    expression["attr"] = "test.entity.undeclared_numeric"
    unsupported = backend.materialize_bounded_candidates(expression)
    assert unsupported["status"] == "unsupported"
    assert unsupported["reason"] == "numeric_filter_requires_bounded_candidates"
    assert backend.queries == []


@pytest.mark.parametrize("limit", [0, -1, "not-a-budget"])
def test_invalid_budget_never_reaches_backend(limit):
    backend = _backend()
    result = backend.materialize_bounded_candidates(_filtered_expr(), candidate_limit=limit)
    assert result["status"] == "unsupported" and not result["complete"]
    assert backend.queries == []


def test_standalone_orderby_does_not_add_unnecessary_ordering_to_id_inventory():
    backend = _backend([("m.a",)])
    expression = {"op": "orderby", "input": _filtered_expr(), "attr": "test.entity.score", "dir": "DESC"}
    result = backend.materialize_bounded_candidates(expression)
    assert result["complete"]
    assert "ORDER BY" not in backend.queries[0]
    assert result["backend_expr"] == expression


@pytest.fixture
def local_rdf():
    rdflib = pytest.importorskip("rdflib", reason="local SPARQL acceptance uses an isolated rdflib target")
    backend = _backend()
    store = rdflib.Graph()
    ns = rdflib.Namespace("http://rdf.freebase.com/ns/")
    for identifier, value in (("m.low", 5), ("m.mid", 15), ("m.high", 25)):
        store.add((ns[identifier], ns["type.object.type"], ns["test.entity"]))
        store.add((ns[identifier], ns["test.entity.score"], rdflib.Literal(value)))
        store.add((ns[identifier], ns["type.object.name"], rdflib.Literal(identifier, lang="en")))

    def select(query):
        backend.queries.append(query)
        return [tuple(str(value) for value in row) for row in store.query(query)]

    backend._sparql_rows = select
    backend.rdf_store = store
    return backend


def test_local_sparql_terminal_ids_then_feature_read_is_complete(local_rdf):
    candidates = local_rdf.materialize_bounded_candidates(_filtered_expr())
    assert candidates["complete"] and candidates["members"] == ["m.high", "m.mid"]
    assert len(local_rdf.queries) == 1
    assert "ORDER BY" not in local_rdf.queries[0]
    read = local_rdf.read_feature_values(
        {"op": "ids", "ids": candidates["members"]}, "name", member_ids_complete=candidates["complete"],
    )
    assert read["complete"]
    assert [row["value"] for row in read["values"]] == ["m.high", "m.mid"]
    assert len(local_rdf.queries) == 2
    assert "VALUES ?x { fb:m.high fb:m.mid }" in local_rdf.queries[1]


def test_local_sparql_topk_of_complete_empty_expression_stays_empty(local_rdf):
    result = local_rdf.materialize_bounded_candidates({
        "op": "topk", "input": {"op": "ids", "ids": []}, "k": 1,
    })
    assert result["status"] == "empty" and result["complete"]
    assert result["members"] == [] and result["exact_size"] == 0
    assert len(local_rdf.queries) == 1


def test_local_sparql_overflow_cannot_become_a_terminal_feature_sample(local_rdf):
    result = local_rdf.materialize_bounded_candidates({"op": "class", "type": "test.entity"})
    assert result["status"] == "incomplete" and result["members"] == []
    assert len(local_rdf.queries) == 1 and "ORDER BY" not in local_rdf.queries[0]


def test_local_sparql_topk_retains_required_selection_but_no_outer_sort(local_rdf):
    expression = {
        "op": "topk", "k": 1,
        "input": {"op": "orderby", "input": {"op": "class", "type": "test.entity"},
                  "attr": "test.entity.score", "dir": "DESC", "value_type": "type.int"},
    }
    result = local_rdf.materialize_bounded_candidates(expression)
    assert result["complete"] and result["members"] == ["m.high"], result
    query = local_rdf.queries[0]
    assert query.count("ORDER BY") == 1
    assert "LIMIT 1" in query and query.endswith("LIMIT 3")


@pytest.mark.parametrize("rows,after", [([("m.b",), ("m.a",)], ""),
                                       ([("m.a",), ("m.a",)], ""),
                                       ([("m.a",)], "m.b")])
def test_candidate_pages_reject_duplicate_reordered_or_stale_cursor_rows(rows, after):
    result = _backend(rows).materialize_bounded_candidates(_filtered_expr(), page_after=after)
    assert not result.get("page_complete") and not result["complete"]
    assert result["members"] == [] and result["reason"] == "candidate_page_order_or_cursor_invalid"


def test_entity_membership_reads_every_expected_id_without_source_sort_or_default_budget(local_rdf):
    expression = {"op": "class", "type": "test.entity"}
    proof = local_rdf.backend_expr_membership(
        expression, ["m.low", "http://rdf.freebase.com/ns/m.high", "m.mid", "m.low"],
    )
    assert proof == {"status": "ok", "complete": True,
                     "matched_ids": ["m.high", "m.low", "m.mid"], "reason": ""}
    assert expression == {"op": "class", "type": "test.entity"}
    assert len(local_rdf.queries) == 1
    assert "ORDER BY" not in local_rdf.queries[0]
    assert local_rdf.queries[0].endswith("LIMIT 4")


def test_entity_membership_does_not_match_a_literal_spelling_an_entity_id(local_rdf):
    from rdflib import Literal, Namespace

    ns = Namespace("http://rdf.freebase.com/ns/")
    local_rdf.rdf_store.add((ns["m.source"], ns["test.output"], ns["m.high"]))
    local_rdf.rdf_store.add((ns["m.source"], ns["test.output"], Literal("m.low")))
    local_rdf.rdf_store.add((ns["m.source"], ns["test.output"], Literal(str(ns["m.low"]))))
    expression = {"op": "hop", "src_expr": {"op": "ids", "ids": ["m.source"]},
                  "rel": "test.output", "k": 1, "strict_direction": True}
    proof = local_rdf.backend_expr_membership(expression, ["m.high", "m.low"])
    assert proof["complete"] and proof["matched_ids"] == ["m.high"]


@pytest.mark.parametrize("include_ties", [False, True])
def test_entity_membership_keeps_ranked_selection_before_expected_id_restriction(local_rdf, include_ties):
    from rdflib import Literal, Namespace

    ns = Namespace("http://rdf.freebase.com/ns/")
    local_rdf.rdf_store.add((ns["m.tie"], ns["type.object.type"], ns["test.entity"]))
    local_rdf.rdf_store.add((ns["m.tie"], ns["test.entity.score"], Literal(25)))
    expression = {
        "op": "topk", "k": 1, "include_ties": include_ties,
        "input": {"op": "orderby", "input": {"op": "class", "type": "test.entity"},
                  "attr": "test.entity.score", "dir": "DESC", "value_type": "type.int"},
    }
    excluded = local_rdf.backend_expr_membership(expression, ["m.low"])
    assert excluded["complete"] and excluded["matched_ids"] == []
    included = local_rdf.backend_expr_membership(expression, ["m.high", "m.tie"])
    assert included["complete"]
    assert included["matched_ids"] == (["m.high", "m.tie"] if include_ties else ["m.high"])
    assert len(local_rdf.queries) == 2
    if not include_ties:
        assert all(query.count("ORDER BY") == 1 for query in local_rdf.queries)


def test_entity_membership_empty_expected_set_needs_no_backend_query():
    backend = _backend()
    assert backend.backend_expr_membership({"op": "class", "type": "test.entity"}, []) == {
        "status": "ok", "complete": True, "matched_ids": [],
    }
    assert backend.queries == []


def test_entity_membership_backend_failure_preserves_error_without_claiming_miss():
    backend = _backend()

    def fail(query):
        backend.queries.append(query)
        raise TimeoutError("fixture_membership_read_timeout")

    backend._sparql_rows = fail
    assert backend.backend_expr_membership(_filtered_expr(), ["m.high"]) == {
        "status": "failed", "complete": False, "matched_ids": [],
        "reason": "fixture_membership_read_timeout",
    }
    assert len(backend.queries) == 1


@pytest.mark.parametrize("complete,limited", [(False, False), (True, True)])
def test_entity_membership_rejects_a_positive_but_incomplete_receipt(complete, limited):
    backend = _backend()
    backend.materialize_bounded_candidates = lambda *args, **kwargs: {
        "status": "ok", "complete": complete, "members_limited": limited,
        "members": ["m.high"], "reason": "fixture_incomplete",
    }
    assert backend.backend_expr_membership(_filtered_expr(), ["m.high"]) == {
        "status": "failed", "complete": False, "matched_ids": [],
        "reason": "fixture_incomplete",
    }
