"""The engine owner receives only complete bounded literals, never a table."""
from copy import deepcopy

import pytest
from tests.freebase_scalar_transport import scalar_transport_functions
from rdflib import Literal, URIRef

from tests.test_freebase_path_comparison import backend
from tot.agent.fb_graph_funcs import FBGraphFuncs

XSD = "http://www.w3.org/2001/XMLSchema#"


def receipt(*texts):
    return {"complete": True, "records": [
        {"id": f"m.{index}", "present": text is not None, "value": text or "",
         "datatype": XSD + "string" if text is not None else "", "language": "",
         "engine_literal_hex": Literal(text, datatype=URIRef(XSD + "string"), normalize=False).n3().encode().hex()
         if text is not None else ""}
        for index, text in enumerate(texts)], "debug": {}}


def execute(graph, read, **kwargs):
    return graph._filter_engine_numeric_cast(read, field_cast="xsd:integer", op=">",
                                            value="5", value_type="xsd:integer", **kwargs)


def test_deduplicates_only_complete_equal_rdf_terms_without_changing_records(backend):
    source = receipt("10", "2", "10", None)
    before = deepcopy(source)
    result = execute(backend, source)
    assert result["complete"] and result["matched_records"] == [0, 2]
    assert source == before
    assert result["debug"]["distinct_value_count"] == 2
    assert result["debug"]["query_count"] == 1
    assert "FILTER(xsd:integer(?__cast_raw) >" in backend.queries[0]
    assert "?subject" not in backend.queries[0] and "fb:" not in backend.queries[0]


@pytest.mark.parametrize("setting,value,expected", [
    ("_feature_read_value_row_limit", 1, "numeric_cast_value_budget_exceeded"),
    ("_numeric_cast_query_bytes", 20, "numeric_cast_query_budget_exceeded"),
    ("_numeric_cast_batch_size", 0, "numeric_cast_budget_invalid"),
])
def test_rejects_budgets_before_any_query(backend, setting, value, expected):
    setattr(backend, setting, value)
    result = execute(backend, receipt("10", "20"))
    assert not result["complete"] and result["reason"] == expected
    assert result["matched_records"] == [] and backend.queries == []


def test_never_evaluates_partial_value_read(backend):
    source = receipt("10")
    source["complete"] = False
    assert execute(backend, source)["reason"] == "numeric_cast_read_incomplete"
    assert backend.queries == []


@pytest.mark.parametrize("rows", [[], [(0, 1)], [(0, 0), (0, 0)], [(99, 0)], [(0, 2)], [(0, 0, 1)]])
def test_missing_or_malformed_coverage_is_not_an_empty_answer(backend, rows):
    backend._sparql_rows = lambda query: rows
    result = execute(backend, receipt("10"))
    assert not result["complete"] and result["matched_records"] == []


def test_later_batch_failure_discards_previous_matches_and_does_not_retry(backend):
    backend._numeric_cast_batch_size = 1
    query = backend._sparql_rows
    calls = []
    def failing(text):
        calls.append(text)
        if len(calls) == 2:
            raise TimeoutError("test interrupted engine")
        return query(text)
    backend._sparql_rows = failing
    result = execute(backend, receipt("10", "20"))
    assert result["status"] == "failed" and not result["complete"]
    assert result["matched_records"] == [] and len(calls) == 2


def test_preserves_language_and_rejects_unserializable_types(backend):
    from rdflib import Literal, Namespace
    ns = Namespace("http://rdf.freebase.com/ns/")
    backend.rdf_store.add((ns["m.a"], ns["test.value"], Literal("12", lang="en")))
    read = backend.read_feature_values({"op": "ids", "ids": ["m.a"]}, "test.value",
                                      member_ids_complete=True, preserve_rdf_terms=True)
    assert read["complete"] and read["records"][0]["language"] == "en"
    assert backend._numeric_cast_literal_term(read["records"][0]) == '"12"@en'
    record = dict(read["records"][0], language="")
    with pytest.raises(ValueError, match="language_missing"):
        backend._numeric_cast_literal_term(record)
    record = dict(record, datatype='http://invalid/> . ?s ?p ?o #')
    with pytest.raises(ValueError, match="datatype_invalid"):
        backend._numeric_cast_literal_term(record)


def test_empty_read_is_complete_without_engine_queries(backend):
    result = execute(backend, receipt())
    assert result["complete"] and result["matched_records"] == []
    assert backend.queries == []


@pytest.mark.parametrize("payload", [None, "", "not hex", "a", '00") } ?s ?p ?o #'])
def test_lossless_payload_is_required_before_engine_execution(backend, payload):
    source = receipt("10")
    source["records"][0]["engine_literal_hex"] = payload
    result = execute(backend, source)
    assert not result["complete"] and result["matched_records"] == []
    assert result["reason"] == "numeric_cast_lossless_payload_missing_or_invalid"
    assert backend.queries == []


def test_order_never_publishes_a_partial_rank_or_retries_failed_ties(backend):
    source = receipt("10", "2")
    backend._sparql_rows = lambda query: [(0, 1)]
    result = backend._order_engine_numeric_cast(source, field_cast="xsd:integer",
                                               descending=True, include_ties=False)
    assert not result["complete"] and result["members"] == []
    assert result["reason"] == "numeric_cast_coverage_incomplete"
    calls = []
    def fail_ties(query):
        calls.append(query)
        if len(calls) == 2:
            raise TimeoutError("test ties timeout")
        return [(0, 1), (1, 1)]
    backend._sparql_rows = fail_ties
    result = backend._order_engine_numeric_cast(source, field_cast="xsd:integer",
                                               descending=True, include_ties=True)
    assert result["status"] == "failed" and result["members"] == [] and len(calls) == 2


def test_order_budget_rejection_happens_before_query(backend):
    backend._numeric_cast_query_bytes = 10
    result = backend._order_engine_numeric_cast(receipt("10"), field_cast="xsd:integer",
                                               descending=True, include_ties=True)
    assert not result["complete"] and backend.queries == []


def test_multivalued_engine_keys_and_stable_ties(backend):
    source = receipt("1", "8", "2", "8")
    source["records"][2]["id"] = "m.0"
    source["records"][3]["id"] = "m.0"
    # Both entities have maximum 8, but entity 0 has the only minimum 1.
    for descending, expected in ((True, ["m.0", "m.1"]), (False, ["m.0"])):
        result = backend._order_engine_numeric_cast(source, field_cast="xsd:integer",
                                                   descending=descending, include_ties=True)
        assert result["complete"] and result["members"] == expected


@pytest.mark.parametrize("count", [1, 500])
def test_complete_numeric_topk_pages_retain_the_last_candidate(backend, count):
    from rdflib import Namespace
    ns = Namespace("http://rdf.freebase.com/ns/")
    backend._feature_read_candidate_limit = 17
    for index in range(count):
        subject = ns[f"m.item{index:04}"]
        backend.rdf_store.add((subject, ns["type.object.type"], ns["test.item"]))
        backend.rdf_store.add((subject, ns["test.metric"], Literal(str(index))))
    order = {"op": "orderby", "input": {"op": "class", "type": "test.item"},
             "attr": "test.metric", "dir": "DESC", "field_cast": "xsd:integer"}
    result = backend._materialize_bounded_numeric_order({"op": "topk", "input": order, "k": 1}, order, 17)
    assert result["complete"] and result["members"] == [f"m.item{count - 1:04}"], result
    if count > 17:
        assert result["debug"]["candidate_count"] == count
        assert result["debug"]["candidates_complete"] is True
    assert all("test.metric" not in query for query in backend.queries if "SELECT DISTINCT ?x" in query)


@pytest.mark.parametrize("k,ties,expected", [(1, False, ["m.2"]), (1, True, ["m.2", "m.5", "m.6"]),
                                             (5, False, ["m.2", "m.5", "m.6", "m.3", "m.1"])])
def test_page_merges_match_global_numeric_order_with_multivalues_missing_and_ties(backend, k, ties, expected):
    from rdflib import Namespace
    ns = Namespace("http://rdf.freebase.com/ns/")
    data = {"m.0": [], "m.1": ["1"], "m.2": ["2", "20"], "m.3": ["3"],
            "m.4": [], "m.5": ["20"], "m.6": ["20.0"]}
    for identifier, values in data.items():
        backend.rdf_store.add((ns[identifier], ns["type.object.type"], ns["test.item"]))
        for value in values:
            backend.rdf_store.add((ns[identifier], ns["test.metric"], Literal(value)))
    backend._feature_read_candidate_limit = 3
    order = {"op": "orderby", "input": {"op": "class", "type": "test.item"},
             "attr": "test.metric", "dir": "DESC", "field_cast": "xsd:float"}
    result = backend._materialize_bounded_numeric_order(
        {"op": "topk", "input": order, "k": k, "include_ties": ties}, order, 10)
    assert result["complete"] and result["members"] == expected, result
    assert result["debug"]["candidate_count"] == len(data)


def test_numeric_topk_never_publishes_earlier_winners_after_page_failure(backend):
    from rdflib import Namespace
    ns = Namespace("http://rdf.freebase.com/ns/")
    backend._feature_read_candidate_limit = 2
    for index in range(4):
        backend.rdf_store.add((ns[f"m.{index}"], ns["type.object.type"], ns["test.item"]))
        backend.rdf_store.add((ns[f"m.{index}"], ns["test.metric"], Literal(str(index))))
    query = backend._sparql_rows
    def failed(text):
        if "SELECT DISTINCT ?x" in text and "FILTER(STR(?x) >" in text:
            raise TimeoutError("later page unavailable")
        return query(text)
    backend._sparql_rows = failed
    order = {"op": "orderby", "input": {"op": "class", "type": "test.item"},
             "attr": "test.metric", "dir": "DESC", "field_cast": "xsd:integer"}
    result = backend._materialize_bounded_numeric_order({"op": "topk", "input": order, "k": 1}, order, 2)
    assert not result["complete"] and result["members"] == []
    assert result["reason"] == "candidate_materialization_backend_failed"


def test_serializer_completes_outlined_storage_reference_before_testing_box_kind(backend, monkeypatch):
    from rdflib import Literal, URIRef
    from rdflib.plugins.sparql.operators import _CUSTOM_FUNCTIONS
    stored = URIRef('urn:test:outlined-scalar')
    literal = Literal('109564001')
    monkeypatch.setitem(_CUSTOM_FUNCTIONS, URIRef('bif:__rdf_long_of_obj'),
                        (lambda value: literal if value == stored else value, False))
    monkeypatch.setitem(_CUSTOM_FUNCTIONS, URIRef('bif:is_rdf_box'),
                        (lambda value: Literal(int(isinstance(value, Literal))), False))
    expression = backend._numeric_cast_serialize_expr('?raw')
    rows = backend._sparql_rows('PREFIX bif: <bif:> SELECT (' + expression
                                + ' AS ?encoded) WHERE { VALUES ?raw { <urn:test:outlined-scalar> } }')
    assert bytes.fromhex(rows[0][0]).decode() == literal.n3()


def test_unranked_engine_values_and_missing_members_share_the_same_id_tie_breaker(backend):
    source = receipt(None, 'invalid', '7', None)
    backend._sparql_rows = lambda query: [(1, 1), (0, 0)]
    result = backend._order_engine_numeric_cast(source, field_cast='xsd:float', descending=True, include_ties=False)
    assert result['complete'] and result['members'] == ['m.2', 'm.0', 'm.1', 'm.3']
