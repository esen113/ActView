"""Ontology-first numeric dispatch, including actual Freebase field names."""

from pathlib import Path

import pytest

from tot.agent.fb_graph_funcs import FBGraphFuncs
from tot.ontology.freebase_schema import load_freebase_schema


NUMERIC_FIELDS = ("soccer.football_match.attendance", "base.slamdunk.player.year")


@pytest.fixture(scope="module")
def public_schema():
    return load_freebase_schema(Path(__file__).resolve().parents[1] / "tot/ontology")


@pytest.fixture
def local_backend(public_schema):
    rdf = pytest.importorskip("rdflib", reason="existing isolated local RDF test target")

    def make(field, *, datatype="type.int", exact=1000, bigger=10000):
        graph = FBGraphFuncs.__new__(FBGraphFuncs)
        if field in NUMERIC_FIELDS:
            assert public_schema.property_range_map[field] == datatype
        graph.property_range_map = {field: datatype} if datatype else {}
        graph.reverse_map = {}
        graph._profile_emit = lambda *a, **k: None
        graph.queries = []
        store = rdf.Graph()
        fb = rdf.Namespace("http://rdf.freebase.com/ns/")
        for identifier, value in (("m.exact", exact), ("m.bigger", bigger)):
            store.add((fb[identifier], fb[field], rdf.Literal(value)))

        def query(text):
            graph.queries.append(text)
            return list(store.query(text))

        graph._sparql_rows = query
        return graph

    return make


def _expr(field, op="==", value="1000"):
    return {
        "op": "filter", "input": {"op": "ids", "ids": ["m.exact", "m.bigger", "m.missing"]},
        "attr": field, "filter_op": op, "value": value,
    }


@pytest.mark.parametrize("field", NUMERIC_FIELDS)
@pytest.mark.parametrize("op,expected", [
    ("==", ["m.exact"]), ("!=", ["m.bigger", "m.missing"]),
    ("<", []), ("<=", ["m.exact"]), (">", ["m.bigger"]), (">=", ["m.bigger", "m.exact"]),
])
def test_actual_integer_attendance_and_year_never_use_temporal_prefix(local_backend, field, op, expected):
    backend = local_backend(field)
    result = backend.materialize_backend_expr(_expr(field, op))
    assert result["status"] in {"ok", "empty"} and result["members"] == expected, result
    assert not result["members_limited"]
    assert len(backend.queries) == 1
    assert "isNumeric(" in backend.queries[0]
    assert all(token not in backend.queries[0] for token in ("STRSTARTS(", "SUBSTR(", "REGEX(", "REPLACE(", "xsd:double("))


@pytest.mark.parametrize("field", NUMERIC_FIELDS)
@pytest.mark.parametrize("op,expected", [("==", ["m.exact"]), ("!=", ["m.bigger", "m.missing"])])
def test_positive_signed_typed_integer_uses_shared_numeric_parser(local_backend, field, op, expected):
    backend = local_backend(field, exact=2, bigger=20)
    result = backend.materialize_backend_expr(_expr(field, op, "+2"))
    assert result["status"] in {"ok", "empty"} and result["members"] == expected, result
    assert "isNumeric(" in backend.queries[0]
    assert '"+2"' not in backend.queries[0]


def test_positive_signed_large_integer_keeps_exact_decimal_boundary(local_backend):
    field = NUMERIC_FIELDS[0]
    backend = local_backend(field, exact=9007199254740993, bigger=9007199254740994)
    result = backend.materialize_backend_expr(_expr(field, value="+9007199254740993"))
    assert result["members"] == ["m.exact"], result
    assert "9007199254740993" in backend.queries[0]


@pytest.mark.parametrize("value", ["2010-01-01", "not numeric", "NaN", "Infinity"])
def test_numeric_declaration_never_falls_back_to_dates_or_text_for_invalid_values(local_backend, value):
    field = NUMERIC_FIELDS[1]
    backend = local_backend(field)
    result = backend.materialize_backend_expr(_expr(field, value=value))
    assert result["status"] == "unsupported" and result["members"] == []
    assert result["reason"] == "numeric_filter_value_unsupported"
    assert backend.queries == []


def test_declared_text_year_uses_exact_text_not_numeric_or_date_dispatch(local_backend):
    field = "test.record.year"
    backend = local_backend(field, datatype="type.text", exact="1000", bigger="10000")
    result = backend.materialize_backend_expr(_expr(field))
    assert result["members"] == ["m.exact"], result
    assert "STRSTARTS(" not in backend.queries[0] and "isNumeric(" not in backend.queries[0]


def test_temporal_declaration_without_name_hint_keeps_year_precision(local_backend):
    field = "test.record.value"
    backend = local_backend(field, datatype="type.datetime", exact="2010-05-06", bigger="2011-05-06")
    result = backend.materialize_backend_expr(_expr(field, value="2010"))
    assert result["members"] == ["m.exact"], result
    assert "STRSTARTS(" in backend.queries[0] and "isNumeric(" not in backend.queries[0]


def test_unknown_temporal_field_keeps_name_heuristic_as_fallback(local_backend):
    field = "test.record.year"
    backend = local_backend(field, datatype="", exact="2010-05-06", bigger="2011-05-06")
    result = backend.materialize_backend_expr(_expr(field, value="2010"))
    assert result["members"] == ["m.exact"], result
    assert "STRSTARTS(" in backend.queries[0]


def test_unknown_positive_signed_numeric_uses_only_bounded_lexical_reader(local_backend):
    field = "test.record.measure"
    backend = local_backend(field, datatype="", exact="+2", bigger="20")
    result = backend.materialize_backend_expr(_expr(field, value="+2"))
    assert result["complete"] and result["members"] == ["m.exact"], result
    assert result["debug"]["strategy"] == "bounded_numeric_normalization"
    assert len(backend.queries) == 1 and "VALUES ?x" in backend.queries[0]
    assert all(token not in backend.queries[0] for token in ("STRSTARTS(", "isNumeric(", "REGEX(", "REPLACE(", "xsd:double("))


@pytest.mark.parametrize("ids", [[], ["m.exact"]])
def test_native_filter_and_compiler_reject_every_partial_id_scope(local_backend, ids):
    field = NUMERIC_FIELDS[0]
    backend = local_backend(field)
    source = {"op": "ids", "ids": ids, "members_limited": True}
    with pytest.raises(ValueError, match="backend_ids_candidates_incomplete"):
        backend._backend_expr_where(source)
    expr = dict(_expr(field), input=source)
    result = backend.materialize_backend_expr(expr)
    assert result["status"] == "unsupported" and result["members"] == []
    assert result["reason"] == "backend_ids_candidates_incomplete"
    composed = backend.compose_setop_expr("Filter", {"attr": field, "op": "==", "value": 1000}, [source])
    assert composed["status"] == "unsupported"
    assert backend.queries == []
