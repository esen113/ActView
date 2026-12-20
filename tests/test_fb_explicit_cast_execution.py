"""Focused, database-free execution checks for the staged shared FB owner."""
from copy import deepcopy

import pytest
from tests.freebase_scalar_transport import scalar_transport_functions
from rdflib import Literal, Namespace
from rdflib.namespace import XSD

from tests.test_freebase_path_comparison import backend, _handles

NS = Namespace("http://rdf.freebase.com/ns/")
FIELD = "test.player.identifier"


def assert_casts_only_on_bounded_constants(queries):
    for query in queries:
        assert "REGEX(" not in query
        if any(f"xsd:{kind}(" in query for kind in ("integer", "decimal", "float", "double")):
            assert any(pattern in query for pattern in ("VALUES (?__cast_index ?__cast_encoded)",
                                                       "VALUES (?__cast_entity ?__cast_encoded)"))
            assert "fb:" not in query and "?x" not in query


def values(graph, records):
    graph.property_range_map[FIELD] = "type.enumeration"
    for identifier, text, datatype in records:
        graph.rdf_store.add((NS[identifier], NS[FIELD], Literal(text, datatype=datatype, normalize=False)))


def filtered(graph, source, *, op=">", value="5", field_cast="xsd:integer", **extra):
    result = graph.compose_setop_expr("Filter", {
        "attr": FIELD, "op": op, "value": value, "field_cast": field_cast, **extra,
    }, [source])
    assert result["status"] == "deferred", result
    return result["backend_expr"]


def test_conversion_uses_complete_reads_and_does_not_publish_private_resolution(backend):
    values(backend, [("m.a", "10", XSD.string), ("m.b", "2", XSD.string), ("m.c", "1,000", XSD.string)])
    expr = filtered(backend, {"op": "ids", "ids": ["m.a", "m.b", "m.c"]})
    original = deepcopy(expr)
    assert backend.queries == []  # Composing never reads values.
    result = backend.materialize_backend_expr(expr)
    assert result["status"] == "ok", result
    assert result["members"] == ["m.a"]
    assert result["backend_expr"] == expr == original
    assert "_field_cast_members" not in repr(result["backend_expr"])
    assert backend.property_range_map[FIELD] == "type.enumeration"
    assert_casts_only_on_bounded_constants(backend.queries)
    assert backend.count_backend_expr(expr)["value"] == 1


def test_anchored_intersection_bounds_class_before_read_and_never_caches_partial_child(backend):
    values(backend, [("m.a", "10", XSD.string), ("m.b", "20", XSD.string), ("m.c", "30", XSD.string)])
    for identifier in ("m.a", "m.b", "m.c"):
        backend.rdf_store.add((NS[identifier], NS["type.object.type"], NS["test.player"]))
    backend._feature_read_candidate_limit = 2
    expr = filtered(backend, {"op": "class", "type": "test.player"})
    joined = {"op": "intersect", "inputs": [expr, {"op": "ids", "ids": ["m.b"]}]}
    result = backend.materialize_backend_expr(joined)
    assert result["members"] == ["m.b"], result
    assert "_field_cast_members" not in repr(joined)
    result = backend.materialize_backend_expr(expr)
    assert result["status"] == "incomplete", result
    assert result["complete"] is False and result["members"] == []
    count = backend.count_backend_expr(expr)
    assert count["status"] == "incomplete" and count["value"] is None


def test_bounded_conversion_keeps_source_positions_for_later_same_path_compare(backend):
    values(backend, [("m.a", "10", XSD.string), ("m.b", "2", XSD.string), ("m.c", "30", XSD.string)])
    handles = _handles()
    expr = filtered(backend, handles["S2"]["backend_expr"])
    handles["S3"] = {"backend_expr": expr, "requires": ["S2"], "handle_kind": "entity_set"}
    result = backend.execute_typed_action("Compare", {
        "from_set": "S3", "mode": "same_path", "left_path": ["S3"],
        "right_path": ["S3", "S2", "S1", "S0"], "op": "!=",
    }, input_handles={"by_id": handles})
    assert result["status"] == "ok", result
    assert result["items"] == ["m.a"]
    assert "_field_cast_members" not in repr(result["backend_expr"])


@pytest.mark.parametrize("include_ties", [False, True])
def test_cast_ranking_composes_without_reads_and_works_inside_intersection(backend, include_ties):
    values(backend, [("m.a", "10", XSD.string), ("m.b", "2", XSD.string), ("m.c", "10", XSD.string)])
    source = {"op": "ids", "ids": ["m.a", "m.b", "m.c"]}
    order = backend.compose_setop_expr("OrderBy", {"attr": FIELD, "dir": "DESC", "field_cast": "xsd:integer"}, [source])
    assert order["status"] == "deferred", order
    top = backend.compose_setop_expr("TopK", {"k": 1, "include_ties": include_ties}, [order["backend_expr"]])
    assert top["status"] == "deferred", top
    assert backend.queries == []
    expr = top["backend_expr"]
    expected = ["m.a", "m.c"] if include_ties else ["m.a"]
    assert backend.materialize_backend_expr(expr)["members"] == expected
    # An outer restriction must not move before the ranking and refill it.
    joined = {"op": "intersect", "inputs": [expr, {"op": "ids", "ids": ["m.b"]}]}
    assert backend.materialize_backend_expr(joined)["members"] == []
    assert backend.materialize_bounded_candidates(expr)["members"] == expected
    assert_casts_only_on_bounded_constants(backend.queries)


def test_value_read_failure_remains_failed_instead_of_empty_or_unsupported(backend):
    expr = filtered(backend, {"op": "ids", "ids": ["m.a"]})
    backend.read_feature_values = lambda *args, **kwargs: {
        "status": "failed", "complete": False, "reason": "feature_read_backend_failed", "debug": {"backend_error": "test"},
    }
    result = backend.materialize_backend_expr(expr)
    assert result["status"] == "failed" and result["complete"] is False and result["members"] == []
    assert backend.count_backend_expr(expr)["value"] is None


def test_cast_filter_input_is_resolved_once_for_existing_text_tied_extreme(backend):
    values(backend, [("m.a", "10", XSD.string), ("m.b", "2", XSD.string), ("m.c", "30", XSD.string)])
    for identifier, label in (("m.a", "Zebra"), ("m.b", "Atlas"), ("m.c", "Omega")):
        backend.rdf_store.add((NS[identifier], NS["type.object.name"], Literal(label)))
    expr = filtered(backend, {"op": "ids", "ids": ["m.a", "m.b", "m.c"]})
    order = {"op": "orderby", "input": expr, "attr": "type.object.name", "dir": "ASC"}
    ranked = {"op": "topk", "input": order, "k": 1, "include_ties": True}
    result = backend.materialize_backend_expr(ranked)
    assert result["members"] == ["m.c"], result
    assert sum("SELECT ?x ?__feature_value" in query for query in backend.queries) == 1
    assert result["backend_expr"] == ranked


def test_float_promotion_cast_errors_and_existential_inequality(backend):
    values(backend, [("m.a", "16777217", XSD.string), ("m.b", "bad", XSD.string), ("m.c", "NaN", XSD.string)])
    source = {"op": "ids", "ids": ["m.a", "m.b", "m.c", "m.missing"]}
    expr = filtered(backend, source, field_cast="xsd:float", op="==", value="16777217")
    assert backend.materialize_backend_expr(expr)["members"] == ["m.a"]  # Integer bound promotes to float32 too.
    expr = filtered(backend, source, field_cast="xsd:float", op="!=", value="16777217")
    assert backend.materialize_backend_expr(expr)["members"] == ["m.c"]
    values(backend, [("m.a", "3", XSD.string)])
    expr = filtered(backend, source, op="!=", value="16777217")
    assert backend.materialize_backend_expr(expr)["members"] == ["m.a"]


@pytest.mark.parametrize("action", ["Filter", "OrderBy"])
def test_graphagent_forwards_conversion_in_shared_backend_action(action):
    from tests.test_schema_deferred_execution_v2 import _fixture, _run, _last_meta
    agent, state, graph = _fixture()
    graph.property_range_map[FIELD] = "type.enumeration"
    _run(agent, state, "ClassSet", type="test.player")
    args = {"from_set": state["last_set_id"], "attr": FIELD, "field_cast": "xsd:integer"}
    if action == "Filter":
        args.update(op=">", value="5")
    obs, _, _, _, progress, _ = _run(agent, state, action, **args)
    assert progress and "ERROR" not in obs, obs
    assert _last_meta(state)["backend_expr"]["field_cast"] == "xsd:integer"
