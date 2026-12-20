"""Opt-in integration tests against an actual local Virtuoso SQL endpoint."""
from __future__ import annotations

import json
import os
import uuid
from urllib.parse import urlencode

import pytest

from tot.agent.fb_graph_funcs import FBGraphFuncs, NS
from tot.agent.virtuoso_retrieval_membership import MEMBER_IRI, MEMBER_TABLE, RESULT_TABLE
from tot.utils.immutable_json import freeze_json


pytestmark = pytest.mark.skipif(os.getenv("TOT_TEST_VIRTUOSO") != "1", reason="requires an isolated test Virtuoso endpoint")


@pytest.fixture
def backend():
    graph = FBGraphFuncs(retrieval_inline_bytes=1,
                         sparql_url=os.getenv("TOT_TEST_VIRTUOSO_HTTP", "http://127.0.0.1:8890/sparql"))
    suffix = uuid.uuid4().hex
    ids = [f"m.rt_{suffix}_{index}" for index in range(4)]
    graph_uri = "urn:tot:retrieve-tree:test:" + suffix
    rel, field = "people.person.children", "type.object.name"
    graph._cur.execute('SPARQL INSERT DATA { GRAPH <' + graph_uri + '> { '
        f'<{NS}{ids[0]}> <{NS}{rel}> <{NS}{ids[2]}> . '
        f'<{NS}{ids[3]}> <{NS}{rel}> <{NS}{ids[1]}> . '
        f'<{NS}{ids[0]}> <{NS}{field}> "alpha" . '
        f'<{NS}{ids[1]}> <{NS}{field}> "beta" . }} }}')
    expr = graph.retrieval_result_expr(ids[:2], {})
    try:
        yield graph, expr, ids, rel, field
    finally:
        graph._cur.execute('SPARQL CLEAR GRAPH <' + graph_uri + '>')
        cursor = graph._conn.cursor()
        cursor.execute(f"DELETE FROM {MEMBER_TABLE} WHERE RESULT_ID = ?", expr["ref"])
        cursor.execute(f"DELETE FROM {RESULT_TABLE} WHERE RESULT_ID = ?", expr["ref"])
        cursor.close()


def test_persistent_reference_matches_inline_scope_for_existing_operators(backend):
    graph, expr, ids, rel, field = backend
    assert expr["op"] == "retrieval_ref" and "ids" not in expr
    inline = {"op": "ids", "ids": ids[:2]}
    builds = [
        lambda source: source,
        lambda source: {"op": "hop", "src_expr": source, "rel": rel},
        lambda source: {"op": "hop", "src_expr": source, "rel": rel, "reverse": True},
        lambda source: {"op": "filter", "input": source, "attr": field, "filter_op": "==", "value": "alpha", "value_type": "string"},
        lambda source: {"op": "union", "inputs": [source, {"op": "ids", "ids": ids[2:]}]},
        lambda source: {"op": "intersect", "inputs": [source, {"op": "ids", "ids": ids[1:]}]},
        lambda source: {"op": "diff", "inputs": [source, {"op": "ids", "ids": ids[1:]}]},
        lambda source: {"op": "topk", "k": 1, "input": {"op": "orderby", "input": source, "attr": field, "value_type": "string", "dir": "ASC"}},
    ]
    for build in builds:
        expected_expr = build(inline)
        if expected_expr["op"] == "union":
            # This Virtuoso version can miscompile UNION of disjoint VALUES.
            # The fixture's complete ID union is an independent set oracle.
            expected_expr = {"op": "ids", "ids": ids}
        expected = graph.materialize_backend_expr(expected_expr, sample_limit=10)
        actual = graph.materialize_backend_expr(build(expr), sample_limit=10)
        assert expected["status"] in {"ok", "empty"}, expected
        assert actual["status"] == expected["status"], actual
        assert actual["members"] == expected["members"]
        assert actual["members_limited"] is False
        assert graph.count_backend_expr(build(expr))["value"] == len(expected["members"])
    assert graph.backend_expr_membership(expr, ids)["matched_ids"] == ids[:2]
    # A fresh backend/store resolves the same persistent reference.
    fresh = FBGraphFuncs(retrieval_inline_bytes=1)
    assert fresh.materialize_backend_expr(json.loads(json.dumps(expr)), sample_limit=3)["members"] == ids[:2]


def test_membership_never_enters_entity_inventory_or_default_dataset(backend):
    graph, expr, ids, rel, field = backend
    inline = {"op": "ids", "ids": ids[:2]}
    expected = graph.catalog_inventory_for_backend_expr(inline)
    actual = graph.catalog_inventory_for_backend_expr(expr)
    assert actual["complete"] and actual["status"] == "ok"
    assert actual["bindings"] == expected["bindings"]
    assert MEMBER_IRI not in actual["relations"]
    assert graph._sparql_rows(f"SELECT ?s WHERE {{ ?s <{MEMBER_IRI}> ?o }}") == []
    assert graph.sparql_rows_http("SELECT (COUNT(*) AS ?n) WHERE { " + graph._backend_expr_where(expr) + " }") == [("2",)]


def test_partitioned_inventory_preserves_tail_structure_and_matches_complete_ids(backend, monkeypatch):
    graph, reference, ids, relation, name = backend
    graph_uri = "urn:tot:retrieve-tree:partition-test:" + uuid.uuid4().hex
    tail_predicate = "example.partition_tail"
    graph._cur.execute(
        f'SPARQL INSERT DATA {{ GRAPH <{graph_uri}> {{ '
        f'<{NS}{ids[1]}> <{NS}{tail_predicate}> "9"^^<http://www.w3.org/2001/XMLSchema#integer> . }} }}'
    )
    try:
        expected = graph.catalog_inventory_for_backend_expr({"op": "ids", "ids": ids[:2]})
        store = graph._retrieval_membership()
        original_ranges = store.iter_member_ranges
        monkeypatch.setattr(store, "iter_member_ranges", lambda expression: original_ranges(expression, batch_size=1))
        actual = graph.catalog_inventory_for_backend_expr(reference)
        assert expected["complete"] and actual["complete"]
        assert actual["query_count"] == 2
        assert actual["bindings"] == expected["bindings"]
        assert tail_predicate in actual["relations"]
        assert graph.count_backend_expr(reference)["value"] == 2
        assert graph.materialize_backend_expr(reference, sample_limit=3)["members"] == ids[:2]
        # Replay still uses the original complete reference, without recording
        # an implementation range in the executable state expression.
        fresh = FBGraphFuncs(retrieval_inline_bytes=1)
        replay = fresh.catalog_inventory_for_backend_expr(json.loads(json.dumps(reference)))
        assert replay["complete"] and replay["bindings"] == actual["bindings"]
    finally:
        graph._cur.execute(f"SPARQL CLEAR GRAPH <{graph_uri}>")


def test_catalog_public_namespace_excludes_external_predicates_before_limit(backend):
    graph, reference, ids, relation, name = backend
    graph_uri = "urn:tot:retrieve-tree:namespace-test:" + uuid.uuid4().hex
    unknown = "example.undeclared_predicate"
    external = ["http://www.w3.org/1999/02/22-rdf-syntax-ns#type"] + [
        f"http://rdf.freebase.com/key/test/{index}" for index in range(12)
    ]
    triples = [f"<{NS}{ids[3]}> <{NS}{unknown}> <{NS}{ids[0]}> ."]
    for predicate in external:
        triples.extend([
            f"<{NS}{ids[0]}> <{predicate}> <{NS}{ids[3]}> .",
            f"<{NS}{ids[3]}> <{predicate}> <{NS}{ids[1]}> .",
        ])
    graph._cur.execute(f"SPARQL INSERT DATA {{ GRAPH <{graph_uri}> {{ " + " ".join(triples) + " } }")
    graph._schema_inventory_row_limit = 5
    try:
        inline = {"op": "ids", "ids": ids[:2]}
        expected = graph.catalog_inventory_for_backend_expr(inline)
        actual = graph.catalog_inventory_for_backend_expr(reference)
        assert expected["complete"] and actual["complete"] and not actual["limited"]
        assert actual["bindings"] == expected["bindings"]
        assert actual["predicate_namespace"] == NS
        assert unknown in actual["relations"]
        assert name in actual["relations"] and relation in actual["relations"]
        assert not set(external).intersection(actual["relations"])
        assert graph.materialize_backend_expr(reference, sample_limit=10)["members"] == ids[:2]
        assert graph.count_backend_expr(reference)["value"] == 2
    finally:
        graph._cur.execute(f"SPARQL CLEAR GRAPH <{graph_uri}>")


def test_http_private_scope_keeps_default_dataset_and_fails_closed_on_client_timeout(backend, monkeypatch):
    graph, reference, ids, relation, name = backend
    graph_uri = "urn:tot:retrieve-tree:http-test:" + uuid.uuid4().hex
    graph._cur.execute(
        f'SPARQL INSERT DATA {{ GRAPH <{graph_uri}> {{ '
        f'<{NS}{ids[0]}> <{NS}{name}> "HTTP alpha" . '
        f'<{NS}{ids[1]}> <{NS}{relation}> <{NS}{ids[3]}> . }} }}'
    )
    endpoint = os.getenv("TOT_TEST_VIRTUOSO_HTTP", "http://127.0.0.1:8890/sparql")
    query = "SELECT ?member WHERE { " + graph._backend_expr_where(reference, "?member") + " }"
    expected_members = sorted(NS + member for member in ids[:2])
    try:
        with monkeypatch.context() as patch:
            patch.setattr(graph, "sparql_url", endpoint + "?" + urlencode({
                "default-graph-uri": graph_uri, "named-graph-uri": "urn:tot:retained-named-graph",
            }))
            patch.setattr(graph, "_http_max_retry", 0)
            assert sorted(row[0] for row in graph.sparql_rows_http(query)) == expected_members
            original_rows = graph._sparql_rows
            patch.setattr(graph, "_sparql_rows", graph.sparql_rows_http)
            expected = graph.catalog_inventory_for_backend_expr({"op": "ids", "ids": ids[:2]})
            actual = graph.catalog_inventory_for_backend_expr(reference)
            assert expected["complete"] and actual["complete"]
            assert actual["bindings"] == expected["bindings"]
            assert (relation, "reverse") not in {
                (binding["entry_id"], binding["direction"]) for binding in actual["bindings"]
            }  # The fixture's other graph has this edge; the default dataset excludes it.
            graph._catalog_inventory_expr_cache.clear()
            patch.setattr(graph, "_http_timeout", 0.000001)
            incomplete = graph.catalog_inventory_for_backend_expr(reference)
            assert not incomplete["complete"] and incomplete["status"] == "incomplete"
            assert "schema_inventory_timeout" in incomplete["reason"]
            assert graph._catalog_inventory_expr_cache == {}
            patch.setattr(graph, "_http_timeout", 12)

            class FailedOdbc:
                def execute(self, _query):
                    raise RuntimeError("forced isolated ODBC fallback")

            patch.setattr(graph, "_cur", FailedOdbc())
            patch.setattr(graph, "_sparql_rows", original_rows)
            assert sorted(row[0] for row in graph._sparql_rows(query)) == expected_members
            fallback = graph.catalog_inventory_for_backend_expr(reference)
            assert fallback["complete"] and fallback["bindings"] == expected["bindings"]
    finally:
        graph._cur.execute(f"SPARQL CLEAR GRAPH <{graph_uri}>")


def test_metadata_native_ids_preserve_nested_scope_and_mixed_datatypes(backend):
    graph, reference, ids, relation, name = backend
    graph_uri = "urn:tot:retrieve-tree:metadata-test:" + uuid.uuid4().hex
    predicate = "example.mixed_value"
    graph._cur.execute(
        f'SPARQL INSERT DATA {{ GRAPH <{graph_uri}> {{ '
        f'<{NS}{ids[0]}> <{NS}{predicate}> "7"^^<http://www.w3.org/2001/XMLSchema#integer> . '
        f'<{NS}{ids[1]}> <{NS}{predicate}> "seven" . '
        f'<{NS}{ids[0]}> <{NS}{predicate}> <{NS}{ids[3]}> . }} }}'
    )
    inline = {"op": "ids", "ids": ids[:2]}
    union = lambda source: {"op": "union", "inputs": [source, {"op": "ids", "ids": ids[2:]}]}
    builds = [
        lambda source: source,
        union,
        lambda source: {"op": "intersect", "inputs": [source, {"op": "ids", "ids": ids[1:]}]},
        lambda source: {"op": "filter", "input": source, "attr": name,
                        "filter_op": "==", "value": "alpha", "value_type": "string"},
        # The fixture allocates native IDs in a different order from URI text.
        lambda source: {"op": "topk", "k": 2, "input": union(source)},
        lambda source: {"op": "topk", "k": 1, "input": {
            "op": "orderby", "input": source, "attr": name, "value_type": "string", "dir": "ASC"}},
    ]
    try:
        for build in builds:
            expected_expr = build(inline)
            if expected_expr["op"] == "union":
                expected_expr = {"op": "ids", "ids": ids}
            elif expected_expr["op"] == "topk" and expected_expr["input"]["op"] == "union":
                expected_expr = dict(expected_expr, input={"op": "ids", "ids": ids})
            expected = graph.catalog_inventory_for_backend_expr(expected_expr)
            actual = graph.catalog_inventory_for_backend_expr(build(reference))
            assert expected["complete"] and actual["complete"], (expected, actual)
            assert actual["bindings"] == expected["bindings"]
            assert MEMBER_IRI not in actual["relations"]
            public = graph.materialize_backend_expr(build(reference), sample_limit=10)
            expected_public = graph.materialize_backend_expr(expected_expr, sample_limit=10)
            assert public["status"] in {"ok", "empty"} and not public["members_limited"]
            assert public["members"] == expected_public["members"]
            assert all(member.startswith(("m.", "g.")) for member in public["members"])
        mixed = graph.catalog_inventory_for_backend_expr(reference)
        assert mixed["predicate_kinds"][predicate] == ["field", "relation"]
        assert set(mixed["observed_datatypes"][predicate]) == {
            "http://www.w3.org/2001/XMLSchema#integer", "http://www.w3.org/2001/XMLSchema#string"}
        assert any(binding["direction"] == "reverse" for binding in mixed["bindings"])
    finally:
        graph._cur.execute(f"SPARQL CLEAR GRAPH <{graph_uri}>")


def test_missing_reference_fails_without_becoming_empty(backend):
    graph, expr, ids, rel, field = backend
    missing = {**expr, "ref": "0" * 64}
    result = graph.materialize_backend_expr(missing, sample_limit=1)
    assert result["status"] == "unsupported"
    assert "reference_unavailable" in result["reason"]


def test_metadata_lookup_does_not_allocate_unknown_entity_iris(backend):
    graph, _, _, _, _ = backend
    unknown = "m.rt_unknown_" + uuid.uuid4().hex
    uri = NS + unknown
    cursor = graph._conn.cursor()
    reference = None
    try:
        cursor.execute("SELECT iri_to_id(?, 0)", uri)
        assert cursor.fetchone()[0] is None
        reference = graph.retrieval_result_expr([unknown], {})
        result = graph.catalog_inventory_for_backend_expr(reference)
        assert result["complete"] and result["status"] == "empty" and result["bindings"] == []
        cursor.execute("SELECT iri_to_id(?, 0)", uri)
        assert cursor.fetchone()[0] is None
    finally:
        if reference is not None:
            cursor.execute(f"DELETE FROM {MEMBER_TABLE} WHERE RESULT_ID = ?", reference["ref"])
            cursor.execute(f"DELETE FROM {RESULT_TABLE} WHERE RESULT_ID = ?", reference["ref"])
        cursor.close()


def test_large_reverse_hop_preserves_full_scope_nested_algebra_and_public_bindings(backend):
    graph, _, _, _, _ = backend
    suffix = uuid.uuid4().hex
    members = [f"m.rt_hop_{suffix}_{index}" for index in range(10001)]
    outputs = [f"m.rt_hop_out_{suffix}_{index}" for index in range(3)]
    relation = "example.retrieval_reverse_hop"
    graph_uri = "urn:tot:retrieve-tree:large-hop:" + suffix
    graph._cur.execute(f"SPARQL INSERT DATA {{ GRAPH <{graph_uri}> {{ " + " ".join(
        f"<{NS}{output}> <{NS}{relation}> <{NS}{target}> ."
        for output, target in zip(outputs, [members[0], members[9999], members[10000]])
    ) + " } }")
    reference = graph.retrieval_result_expr(members[:10000], {})
    cursor = graph._conn.cursor()
    unknown_uri = NS + "m.rt_lookup0_" + uuid.uuid4().hex

    def hop(source, reverse=True):
        return {"op": "hop", "src_expr": source, "rel": relation,
                "reverse": reverse, "strict_direction": True, "k": 1}

    reverse = hop(reference)
    multi = freeze_json(hop(reverse, reverse=False))
    cases = [
        (reverse, outputs[:2]),
        (hop({"op": "union", "inputs": [reference, {"op": "ids", "ids": members[10000:]}]}), outputs),
        (hop({"op": "intersect", "inputs": [reference, {"op": "ids", "ids": members[:1]}]}), outputs[:1]),
        (hop({"op": "diff", "inputs": [reference, {"op": "ids", "ids": members[:1]}]}), outputs[1:2]),
        (hop({"op": "topk", "k": 1, "input": reference}), outputs[:1]),
        (multi, [members[0], members[9999]]),
        ({"op": "intersect", "inputs": [reverse, {"op": "ids", "ids": outputs[:1]}]}, outputs[:1]),
        ({"op": "binding_project", "input": reverse, "binding_path": ["src_expr"]},
         [members[0], members[9999]]),
        ({"op": "binding_project", "input": multi, "binding_path": ["src_expr", "src_expr"]},
         [members[0], members[9999]]),
        ({"op": "binding_project", "input": multi, "binding_path": ["src_expr"]}, outputs[:2]),
        ({"op": "binding_compare", "input": multi, "left_path": ["src_expr", "src_expr"],
          "right_path": [], "comparison": "="}, [members[0], members[9999]]),
    ]
    try:
        assert reference["op"] == "retrieval_ref" and reference["size"] == 10000
        cursor.execute("SELECT iri_to_id(?, 0)", unknown_uri)
        assert cursor.fetchone()[0] is None
        assert graph._sparql_rows(
            'SELECT (bif:iri_to_id(STR("' + unknown_uri + '"), 0) AS ?native) WHERE {}'
        ) == [(None,)]
        cursor.execute("SELECT iri_to_id(?, 0)", unknown_uri)
        assert cursor.fetchone()[0] is None
        assert "_capture_bindings" not in reference
        for expression, expected in cases:
            result = graph.materialize_backend_expr(expression, sample_limit=10)
            assert result["status"] == "ok", result.get("reason")
            assert not result["members_limited"], result
            assert sorted(result["members"]) == sorted(expected)
            assert all(member.startswith("m.") for member in result["members"])
            assert graph.count_backend_expr(expression)["value"] == len(expected)
        assert "_capture_bindings" not in reference
        # Reading/projecting the source still exposes ordinary public MIDs.
        source = graph.materialize_backend_expr(reference, sample_limit=3)
        assert source["status"] == "ok" and source["members_limited"]
        assert all(member.startswith("m.") for member in source["members"])
    finally:
        graph._cur.execute(f"SPARQL CLEAR GRAPH <{graph_uri}>")
        cursor.execute(f"DELETE FROM {MEMBER_TABLE} WHERE RESULT_ID = ?", reference["ref"])
        cursor.execute(f"DELETE FROM {RESULT_TABLE} WHERE RESULT_ID = ?", reference["ref"])
        cursor.close()
