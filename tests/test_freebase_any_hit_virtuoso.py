"""Opt-in checks of final-answer existence using RDF term identity."""
import os
import uuid
from types import SimpleNamespace

import pytest

from tests.test_retrieve_tree_virtuoso import backend
from tot.agent.fb_graph_funcs import NS
from tot.protocol.parity import FreebaseParityAdapter, build_parity_context


pytestmark = pytest.mark.skipif(os.getenv("TOT_TEST_VIRTUOSO") != "1",
                               reason="requires an isolated test Virtuoso endpoint")


def _context(graph, expr, official):
    agent = SimpleNamespace(gfunc=graph, _current=SimpleNamespace(state={
        "sets_meta": {"Final": {"backend_expr": expr}}}))
    return build_parity_context(agent=agent,
        raw={"answers": [{"answer_id": official}]})


def test_any_hit_checks_unsampled_member_of_real_persistent_union(backend, monkeypatch):
    graph, reference, ids, _, _ = backend
    expr = {"op": "union", "inputs": [reference, {"op": "ids", "ids": ids[2:]}]}
    preview = graph.materialize_backend_expr(expr, sample_limit=2)
    assert preview["members_limited"] and ids[-1] not in preview["members"], preview
    materialize = graph.materialize_bounded_candidates
    calls = []

    def checked_materialize(source, *, candidate_limit):
        calls.append(source)
        assert source["op"] == "intersect"  # Only the existing membership check.
        assert candidate_limit == 1
        return materialize(source, candidate_limit=candidate_limit)

    monkeypatch.setattr(graph, "materialize_bounded_candidates", checked_materialize)
    monkeypatch.setattr(graph, "materialize_backend_expr",
        lambda *args, **kwargs: pytest.fail("entity AnyHit must not request a preview"))
    result = FreebaseParityAdapter().evaluate(_context(graph, expr, ids[-1]),
        [{"kind": "hop", "produces": "Final"}], answer_criterion="any_hit")
    assert len(calls) == 1
    assert result["plan_status"] == "not_requested", result
    assert result["plan_denotation"] is None, result
    assert result["gold_sparql_status"] == "not_requested", result
    assert result["plan_official_any_hit"] is True, result
    assert result["any_hit_witness"]["sample"] == [ids[-1]], result


def test_any_hit_does_not_match_rdf_literal_spelling_an_entity_id(backend):
    graph, reference, ids, _, _ = backend
    graph_uri = "urn:tot:any-hit:literal-test:" + uuid.uuid4().hex
    rel = "example.any_hit_literal"
    graph._cur.execute(f'SPARQL INSERT DATA {{ GRAPH <{graph_uri}> {{ '
        f'<{NS}{ids[0]}> <{NS}{rel}> "{ids[2]}" . }} }}')
    try:
        expr = {"op": "hop", "src_expr": reference, "rel": rel}
        assert graph.materialize_backend_expr(expr, sample_limit=2)["members"] == [ids[2]]
        result = FreebaseParityAdapter().evaluate_any_hit(_context(graph, expr, ids[2]),
            [{"kind": "hop", "produces": "Final"}])
        assert result["plan_denotation"] is None, result
        assert result["plan_official_any_hit"] is False, result
    finally:
        graph._cur.execute(f"SPARQL CLEAR GRAPH <{graph_uri}>")
