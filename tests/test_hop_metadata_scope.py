"""Exercise real Hop and metadata owners without a SPARQL endpoint."""
from contextlib import contextmanager

import pytest

from tests.test_hop_performance_diagnostics import Graph, REL, _fixture, _run
from tot.agent.fb_graph_funcs import FBGraphFuncs


class MetadataGraph(Graph, FBGraphFuncs):
    list_relations = FBGraphFuncs.list_relations
    list_features = FBGraphFuncs.list_features

    def __init__(self, *, count=3, batch_size=128, row_limit=100, predicate_limit=10,
                 fail_prefetch=False, malformed_prefetch=False, fail_hydration=False):
        Graph.__init__(self, fail_hydration=fail_hydration)
        rdf = pytest.importorskip("rdflib")
        self.store = rdf.Graph()
        ns = rdf.Namespace("http://rdf.freebase.com/ns/")
        self.members = [f"m.hit{index}" for index in range(count)]
        for node in self.members:
            self.store.add((ns[node], ns[REL], ns["m.target"]))
            self.store.add((ns[node], ns["test.title"], rdf.Literal(node)))
        self._schema_inventory_batch_size = batch_size
        self._schema_inventory_row_limit = row_limit
        self._list_pred_limit = predicate_limit
        self.fail_prefetch = fail_prefetch
        self.malformed_prefetch = malformed_prefetch
        self.queries = []

    def materialize_backend_expr(self, expr, sample_limit):
        return {"status": "ok", "members": list(reversed(self.members)), "members_limited": False}

    def _sparql_rows(self, query):
        self.queries.append(query)
        if "?kind" in query:
            if self.fail_prefetch:
                raise TimeoutError("prefetch failed")
            if self.malformed_prefetch:
                return [("http://rdf.freebase.com/ns/m.outside", REL, "relation")]
        return [tuple(str(value) for value in row) for row in self.store.query(query)]


def run_hop(*, expire_before_tail=False, strict=False, hydrate_limit=40, **graph_options):
    agent, state, _, _ = _fixture(enabled=False, strict=strict)
    graph = MetadataGraph(**graph_options)
    agent.gfunc = graph
    agent.set_op_detail_limit = hydrate_limit
    if expire_before_tail:
        original_scope = graph.metadata_read_scope

        @contextmanager
        def expired_scope(nodes, **kwargs):
            with original_scope(nodes, **kwargs) as ordered:
                def members():
                    yield from ordered
                    # Control: getters see no prefetch after hydration, as at
                    # the old scope boundary. Their production fallback stays real.
                    graph._metadata_predicate_cache.clear()
                yield members()

        graph.metadata_read_scope = expired_scope
    result = _run(agent, state)
    return result, state, agent.g_evidence, graph


@pytest.mark.parametrize("options,strict,hydrate_limit,queries_saved", [
    ({}, False, 40, 6),
    ({"batch_size": 2}, False, 40, 2),
    ({"count": 5, "batch_size": 2}, False, 3, 0),
    ({"row_limit": 2}, False, 40, 0),
    ({"predicate_limit": 1}, False, 40, 0),
    ({"fail_prefetch": True}, False, 40, 0),
    ({"malformed_prefetch": True}, False, 40, 0),
    ({}, False, 1, 2),
    ({}, True, 40, 0),
])
def test_hop_tail_reuses_only_complete_current_batch_without_changing_results(
    options, strict, hydrate_limit, queries_saved,
):
    control = run_hop(expire_before_tail=True, strict=strict, hydrate_limit=hydrate_limit, **options)
    actual = run_hop(strict=strict, hydrate_limit=hydrate_limit, **options)
    assert actual[:3] == control[:3]  # Public observation, full state and evidence.
    result, state, evidence, graph = actual
    assert state["sets_meta"]["Sresult"]["members"] == graph.members
    assert list(state["retrieved"]) == graph.members
    assert len(state["retrieved_nodes"]) == (0 if strict else min(hydrate_limit, len(graph.members)))
    assert state["last_relations"] == ([] if strict else [REL])
    assert state["last_features"] == ([] if strict else ["test.title"])
    assert len(control[3].queries) - len(graph.queries) == queries_saved
    assert getattr(graph, "_metadata_predicate_cache", None) is None
    if strict:
        assert not graph.queries


def test_hydration_exception_keeps_error_and_restores_prior_metadata_scope():
    agent, state, _, _ = _fixture(enabled=False)
    graph = MetadataGraph(fail_hydration=True)
    previous = {("m.previous", "relation"): ("previous.relation",)}
    graph._metadata_predicate_cache = previous
    agent.gfunc = graph
    with pytest.raises(RuntimeError, match="private SQL"):
        _run(agent, state)
    assert graph._metadata_predicate_cache is previous
    assert not state["retrieved_nodes"]
