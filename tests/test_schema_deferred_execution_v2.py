"""Small execution trajectories: real GraphAgent + FB compiler, fake IO only.

These tests stop at the SPARQL transport boundary. They do not replace the
set-expression builder, materializer, completeness adapter, or set persistence.
Schema authorization/navigation has separate tests; lightweight rendering here
prevents member labels from adding unrelated value queries to the IO audit.
"""

from __future__ import annotations

import copy

import pytest

from tot.agent.GraphAgent import GraphAgent
from tot.agent.fb_graph_funcs import FBGraphFuncs


FIELD = "test.entity.measure"
CLASS = "test.entity"


def _fixture(*, rows=(("m.keep",),), field_type="type.float"):
    graph = FBGraphFuncs.__new__(FBGraphFuncs)
    graph.property_domain_map = {FIELD: CLASS}
    graph.property_range_map = {FIELD: field_type}
    graph.type_parents = {CLASS: ["type.object"]}
    graph.roles = {FIELD}
    graph.reverse_map = {}
    graph.queries = []
    graph.legacy_calls = []

    def select(query):
        graph.queries.append(query)
        return list(rows)

    def forbidden_legacy(*args, **kwargs):
        graph.legacy_calls.append((args, kwargs))
        raise AssertionError("never compute on a preview via the legacy handler")

    graph._sparql_rows = select
    graph.Filter = forbidden_legacy
    graph.Intersect = forbidden_legacy
    graph.OrderBy = forbidden_legacy
    graph._get_node_data = lambda node: {}
    graph._lookup_mid_by_label = lambda label: None

    agent = GraphAgent.__new__(GraphAgent)
    agent.gfunc = graph
    agent.detector = None
    agent.stage_mgr = None
    agent.enable_classset = True
    agent.set_id_hybrid = True
    agent.set_id_remap = False
    agent.SET_PREVIEW_LIMIT = 5
    agent.executed_actions = set()
    agent._last_action_meta = None
    agent._phase = "action"
    agent._last_action_json = ""
    agent._sig2pretty = {}
    agent._label_cache = {}
    agent._label_reverse = {}
    agent._step_no = 1
    agent._pending_step_evidence = {"step_idx": 1, "shown_nodes": {}, "shown_sets": {}}
    agent._pending_action_meta = {}
    agent._pinned_steps = {}
    agent._pinned_order = []
    agent._obs_entries = []
    agent._obs_by_step = {}
    agent.question = "Which anchored entities have a measure greater than 2.2?"
    agent._ensure_expand_runtime_attrs()
    # Only optional label/detail presentation is replaced; execution, scope
    # completeness, schema surfaces and persisted metadata stay production code.
    agent._sample_member_lines = lambda *args, **kwargs: []
    agent._preview_members = lambda members, limit, **kwargs: (", ".join(members[:limit]), max(0, len(members) - limit))
    agent._render_set_op_member_details = lambda *args, **kwargs: []
    agent._compose_observation = lambda state, fallback_lines=None: "\n".join(fallback_lines or [])
    return agent, {"sets_meta": {}}, graph


def _run(agent, state, name, **args):
    action = {"name": name, "args": copy.deepcopy(args)}
    return agent._exec_dynamic(name, args, state, f"action:{len(agent.executed_actions)}:{name}", action)


def _last_meta(state):
    return state["sets_meta"][state["last_set_id"]]


def _assert_deferred(agent, state, observation):
    meta = _last_meta(state)
    assert meta["materialization_status"] == "deferred"
    assert meta["members_limited"] is True
    assert meta["size_exact"] is False
    assert meta["exact_size"] is None
    assert meta["members"] == []
    assert "size=unknown" in observation
    assert "size=0" not in observation
    assert "Members (0)" not in observation and "∅" not in observation
    assert agent._set_size_display(meta) == "size=unknown"
    inputs = agent._schema_scope_inputs(state, agent._schema_set_scope(state, state["last_set_id"]))
    assert inputs["member_ids_complete"] is False


def test_class_filter_stays_deferred_until_anchored_intersect():
    agent, state, graph = _fixture()
    class_result = _run(agent, state, "ClassSet", type=CLASS)
    class_set = state["last_set_id"]
    _assert_deferred(agent, state, class_result[0])
    assert class_result[4] is True, "a newly registered deferred ClassSet is real progress"
    assert graph.queries == []
    state["sets_meta"][class_set]["members"] = ["m.class_preview"]
    filtered = _run(agent, state, "Filter", from_set=class_set, attr=FIELD, op=">", value=2.2)
    filter_set = state["last_set_id"]
    _assert_deferred(agent, state, filtered[0])
    assert filtered[4] is True
    assert graph.queries == []
    assert _last_meta(state)["backend_expr"]["input"] == {"op": "class", "type": CLASS}

    # An independently anchored track excludes m.preview and includes m.keep.
    # Intersect must use its whole backend expression, not either track's sample.
    anchor_expr = {"op": "hop", "src_expr": {"op": "ids", "ids": ["m.anchor"]},
                   "rel": "test.anchor.entities", "reverse": False}
    state["sets_meta"]["Sanchor"] = {
        "members": ["m.preview"], "size": 1, "exact_size": None,
        "members_limited": True, "size_exact": False, "backend_expr": anchor_expr,
    }
    result = _run(agent, state, "Intersect", sets=[filter_set, "Sanchor"])
    assert len(graph.queries) == 1
    query = graph.queries[0]
    assert "SELECT DISTINCT ?x" in query
    assert "fb:type.object.type fb:test.entity" in query
    assert f"fb:{FIELD}" in query and "> 2.2000022" in query
    assert "fb:m.anchor" in query and "fb:test.anchor.entities" in query
    assert "m.preview" not in query and "m.class_preview" not in query
    assert all(token not in query for token in ("REGEX(", "REPLACE(", "xsd:double("))
    assert _last_meta(state)["members"] == ["m.keep"]
    assert _last_meta(state)["materialization_status"] == "complete"
    assert _last_meta(state)["size_exact"] is True
    assert _last_meta(state)["exact_size"] == 1
    assert result[4] is True
    assert graph.legacy_calls == []


def test_orderby_on_deferred_class_composes_without_preview_query():
    agent, state, graph = _fixture()
    _run(agent, state, "ClassSet", type=CLASS)
    source = state["last_set_id"]
    result = _run(agent, state, "OrderBy", from_set=source, attr=FIELD, dir="DESC")
    _assert_deferred(agent, state, result[0])
    assert _last_meta(state)["backend_expr"]["op"] == "orderby"
    assert graph.queries == [] and graph.legacy_calls == []


def test_topk_backend_failure_never_selects_from_unordered_preview():
    agent, state, graph = _fixture()
    _run(agent, state, "ClassSet", type=CLASS)
    source = state["last_set_id"]
    state["sets_meta"][source]["members"] = ["m.preview"]
    before = copy.deepcopy(state["sets_meta"])
    graph._sparql_rows = lambda query: (_ for _ in ()).throw(RuntimeError("backend_unavailable"))
    result = _run(agent, state, "TopK", from_set=source, k=1)
    assert "topk_backend_failed" in result[0]
    assert state["sets_meta"] == before
    assert state["last_backend_failure"]["status"] == "failed"


def test_topk_complete_empty_denotation_is_not_an_execution_error():
    agent, state, graph = _fixture(rows=())
    state["sets_meta"]["Sempty"] = {
        "members": [], "size": 0, "exact_size": 0, "members_limited": False,
        "backend_expr": {"op": "ids", "ids": []},
    }
    _run(agent, state, "TopK", from_set="Sempty", k=1)
    assert not state.get("last_err_code")
    assert _last_meta(state)["members"] == []
    assert _last_meta(state)["materialization_status"] == "complete"


def test_unknown_numeric_storage_on_deferred_class_never_filters_preview():
    agent, state, graph = _fixture(field_type="")
    _run(agent, state, "ClassSet", type=CLASS)
    source = state["last_set_id"]
    # Even if a display sample exists, it is not a complete candidate list.
    state["sets_meta"][source]["members"] = ["m.preview"]
    before_sets = copy.deepcopy(state["sets_meta"])
    result = _run(agent, state, "Filter", from_set=source, attr=FIELD, op=">", value=2.2)
    assert "numeric_filter_requires_bounded_candidates" in result[0]
    assert result[4] is False
    assert state["sets_meta"] == before_sets
    assert state["last_backend_failure"]["status"] == "unsupported"
    assert graph.queries == [] and graph.legacy_calls == []


def test_bounded_numeric_incomplete_receipt_never_falls_back_to_legacy_filter():
    agent, state, graph = _fixture(field_type="")
    graph._feature_read_candidate_limit = 1
    state["sets_meta"]["Ssmall"] = {
        "members": ["m.keep", "m.other"], "size": 2, "exact_size": 2,
        "members_limited": False, "size_exact": True,
        "backend_expr": {"op": "ids", "ids": ["m.keep", "m.other"]},
    }
    result = _run(agent, state, "Filter", from_set="Ssmall", attr=FIELD, op=">", value=2.2)
    assert "numeric_filter_candidate_budget_exceeded" in result[0]
    assert result[4] is False
    assert set(state["sets_meta"]) == {"Ssmall"}
    assert state["last_backend_failure"]["status"] == "incomplete"
    assert graph.queries == [] and graph.legacy_calls == []


def test_backend_failure_on_intersect_does_not_publish_preview_intersection():
    agent, state, graph = _fixture()
    _run(agent, state, "ClassSet", type=CLASS)
    deferred = state["last_set_id"]
    state["sets_meta"][deferred]["members"] = ["m.preview"]
    state["sets_meta"]["Sanchor"] = {
        "members": ["m.preview"], "size": 1, "exact_size": 1,
        "members_limited": False, "size_exact": True,
        "backend_expr": {"op": "ids", "ids": ["m.preview"]},
    }
    before = copy.deepcopy(state["sets_meta"])

    def failing_transport(query):
        graph.queries.append(query)
        raise RuntimeError("fixture_backend_unavailable")

    graph._sparql_rows = failing_transport
    result = _run(agent, state, "Intersect", sets=[deferred, "Sanchor"])
    assert "fixture_backend_unavailable" in result[0]
    assert result[4] is False
    assert state["sets_meta"] == before
    assert state["last_backend_failure"]["status"] == "failed"
    assert len(graph.queries) == 1 and graph.legacy_calls == []


@pytest.mark.parametrize("rows, expected", [((("m.keep",),), ["m.keep"]), ((), [])])
def test_complete_small_typed_filter_remains_exact(rows, expected):
    agent, state, graph = _fixture(rows=rows)
    state["sets_meta"]["Ssmall"] = {
        "members": ["m.keep", "m.other"], "size": 2, "exact_size": 2,
        "members_limited": False, "size_exact": True,
        "backend_expr": {"op": "ids", "ids": ["m.keep", "m.other"]},
    }
    result = _run(agent, state, "Filter", from_set="Ssmall", attr=FIELD, op=">", value=2.2)
    assert "ERROR" not in result[0]
    assert len(graph.queries) == 1
    assert "VALUES ?x { fb:m.keep fb:m.other }" in graph.queries[0]
    assert _last_meta(state)["members"] == expected
    assert _last_meta(state)["materialization_status"] == "complete"
    assert _last_meta(state)["size_exact"] is True
    assert _last_meta(state)["exact_size"] == len(expected)
    assert graph.legacy_calls == []


def test_dynamic_interval_reference_cannot_use_incomplete_preview_without_expression():
    agent, state, graph = _fixture()
    _run(agent, state, "ClassSet", type=CLASS)
    candidate = state["last_set_id"]
    state["sets_meta"]["Sreference"] = {
        "members": ["m.reference_preview"], "members_limited": True,
        "size_exact": False, "exact_size": None,
    }
    result = _run(
        agent, state, "Filter", from_set=candidate, attr="overlap", op="",
        value=["candidate.interval.start", "candidate.interval.end", "reference_interval", "reference_interval"],
        dynamic_bounds={"reference_set": "Sreference", "start_attr": "reference.interval.start", "end_attr": "reference.interval.end"},
        missing_policy="exclude",
    )
    assert "overlap_reference_expr_missing" in result[0]
    assert state["last_set_id"] == candidate
    assert graph.queries == [] and graph.legacy_calls == []


def test_known_empty_dynamic_reference_is_complete_ids_not_unknown():
    agent, state, _ = _fixture()
    state["sets_meta"]["Sempty"] = {
        "members": [], "members_limited": False, "size_exact": True,
        "size": 0, "exact_size": 0,
    }
    assert agent._dynamic_interval_reference_expr({"reference_set": "Sempty"}, state) == {
        "op": "ids", "ids": [],
    }


def test_graphagent_dynamic_interval_uses_full_reference_expression_with_real_local_sparql():
    rdflib = pytest.importorskip("rdflib", reason="local SPARQL acceptance uses an isolated rdflib target")
    agent, state, graph = _fixture()
    store = rdflib.Graph()
    ns = rdflib.Namespace("http://rdf.freebase.com/ns/")
    for identifier, start, end, kind in (
        ("m.left", "2000-01-01", "2002-01-01", "reference"),
        ("m.right", "2008-01-01", "2010-01-01", "reference"),
        ("m.keep", "2001-01-01", "2001-06-01", "candidate"),
        ("m.unanchored", "2001-01-01", "2001-06-01", "candidate"),
        ("m.gap", "2004-01-01", "2006-01-01", "candidate"),
    ):
        store.add((ns[identifier], ns["type.object.type"], ns[CLASS if kind == "candidate" else "reference.interval"]))
        for key, value in (("start", start), ("end", end)):
            store.add((ns[identifier], ns[f"{kind}.interval.{key}"], rdflib.Literal(value, datatype=rdflib.XSD.date)))

    def select(query):
        graph.queries.append(query)
        return [tuple(str(value) for value in row) for row in store.query(query)]

    graph._sparql_rows = select
    graph.get_feature = lambda *args: pytest.fail("dynamic reference must not trigger hidden NodeFeature")
    graph.read_feature_values = lambda *args, **kwargs: pytest.fail("correlated intervals must not be converted to scalar reads")
    _run(agent, state, "ClassSet", type=CLASS)
    candidate = state["last_set_id"]
    reference_expr = {"op": "class", "type": "reference.interval"}
    state["sets_meta"]["Sreference"] = {
        "members": ["m.reference_preview"], "members_limited": True,
        "size_exact": False, "exact_size": None, "backend_expr": reference_expr,
    }
    bounds = {"reference_set": "Sreference", "start_attr": "reference.interval.start", "end_attr": "reference.interval.end"}
    result = _run(
        agent, state, "Filter", from_set=candidate, attr="overlap", op="",
        value=["candidate.interval.start", "candidate.interval.end", "reference_interval", "reference_interval"],
        dynamic_bounds=bounds, missing_policy="exclude",
    )
    _assert_deferred(agent, state, result[0])
    filtered = state["last_set_id"]
    assert _last_meta(state)["backend_expr"]["reference_expr"] == reference_expr
    assert _last_meta(state)["backend_expr"]["dynamic_bounds"] == bounds
    assert "reference_expr" not in state["last_action"]["args"]
    assert "2000-01-01" not in result[0] and "2010-01-01" not in result[0]
    assert graph.queries == []
    state["sets_meta"]["Sanchor"] = {
        "members": ["m.keep", "m.gap"], "members_limited": False,
        "size_exact": True, "size": 2, "exact_size": 2,
        "backend_expr": {"op": "ids", "ids": ["m.keep", "m.gap"]},
    }
    final = _run(agent, state, "Intersect", sets=[filtered, "Sanchor"])
    assert "ERROR" not in final[0]
    assert _last_meta(state)["members"] == ["m.keep"]
    assert _last_meta(state)["exact_size"] == 1
    assert len(graph.queries) == 1 and "m.reference_preview" not in graph.queries[0]
    assert graph.legacy_calls == []
