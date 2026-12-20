"""Joint witnesses survive until explicit comparison, never global Diff."""
from copy import deepcopy

import pytest

from tot.agent.fb_graph_funcs import FBGraphFuncs
from tot.protocol.actions import ActionSchemaError, action_registry
from tot.protocol.authorization import authorize
from tot.protocol.evidence import EvidenceFrontierBuilder
from tot.protocol.grounding import grounding_planner
from tot.protocol.profiles import profile_registry


def _handles():
    source = {"op": "ids", "ids": ["m.a", "m.b", "m.c"]}
    event = {"op": "hop", "src_expr": source, "rel": "test.play", "reverse": False}
    answer = {"op": "hop", "src_expr": event, "rel": "test.play", "reverse": True}
    return {"S0": {"backend_expr": source, "requires": [], "handle_kind": "entity_set"},
            "S1": {"backend_expr": event, "requires": ["S0"], "handle_kind": "entity_set"},
            "S2": {"backend_expr": answer, "requires": ["S1"], "handle_kind": "entity_set"}}


def _action(op="!="):
    return {"name": "Compare", "args": {"from_set": "S2", "mode": "same_path", "op": op,
                                          "left_path": ["S2"], "right_path": ["S2", "S1", "S0"]}}


@pytest.fixture
def backend():
    rdf = pytest.importorskip("rdflib")
    store = rdf.Graph()
    ns = rdf.Namespace("http://rdf.freebase.com/ns/")
    for player, event in (("m.a", "m.shared"), ("m.b", "m.shared"), ("m.c", "m.solo")):
        store.add((ns[player], ns["test.play"], ns[event]))
    graph = FBGraphFuncs.__new__(FBGraphFuncs)
    graph.reverse_map = {}
    graph.property_domain_map = {"test.play": "test.player"}
    graph.property_range_map = {"test.play": "test.event"}
    graph.queries = []
    def query(text):
        graph.queries.append(text)
        return [tuple(str(cell) for cell in row) for row in store.query(text)]
    graph._sparql_rows = query
    graph.rdf_store = store
    return graph


@pytest.mark.parametrize("op,expected", [("!=", ["m.a", "m.b"]), ("=", ["m.a", "m.b", "m.c"]),
                                         ("==", ["m.a", "m.b", "m.c"])])
def test_compare_each_witness_then_project_deduplicated_members(backend, op, expected):
    handles = _handles()
    before = deepcopy(handles)
    result = backend.execute_typed_action("Compare", _action(op)["args"], input_handles={"by_id": handles})
    assert result["status"] == "ok", result
    assert result["items"] == expected and result["size_exact"]
    assert handles == before
    assert backend._backend_expr_output_type(result["backend_expr"]) == "test.player"
    assert len(backend.queries) == 1
    assert "ORDER BY ASC(STR(?x))" in backend.queries[0]
    # The intermediate DISTINCT retains the source binding for the comparison.
    assert "SELECT DISTINCT ?__be_hop_3 ?__be_hop_4" in backend.queries[0]
    original = backend.materialize_backend_expr(handles["S2"]["backend_expr"])
    assert original["members"] == ["m.a", "m.b", "m.c"]
    assert "binding_key" not in backend.queries[-1]


def test_complete_runtime_scope_anchors_compare_and_keeps_joint_witness_lineage(backend):
    from tests.test_schema_deferred_execution_v2 import _fixture

    agent, state, _ = _fixture()
    handles = _handles()
    handles["S2"].update(members=["m.a", "m.b", "m.c"], exact_size=3, members_limited=False)
    state["sets_meta"] = handles
    before = deepcopy(handles)
    inputs, requires = agent._typed_action_source_handles("Compare", _action()["args"], state)
    result = backend.execute_typed_action("Compare", _action()["args"], input_handles=inputs)
    assert inputs["execution_scope"]["member_ids_complete"] is True
    assert requires == ["S2", "S1", "S0"] and handles == before
    assert result["items"] == ["m.a", "m.b"] and result["size_exact"]
    natural_query = backend.queries[-1]
    original = backend.materialize_backend_expr(result["backend_expr"])
    assert result["items"] == original["members"]
    assert natural_query == backend.queries[-1]
    assert "VALUES ?x { fb:m.a fb:m.b fb:m.c }" not in natural_query
    assert result["backend_expr"]["input"] == before["S2"]["backend_expr"]
    assert "execution_scope" not in result

    # Another comparison must constrain the SAME witness, not independently
    # find an equal witness after the first inequality has projected its IDs.
    handles["S3"] = {"backend_expr": result["backend_expr"], "requires": requires,
                     "members": result["items"], "exact_size": 2, "members_limited": False}
    args = {"from_set": "S3", "mode": "same_path", "op": "==", "left_path": ["S3"],
            "right_path": ["S3", "S2", "S1", "S0"]}
    inputs, _ = agent._typed_action_source_handles("Compare", args, state)
    second = backend.execute_typed_action("Compare", args, input_handles=inputs)
    assert second["status"] == "empty" and second["size_exact"]
    assert second["backend_expr"]["input"] == result["backend_expr"]


@pytest.mark.parametrize("member_count", [0, 1, 2, 5, 28])
def test_complete_compare_scope_matches_original_semantics_at_every_size(backend, monkeypatch, member_count):
    from rdflib import Namespace

    ns = Namespace("http://rdf.freebase.com/ns/")
    members = [f"m.case_{i}" for i in range(member_count)]
    for member in members:
        backend.rdf_store.add((ns["m.origin"], ns["test.member"], ns[member]))
    source = {"op": "hop", "src_expr": {"op": "ids", "ids": ["m.origin"]},
              "rel": "test.member"}
    args = {"from_set": "S0", "mode": "same_path", "op": "==",
            "left_path": ["S0"], "right_path": ["S0"]}
    inputs = {"by_id": {"S0": {"backend_expr": source, "handle_kind": "entity_set", "requires": []}},
              "execution_scope": {"member_ids": members, "member_ids_complete": True, "backend_expr": source}}
    before = deepcopy(inputs)
    materialize = backend.materialize_backend_expr
    executions = []

    def capture(expr, **kwargs):
        executions.append(deepcopy(expr))
        return materialize(expr, **kwargs)

    monkeypatch.setattr(backend, "materialize_backend_expr", capture)
    result = backend.execute_typed_action("Compare", args, input_handles=inputs)
    natural_query = backend.queries[-1]
    original = materialize(result["backend_expr"])
    assert result["items"] == original["members"] == sorted(members)
    assert result["size_exact"] and not original["members_limited"]
    assert inputs == before
    assert result["backend_expr"]["input"] == source
    if member_count == 1:
        assert executions == [{"op": "intersect", "inputs": [
            {"op": "ids", "ids": members}, result["backend_expr"]]}]
        assert "VALUES ?x { fb:m.case_0 }" in natural_query
    else:
        assert executions == [result["backend_expr"]]
        assert natural_query == backend.queries[-1]


@pytest.mark.parametrize("unsafe", ["partial", "invalid_single_id", "wrong_expression"])
def test_singleton_compare_scope_keeps_existing_authority_checks(backend, unsafe):
    handles = _handles()
    scope = {"member_ids": ["m.a"], "member_ids_complete": True,
             "backend_expr": handles["S2"]["backend_expr"]}
    if unsafe == "partial":
        scope["member_ids_complete"] = False
    elif unsafe == "invalid_single_id":
        scope["member_ids"] = ["ns:test.player"]
    else:
        scope["backend_expr"] = {"op": "ids", "ids": ["m.a"]}
    inputs = {"by_id": handles, "execution_scope": scope}
    result = backend.execute_typed_action("Compare", _action()["args"], input_handles=inputs)
    natural_query = backend.queries[-1]
    original = backend.materialize_backend_expr(result["backend_expr"])
    assert result["items"] == original["members"] == ["m.a", "m.b"]
    assert result["size_exact"] and natural_query == backend.queries[-1]
    assert "VALUES ?x" not in natural_query


def test_empty_compare_scope_still_validates_the_original_binding_path(backend):
    handles = _handles()
    args = _action()["args"]
    args["right_path"] = ["S2", "missing"]
    result = backend.execute_typed_action("Compare", args, input_handles={
        "by_id": handles, "execution_scope": {"member_ids": [], "member_ids_complete": True,
                                               "backend_expr": handles["S2"]["backend_expr"]}})
    assert result["status"] == "unsupported" and result["reason"]
    assert backend.queries == []


@pytest.mark.parametrize("unsafe", ["partial", "invalid_id", "wrong_expression"])
def test_unsafe_candidate_scope_keeps_full_original_compare(backend, unsafe):
    from tests.test_schema_deferred_execution_v2 import _fixture

    agent, state, _ = _fixture()
    state["sets_meta"] = _handles()
    state["sets_meta"]["S2"].update(members=["m.a"], exact_size=3, members_limited=True)
    inputs, _ = agent._typed_action_source_handles("Compare", _action()["args"], state)
    assert inputs["execution_scope"]["member_ids_complete"] is False
    if unsafe == "invalid_id":
        # Silently filtering out the schema resource would still incorrectly
        # narrow this forged scope to a, losing the valid answer b.
        inputs["execution_scope"].update(member_ids=["m.a", "ns:test.player"], member_ids_complete=True)
    elif unsafe == "wrong_expression":
        inputs["execution_scope"].update(member_ids_complete=True, backend_expr={"op": "ids", "ids": ["m.a"]})
    result = backend.execute_typed_action("Compare", _action()["args"], input_handles=inputs)
    assert result["items"] == ["m.a", "m.b"] and result["size_exact"]
    assert "VALUES ?x" not in backend.queries[-1]


def test_compare_candidate_does_not_refill_a_ranked_self_match(backend):
    from rdflib import Namespace
    from tests.test_schema_deferred_execution_v2 import _fixture

    ns = Namespace("http://rdf.freebase.com/ns/")
    backend.rdf_store.remove((None, None, None))
    for player, event in (("m.a", "m.solo"), ("m.b", "m.shared"), ("m.c", "m.shared")):
        backend.rdf_store.add((ns[player], ns["test.play"], ns[event]))
    agent, state, _ = _fixture()
    handles = _handles()
    handles["S3"] = {"backend_expr": {"op": "topk", "input": handles["S2"]["backend_expr"], "k": 1},
                     "requires": ["S2"], "members": ["m.a"], "exact_size": 1, "members_limited": False}
    state["sets_meta"] = handles
    args = {"from_set": "S3", "mode": "same_path", "op": "!=", "left_path": ["S3"],
            "right_path": ["S3", "S2", "S1", "S0"]}
    inputs, _ = agent._typed_action_source_handles("Compare", args, state)
    result = backend.execute_typed_action("Compare", args, input_handles=inputs)
    assert result["status"] == "empty" and result["size_exact"]
    assert result["backend_expr"]["input"] == handles["S3"]["backend_expr"]
    assert "LIMIT 1" in backend.queries[-1] and "VALUES ?x { fb:m.a }" in backend.queries[-1]
    # Moving the comparison before ranking would instead refill with b.
    filtered = backend.execute_typed_action("Compare", _action()["args"], input_handles={"by_id": handles})
    reordered = backend.materialize_backend_expr({"op": "topk", "input": filtered["backend_expr"], "k": 1})
    assert reordered["members"] == ["m.b"]


def test_project_ignores_compare_candidate_scope_with_different_output_ids(backend):
    from tests.test_schema_deferred_execution_v2 import _fixture

    agent, state, _ = _fixture()
    state["sets_meta"] = _handles()
    state["sets_meta"]["S2"].update(members=["m.a", "m.b", "m.c"], exact_size=3, members_limited=False)
    args = {"from_set": "S2", "mode": "same_path", "binding_path": ["S2", "S1"]}
    inputs, _ = agent._typed_action_source_handles("Project", args, state)
    assert "execution_scope" not in inputs
    # Even an internal caller supplying a complete Compare hint must not
    # constrain projected events to the original player IDs.
    compared_inputs, _ = agent._typed_action_source_handles("Compare", _action()["args"], state)
    inputs["execution_scope"] = compared_inputs["execution_scope"]
    result = backend.execute_typed_action("Project", args, input_handles=inputs)
    assert result["items"] == ["m.shared", "m.solo"] and result["size_exact"]


def test_preview_is_not_the_set_used_by_later_intersection(backend):
    result = backend.execute_typed_action("Compare", _action()["args"],
                                          input_handles={"by_id": _handles()}, sample_limit=1)
    assert result["items"] == ["m.a"] and result["limited"] and not result["size_exact"]
    final = backend.materialize_backend_expr({"op": "intersect", "inputs": [
        result["backend_expr"], {"op": "ids", "ids": ["m.b"]}]})
    assert final["members"] == ["m.b"]


def test_existence_probe_checks_full_expression_without_a_sorted_preview(backend, monkeypatch):
    compared = backend.execute_typed_action("Compare", _action()["args"],
        input_handles={"by_id": _handles()})["backend_expr"]
    backend.queries.clear()
    monkeypatch.setattr(backend, "materialize_backend_expr", lambda *a, **kw: pytest.fail("unexpected preview"))
    assert backend.probe_backend_expr(compared) is True
    assert len(backend.queries) == 1
    query = backend.queries[0]
    assert query.endswith("LIMIT 1") and "ORDER BY" not in query
    assert "SELECT DISTINCT ?__be_hop_3 ?__be_hop_4" in query  # Joint witness dedup stays inside.
    assert backend.probe_backend_expr({"op": "ids", "ids": []}) is False


def test_existence_probe_preserves_nested_topk_selection(backend):
    expr = {"op": "intersect", "inputs": [
        {"op": "topk", "input": {"op": "ids", "ids": ["m.b", "m.a"]}, "k": 1},
        {"op": "ids", "ids": ["m.b"]},
    ]}
    assert backend.probe_backend_expr(expr) is False
    assert backend.queries[0].count("ORDER BY") == 1
    assert backend.queries[0].endswith("LIMIT 1")


def test_existence_probe_does_not_retry_transport_failure_as_materialization(backend, monkeypatch):
    calls = []

    def fail(query):
        calls.append(query)
        raise TimeoutError("probe_timeout")

    backend._sparql_rows = fail
    monkeypatch.setattr(backend, "materialize_backend_expr", lambda *a, **kw: pytest.fail("unexpected retry"))
    assert backend.probe_backend_expr({"op": "ids", "ids": ["m.a"]}) is False
    assert len(calls) == 1


def test_direct_orderby_probe_retains_existing_validation(backend):
    expr = {"op": "orderby", "input": {"op": "ids", "ids": ["m.a"]},
            "attr": "test.undeclared_numeric", "dir": "ASC"}
    assert backend.probe_backend_expr(expr) is False


def test_zero_topk_probe_does_not_prepare_or_query_its_input(backend, monkeypatch):
    monkeypatch.setattr(backend, "_backend_execution_where", lambda *a, **kw: pytest.fail("unexpected input read"))
    assert backend.probe_backend_expr({"op": "topk", "input": {"op": "class", "type": "test.entity"}, "k": 0}) is False
    assert backend.queries == []


@pytest.mark.parametrize("expr", [None, []])
def test_invalid_existence_probe_keeps_false_without_querying(backend, expr):
    assert backend.probe_backend_expr(expr) is False
    assert backend.queries == []


def test_shared_subexpression_occurrences_are_distinguished_by_public_dependency_path(backend):
    handles = _handles()
    handles["S3"] = {"requires": ["S2", "S0"], "backend_expr": {"op": "intersect", "inputs": [
        handles["S2"]["backend_expr"], handles["S0"]["backend_expr"]]}}
    result = backend.execute_typed_action("Compare", {"from_set": "S3", "mode": "same_path", "op": "!=",
        "left_path": ["S3"], "right_path": ["S3", "S2", "S1", "S0"]}, input_handles={"by_id": handles})
    assert result["items"] == ["m.a", "m.b"], result


def test_empty_and_repeated_correlated_comparison_keep_exact_semantics(backend):
    handles = _handles()
    same = _action()["args"]
    same["right_path"] = ["S2"]
    empty = backend.execute_typed_action("Compare", same, input_handles={"by_id": handles})
    assert empty["status"] == "empty" and empty["items"] == [] and empty["size_exact"]
    first = backend.execute_typed_action("Compare", _action()["args"], input_handles={"by_id": handles})
    handles["S3"] = {"backend_expr": first["backend_expr"], "requires": ["S2", "S1", "S0"]}
    second = backend.execute_typed_action("Compare", {"from_set": "S3", "mode": "same_path", "op": "==",
        "left_path": ["S3"], "right_path": ["S3", "S2", "S1", "S0"]}, input_handles={"by_id": handles})
    assert second["status"] == "empty", second  # Same witness cannot be both equal and unequal.


@pytest.mark.parametrize("mutation,reason", [
    (lambda h: h["S2"].update(requires=["S0"]), "not_unique_dependency"),
    (lambda h: h["S0"].update(backend_expr={"op": "ids", "ids": ["m.x"]}), "expression_mismatch"),
    (lambda h: h["S2"].update(backend_expr={"op": "union", "inputs": [h["S1"]["backend_expr"]]}), "projection_boundary"),
])
def test_missing_or_projected_bindings_fail_before_query(backend, mutation, reason):
    handles = _handles()
    mutation(handles)
    result = backend.execute_typed_action("Compare", _action()["args"], input_handles={"by_id": handles})
    assert result["status"] == "unsupported" and reason in result["reason"]
    assert not backend.queries


@pytest.mark.parametrize("name", ["Compare", "Project"])
def test_public_paths_share_authorization_grounding_and_set_remapping(name):
    frontier = EvidenceFrontierBuilder.from_observation_records(entries=[{
        "observation_id": "O1", "shown_sets": {key: {"display_id": key} for key in _handles()},
    }], question="Find other players in the same event.")
    action = (_action() if name == "Compare" else {"name": name, "args": {
        "from_set": "S2", "mode": "same_path", "binding_path": ["S2", "S1", "S0"]}})
    path_key = "right_path" if name == "Compare" else "binding_path"
    for benchmark in ("cwq", "webqsp", "grailqa"):
        profile = profile_registry.resolve(benchmark)
        assert name in action_registry.public_action_names(profile=profile)
        decision = authorize(action, frontier, profile=profile)
        assert decision.allowed, decision
        plan = grounding_planner.plan(action, frontier, profile=profile)
        assert plan.ready and not plan.prerequisites
    assert not authorize(action, frontier, profile=profile_registry.resolve("kqapro")).allowed
    mapped = action_registry.remap_set_references(name, action["args"], lambda sid: "I" + sid[1:])
    assert mapped["from_set"] == "I2" and mapped[path_key] == ["I2", "I1", "I0"]
    hidden = deepcopy(action)
    hidden["args"][path_key][-1] = "Ssecret"
    assert not authorize(hidden, frontier).allowed


def test_projection_through_topk_keeps_selected_ids_and_original_witnesses(backend):
    handles = _handles()
    filtered = backend.execute_typed_action("Compare", _action()["args"], input_handles={"by_id": handles})
    handles["S3"] = {"backend_expr": filtered["backend_expr"], "requires": ["S2", "S1", "S0"]}
    events = backend.execute_typed_action("Project", {"from_set": "S3", "mode": "same_path",
        "binding_path": ["S3", "S2", "S1"]}, input_handles={"by_id": handles})
    assert events["items"] == ["m.shared"], events
    assert backend._backend_expr_output_type(events["backend_expr"]) == "test.event"
    handles["S4"] = {"backend_expr": events["backend_expr"], "requires": ["S3", "S2", "S1"]}
    handles["S5"] = {"backend_expr": {"op": "topk", "input": events["backend_expr"], "k": 1}, "requires": ["S4"]}
    answers = backend.execute_typed_action("Project", {"from_set": "S5", "mode": "same_path",
        "binding_path": ["S5", "S4", "S3"]}, input_handles={"by_id": handles})
    assert answers["items"] == ["m.a", "m.b"], answers
    assert "LIMIT 1" in backend.queries[-1]
    # A comparison after ranking does not refill from the next ranked ID.
    handles = _handles()
    handles["S3"] = {"backend_expr": {"op": "topk", "input": handles["S2"]["backend_expr"], "k": 1}, "requires": ["S2"]}
    equality = backend.execute_typed_action("Compare", {"from_set": "S3", "mode": "same_path", "op": "==",
        "left_path": ["S3"], "right_path": ["S3", "S2", "S1", "S0"]}, input_handles={"by_id": handles})
    assert equality["items"] == ["m.a"], equality


def test_sql2plan_comparison_precedes_ranking_and_projects_the_same_answer(backend):
    from rdflib import Literal, Namespace
    from rdflib.namespace import XSD
    from tests.test_sql2linear_fixed_qids import Q866
    from tot.planner.sql2linear_pipeline import compile_query

    ns = Namespace("http://rdf.freebase.com/ns/")
    store = backend.rdf_store
    store.add((ns["m.composer"], ns["music.composer.compositions"], ns["m.01099x08"]))
    # The earlier row is a self-match. Ranking first would incorrectly return
    # nothing; hopping again after ranking would lose the witness constraint.
    for marriage, spouse, year in (("m.early", "m.composer", 2000), ("m.later", "m.good", 2001)):
        for subject, predicate, value in (
            ("m.composer", "people.person.spouse_s", ns[marriage]),
            (marriage, "people.marriage.spouse", ns[spouse]),
            (marriage, "people.marriage.type_of_union", ns["m.04ztj"]),
            (marriage, "people.marriage.from", Literal(f"{year}-01-01T00:00:00", datatype=XSD.dateTime)),
        ):
            store.add((ns[subject], ns[predicate], value))
    backend.property_range_map.update({"people.marriage.from": "type.datetime"})
    output = compile_query(sparql=Q866, question="Who composed Come in Stranger's first wife?")
    assert output.status == "executable"
    handles = {}
    for step in output.L3b_visible_steps:
        inputs = [handles[sid]["backend_expr"] for sid in step.requires]
        if step.op == "RETRIEVE":
            expr = {"op": "ids", "ids": [step.args["mid"]]}
        elif step.op == "HOP":
            expr = {"op": "hop", "src_expr": inputs[0], "rel": step.args["pred"],
                    "reverse": step.args["direction"] == "rev"}
        elif step.op in {"COMPARE", "PROJECT"}:
            result = backend.execute_typed_action(step.op.title(), step.args, input_handles={"by_id": handles})
            assert result["status"] == "ok", result
            expr = result["backend_expr"]
        elif step.op == "NODE_FEATURE":
            break  # Answer labels do not change the selected entity IDs.
        else:
            name = {"FILTER": "Filter", "ORDER_BY": "OrderBy", "TOPK": "TopK"}[step.op]
            composed = backend.compose_setop_expr(name, step.args, inputs)
            assert composed["status"] == "deferred", composed
            expr = composed["backend_expr"]
        handles[step.produces] = {"backend_expr": expr, "requires": step.requires, "handle_kind": "entity_set"}
    actual = backend.materialize_backend_expr(expr)
    # The compiler accepts the legacy lowercase spelling in source data;
    # execution of the independent reference needs standard dateTime syntax.
    reference = "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\n" + Q866.replace("xsd:datetime", "xsd:dateTime")
    # All fixture endpoints are IRIs; the language guard is vacuous. Omit its
    # empty short-string spelling unsupported by this RDFLib/parser pairing.
    reference = "\n".join(line for line in reference.splitlines() if "langMatches" not in line)
    expected = [str(row[0]).removeprefix(str(ns)) for row in store.query(reference)]
    assert actual["members"] == expected == ["m.good"]


@pytest.mark.parametrize("update", [{"op": ">"}, {"right_path": ["S0"]}, {"value": "gold"},
                                     {"right_path": ["S2", "S2"]}, {"mode": "other"}])
def test_invalid_binding_comparison_shape_is_rejected(update):
    action = _action()
    action["args"].update(update)
    with pytest.raises(ActionSchemaError):
        action_registry.validate_structure(action)


@pytest.mark.parametrize("name", ["Compare", "Project"])
def test_graphagent_uses_the_same_backend_and_preserves_path_handles(name):
    from tests.test_schema_deferred_execution_v2 import _fixture, _run, _last_meta
    agent, state, graph = _fixture(rows=(("m.a",), ("m.b",)))
    state["sets_meta"].update(_handles())
    args = (_action()["args"] if name == "Compare" else {
        "from_set": "S2", "mode": "same_path", "binding_path": ["S2", "S1", "S0"]})
    obs, _, _, _, progress, _ = _run(agent, state, name, **args)
    result = _last_meta(state)
    assert progress and "ERROR" not in obs
    assert result["members"] == ["m.a", "m.b"]
    assert result["backend_expr"]["op"] == "binding_" + name.lower()
    assert result["requires"] == ["S2", "S1", "S0"]
    assert not graph.legacy_calls and len(graph.queries) == 1


def test_grailqa_compiler_emits_exact_public_paths_not_diff_for_variable_inequality():
    from tests.test_grailqa_graphquery_pipeline import _class, _entity, _compile
    nodes = [_class(0, "test.player", question_node=1), _class(1, "test.event"),
             _class(2, "test.player"), _entity(3, "m.league", "test.league")]
    edges = [{"start": 0, "end": 1, "relation": "test.play"},
             {"start": 2, "end": 1, "relation": "test.play"},
             {"start": 2, "end": 3, "relation": "test.league"}]
    old = _compile(nodes, edges)
    steps = _compile(nodes, edges, sparql="FILTER(?x0 != ?x2)")
    compare, = [step for step in steps if step["kind"] == "compare"]
    assert not any(step["kind"] == "diff" for step in steps)
    assert len(steps) == len(old) + 1
    by_set = {step["produces"]: step for step in steps}
    for key in ("left_path", "right_path"):
        path = compare["compare"][key]
        for parent, child in zip(path, path[1:]):
            assert child in by_set[parent]["requires"]
    assert compare["compare"]["left_path"] == [compare["compare"]["from_set"]]
    assert len(compare["compare"]["right_path"]) > 2


@pytest.mark.parametrize("ranked", [False, True])
@pytest.mark.parametrize("renamed", [False, True])
@pytest.mark.parametrize("inverse_edge", [False, True])
def test_compiler_closes_non_target_cycles_without_cross_city_witnesses(backend, renamed, inverse_edge, ranked):
    from rdflib import Namespace
    from tot.planner.sql2linear_pipeline import compile_query
    ns = Namespace("http://rdf.freebase.com/ns/")
    edge = "?route ns:test.route_city ?city" if inverse_edge else "?city ns:test.routes ?route"
    query = f"""PREFIX ns: <http://rdf.freebase.com/ns/>
    SELECT DISTINCT ?answer WHERE {{
        ns:m.allowed ns:test.cities ?city .
        {edge} .
        ?route ns:test.terminus ?answer .
        ?route ns:test.mode ns:m.rail .
        ?answer ns:test.containedby ?city .
    }}"""
    triples = [
        ("m.allowed", "test.cities", "m.a"), ("m.allowed", "test.cities", "m.b"),
        ("m.a", "test.routes", "m.good_route"),
        ("m.good_route", "test.terminus", "m.good"),
        ("m.good_route", "test.mode", "m.rail"),
        ("m.good", "test.containedby", "m.a"),
        # Both cities are valid individually, but this train route and its
        # station refer to different cities. A set-membership check leaks it.
        ("m.b", "test.routes", "m.wrong_route"),
        ("m.wrong_route", "test.terminus", "m.wrong"),
        ("m.wrong_route", "test.mode", "m.rail"),
        ("m.wrong", "test.containedby", "m.a"),
        # A bus route to the same station must not repair the train witness.
        ("m.a", "test.routes", "m.bus_route"),
        ("m.bus_route", "test.terminus", "m.wrong"),
        ("m.bus_route", "test.mode", "m.bus"),
    ]
    for subject, predicate, obj in triples:
        if inverse_edge and predicate == "test.routes":
            subject, predicate, obj = obj, "test.route_city", subject
        if renamed:
            subject, predicate, obj = (v.replace("test.", "other.").replace("m.", "g.") for v in (subject, predicate, obj))
        backend.rdf_store.add((ns[subject], ns[predicate], ns[obj]))
    if ranked:
        from rdflib import Literal
        query = query.replace("}", "?route ns:test.year ?year . } ORDER BY ?year LIMIT 1")
        for route, year in (("m.wrong_route", 1), ("m.good_route", 2), ("m.bus_route", 3)):
            if renamed:
                route = route.replace("m.", "g.")
            field = "other.year" if renamed else "test.year"
            backend.rdf_store.add((ns[route], ns[field], Literal(year)))
            backend.property_range_map[field] = "type.int"
    if renamed:
        query = query.replace("test.", "other.").replace("ns:m.", "ns:g.")
        query = query.replace("?city", "?v1").replace("?route", "?v2").replace("?answer", "?v3")
    out = compile_query(sparql=query, property_range_resolver=lambda p: "type.int" if p.endswith(".year") else "common.topic")
    assert out.status == "executable" and out.source_coverage == out.constraint_coverage == 1.0
    handles = {}
    for step in out.L3b_visible_steps:
        inputs = [handles[sid]["backend_expr"] for sid in step.requires]
        if step.op == "RETRIEVE":
            expr = {"op": "ids", "ids": [step.args["mid"]]}
        elif step.op == "HOP":
            expr = {"op": "hop", "src_expr": inputs[0], "rel": step.args["pred"], "reverse": step.args["direction"] == "rev"}
        elif step.op in {"COMPARE", "PROJECT"}:
            result = backend.execute_typed_action(step.op.title(), step.args, input_handles={"by_id": handles})
            assert result["status"] == "ok", result
            expr = result["backend_expr"]
        elif step.op == "NODE_FEATURE":
            break
        else:
            names = {"FILTER": "Filter", "INTERSECT": "Intersect", "UNION": "Union", "DIFF": "Diff", "ORDER_BY": "OrderBy", "TOPK": "TopK"}
            result = backend.compose_setop_expr(names[step.op], step.args, inputs)
            assert result["status"] == "deferred", result
            expr = result["backend_expr"]
        handles[step.produces] = {"backend_expr": expr, "requires": step.requires, "handle_kind": "entity_set"}
    expected = sorted(str(row[0]).removeprefix(str(ns)) for row in backend.rdf_store.query(query))
    actual = backend.materialize_backend_expr(expr)
    assert actual["members"] == expected == ["g.good" if renamed else "m.good"]
