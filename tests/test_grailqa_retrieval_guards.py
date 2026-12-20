"""GrailQA source inequalities retain their bindings when roots are widened."""
from copy import deepcopy

import pytest

from tests.test_freebase_path_comparison import backend
from tests.test_grailqa_graphquery_pipeline import _class, _entity, _literal
from tot.planner.plan_actions import adapt_plan_for_retrieval
from tot.planner.plan_adapters import compile_plan


def _compile(*, internal=False, function="none", shared=False):
    nodes = [_class(0, "test.person", question_node=1), _entity(1, "m.anchor", "test.person")]
    edges = [{"start": 1, "end": 0, "relation": "test.parent"}]
    owner = 0
    if internal:
        nodes[0] = _class(0, "test.work", question_node=1)
        nodes.append(_class(2, "test.person"))
        edges = [{"start": 0, "end": 2, "relation": "test.creator"},
                 {"start": 1, "end": 2, "relation": "test.parent"}]
        owner = 2
    if shared:
        edges.append({"start": 1, "end": 0, "relation": "test.other_parent"})
    if function == "argmax":
        nodes.append(_literal(3, "0^^xsd:int", "type.int", function="argmax"))
        edges.append({"start": 0, "end": 3, "relation": "test.score"})
    return compile_plan("grailqa_graph_query", raw={
        "function": function, "sparql_query": f"FILTER (?x{owner} != ?x1)",
        "graph_query": {"nodes": nodes, "edges": edges},
    }, question="Synthetic question", qid="guard")


@pytest.mark.parametrize("internal,function", [(False, "none"), (True, "count"), (False, "argmax")])
def test_compiler_attests_root_and_internal_guards_before_aggregation(internal, function):
    bundle, pipeline = _compile(internal=internal, function=function)
    assert bundle.executable
    record, = bundle.constraint_records
    assert pipeline.constraint_records == list(bundle.constraint_records)
    assert record["status"] == "lowered"
    assert record["lowering_kind"] == "answer_anchor_inequality"
    assert record["owner_var"] == ("?x2" if internal else "?x0")
    source = deepcopy(list(bundle.linear))
    diff, = [step for step in source if step["kind"] == "diff"]
    assert diff["bound_var"] == record["owner_var"]
    assert diff["uid"] == record["lowered_plan_step"]
    assert adapt_plan_for_retrieval(source, bundle.constraint_records,
                                   starting_point_policy="provided_roots_v1") == source
    execution = adapt_plan_for_retrieval(source, bundle.constraint_records,
                                       starting_point_policy="retrieve_tree")
    compare, = [step for step in execution if step["uid"] == diff["uid"]]
    assert compare["kind"] == "compare" and compare["compare"]["op"] == "!="
    assert compare["produces"] == diff["produces"]
    if function in {"count", "argmax"}:
        boundary = next(i for i, step in enumerate(execution) if step["kind"] in {"count", "sort"})
        assert execution.index(compare) < boundary
    assert list(bundle.linear) == source


@pytest.mark.parametrize("shared", [False, True])
def test_full_candidates_do_not_delete_the_answer_or_cross_root_witnesses(backend, shared):
    from rdflib import Namespace

    bundle, _ = _compile(shared=shared)
    ns = Namespace("http://rdf.freebase.com/ns/")
    for mid in ["m.anchor", "m.answer", "m.other", "m.cross"]:
        backend.rdf_store.add((ns[mid], ns["type.object.type"], ns["test.person"]))
    for head, rel, tail in [
        ("m.anchor", "test.parent", "m.answer"),
        ("m.anchor", "test.other_parent", "m.answer"),
        ("m.anchor", "test.parent", "m.cross"),
        ("m.other", "test.other_parent", "m.cross"),
    ]:
        backend.rdf_store.add((ns[head], ns[rel], ns[tail]))
    steps = adapt_plan_for_retrieval(bundle.linear, bundle.constraint_records,
                                    starting_point_policy="retrieve_tree")
    handles = {}
    for step in steps:
        kind = step["kind"]
        if kind == "retrieve":
            expr = {"op": "ids", "ids": ["m.anchor", "m.answer", "m.other"]}
        elif kind == "classset":
            expr = {"op": "class", "type": step["classset"]["type"]}
        elif kind == "hop":
            cfg = step["hop"]
            expr = {"op": "hop", "src_expr": handles[cfg["bind_from"]]["backend_expr"],
                    "rel": cfg["rel"], "reverse": cfg["reverse"]}
        elif kind == "intersect":
            expr = {"op": "intersect", "inputs": [handles[ref]["backend_expr"] for ref in step["requires"]]}
        elif kind == "diff":
            expr = {"op": "diff", "inputs": [handles[ref]["backend_expr"] for ref in step["requires"]]}
        elif kind == "compare":
            result = backend.execute_typed_action("Compare", step["compare"], input_handles={"by_id": handles})
            assert result["status"] == "ok", result
            expr = result["backend_expr"]
        else:
            break
        handles[step["produces"]] = {"backend_expr": expr, "requires": step.get("requires", []),
                                    "handle_kind": "entity_set"}
    assert backend.materialize_backend_expr(expr)["members"] == (["m.answer"] if shared else ["m.answer", "m.cross"])
