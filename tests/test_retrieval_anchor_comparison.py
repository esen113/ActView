"""Widened roots preserve source inequalities without changing true Diff."""
import copy
import json
from pathlib import Path

import pytest

from tests.test_freebase_path_comparison import backend
from tot.planner.plan_actions import (
    PlanExecutionView,
    RetrievalPlanAdaptationError,
    adapt_plan_for_retrieval,
    plan_action_adapter,
    remap_plan_step_references,
)
from tot.planner.sql2linear_pipeline import compile_query


def _compile(guard="?x != ns:m.a"):
    return compile_query(sparql=f"""
        PREFIX ns: <http://rdf.freebase.com/ns/>
        SELECT DISTINCT ?x WHERE {{
          ns:m.a ns:test.play ?event . ?x ns:test.play ?event .
          FILTER ({guard})
        }}""")


def _adapt(output, policy="retrieve_tree"):
    return adapt_plan_for_retrieval(output.stage_linear_steps, output.constraint_records,
                                   starting_point_policy=policy)


@pytest.mark.parametrize("guard", ["?x != ns:m.a", "ns:m.a != ?x"])
def test_source_guard_is_attested_and_only_retrieval_execution_changes(guard):
    output = _compile(guard)
    assert output.status == "executable", output.validation_issues
    before = copy.deepcopy(output.stage_linear_steps)
    record, = [r for r in output.constraint_records if r["lowering_kind"] == "answer_anchor_inequality"]
    source_diff, = [s for s in before if s["kind"] == "diff"]
    assert record["status"] == "lowered" and record["lowered_plan_step"] == source_diff["uid"]
    assert _adapt(output, "provided_roots_v1") == before
    execution = _adapt(output)
    compare, = [s for s in execution if s["kind"] == "compare"]
    assert compare["uid"] == source_diff["uid"]
    assert compare["produces"] == source_diff["produces"]
    assert compare["compare"] == {"from_set": "S2", "mode": "same_path", "op": "!=",
                                  "left_path": ["S2"], "right_path": ["S2", "S1", "S0"]}
    assert output.stage_linear_steps == before
    # Public/runtime handle remapping covers every path entry.
    mapped = remap_plan_step_references(compare, resolve_ref=lambda ref: "runtime_" + ref)
    action = plan_action_adapter.materialize(mapped, PlanExecutionView()).wire_action
    assert action["name"] == "Compare"
    assert action["args"]["right_path"] == ["runtime_S2", "runtime_S1", "runtime_S0"]


def test_broad_root_keeps_corresponding_witness_instead_of_subtracting_all_candidates(backend):
    output = _compile()
    handles = {}
    for step in _adapt(output):
        kind = step["kind"]
        if kind == "retrieve":
            expression = {"op": "ids", "ids": ["m.a", "m.b", "m.c"]}
        elif kind == "hop":
            config = step["hop"]
            expression = {"op": "hop", "src_expr": handles[config["bind_from"]]["backend_expr"],
                          "rel": config["rel"], "reverse": config["reverse"]}
        elif kind == "compare":
            result = backend.execute_typed_action("Compare", step["compare"], input_handles={"by_id": handles})
            assert result["status"] == "ok", result
            expression = result["backend_expr"]
        else:
            break
        handles[step["produces"]] = {"backend_expr": expression, "requires": step["requires"],
                                    "handle_kind": "entity_set"}
    assert backend.materialize_backend_expr(expression)["members"] == ["m.a", "m.b"]
    globally_subtracted = {"op": "diff", "inputs": [handles["S2"]["backend_expr"],
                                                    handles["S0"]["backend_expr"]]}
    assert backend.materialize_backend_expr(globally_subtracted)["members"] == []


def _compile_shared_root():
    return compile_query(sparql="""SELECT DISTINCT ?x WHERE {
        ns:m.a ns:test.left ?x . ns:m.a ns:test.right ?x . FILTER(?x != ns:m.a)
    }""")


def test_two_root_occurrences_share_one_witness_across_both_comparisons(backend):
    from rdflib import Namespace

    output = _compile_shared_root()
    assert output.status == "executable", output.validation_issues
    original = copy.deepcopy(output.stage_linear_steps)
    execution = _adapt(output)
    equality, inequality = [step for step in execution if step["kind"] == "compare"]
    source_diff = next(step for step in original if step["kind"] == "diff")
    assert inequality["uid"] == source_diff["uid"] and inequality["produces"] == source_diff["produces"]
    assert [step["uid"] for step in execution if step is not equality] == [step["uid"] for step in original]
    assert output.stage_linear_steps == original

    ns = Namespace("http://rdf.freebase.com/ns/")
    for root, rel, answer in (
        ("m.a", "test.left", "m.good"), ("m.a", "test.right", "m.good"),
        ("m.a", "test.left", "m.cross"), ("m.b", "test.right", "m.cross"),
        ("m.a", "test.left", "m.a"), ("m.b", "test.left", "m.a"),
        ("m.a", "test.right", "m.a"), ("m.c", "test.right", "m.a"),
    ):
        backend.rdf_store.add((ns[root], ns[rel], ns[answer]))
    handles, results = {}, {}
    for step in execution:
        kind = step["kind"]
        if kind == "retrieve":
            expr = {"op": "ids", "ids": ["m.a", "m.b", "m.c"]}
        elif kind == "hop":
            config = step["hop"]
            expr = {"op": "hop", "src_expr": handles[config["bind_from"]]["backend_expr"],
                    "rel": config["rel"], "reverse": config["reverse"]}
        elif kind == "intersect":
            expr = backend._build_setop_expr("Intersect", {}, [
                handles[name]["backend_expr"] for name in step["requires"]])["backend_expr"]
        elif kind == "compare":
            action = plan_action_adapter.materialize(step, PlanExecutionView()).wire_action
            result = backend.execute_typed_action(action["name"], action["args"], input_handles={"by_id": handles})
            assert result["status"] == "ok", result
            results[step["uid"]] = result
            expr = result["backend_expr"]
        else:
            break
        handles[step["produces"]] = {"backend_expr": expr, "requires": step["requires"],
                                    "handle_kind": "entity_set"}
    assert results[equality["uid"]]["items"] == ["m.a", "m.good"]
    assert results[inequality["uid"]]["items"] == ["m.good"]
    assert results[inequality["uid"]]["backend_expr"]["input"] == results[equality["uid"]]["backend_expr"]
    # A separate existential comparison on the old expression would retain
    # a using another root witness, even after intersecting equality's IDs.
    independent = backend.execute_typed_action("Compare", {
        "from_set": "S3", "mode": "same_path", "op": "!=", "left_path": ["S3"],
        "right_path": ["S3", "S1", "S0"]}, input_handles={"by_id": handles})
    assert sorted(backend.set_intersect(results[equality["uid"]]["items"], independent["items"])) == ["m.a", "m.good"]
    oracle = """PREFIX ns: <http://rdf.freebase.com/ns/>
        SELECT DISTINCT ?x WHERE { VALUES ?root { ns:m.a ns:m.b ns:m.c }
        ?root ns:test.left ?x . ?root ns:test.right ?x . FILTER(?x != ?root) }"""
    assert sorted(str(row[0]).removeprefix(str(ns)) for row in backend.rdf_store.query(oracle)) == ["m.good"]


@pytest.mark.parametrize("hidden_kind", ["union", "topk", "diff", "dynamic_filter"])
def test_two_visible_paths_do_not_hide_an_unproved_scope_boundary(hidden_kind):
    output = _compile_shared_root()
    source = next(step for step in output.stage_linear_steps if step["kind"] == "intersect")
    if hidden_kind == "dynamic_filter":
        branch = output.stage_linear_steps[1]
        branch.update(kind="filter", filter={"from_set": "S0", "attr": "overlap",
            "dynamic_bounds": {"anchor_id": "m.a", "start_attr": "test.start", "end_attr": "test.end"}})
    else:
        hidden = {"uid": "hidden", "kind": hidden_kind, "produces": "Hidden", "requires": ["S0"]}
        hidden[hidden_kind] = {"sets": ["S0"]} if hidden_kind in {"union", "diff"} else {"from_set": "S0", "k": 1}
        output.stage_linear_steps.insert(output.stage_linear_steps.index(source), hidden)
        source["requires"].append("Hidden")
        source["intersect"]["sets"].append("Hidden")
    with pytest.raises(RetrievalPlanAdaptationError, match="binding_unavailable_or_ambiguous"):
        _adapt(output)


def test_two_occurrence_helper_does_not_reuse_an_existing_alias_or_uid():
    output = _compile_shared_root()
    diff = next(step for step in output.stage_linear_steps if step["kind"] == "diff")
    occupied = {"uid": diff["uid"] + "_anchor_binding", "kind": "retrieve",
                "produces": diff["produces"] + "_anchor_binding", "requires": [],
                "retrieve": {"anchor_id": "m.other"}}
    output.stage_linear_steps.insert(0, occupied)
    source = copy.deepcopy(output.stage_linear_steps)
    execution = _adapt(output)
    assert len(execution) == len(source) + 1
    assert len({step["uid"] for step in execution}) == len(execution)
    assert len({step["produces"] for step in execution}) == len(execution)
    assert output.stage_linear_steps == source


def test_true_set_difference_and_missing_source_annotation_are_not_guessed():
    output = _compile()
    assert adapt_plan_for_retrieval(output.stage_linear_steps, [],
                                   starting_point_policy="retrieve_tree") == output.stage_linear_steps
    records = copy.deepcopy(output.constraint_records)
    records[0].update(status="intentionally_ignored", lowered_plan_step=None)
    with pytest.raises(RetrievalPlanAdaptationError, match="guard_source_unbound"):
        adapt_plan_for_retrieval(output.stage_linear_steps, records, starting_point_policy="retrieve_tree")


@pytest.mark.parametrize("mode", ["unreachable", "ambiguous", "union", "topk", "diff"])
def test_unproved_anchor_path_fails_instead_of_selecting_a_different_root(mode):
    output = _compile()
    steps = copy.deepcopy(output.stage_linear_steps)
    if mode == "unreachable":
        steps[1]["requires"] = ["OtherRoot"]
    elif mode in {"ambiguous", "union"}:
        steps[1].update(kind=mode if mode == "union" else "intersect", requires=["S0", "S0"])
        steps[1][steps[1]["kind"]] = {"sets": ["S0", "S0"]}
    else:
        steps[1].update(kind=mode)
    with pytest.raises(RetrievalPlanAdaptationError, match="binding_unavailable_or_ambiguous"):
        adapt_plan_for_retrieval(steps, output.constraint_records, starting_point_policy="retrieve_tree")


def test_multiple_guard_roots_fail_explicitly():
    output = compile_query(sparql="""
        SELECT DISTINCT ?x WHERE {
          ns:m.a ns:test.play ?event . ?x ns:test.play ?event .
          FILTER (?x != ns:m.a) FILTER (?x != ns:m.b)
        }""")
    assert output.status == "executable", output.validation_issues
    with pytest.raises(RetrievalPlanAdaptationError, match="requires_single_root"):
        _adapt(output)


@pytest.mark.parametrize("qid", [
    "WebQTrn-3246_bd2ff36ea36c4c70eaa9de55db019625",
    "WebQTest-153_0345a97dbf60947ca0cbf206c0bbba50",
    "WebQTrn-2312_44a8bdfe8e2f0153b7399df4cfad1d9b",
    "WebQTrn-2312_7f402c5003b9f339e7bfe4973f02d0d6",
    "WebQTrn-942_2451ce545a3ee80dba7e7c9e75169256",
])
def test_real_cwq_guard_plans_keep_original_source_bindings(qid):
    dataset = Path(__file__).resolve().parents[1] / "data/CWQ/train.json"
    if not dataset.exists():
        pytest.skip("Optional CWQ source dataset is unavailable")
    row = next(row for row in json.loads(dataset.read_text()) if row["ID"] == qid)
    output = compile_query(sparql=row["sparql"], question=row["question"])
    assert output.status == "executable", output.validation_issues
    source = copy.deepcopy(output.stage_linear_steps)
    execution = _adapt(output)
    changed = [(before, after) for before, after in zip(source, execution) if before != after]
    assert len(changed) == 1
    before, after = changed[0]
    assert before["kind"] == "diff" and after["kind"] == "compare"
    assert before["uid"] == after["uid"] and before["produces"] == after["produces"]
    assert output.stage_linear_steps == source
