import copy
from types import SimpleNamespace

import pytest

from tot.planner.plan_adapters import compile_profile_plan
from tot.planner.plan_schedule import schedule_plan_bundle, schedule_plan_steps
from tot.protocol.intents import FeatureReference
from tot.protocol.planning import PlanBundle
from tot.protocol.profiles import profile_registry


def node(index, kind, refs=(), **args):
    return {"uid": f"p{index}", "kind": kind, "produces": f"S{index}",
            "requires": list(refs), kind: args}


def retrieve(index):
    return node(index, "retrieve", anchor_id=f"m.anchor{index}")


def hop(index, source, *, reverse=False):
    return node(index, "hop", [source], bind_from=source, rel="test.record.subject", reverse=reverse, k=1)


def combine(index, kind, *sources):
    return node(index, kind, sources, sets=list(sources))


def branches():
    return [retrieve(0), hop(1, "S0", reverse=True), retrieve(2), hop(3, "S2"),
            hop(4, "S1"), hop(5, "S3"), combine(6, "intersect", "S4", "S5"),
            combine(7, "diff", "S6", "S2")]


def test_branches_complete_before_join_without_rewriting_nodes():
    steps = branches()
    steps[4].update(bound_var="?answer", constraint_ids=["source_constraint"])
    original = copy.deepcopy(steps)
    bundle = PlanBundle(linear=tuple(steps), plan_text="source order", extensions={"subgraph": {"x": 1}})
    scheduled = schedule_plan_bundle(bundle)
    assert [s["uid"] for s in scheduled.linear] == [f"p{i}" for i in (0, 1, 4, 2, 3, 5, 6, 7)]
    assert {s["uid"]: s for s in scheduled.linear} == {s["uid"]: s for s in original}
    assert steps == original
    assert scheduled.linear[-1] == original[-1]
    assert scheduled.linear[-1]["diff"]["sets"] == ["S6", "S2"]
    assert scheduled.extensions["subgraph"] == {"x": 1}
    assert scheduled.plan_text == bundle.plan_text
    assert schedule_plan_bundle(scheduled).digest() == scheduled.digest()
    assert schedule_plan_steps(scheduled.linear)[0] == tuple(range(len(steps)))


def test_shared_row_join_stays_before_projection():
    steps = [retrieve(0), hop(1, "S0"), retrieve(2), hop(3, "S2"),
             combine(4, "intersect", "S1", "S3"), hop(5, "S4")]
    steps[1]["bound_var"] = steps[3]["bound_var"] = "?same_record"
    order, _ = schedule_plan_steps(steps)
    assert order == tuple(range(6))
    # Intersect record identities first: separate projection then intersection
    # could incorrectly combine two different witnesses.
    assert order.index(4) < order.index(5)


def test_shared_prefix_does_not_sacrifice_another_schema_consumer():
    steps = [retrieve(0), hop(1, "S0"), retrieve(2), hop(3, "S0"), hop(4, "S2"),
             hop(5, "S1"), combine(6, "intersect", "S5", "S3"), combine(7, "union", "S6", "S4")]
    order, diagnostic = schedule_plan_steps(steps)
    assert order == tuple(range(8))
    assert diagnostic["reason"] == "would_extend_schema_lifetime"
    assert {"producer_uid": "p0", "consumer_uid": "p3", "added_intervening_uids": ["p5"]} in diagnostic["blocked_edges"]


def test_fact_head_schema_produced_last_qualifier_direction_unchanged():
    steps = [retrieve(0), retrieve(1),
             node(2, "filter", ["S1"], from_set="S1", attr="attr:website", op="==", value="example.org"),
             node(3, "matchfact", ["S0", "S2"], head_set="S0", tail_set="S2", scope="relation",
                  key="rel:headquarters", direction="forward"),
             node(4, "project", ["S3"], from_set="S3", target="qualifier", qualifier_key="point in time")]
    before = copy.deepcopy(steps)
    order, diagnostic = schedule_plan_steps(steps)
    assert order == (1, 2, 0, 3, 4)
    assert diagnostic["status"] == "reordered"
    assert steps == before


def test_deferred_feature_read_retains_its_schema_dependency():
    steps = [retrieve(0), retrieve(1), hop(2, "S0"),
             node(3, "filter", ["S2"], from_set="S2", attr="test.height", op=">",
                  value_source=FeatureReference(from_set="S1", attr="test.height").to_dict())]
    # S1 is absent from requires but present in the semantic value source.
    # Both parents need schema: retaining their declared order would put a new
    # S1 retrieval between S2 and its Filter. The conservative guard declines.
    order, diagnostic = schedule_plan_steps(steps)
    assert order == (0, 1, 2, 3)
    assert diagnostic["reason"] == "would_extend_schema_lifetime"
    assert {"producer_uid": "p2", "consumer_uid": "p3", "added_intervening_uids": ["p1"]} in diagnostic["blocked_edges"]


def test_dynamic_bounds_reference_is_not_a_handle_only_dependency():
    steps = [retrieve(0), retrieve(1), hop(2, "S0"),
             node(3, "filter", ["S2"], from_set="S2", attr="overlap", op="==",
                  value=["test.start", "test.end", "reference", "reference"],
                  dynamic_bounds={"reference_set": "S1", "start_attr": "test.start", "end_attr": "test.end"})]
    order, diagnostic = schedule_plan_steps(steps)
    assert order == (0, 1, 2, 3)
    assert diagnostic["reason"] == "would_extend_schema_lifetime"


@pytest.mark.parametrize("mutation", ["duplicate_output", "duplicate_uid", "forward_ref", "unknown_ref", "unknown_action"])
def test_unanalysable_plan_keeps_original_order(mutation):
    steps = branches()
    if mutation == "duplicate_output":
        steps[2]["produces"] = "S0"
    elif mutation == "duplicate_uid":
        steps[2]["uid"] = "p0"
    elif mutation in {"forward_ref", "unknown_ref"}:
        steps[1]["requires"] = ["S7" if mutation == "forward_ref" else "missing"]
    else:
        steps[1]["kind"] = "future_action"
    before = copy.deepcopy(steps)
    order, diagnostic = schedule_plan_steps(steps)
    assert order == tuple(range(len(steps)))
    assert diagnostic["reason"] == "dependency_analysis_failed"
    assert steps == before


def test_rank_and_terminal_outputs_are_preserved():
    steps = branches() + [node(8, "sort", ["S7"], from_set="S7", attr="test.date", dir="DESC"),
                         node(9, "topk", ["S8"], from_set="S8", k=3),
                         node(10, "node_feature_scan", ["S9"], from_set="S9", attr="name")]
    order, _ = schedule_plan_steps(steps)
    assert order[-3:] == (8, 9, 10)
    assert len(set(order)) == len(steps)


@pytest.mark.parametrize("benchmark,raw", [
    ("cwq", {"sparql": "source"}), ("webqsp", {"sparql": "source"}),
    ("grailqa", {"graph_query": {}}), ("kqapro", {"program": []}),
    ("lcquad2", {"sparql": "source"}),
])
@pytest.mark.parametrize("policy", ["legacy", "linear_window_v1"])
def test_every_profile_uses_one_schedule_boundary(monkeypatch, benchmark, raw, policy):
    monkeypatch.setenv("TOT_HISTORY_POLICY", policy)
    monkeypatch.setenv("CONTEXT_COMPRESS_WINDOW", "2")
    steps = branches()
    output = SimpleNamespace(status="executable", stage_linear_steps=copy.deepcopy(steps),
                             constraint_coverage=1.0, source_coverage=1.0)
    bundle, pipeline = compile_profile_plan(profile_registry.resolve(benchmark), raw=raw,
        question="arbitrary", qid="unrelated", compiler=lambda **_: output)
    assert pipeline is output and pipeline.stage_linear_steps == steps
    if policy == "legacy":
        assert list(bundle.linear) == steps
        assert "execution_schedule" not in bundle.extensions
    else:
        assert bundle.extensions["execution_schedule"]["status"] == "reordered"
        assert [s["uid"] for s in bundle.linear] == [f"p{i}" for i in (0, 1, 4, 2, 3, 5, 6, 7)]


def test_incomplete_and_empty_plans_are_not_scheduled():
    invalid = PlanBundle(linear=tuple(branches()), constraint_coverage=0.5)
    assert schedule_plan_bundle(invalid) is invalid
    empty = PlanBundle()
    assert schedule_plan_bundle(empty) is empty
