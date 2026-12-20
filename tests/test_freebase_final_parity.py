from types import SimpleNamespace

import pytest

from tot.protocol.parity import FreebaseParityAdapter
from tot.sft.generate_freebase_plan_sft import PlanRollout


def _rollout(
    *,
    official,
    gold_rows=None,
    gold_cells=None,
    actual=None,
    answer_agg="",
    query_error=None,
    dataset_key="cwq",
):
    rollout = PlanRollout.__new__(PlanRollout)
    rollout.sample_obj = SimpleNamespace(
        raw={
            "answers": official,
            "sparql": "SELECT DISTINCT ?x WHERE { ?x ?p ?o }",
        }
    )
    rollout.answer = []
    rollout.backend_exprs = {}
    rollout.sets = {}

    def sparql_rows(_query):
        if query_error is not None:
            raise query_error
        return list(gold_rows or [])

    gfunc = SimpleNamespace(
        _sparql_rows=sparql_rows,
        materialize_backend_expr=lambda _expr, sample_limit: {
            "status": "ok" if actual else "empty",
            "members": list(actual or []),
            "members_limited": False,
        },
    )
    if gold_cells is not None:
        gfunc.sparql_cells_http = lambda _query: list(gold_cells)
    state = {
        "sets_meta": {"S0": {"backend_expr": {"op": "ids", "ids": list(actual or [])}}}
    }
    rollout.agent = SimpleNamespace(
        _current=SimpleNamespace(state=state),
        _plan_answer_agg=answer_agg,
        dataset_key=dataset_key,
        gfunc=gfunc,
        _resolve_set_ref_internal=lambda current, ref: ref,
    )
    rollout._resolve_ref = lambda ref: ref
    return rollout


def _plan():
    return [{"kind": "hop", "requires": ["S-prev"], "produces": "S0"}]


def test_final_parity_uses_executed_nodefeature_source_after_grounding_inserts():
    rollout = _rollout(
        official=[{"answer_id": "m.a", "answer": "A"}],
        gold_rows=[("http://rdf.freebase.com/ns/m.a",)],
        actual=[],
    )
    rollout.agent._current.state["sets_meta"] = {
        "S-plan": {"backend_expr": {"op": "ids", "ids": ["m.wrong"]}},
        "S-runtime": {"backend_expr": {"op": "ids", "ids": ["m.a"]}},
        "Ans": {
            "from_set": "S-runtime",
            "actual": {"kind": "node_feature_scan", "from_set": "S-runtime"},
        },
    }
    rollout.agent._current.state["__last_projection_source__"] = {
        "action_name": "NodeFeature",
        "from_set": "S-runtime",
        "ids": [],
        "attr": "name",
    }
    rollout.agent.gfunc.materialize_backend_expr = lambda expr, sample_limit: {
        "status": "ok",
        "members": list(expr.get("ids") or []),
        "members_limited": False,
    }
    plan = [
        {
            "kind": "node_feature_scan",
            "requires": ["S-plan"],
            "produces": "Ans",
            "node_feature_scan": {"from_set": "S-plan", "attr": "name"},
        }
    ]

    result = rollout.freebase_final_parity(plan)

    assert result["passed"] is True
    assert result["plan_denotation"]["sample"] == ["m.a"]


def test_freebase_final_parity_accepts_three_way_mid_match():
    rollout = _rollout(
        official=[{"answer_id": "m.a", "answer": "A"}],
        gold_rows=[("http://rdf.freebase.com/ns/m.a",)],
        actual=["m.a"],
    )

    result = rollout.freebase_final_parity(_plan())

    assert result["passed"] is True
    assert result["status"] == "passed"
    assert result["kind"] == "mid"
    assert result["plan_gold_match"] is True
    assert result["gold_official_match"] is True


def test_gold_parity_prefers_isolated_http_executor_over_rollout_cursor():
    rollout = _rollout(
        official=[{"answer_id": "m.a", "answer": "A"}],
        gold_rows=[],
        actual=["m.a"],
    )
    rollout.agent.gfunc.sparql_rows_http = lambda _query: [
        ("http://rdf.freebase.com/ns/m.a",)
    ]

    result = rollout.freebase_final_parity(_plan())

    assert result["passed"] is True
    assert result["status"] == "passed"


def test_freebase_final_parity_classifies_plan_mismatch_as_compiler_runtime_failure():
    rollout = _rollout(
        official=[{"answer_id": "m.a", "answer": "A"}],
        gold_rows=[("http://rdf.freebase.com/ns/m.a",)],
        actual=["m.wrong"],
    )

    result = rollout.freebase_final_parity(_plan())

    assert result["passed"] is False
    assert result["status"] == "compiler_runtime_failure"
    assert result["plan_missing_from_gold"] == ["m.a"]
    assert result["plan_extra_vs_gold"] == ["m.wrong"]


def test_freebase_final_parity_quarantines_dataset_drift_before_plan_failure():
    rollout = _rollout(
        official=[{"answer_id": "m.official", "answer": "Official"}],
        gold_rows=[("http://rdf.freebase.com/ns/m.gold",)],
        actual=["m.gold"],
    )

    result = rollout.freebase_final_parity(_plan())

    assert result["passed"] is False
    assert result["status"] == "dataset_drift"
    assert result["plan_gold_match"] is True
    assert result["gold_official_match"] is False


def test_freebase_final_parity_fails_closed_when_gold_query_cannot_execute():
    rollout = _rollout(
        official=[{"answer_id": "m.a", "answer": "A"}],
        actual=["m.a"],
        query_error=RuntimeError("backend unavailable"),
    )

    result = rollout.freebase_final_parity(_plan())

    assert result["passed"] is False
    assert result["status"] == "evaluator_failure"
    assert result["gold_sparql_status"] == "query_error"


def test_freebase_final_parity_normalizes_count_values():
    rollout = _rollout(
        official=[{"answer_id": "2", "answer": "2"}],
        gold_rows=[("2.0",)],
        actual=[],
        answer_agg="count",
    )
    rollout.agent._current.state["last_count_value"] = 2

    result = rollout.freebase_final_parity([{"kind": "count", "produces": "Ans"}])

    assert result["passed"] is True
    assert result["kind"] == "count"


def test_freebase_final_parity_normalizes_xsd_date_timezone_lexical_forms():
    assert PlanRollout._normalize_parity_value(
        "1672-04-04-08:00",
        kind="value",
    ) == "1672-04-04"
    assert PlanRollout._normalize_parity_value(
        "1945-04-12T00:00:00Z",
        kind="value",
    ) == "1945-04-12"
    assert PlanRollout._normalize_parity_value(
        "1945-04-12T12:30:00Z",
        kind="value",
    ) == "1945-04-12t12:30:00z"
    assert PlanRollout._normalize_parity_value(
        "1996-08:00",
        kind="value",
    ) == "1996"
    assert PlanRollout._normalize_parity_value(
        "0030-08:00",
        kind="value",
    ) == "30"
    assert PlanRollout._normalize_parity_value(
        "-1332-08:00",
        kind="value",
    ) == "-1332"


def test_freebase_final_parity_compares_float_in_rdf_value_space():
    float_datatype = "http://www.w3.org/2001/XMLSchema#float"
    rollout = _rollout(
        official=[{"AnswerType": "Value", "AnswerArgument": "0.01"}],
        gold_cells=[
            (
                {
                    "type": "literal",
                    "datatype": float_datatype,
                    "value": "0.0099999997764825820923",
                },
            )
        ],
        actual=["0.009999999776482582"],
        dataset_key="webqsp",
    )

    result = rollout.freebase_final_parity(_plan())

    assert result["passed"] is True
    assert result["comparison_datatype"] == float_datatype


def test_freebase_final_parity_does_not_use_float_tolerance():
    float_datatype = "http://www.w3.org/2001/XMLSchema#float"
    rollout = _rollout(
        official=[{"AnswerType": "Value", "AnswerArgument": "0.0101"}],
        gold_cells=[
            (
                {
                    "type": "literal",
                    "datatype": float_datatype,
                    "value": "0.0099999997764825820923",
                },
            )
        ],
        actual=["0.009999999776482582"],
        dataset_key="webqsp",
    )

    result = rollout.freebase_final_parity(_plan())

    assert result["passed"] is False
    assert result["status"] == "dataset_drift"


def test_final_scalar_feature_aggregates_complete_backend_expr_before_sampling():
    rollout = _rollout(
        official=[{"answer_id": "2000"}, {"answer_id": "2001"}],
        gold_rows=[("2000",), ("2001",)],
        actual=["m.cvt1", "m.cvt2", "m.cvt3"],
    )
    rollout.agent.gfunc.materialize_backend_expr = lambda _expr, sample_limit: {
        "status": "ok",
        "members": ["m.cvt1"],
        "members_limited": True,
    }
    rollout.agent.gfunc.aggregate_feature_values = lambda expr, attr: {
        "status": "ok",
        "values": [
            {"value": "2000", "frequency": 1},
            {"value": "2001", "frequency": 2},
        ],
    }
    plan = [
        {
            "kind": "node_feature_scan",
            "requires": ["S0"],
            "node_feature_scan": {
                "from_set": "S0",
                "attr": "tennis.tennis_tournament_championship.year",
            },
        }
    ]

    result = rollout.freebase_final_parity(plan)

    assert result["passed"] is True
    assert result["plan_source"] == "node_feature_backend_expr"


def _any_hit_rollout(*, preview, full_entities, limited=False, query_error=None, gold_rows=None):
    rollout = _rollout(official=[{"answer_id": "m.a", "answer": "A"}],
        gold_rows=gold_rows if gold_rows is not None else [("http://rdf.freebase.com/ns/m.a",)],
        actual=preview, query_error=query_error)
    rollout.answer_criterion = "any_hit"
    source = rollout.agent._current.state["sets_meta"]["S0"]["backend_expr"]
    source.update(op="hop", src_expr={"op": "ids", "ids": ["m.root"]}, rel="test.relation")
    source.pop("ids", None)
    calls = []

    def materialize(expr, sample_limit):
        calls.append((expr, sample_limit))
        return {"status": "ok" if preview else "empty", "members": preview,
                "members_limited": limited}

    def membership(expr, expected):
        assert expr == source
        assert expected == ["m.a"]
        calls.append((expr, expected))
        return {"status": "ok", "complete": True,
                "matched_ids": sorted(set(full_entities) & set(expected))}

    rollout.agent.gfunc.materialize_backend_expr = materialize
    rollout.agent.gfunc.backend_expr_membership = membership
    return rollout, calls


def test_any_hit_accepts_extra_answers_without_claiming_exact_match():
    rollout, calls = _any_hit_rollout(preview=["m.a", "m.extra"],
                                     full_entities=["m.a", "m.extra"], limited=True)
    result = rollout.freebase_final_parity(_plan())
    assert result["passed"] is True
    assert result["plan_official_any_hit"] is True
    assert result["plan_gold_match"] is None
    assert result["plan_official_match"] is None
    assert result["answer_basis"] == "official_answers"
    assert result["any_hit_witness"]["sample"] == ["m.a"]
    assert calls[-1][1] == ["m.a"]
    assert len(calls) == 1
    assert result["exact_evaluation_status"] == "not_requested"


def test_any_hit_checks_full_expression_when_preview_omits_gold():
    rollout, _ = _any_hit_rollout(preview=["m.extra1", "m.extra2"],
                                full_entities=["m.a", "m.extra1", "m.extra2"], limited=True)
    result = rollout.freebase_final_parity(_plan())
    assert result["passed"] is True
    assert result["plan_denotation"] is None
    assert result["plan_status"] == "not_requested"
    assert result["any_hit_evidence"] == "full_expression_intersection"


def test_any_hit_complete_wrong_answers_fail_despite_teacher_answer():
    rollout, _ = _any_hit_rollout(preview=["m.extra"], full_entities=["m.extra"])
    rollout.agent.answer = ["m.a"]
    result = rollout.freebase_final_parity(_plan())
    assert result["passed"] is False
    assert result["plan_official_any_hit"] is False
    assert result["status"] == "answer_miss"


def test_any_hit_uses_rdf_entity_identity_not_literal_spelling():
    # A string literal can spell an ID after the old preview normalization.
    # RDF intersection with official entity IRIs must still return empty.
    rollout, _ = _any_hit_rollout(preview=['"m.a"^^http://www.w3.org/2001/XMLSchema#string'],
                                full_entities=[])
    result = rollout.freebase_final_parity(_plan())
    assert result["plan_denotation"] is None
    assert result["plan_official_any_hit"] is False


def test_any_hit_failed_existence_query_is_unknown_not_a_miss():
    rollout, _ = _any_hit_rollout(preview=["m.extra1", "m.extra2"], full_entities=[], limited=True)
    rollout.agent.gfunc.backend_expr_membership = lambda expr, expected: {
        "status": "failed", "complete": False, "reason": "timeout"}
    result = rollout.freebase_final_parity(_plan())
    assert result["passed"] is False
    assert result["plan_official_any_hit"] is None
    assert result["any_hit_error"] == "timeout"


def test_any_hit_without_complete_expression_cannot_infer_miss_from_preview():
    rollout, _ = _any_hit_rollout(preview=[], full_entities=[])
    context = rollout._parity_context()
    result = FreebaseParityAdapter().evaluate_any_hit(context, [],
        runtime_denotation=("materialized_members_incomplete", ["m.extra"], "materialized_members"))
    assert result["plan_official_any_hit"] is None
    assert result["any_hit_evidence"] == "limited_runtime_denotation"


def test_any_hit_retains_dataset_drift_evidence_but_scores_official_answers():
    rollout, _ = _any_hit_rollout(preview=["m.a"], full_entities=["m.a"], gold_rows=[("m.other",)])
    rollout.answer_criterion = "exact"
    exact = rollout.freebase_final_parity(_plan())
    assert exact["status"] == "dataset_drift"
    assert exact["gold_official_match"] is False
    rollout.answer_criterion = "any_hit"
    result = rollout.freebase_final_parity(_plan())
    assert result["passed"] is True
    assert result["gold_official_match"] is None
    assert result["plan_gold_match"] is None
    assert result["exact_evaluation_status"] == "not_requested"


def test_any_hit_official_checker_can_pass_when_gold_query_fails():
    rollout, _ = _any_hit_rollout(preview=["m.a"], full_entities=["m.a"],
                                query_error=TimeoutError("gold query timeout"))
    rollout.answer_criterion = "exact"
    exact = rollout.freebase_final_parity(_plan())
    assert exact["status"] == "evaluator_failure"
    assert exact["gold_sparql_error"] == "TimeoutError: gold query timeout"
    rollout.answer_criterion = "any_hit"
    result = rollout.freebase_final_parity(_plan())
    assert result["passed"] is True
    assert result["gold_sparql_status"] == "not_requested"
    assert result["gold_sparql_error"] is None
    assert result["exact_evaluation_status"] == "not_requested"
    assert result["plan_gold_match"] is None


def test_mid_any_hit_never_runs_gold_query_or_full_denotation_preview():
    rollout, calls = _any_hit_rollout(preview=[], full_entities=["m.a"])

    def forbidden(*args, **kwargs):
        pytest.fail("MID AnyHit must not request gold SPARQL or a denotation preview")

    rollout.agent.gfunc._sparql_rows = forbidden
    rollout.agent.gfunc.sparql_rows_http = forbidden
    rollout.agent.gfunc.sparql_cells_http = forbidden
    rollout.agent.gfunc.materialize_backend_expr = forbidden
    result = rollout.freebase_final_parity(_plan())
    assert result["passed"] is True
    assert result["any_hit_witness"]["sample"] == ["m.a"]
    assert len(calls) == 1
    assert result["gold_sparql_status"] == "not_requested"
    assert result["plan_status"] == "not_requested"
    assert result["gold_official_match"] is None


def test_any_hit_count_keeps_existing_numeric_normalization():
    rollout = _rollout(official=[{"answer_id": "2.0"}], gold_rows=[("2",)], answer_agg="count")
    rollout.answer_criterion = "any_hit"
    rollout.agent._current.state["last_count_value"] = 2
    result = rollout.freebase_final_parity([{"kind": "count", "produces": "Ans"}])
    assert result["passed"] is True
    assert result["any_hit_witness"]["sample"] == ["2"]


def test_any_hit_date_uses_complete_feature_values_and_temporal_normalization():
    rollout = _rollout(official=[{"answer_id": "1945-04-12"}], gold_rows=[("1945-04-12",)])
    rollout.answer_criterion = "any_hit"
    rollout.agent.gfunc.aggregate_feature_values = lambda expr, attr: {
        "status": "ok", "values": [{"value": "1945-04-12T00:00:00Z"}, {"value": "1945-04-13"}]}
    result = rollout.freebase_final_parity([{"kind": "node_feature_scan", "requires": ["S0"],
        "node_feature_scan": {"from_set": "S0", "attr": "people.person.date_of_birth"}}])
    assert result["passed"] is True
    assert result["plan_gold_match"] is False
    assert result["any_hit_witness"]["sample"] == ["1945-04-12"]


def test_resume_and_workers_cannot_mix_exact_and_any_hit_artifacts():
    from tot.sft.generate_freebase_plan_sft import _assert_answer_criterion_manifest_identity
    _assert_answer_criterion_manifest_identity({}, "exact")
    _assert_answer_criterion_manifest_identity({"generation_args": {"answer_criterion": "any_hit"}}, "any_hit")
    with pytest.raises(ValueError, match="answer_criterion:manifest_identity_changed"):
        _assert_answer_criterion_manifest_identity({}, "any_hit")
    with pytest.raises(ValueError, match="answer_criterion:manifest_identity_changed"):
        _assert_answer_criterion_manifest_identity({"generation_args": {"answer_criterion": "any_hit"}}, "exact")
