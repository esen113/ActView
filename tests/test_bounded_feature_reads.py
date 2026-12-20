import pytest

from tot.agent.kqapro_graph_funcs import KQAProGraphFuncs


def graph():
    return KQAProGraphFuncs(kb_data={
        "concepts": {"Q10": {"name": "work", "instanceOf": []}},
        "entities": {
            "Q1": {"name": "A", "instanceOf": ["Q10"], "relations": [], "attributes": [
                {"key": "duration", "value": {"type": "quantity", "value": 100, "unit": "minute"},
                 "qualifiers": {"point in time": [{"type": "year", "value": 2001}]}},
                {"key": "duration", "value": {"type": "quantity", "value": 120, "unit": "minute"}, "qualifiers": {}},
            ]},
            "Q2": {"name": "B", "instanceOf": ["Q10"], "relations": [], "attributes": []},
        },
    })


def test_complete_read_preserves_multiple_values_and_units():
    result = graph().read_feature_values({"op": "ids", "ids": ["Q1"]}, "attr:duration", member_ids_complete=True)
    assert result["complete"]
    assert result["values"] == [
        {"value": 100, "datatype": "quantity", "unit": "minute"},
        {"value": 120, "datatype": "quantity", "unit": "minute"},
    ]


def test_empty_and_qualifier_receipts_are_explicit():
    g = graph()
    empty = g.read_feature_values({"op": "ids", "ids": ["Q2"]}, "attr:duration", member_ids_complete=True)
    assert empty["status"] == "empty" and empty["complete"] and empty["values"] == []
    assert empty["records"] == [{"id": "Q2", "present": False}]
    qualifier = g.read_feature_values({"op": "ids", "ids": ["a:Q1:0"]}, "qual:point in time", member_ids_complete=True)
    assert qualifier["values"] == [{"value": 2001, "datatype": "year"}]


@pytest.mark.parametrize("kwargs,reason", [
    ({"member_ids_complete": False}, "feature_read_candidates_incomplete"),
    ({"member_ids_complete": True, "candidate_limit": 0}, "feature_read_candidate_budget_exceeded"),
    ({"member_ids_complete": True, "value_row_limit": 1}, "feature_read_value_budget_exceeded"),
])
def test_budget_failure_never_publishes_a_partial_value_set(kwargs, reason):
    result = graph().read_feature_values({"op": "ids", "ids": ["Q1"]}, "attr:duration", **kwargs)
    assert result["status"] == "incomplete" and not result["complete"]
    assert result["values"] == result["records"] == []
    assert result["reason"] == reason


def test_class_expression_is_not_evaluated_to_obtain_values():
    result = graph().read_feature_values({"op": "class", "type": "Q10"}, "attr:duration", member_ids_complete=True)
    assert result["status"] == "unsupported" and not result["complete"]
    assert not result["values"]


def runtime_agent():
    from tot.agent.GraphAgent import GraphAgent
    agent = GraphAgent.__new__(GraphAgent)
    agent.gfunc = graph()
    agent.set_id_remap = False
    agent.detector = None
    agent.stage_mgr = None
    agent.llm = None
    agent._label_for = lambda value: str(value)
    # This test isolates the real read/receipt path; complete prompt lifecycle
    # is covered by the schema GraphAgent and clean teacher trajectory tests.
    agent._wrap_observation = lambda state, text: text
    agent._evidence_reset_for_step(1)
    return agent


def test_runtime_set_read_publishes_exact_typed_receipt_and_display():
    agent = runtime_agent()
    state = {}
    text = agent._execute_nodefeature_read(
        {"from_set": "S0", "attr": "attr:duration"}, state,
        {"from_set": "S0", "ok_ids": ["Q1"], "member_ids_complete": True},
    )
    read = agent._pending_step_evidence["shown_sets"]["S0"]["feature_reads"]["attr:duration"]
    assert read["status"] == "complete" and len(read["values"]) == 2
    assert '"datatype": "quantity"' in text and '"unit": "minute"' in text
    assert "100 minute" in text and "120 minute" in text
    assert not state.get("last_err_code")


def test_runtime_empty_is_observed_and_incomplete_never_publishes_values():
    agent = runtime_agent()
    state = {}
    args = {"from_set": "S0", "attr": "attr:duration"}
    for complete, ids, expected in [(True, ["Q2"], "complete"), (False, ["Q1"], "incomplete")]:
        text = agent._execute_nodefeature_read(args, state, {
            "from_set": "S0", "ok_ids": ids, "member_ids_complete": complete,
        })
        read = agent._pending_step_evidence["shown_sets"]["S0"]["feature_reads"]["attr:duration"]
        assert read["status"] == expected and read["values"] == []
        assert (not state.get("last_err_code")) is complete
        assert "100" not in text


def test_runtime_multi_id_read_displays_same_per_entity_partition_as_evidence():
    agent = runtime_agent()
    text = agent._execute_nodefeature_read({"ids": ["Q1", "Q2"], "attr": "attr:duration"}, {}, {
        "ok_ids": ["Q1", "Q2"], "member_ids_complete": True,
    })
    records = agent._pending_step_evidence["shown_nodes"]
    assert len(records["Q1"]["feature_reads"]["attr:duration"]["values"]) == 2
    assert records["Q2"]["feature_reads"]["attr:duration"]["values"] == []
    assert "Q1.attr:duration" in text and "Q2.attr:duration" in text


def test_runtime_output_budget_discards_values_before_evidence_publication():
    agent = runtime_agent()
    agent._enforce_prebuild_prompt_budget = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("budget"))
    state = {}
    text = agent._execute_nodefeature_read({"ids": ["Q1"], "attr": "attr:duration"}, state, {
        "ok_ids": ["Q1"], "member_ids_complete": True,
    })
    read = agent._pending_step_evidence["shown_nodes"]["Q1"]["feature_reads"]["attr:duration"]
    assert read["status"] == "incomplete" and read["values"] == []
    assert state["last_err_code"] == "nodefeature_output_too_large"
    assert "100" not in text and "minute" not in text


def test_runtime_preconditions_do_not_require_legacy_field_cache():
    agent = runtime_agent()
    state = {"sets_meta": {"S0": {"members": [], "size": 0, "members_limited": False}}}
    ok, reason, source = agent._validate_backend_preconditions(
        "NodeFeature", {"from_set": "S0", "attr": "attr:duration"}, state,
    )
    assert ok and not reason and source["member_ids_complete"] and source["ok_ids"] == []


@pytest.mark.parametrize("complete", [False, True])
def test_terminal_read_materializes_full_expression_not_preview(complete):
    agent = runtime_agent()
    expression = {"op": "filter", "from": {"op": "class", "type": "Q10"}, "attr": "attr:duration"}
    original_reader = agent.gfunc.read_feature_values
    calls = []

    def materialize(expr):
        assert expr == expression
        return {"status": "ok" if complete else "incomplete", "complete": complete,
                "members": ["Q2"] if complete else ["Q1"],
                "reason": "" if complete else "candidate_budget_exceeded",
                "backend_expression_digest": "full-expression", "debug": {"query_digest": "ids-only"}}

    def read(expr, attr, **kwargs):
        calls.append(expr)
        return original_reader(expr, attr, **kwargs)

    agent.gfunc.materialize_bounded_candidates = materialize
    agent.gfunc.read_feature_values = read
    state = {}
    text = agent._execute_nodefeature_read({"from_set": "S0", "attr": "attr:duration"}, state, {
        "from_set": "S0", "ok_ids": ["Q1"], "member_ids_complete": False,
        "source_backend_expr": expression,
    })
    receipt = agent._pending_step_evidence["shown_sets"]["S0"]["feature_reads"]["attr:duration"]
    assert receipt["complete"] is complete
    assert calls == ([{"op": "ids", "ids": ["Q2"]}] if complete else [])
    assert "100" not in text
    assert state["last_nodefeature_stats"]["backend_expression_digest"] == "full-expression"


def test_fact_relation_projection_has_same_tail_as_project_action():
    backend = KQAProGraphFuncs(kb_data={"concepts": {"Q10": {"name": "person", "instanceOf": []}}, "entities": {
        "Q1": {"name": "A", "instanceOf": [], "attributes": [], "relations": [
            {"predicate": "spouse", "object": "Q2", "direction": "forward", "qualifiers": {}},
        ]},
        "Q2": {"name": "B", "instanceOf": [], "attributes": [], "relations": []},
    }})
    result = backend.read_feature_values({"op": "ids", "ids": ["r:Q1:0"]}, "rel:spouse", member_ids_complete=True)
    assert result["values"] == [{"value": "Q2", "datatype": "entity_reference"}]
    unmatched = backend.read_feature_values({"op": "ids", "ids": ["r:Q1:0"]}, "rel:parent", member_ids_complete=True)
    assert unmatched["status"] == "empty" and unmatched["complete"]
