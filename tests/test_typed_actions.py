from tot.agent.typed_actions import (
    RELATION_VISIBILITY_FEATURE_EVIDENCE,
    RELATION_VISIBILITY_SCHEMA_FRONTIER,
    TypedActionError,
    action_set_refs,
    normalize_typed_result,
    relation_keys_for_action,
    relation_visibility_mode_for_action,
    relation_visibility_requirements,
    remap_action_set_refs,
    render_typed_observation,
)
from tot.agent.GraphAgent import GraphAgent
from tot.protocol.results import normalize_set_result


def test_set_result_treats_exact_empty_as_value_not_failure():
    result = normalize_set_result(
        items=[],
        kind="entity_set",
        backend_status="ok",
        exact_size=0,
        backend_expr={"op": "hop"},
    )
    assert result["status"] == "empty"
    assert result["kind"] == "entity_set"
    assert result["exact_size"] == 0
    assert result["items"] == []


def test_set_result_never_converts_backend_failure_to_empty():
    result = normalize_set_result(
        items=[],
        kind="entity_set",
        backend_status="failed",
        exact_size=0,
        reason="timeout",
    )
    assert result["status"] == "failed"
    assert result["reason"] == "timeout"


def test_incomplete_backend_read_is_a_failure_without_complete_scope():
    result = normalize_set_result(
        items=[], backend_status="incomplete", size_exact=False, limited=True,
        reason="candidate_materialization_budget_exceeded",
    )
    assert result["status"] == "failed"
    assert result["reason"] == "candidate_materialization_budget_exceeded"
    assert result["limited"] and not result["size_exact"]
    direct = normalize_typed_result({
        "status": "incomplete", "kind": "entity_set", "items": ["m.preview"],
        "limited": True, "size_exact": False, "reason": "bounded_read_incomplete",
    })
    assert direct["status"] == "failed" and direct["items"] == ["m.preview"]


def test_typed_action_refs_are_remapped_without_touching_literals():
    args = {
        "head_set": "S0",
        "tail_set": "S1",
        "key": "rel:nominated for",
        "value": "S0",
    }
    assert action_set_refs("MatchFact", args) == [
        ("head_set", "S0"),
        ("tail_set", "S1"),
    ]
    mapped = remap_action_set_refs(
        "MatchFact", args, lambda value: {"S0": "I0", "S1": "I1"}.get(value)
    )
    assert mapped["head_set"] == "I0"
    assert mapped["tail_set"] == "I1"
    assert mapped["value"] == "S0"


def test_typed_action_unknown_set_is_explicit():
    try:
        remap_action_set_refs("Project", {"from_set": "S9"}, lambda _: None)
    except TypedActionError as exc:
        assert str(exc) == "unknown_set_id:S9"
    else:  # pragma: no cover
        raise AssertionError("unknown set was accepted")


def test_typed_creator_never_leaks_internal_auto_set_ids():
    agent = GraphAgent.__new__(GraphAgent)
    agent.set_id_remap = True
    state = {
        "set_internal_to_display": {"__auto_set_0": "S6"},
        "set_display_to_internal": {"S6": "__auto_set_0"},
    }
    meta = {
        "op": "project",
        "actual": {
            "kind": "project",
            "args": {"from_set": "__auto_set_0", "field": "name"},
        },
    }

    rendered = agent._format_set_creator_for_display(state, meta)

    assert '"from_set": "S6"' in rendered
    assert "__auto_set_" not in rendered


def test_typed_observation_args_never_leak_internal_auto_set_ids():
    agent = GraphAgent.__new__(GraphAgent)
    agent.set_id_remap = True
    state = {
        "set_internal_to_display": {"__auto_set_0": "S0"},
        "set_display_to_internal": {"S0": "__auto_set_0"},
    }

    rendered = agent._typed_action_args_for_display(
        state,
        "MatchFact",
        {
            "from_set": "__auto_set_0",
            "scope": "relation",
            "key": "rel:capital of",
        },
    )

    assert rendered["from_set"] == "S0"
    assert "__auto_set_" not in repr(rendered)


def test_relation_keys_follow_each_actions_own_schema_contract():
    from tot.protocol.actions import action_registry
    import pytest

    path_args = {
        "from_set": "S0",
        "path": {
            "op": "sequence",
            "items": [
                {"rel": "wdt:P31"},
                {"op": "closure", "item": {"rel": "wdt:P279"}},
            ],
        },
    }
    project_args = {
        "from_set": "S0",
        "relation": "wdt:P1082",
    }
    assert relation_keys_for_action("PathHop", path_args) == [
        "wdt:P31",
        "wdt:P279",
    ]
    assert relation_keys_for_action("Project", project_args) == ["wdt:P1082"]
    action_registry.validate_structure({"name": "Project", "args": project_args})
    # Another action's arguments must not silently grant schema authority.
    for name, args in (("PathHop", path_args), ("Project", project_args)):
        with pytest.raises(TypedActionError, match="unknown_argument"):
            action_registry.validate_structure({"name": name, "args": {**args, "fields": [{"relation": "wdt:P1082"}]}})


def test_builtin_slots_are_exempt_but_name_is_a_public_schema_field():
    assert relation_keys_for_action("NodeFeature", {"from_set": "S0", "attr": "name"}) == ["name"]
    assert relation_keys_for_action("Filter", {"attr": "id"}) == []
    assert relation_keys_for_action("Project", {"field": "value"}) == []
    assert relation_keys_for_action("Filter", {"attr": "wdt:P31"}) == ["wdt:P31"]


def test_filter_visibility_policy_is_dataset_aware_without_gold_inputs():
    action_args = {
        "from_set": "S0",
        "attr": "measurement_unit.dated_integer.number",
        "op": "<",
        "value": 79,
    }

    assert relation_visibility_mode_for_action(
        "Filter",
        action_args,
        backend="freebase_sparql",
        dataset="CWQ",
    ) == RELATION_VISIBILITY_SCHEMA_FRONTIER
    assert relation_visibility_mode_for_action(
        "Filter",
        action_args,
        backend="freebase_sparql",
        dataset="WebQSP",
    ) == RELATION_VISIBILITY_SCHEMA_FRONTIER
    assert relation_visibility_mode_for_action(
        "Filter",
        action_args,
        backend="freebase_sparql",
        dataset="GrailQA",
    ) == RELATION_VISIBILITY_SCHEMA_FRONTIER
    assert relation_visibility_mode_for_action(
        "OrderBy",
        action_args,
        backend="kqapro",
        dataset="KQAPro",
    ) == RELATION_VISIBILITY_SCHEMA_FRONTIER
    assert relation_visibility_mode_for_action(
        "Filter",
        {**action_args, "attr": "overlap"},
        backend="freebase_sparql",
        dataset="GrailQA",
    ) == RELATION_VISIBILITY_FEATURE_EVIDENCE


def test_relation_visibility_is_bound_to_the_semantic_source_handle():
    assert relation_visibility_requirements(
        "OrderBy",
        {"from_set": "S9", "attr": "people.person.date_of_birth"},
    ) == [("people.person.date_of_birth", ("S9",))]
    assert relation_visibility_requirements(
        "MatchFact",
        {
            "head_set": "S0",
            "tail_set": "S1",
            "scope": "relation",
            "key": "wdt:P26",
        },
    ) == [("wdt:P26", ("S0",))]
    assert relation_visibility_requirements(
        "Compare",
        {
            "left_set": "S2",
            "right_set": "S3",
            "left_relation": "wdt:P1082",
            "right_relation": "wdt:P2046",
        },
    ) == [
        ("wdt:P1082", ("S2",)),
        ("wdt:P2046", ("S3",)),
    ]


def test_kqapro_qualifier_visibility_uses_the_fact_handle():
    assert relation_visibility_requirements(
        "MatchFact",
        {
            "from_set": "S4",
            "scope": "qualifier",
            "qualifier_key": "qual:start time",
        },
    ) == [("qual:start time", ("S4",))]


def test_typed_result_and_observation_preserve_rows_and_exact_size():
    result = normalize_typed_result(
        {
            "status": "ok",
            "kind": "binding_table",
            "rows": [{"entity": "wd:Q1", "population": 10}],
            "exact_size": 7,
            "limited": True,
            "schema": ["entity", "population"],
            "backend_expr": {"op": "project"},
            "provenance": {"input": "S0"},
        }
    )
    assert result["items"] == [{"entity": "wd:Q1", "population": 10}]
    assert result["exact_size"] == 7
    lines = render_typed_observation(
        display_id="S1",
        action_name="Project",
        action_args={"from_set": "S0"},
        result=result,
    )
    text = "\n".join(lines)
    assert "kind=binding_table" in text
    assert "size=7 [backend-backed]" in text
    assert "Preview (1/7)" in text


def test_typed_boolean_result_does_not_treat_false_string_as_true():
    result = normalize_typed_result(
        {"status": "ok", "kind": "boolean", "value": "false"}
    )

    assert result["value"] is False


def test_graph_agent_archives_exact_typed_observation_projection():
    agent = GraphAgent.__new__(GraphAgent)
    agent._pending_step_evidence = {"typed_results": []}
    agent._evidence_record_typed_result(
        display_id="S4",
        result={
            "kind": "quantity_set",
            "schema": ["amount", "unit"],
            "items": [{"amount": 5, "unit": "metre"}],
            "exact_size": 1,
        },
        preview_limit=3,
    )

    records = agent._pending_step_evidence["typed_results"]
    assert records == [
        {
            "display_id": "S4",
            "kind": "quantity_set",
            "schema": ["amount", "unit"],
            "preview_items": [{"amount": 5, "unit": "metre"}],
        }
    ]
