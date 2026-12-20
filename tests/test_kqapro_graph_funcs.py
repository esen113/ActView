from types import SimpleNamespace

import pytest

from tot.agent.GraphAgent import GraphAgent
from tot.agent.kqapro_graph_funcs import KQAProGraphFuncs, KQAProRetriever
from tot.sft.generate_freebase_plan_sft import PlanRollout


def mini_kb():
    return {
        "concepts": {
            "Q10": {"name": "film", "instanceOf": []},
            "Q11": {"name": "award", "instanceOf": []},
        },
        "entities": {
            "Q1": {
                "name": "Film A",
                "instanceOf": ["Q10"],
                "attributes": [
                    {
                        "key": "duration",
                        "value": {"type": "quantity", "value": 100, "unit": "minute"},
                        "qualifiers": {"point in time": [{"type": "year", "value": 2001}]},
                    }
                ],
                "relations": [
                    {
                        "predicate": "award received",
                        "object": "Q2",
                        "direction": "forward",
                        "qualifiers": {"point in time": [{"type": "year", "value": 2001}]},
                    }
                ],
            },
            "Q2": {
                "name": "Award X",
                "instanceOf": ["Q11"],
                "attributes": [],
                "relations": [
                    {
                        "predicate": "award received",
                        "object": "Q1",
                        "direction": "backward",
                        "qualifiers": {"point in time": [{"type": "year", "value": 2001}]},
                    }
                ],
            },
        },
    }


def handle(expr, members=None, kind="entity_set"):
    return {"backend_expr": expr, "members": list(members or []), "handle_kind": kind}


def inputs(**values):
    return {"by_arg": values, "by_id": {}}


def test_reciprocal_membership_certificate_is_key_scoped_and_fails_closed():
    kb = mini_kb()
    kb["entities"]["Q1"]["relations"].append({
        "predicate": "one sided", "object": "Q2", "direction": "forward", "qualifiers": {},
    })
    graph = KQAProGraphFuncs(kb_data=kb)
    assert graph.relation_has_reciprocal_membership("rel:award received") is True
    cached = graph._reciprocal_relation_keys
    assert graph.relation_has_reciprocal_membership("rel:one sided") is False
    assert graph.relation_has_reciprocal_membership("rel:missing") is False
    assert graph._reciprocal_relation_keys is cached


def test_count_only_reoriented_match_preserves_empty_and_nonempty_membership():
    graph = KQAProGraphFuncs(kb_data=mini_kb())
    assert graph.relation_has_reciprocal_membership("rel:award received")
    for targets in ([], ["Q1"], ["Q1", "Q2"], ["Q2"]):
        head = handle({"op": "ids", "ids": targets}, targets)
        award = handle({"op": "ids", "ids": ["Q2"]}, ["Q2"])
        original = graph.execute_typed_action("MatchFact", {
            "from_set": "Award", "scope": "relation", "key": "rel:award received",
            "direction": "backward", "output": "other",
        }, input_handles=inputs(from_set=award), sample_limit=10)
        oriented = graph.execute_typed_action("MatchFact", {
            "head_set": "Candidates", "tail_set": "Award", "scope": "relation",
            "key": "rel:award received", "direction": "forward", "output": "head",
        }, input_handles=inputs(head_set=head, tail_set=award), sample_limit=10)
        assert set(oriented["items"]) == set(original["items"]) & set(targets)


@pytest.mark.parametrize("field", ["name", "pred:name"])
def test_real_empty_kqa_projection_publishes_an_answer_receipt(field):
    from tot.protocol.results import normalize_typed_result, typed_result_observation_record
    from tot.protocol.evidence import EvidenceFrontierBuilder
    from tot.protocol.answers import answer_contract

    graph = KQAProGraphFuncs(kb_data=mini_kb())
    result = graph.execute_typed_action("Project", {"from_set": "S0", "field": field},
        input_handles=inputs(from_set=handle({"op": "ids", "ids": []})), sample_limit=3)
    record = typed_result_observation_record(display_id="S1", result=normalize_typed_result(result))
    frontier = EvidenceFrontierBuilder.from_observation_records(entries=[{"typed_results": [record]}])
    assert answer_contract.authorize([], frontier).allowed


@pytest.mark.parametrize("field", ["name", "pred:name"])
@pytest.mark.parametrize("selection, expected", [
    ("all", ["Film A", "Award X"]),
    ("first", ["Film A"]),
    ("last", ["Award X"]),
])
def test_name_projection_can_finish_from_its_public_value_result(field, selection, expected):
    from tot.protocol.answers import answer_contract
    from tot.protocol.evidence import EvidenceFrontierBuilder
    from tot.protocol.results import normalize_typed_result, typed_result_observation_record

    graph = KQAProGraphFuncs(kb_data=mini_kb())
    result = graph.execute_typed_action(
        "Project", {"from_set": "S0", "field": field, "selection": selection},
        input_handles=inputs(from_set=handle({"op": "ids", "ids": ["Q1", "Q2"]})),
        sample_limit=10,
    )

    assert result["kind"] == "value_set"
    assert result["items"] == expected
    record = typed_result_observation_record(display_id="S1", result=normalize_typed_result(result))
    frontier = EvidenceFrontierBuilder.from_observation_records(entries=[{"typed_results": [record]}])
    assert answer_contract.from_public_handle(frontier, "set:S1", result) == answer_contract.encode(expected)


def test_name_projection_preview_cannot_be_used_as_a_complete_answer():
    from tot.protocol.answers import answer_contract
    from tot.protocol.evidence import EvidenceFrontierBuilder
    from tot.protocol.results import normalize_typed_result, typed_result_observation_record

    graph = KQAProGraphFuncs(kb_data=mini_kb())
    result = graph.execute_typed_action(
        "Project", {"from_set": "S0", "field": "pred:name"},
        input_handles=inputs(from_set=handle({"op": "ids", "ids": ["Q1", "Q2"]})),
        sample_limit=1,
    )
    record = typed_result_observation_record(display_id="S1", result=normalize_typed_result(result))
    frontier = EvidenceFrontierBuilder.from_observation_records(entries=[{"typed_results": [record]}])

    assert result["exact_size"] == 2
    with pytest.raises(ValueError, match="final_typed_result_incomplete"):
        answer_contract.from_public_handle(frontier, "set:S1", result)


@pytest.mark.parametrize("kind", ["entity_set", "fact_set"])
@pytest.mark.parametrize("field", ["unsupported", "attr:name", "qual:name"])
def test_unsupported_projection_does_not_silently_return_its_input(kind, field):
    graph = KQAProGraphFuncs(kb_data=mini_kb())

    with pytest.raises(ValueError, match="unsupported_project_field:"):
        graph.execute_typed_action(
            "Project", {"from_set": "S0", "field": field},
            input_handles=inputs(from_set=handle({"op": "snapshot", "kind": kind, "items": []}, kind=kind)),
        )


def test_kqapro_retrieval_and_schema_inventory_are_namespaced():
    graph = KQAProGraphFuncs(kb_data=mini_kb())
    retriever = KQAProRetriever(graph)
    assert retriever.search_and_filter("Film A", k=3)[0][1]["id"] == "Q1"
    assert graph.get_type("Q1") == ["Q10"]
    assert graph.list_relations("Q1") == [
        "attr:duration",
        "pred:instance_of",
        "pred:name",
        "qual:point in time",
        "rel:award received",
    ]


def test_matchfact_preserves_fact_for_qualifier_filter():
    graph = KQAProGraphFuncs(kb_data=mini_kb())
    source = handle({"op": "ids", "ids": ["Q1"]}, ["Q1"])
    related = graph.execute_typed_action(
        "MatchFact",
        {
            "from_set": "S0",
            "scope": "relation",
            "key": "rel:award received",
            "direction": "forward",
            "output": "other",
        },
        input_handles=inputs(from_set=source),
        sample_limit=10,
    )
    assert related["items"] == ["Q2"]
    assert related["backend_expr"]["item_facts"]["Q2"] == ["r:Q1:0"]
    assert graph.relation_inventory_for_backend_expr(related["backend_expr"])["relations"] == [
        "pred:instance_of",
        "pred:name",
        "qual:point in time",
        "rel:award received",
    ]

    qualified = graph.execute_typed_action(
        "MatchFact",
        {
            "from_set": "S1",
            "scope": "qualifier",
            "qualifier_key": "qual:point in time",
            "value": "2001",
            "value_type": "year",
            "op": "=",
            "output": "head",
        },
        input_handles=inputs(from_set=handle(related["backend_expr"], related["items"])),
        sample_limit=10,
    )
    assert qualified["items"] == ["Q1"]


def test_relation_surface_is_conditioned_on_the_current_handle():
    kb = mini_kb()
    kb["entities"]["Q3"] = {
        "name": "Musician B",
        "instanceOf": [],
        "attributes": [],
        "relations": [
            {
                "predicate": "instrument",
                "object": "Q2",
                "direction": "forward",
                "qualifiers": {},
            }
        ],
    }
    graph = KQAProGraphFuncs(kb_data=kb)
    expr = {"op": "ids", "ids": ["Q1"]}

    actual = graph.relation_inventory_for_backend_expr(expr)
    surface = graph.relation_surface_inventory_for_backend_expr(expr)

    assert "rel:instrument" not in actual["relations"]
    assert surface == actual
    assert surface["source"] == "kqapro_exact_backend_expr"


def test_unexposed_schema_probe_is_allowed_only_for_an_exact_empty_result():
    graph = KQAProGraphFuncs(kb_data=mini_kb())
    source = handle({"op": "ids", "ids": ["Q1"]}, ["Q1"])
    input_handles = inputs(from_set=source)

    assert graph.schema_action_is_exact_empty(
        "MatchFact",
        {
            "from_set": "S0",
            "scope": "relation",
            "key": "rel:instrument",
            "direction": "forward",
            "output": "other",
        },
        input_handles=input_handles,
    )
    assert not graph.schema_action_is_exact_empty(
        "MatchFact",
        {
            "from_set": "S0",
            "scope": "relation",
            "key": "rel:award received",
            "direction": "forward",
            "output": "other",
        },
        input_handles=input_handles,
    )


def test_hierarchical_set_frontier_reveals_relations_only_at_leaf():
    grouped = {
        "top_category_ids": ["cat_01"],
        "cat_to_rels": {
            "cat_01": ["rel:a", "rel:b", "rel:c"],
            "cat_01_01": ["rel:a", "rel:b"],
            "cat_01_02": ["rel:c"],
        },
        "child_order": {"cat_01": ["cat_01_01", "cat_01_02"]},
        "page_children": {},
        "page_parent": {},
        "page_to_rels": {},
    }
    agent = SimpleNamespace()

    initial = GraphAgent._compute_visible_group_state(agent, grouped, None)
    after_root = GraphAgent._compute_visible_group_state(
        agent,
        grouped,
        {"categories": {"cat_01"}, "order": ["cat_01"]},
    )
    after_leaf = GraphAgent._compute_visible_group_state(
        agent,
        grouped,
        {
            "categories": {"cat_01", "cat_01_01"},
            "order": ["cat_01", "cat_01_01"],
        },
    )

    assert initial["visible_category_ids"] == ["cat_01"]
    assert initial["visible_rels"] == []
    assert after_root["visible_category_ids"] == ["cat_01_01", "cat_01_02"]
    assert after_root["visible_rels"] == []
    assert after_leaf["visible_category_ids"] == ["cat_01_02"]
    assert after_leaf["visible_rels"] == ["rel:a", "rel:b"]


def test_direct_set_frontier_displays_every_relation_below_grouping_threshold():
    agent = GraphAgent.__new__(GraphAgent)
    agent.set_id_remap = False
    agent.hop_src_inline_limit = 40
    agent.relation_grouping_threshold = 20
    visible = [f"rel:key {index:02d}" for index in range(20)]
    # The formatter consumes the shared v2 frontier, not the retired grouped
    # relation side channel. Here only inventory construction is stubbed.
    agent._schema_surfaces_for_set = lambda _st, _set_id: [{
        "display_id": "S0",
        "schema_frontier": {"scope": {"kind": "entity_set", "id": "S0"},
                            "entries": [{"public_id": key, "capabilities": ["hop"]} for key in visible]},
    }]

    lines = agent._format_set_relation_surface_lines(
        {"sets_meta": {"S0": {}}},
        "S0",
        {"size": 1, "backend_expr": {"op": "ids", "ids": ["Q1"]}},
    )

    assert lines == [
        "  S0 relations defaults (all entries): capabilities=hop",
        "  S0 relations=[" + ", ".join(visible) + "]",
    ]
    assert all("…" not in line for line in lines)


def test_fact_set_surface_preserves_exact_backend_qualifier_inventory():
    graph = KQAProGraphFuncs(kb_data=mini_kb())
    facts = graph.execute_typed_action(
        "MatchFact",
        {
            "from_set": "S0",
            "scope": "attribute",
            "key": "attr:duration",
            "output": "fact",
        },
        input_handles=inputs(
            from_set=handle({"op": "ids", "ids": ["Q1"]}, ["Q1"])
        ),
        sample_limit=10,
    )
    assert facts["kind"] == "fact_set"

    def reject_fact_member_scan(node_id):
        raise AssertionError(f"fact ID must not be scanned as an entity: {node_id}")

    graph.list_relations = reject_fact_member_scan
    agent = GraphAgent.__new__(GraphAgent)
    agent.dataset_key = "kqapro"
    agent.kg_backend = "kqapro"
    agent.set_relation_surface_policy = "member_exact_v1"
    agent.relation_grouping_enabled = False
    agent.relation_grouping_threshold = 20
    agent._resolve_set_ref_internal = lambda state, ref: ref
    agent.gfunc = graph
    state = {
        "sets_meta": {
            "S1": {
                "members": list(facts["items"]),
                "size": facts["exact_size"],
                "exact_size": facts["exact_size"],
                "members_limited": False,
                "handle_kind": "fact_set",
                "backend_expr": facts["backend_expr"],
            }
        }
    }

    surface = agent._ensure_set_relation_surface(state, "S1")

    assert surface["visible_rels"] == []  # Qualifiers are not hop relations.
    assert surface["scope"] == {"kind": "fact_set", "id": "S1"}
    assert [entry["public_id"] for entry in surface["schema_frontier"]["entries"]] == ["attr:duration", "qual:point in time"]
    assert surface["debug"]["inventory_complete"] is True


def test_typed_values_filter_order_and_compare_exactly():
    graph = KQAProGraphFuncs(kb_data=mini_kb())
    filtered = graph.execute_setop_expr(
        "Filter",
        {
            "attr": "attr:duration",
            "op": ">",
            "value": "90 minute",
            "value_type": "quantity",
        },
        [{"op": "all"}],
        sample_limit=10,
    )
    assert filtered["members"] == ["Q1"]

    facts = graph.execute_typed_action(
        "MatchFact",
        {"from_set": "S0", "scope": "attribute", "key": "attr:duration", "output": "fact"},
        input_handles=inputs(from_set=handle({"op": "ids", "ids": ["Q1"]}, ["Q1"])),
        sample_limit=10,
    )
    values = graph.execute_typed_action(
        "Project",
        {"from_set": "S1", "field": "value"},
        input_handles=inputs(from_set=handle(facts["backend_expr"], facts["items"], "fact_set")),
        sample_limit=10,
    )
    compared = graph.execute_typed_action(
        "Compare",
        {"from_set": "S2", "value": "100 minute", "value_type": "quantity", "op": "="},
        input_handles=inputs(from_set=handle(values["backend_expr"], values["items"], "value_set")),
        sample_limit=10,
    )
    assert compared["value"] is True


def test_quantity_order_normalizes_compatible_area_units():
    kb = mini_kb()
    kb["entities"]["Q1"]["name"] = "Lake County"
    kb["entities"]["Q1"]["attributes"] = [
        {
            "key": "area",
            "value": {"type": "quantity", "value": 3543, "unit": "square kilometre"},
            "qualifiers": {},
        }
    ]
    kb["entities"]["Q2"]["name"] = "Will County"
    kb["entities"]["Q2"]["attributes"] = [
        {
            "key": "area",
            "value": {"type": "quantity", "value": 849, "unit": "square mile"},
            "qualifiers": {},
        }
    ]
    graph = KQAProGraphFuncs(kb_data=kb)

    assert graph.OrderBy(["Q1", "Q2"], "attr:area", "DESC") == ["Q1", "Q2"]
    assert graph._compare_values(
        {"type": "quantity", "value": 1, "unit": "square kilometre"},
        {"type": "quantity", "value": 1_000_000, "unit": "square metre"},
        "=",
    )


def test_explicit_same_unit_condition_precedes_numeric_inequality():
    graph = KQAProGraphFuncs(kb_data=mini_kb())
    source = handle({"op": "snapshot", "kind": "value_set", "items": [
        {"type": "quantity", "value": 100, "unit": "minute"},
    ]}, kind="value_set")
    args = {"from_set": "S0", "value": "5 second", "value_type": "quantity", "op": "!=", "mode": "any"}
    assert graph.execute_typed_action("Compare", args, input_handles=inputs(from_set=source))["value"] is True
    strict = dict(args, unit_policy="same_unit")
    assert graph.execute_typed_action("Compare", strict, input_handles=inputs(from_set=source))["value"] is False
    strict["value"] = "5 minute"
    assert graph.execute_typed_action("Compare", strict, input_handles=inputs(from_set=source))["value"] is True


def test_explicit_same_unit_condition_reaches_attributes_and_qualifiers():
    kb = mini_kb()
    kb["entities"]["Q1"]["attributes"][0]["qualifiers"]["duration"] = [
        {"type": "quantity", "value": 100, "unit": "minute"},
    ]
    graph = KQAProGraphFuncs(kb_data=kb)
    source = handle({"op": "ids", "ids": ["Q1"]}, ["Q1"])
    args = {"from_set": "S0", "scope": "attribute", "key": "attr:duration", "output": "fact"}
    facts = graph.execute_typed_action("MatchFact", args, input_handles=inputs(from_set=source))
    fact_handle = handle(facts["backend_expr"], facts["items"], "fact_set")
    for scope, source_handle, key_args in (
        ("attribute", source, {"key": "attr:duration"}),
        ("qualifier", fact_handle, {"qualifier_key": "qual:duration"}),
    ):
        args = {"from_set": "S0", "scope": scope, **key_args, "output": "fact",
                "value": "5 second", "value_type": "quantity", "op": "!=", "unit_policy": "same_unit"}
        assert graph.execute_typed_action("MatchFact", args, input_handles=inputs(from_set=source_handle))["items"] == []
        args["value"] = "5 minute"
        assert graph.execute_typed_action("MatchFact", args, input_handles=inputs(from_set=source_handle))["items"]


def test_quantity_order_fails_closed_for_incompatible_units():
    kb = mini_kb()
    kb["entities"]["Q1"]["attributes"] = [
        {
            "key": "cost",
            "value": {"type": "quantity", "value": 10, "unit": "United States dollar"},
            "qualifiers": {},
        }
    ]
    kb["entities"]["Q2"]["attributes"] = [
        {
            "key": "cost",
            "value": {"type": "quantity", "value": 9, "unit": "euro"},
            "qualifiers": {},
        }
    ]
    graph = KQAProGraphFuncs(kb_data=kb)

    result = graph.execute_setop_expr(
        "OrderBy",
        {"attr": "attr:cost", "dir": "DESC"},
        [{"op": "ids", "ids": ["Q1", "Q2"]}],
    )

    assert result["status"] == "unsupported"
    assert result["reason"].startswith("mixed_unit_order_unsupported:cost:")


def test_class_expression_uses_transitive_concept_membership():
    kb = mini_kb()
    kb["concepts"]["Q12"] = {"name": "creative work", "instanceOf": []}
    kb["concepts"]["Q10"]["instanceOf"] = ["Q12"]
    graph = KQAProGraphFuncs(kb_data=kb)
    result = graph.materialize_backend_expr({"op": "class", "type": "creative work"}, sample_limit=10)
    assert result["members"] == ["Q1"]


def test_official_string_time_and_qualifier_selection_semantics():
    kb = mini_kb()
    kb["entities"]["Q1"]["attributes"] = [
        {
            "key": "duration",
            "value": {"type": "quantity", "value": 100, "unit": "minute"},
            "qualifiers": {},
        },
        *kb["entities"]["Q1"]["attributes"],
        {
            "key": "fingerprint",
            "value": {"type": "string", "value": "AA  BB"},
            "qualifiers": {},
        },
        {
            "key": "inception",
            "value": {"type": "date", "value": "1503/01/01"},
            "qualifiers": {},
        },
    ]
    graph = KQAProGraphFuncs(kb_data=kb)

    filtered = graph.execute_setop_expr(
        "Filter",
        {"attr": "attr:fingerprint", "op": "=", "value": "AA  BB", "value_type": "string"},
        [{"op": "ids", "ids": ["Q1"]}],
        sample_limit=10,
    )
    assert filtered["members"] == ["Q1"]
    assert graph._parse_input_value("1503", key="inception") == {"type": "year", "value": 1503}

    facts = graph.execute_typed_action(
        "MatchFact",
        {
            "from_set": "S0",
            "scope": "attribute",
            "key": "attr:duration",
            "value": "100 minute",
            "value_type": "quantity",
            "op": "=",
            "output": "fact",
        },
        input_handles=inputs(from_set=handle({"op": "ids", "ids": ["Q1"]}, ["Q1"])),
        sample_limit=10,
    )
    projected = graph.execute_typed_action(
        "Project",
        {
            "from_set": "S1",
            "field": "qualifier",
            "qualifier_key": "qual:point in time",
            "selection": "first",
        },
        input_handles=inputs(from_set=handle(facts["backend_expr"], facts["items"], "fact_set")),
        sample_limit=10,
    )
    assert projected["items"] == [{"type": "year", "value": 2001}]


def test_graphagent_setop_contract_methods_delegate_to_exact_backend():
    graph = KQAProGraphFuncs(kb_data=mini_kb())
    assert graph.Filter(["Q1", "Q2"], "pred:instance_of", "==", "film") == {"Q1"}
    assert graph.OrderBy(["Q1", "Q2"], "attr:duration", "DESC") == ["Q1"]
    assert graph.TopK(["Q1", "Q2"], 1) == ["Q1"]
    assert graph.Union(["Q1"], ["Q2"]) == {"Q1", "Q2"}
    assert graph.Intersect(["Q1", "Q2"], ["Q2"]) == {"Q2"}
    assert graph.Diff(["Q1", "Q2"], ["Q2"]) == {"Q1"}


def test_setop_backend_expressions_are_compositional_and_replayable():
    graph = KQAProGraphFuncs(kb_data=mini_kb())
    filtered = graph.execute_setop_expr(
        "Filter",
        {"attr": "pred:instance_of", "op": "==", "value": "film"},
        [{"op": "all"}],
        sample_limit=1,
    )
    assert filtered["backend_expr"]["op"] == "filter"
    assert filtered["backend_expr"]["input"] == {"op": "all"}
    assert graph.materialize_backend_expr(filtered["backend_expr"], sample_limit=10)["members"] == ["Q1"]

    intersection = graph.execute_setop_expr(
        "Intersect",
        {},
        [filtered["backend_expr"], {"op": "ids", "ids": ["Q1", "Q2"]}],
        sample_limit=10,
    )
    assert len(intersection["backend_expr"]["inputs"]) == 2
    assert graph.materialize_backend_expr(intersection["backend_expr"], sample_limit=10)["members"] == ["Q1"]


def test_sft_count_zero_is_rendered_and_marks_empty_count_path_valid():
    rollout = PlanRollout.__new__(PlanRollout)
    rollout.sets = {}
    rollout.uid_to_set = {}
    rollout.answer = "0"
    rollout.agent = SimpleNamespace(
        kg_backend="kqapro",
        _current=SimpleNamespace(
            state={"sets_meta": {"S0": {"value": 0, "members": []}}}
        ),
        _resolve_set_ref_internal=lambda state, ref: ref,
        gfunc=SimpleNamespace(label_for=lambda value: ""),
    )

    assert rollout._typed_final_values("S0") == ["0"]
    assert rollout._is_kqapro_zero_count_plan(
        [{"kind": "aggregate", "aggregate": {"from_set": "S0", "op": "count"}}]
    )


def test_url_comparison_uses_shared_structural_canonicalizer() -> None:
    graph = KQAProGraphFuncs(kb_data=mini_kb())

    assert graph._compare_values(
        {"type": "string", "value": "http://www.anticon.com/"},
        {"type": "string", "value": 'http"//www.anticon.com'},
        "=",
    )
    assert not graph._compare_values(
        {"type": "string", "value": "Anticon"},
        {"type": "string", "value": "anticon"},
        "=",
    )


def test_aggregate_feature_values_closes_exact_empty_handle() -> None:
    graph = KQAProGraphFuncs(kb_data=mini_kb())

    result = graph.aggregate_feature_values(
        {"op": "snapshot", "kind": "entity_set", "items": []},
        "pred:name",
    )

    assert result["status"] == "empty"
    assert result["values"] == []
    assert result["distinct_count"] == 0


def test_aggregate_feature_values_uses_complete_snapshot() -> None:
    graph = KQAProGraphFuncs(kb_data=mini_kb())

    result = graph.aggregate_feature_values(
        {"op": "snapshot", "kind": "entity_set", "items": ["Q1", "Q2"]},
        "pred:name",
    )

    assert result["status"] == "ok"
    assert {row["value"] for row in result["values"]} == {
        graph.label_for("Q1"),
        graph.label_for("Q2"),
    }
