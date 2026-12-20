from tot.planner.kqapro_kopl_to_plan import compile_program
import pytest


def test_query_attr_qualifier_uses_public_kb_value_type():
    output = compile_program(
        program=[
            {"function": "Find", "inputs": ["example"], "dependencies": []},
            {
                "function": "QueryAttrQualifier",
                "inputs": ["duration", "98 minute", "point in time"],
                "dependencies": [0],
            },
        ],
        question="When was the 98 minute item recorded?",
        value_type_resolver=lambda key: "quantity" if key == "duration" else "",
    )
    match = next(step for step in output.L3b_visible_steps if step.op == "MATCH_FACT")
    assert match.args["value_type"] == "quantity"


def step(function, dependencies=(), inputs=()):
    return {
        "function": function,
        "dependencies": list(dependencies),
        "inputs": list(inputs),
    }


def _counted_join(direction="backward", *, reversed_inputs=False):
    return [
        step("FindAll"), step("FilterConcept", [0], ["award"]),
        step("Find", inputs=["Artist"]), step("Relate", [2], ["winner", direction]),
        step("And", [3, 1] if reversed_inputs else [1, 3]), step("Count", [4]),
    ]


@pytest.mark.parametrize("direction,expected", [("backward", "forward"), ("forward", "backward")])
@pytest.mark.parametrize("reversed_inputs", [False, True])
def test_counted_join_is_oriented_by_source_semantics_only(direction, expected, reversed_inputs):
    from tot.planner.plan_adapters import compile_profile_plan, collect_runtime_plan_services
    from tot.protocol.profiles import profile_registry
    from types import SimpleNamespace

    calls = []
    def certified(key):
        calls.append(key)
        return True
    services = collect_runtime_plan_services(SimpleNamespace(gfunc=SimpleNamespace(
        relation_has_reciprocal_membership=certified,
    )))
    _, result = compile_profile_plan(
        profile_registry.resolve("kqapro"), raw={"program": _counted_join(direction, reversed_inputs=reversed_inputs)},
        question="How many awards?", qid="arbitrary", **services,
    )
    matches = [s for s in result.L3b_visible_steps if s.op == "MATCH_FACT"]
    assert len(matches) == 1 and calls == ["rel:winner"]
    assert matches[0].args == {"head_set": "S1", "tail_set": "S2", "scope": "relation",
                               "key": "rel:winner", "direction": expected, "output": "head"}
    assert matches[0].requires == ["S1", "S2"]
    assert result.L3b_visible_steps[-1].args["from_set"] == matches[0].produces


@pytest.mark.parametrize("resolver", [None, lambda _: False])
def test_counted_join_without_reciprocal_proof_keeps_original(resolver):
    result = compile_program(program=_counted_join(), relation_inverse_resolver=resolver)
    assert any(s.op == "INTERSECT" for s in result.L3b_visible_steps)
    assert next(s for s in result.L3b_visible_steps if s.op == "MATCH_FACT").args["from_set"] == "S2"


@pytest.mark.parametrize("suffix", ["What", "SelectAmong", "QFilterYear"])
def test_order_or_fact_sensitive_join_is_not_reoriented(suffix):
    program = _counted_join()[:-1]
    args = {"What": [], "SelectAmong": ["inception", "smallest"],
            "QFilterYear": ["point in time", "2001", "="]}[suffix]
    program.append(step(suffix, [4], args))
    program.append(step("Count", [5]))
    result = compile_program(program=program, relation_inverse_resolver=lambda _: True)
    assert any(s.op == "INTERSECT" for s in result.L3b_visible_steps)


def test_shared_relation_result_is_not_removed_by_count_join_rewrite():
    program = _counted_join()[:-1]
    program.extend([step("And", [4, 3]), step("Count", [5])])
    result = compile_program(program=program, relation_inverse_resolver=lambda _: True)
    assert len([s for s in result.L3b_visible_steps if s.op == "INTERSECT"]) == 2


def test_concept_constraint_after_relate_moves_to_the_other_join_input():
    program = _counted_join()[:4]
    program.extend([step("FilterConcept", [3], ["award"]), step("And", [1, 4]), step("Count", [5])])
    result = compile_program(program=program, relation_inverse_resolver=lambda _: True)
    steps = result.L3b_visible_steps
    assert not any(s.op == "INTERSECT" for s in steps)
    assert steps[-3].op == "FILTER" and steps[-3].args["from_set"] == "S1"
    assert steps[-3].args["value"] == "award"
    assert steps[-2].args["head_set"] == steps[-3].produces
    defined = set()
    for item in steps:
        assert set(item.requires) <= defined
        defined.add(item.produces)


def test_source_comparisons_preserve_unit_condition_in_public_actions():
    programs = [
        [step("FindAll"), step("FilterNum", [0], ["duration", "5 second", "!="])],
        [step("Find", inputs=["Film A"]), step("Relate", [0], ["award received", "forward"]),
         step("QFilterNum", [1], ["duration", "5 second", "!="])],
        [step("Find", inputs=["Film A"]), step("QueryAttr", [0], ["duration"]),
         step("VerifyNum", [1], ["5 second", "!="])],
        [step("Find", inputs=["Film A"]), step("QueryAttrQualifier", [0], ["duration", "5 second", "point in time"])],
        [step("Find", inputs=["Film A"]), step("QueryAttrUnderCondition", [0], ["duration", "duration", "5 second"])],
    ]
    for program in programs:
        output = compile_program(program=program, value_type_resolver=lambda _: "quantity")
        assert output.status == "executable", output.gated_reasons
        comparisons = [item[item["kind"]] for item in output.stage_linear_steps
                       if item["kind"] in {"matchfact", "compare"} and "value" in item[item["kind"]]]
        assert comparisons
        assert all(args["unit_policy"] == "same_unit" for args in comparisons)


def test_relate_qualifier_program_lowers_to_provenance_actions():
    output = compile_program(
        question="Which award in 2001?",
        program=[
            step("Find", inputs=["Film A"]),
            step("Relate", [0], ["award received", "forward"]),
            step("QFilterYear", [1], ["point in time", "2001", "="]),
            step("What", [2]),
        ],
    )
    assert output.gated_reasons == []
    assert output.status == "executable"
    assert output.constraint_coverage == 1.0
    assert output.source_coverage == 1.0
    assert [item["kind"] for item in output.stage_linear_steps] == [
        "project",
        "matchfact",
        "matchfact",
        "project",
    ]
    assert output.stage_linear_steps[1]["matchfact"]["key"] == "rel:award received"
    assert output.stage_linear_steps[2]["matchfact"]["qualifier_key"] == "qual:point in time"


def test_query_relation_qualifier_preserves_two_dependencies():
    output = compile_program(
        program=[
            step("Find", inputs=["Film A"]),
            step("Find", inputs=["Award X"]),
            step("QueryRelationQualifier", [0, 1], ["award received", "point in time"]),
        ]
    )
    assert output.gated_reasons == []
    assert output.status == "executable"
    assert output.constraint_coverage == 1.0
    assert output.source_coverage == 1.0
    match = output.stage_linear_steps[2]["matchfact"]
    assert match["head_set"] == "S0"
    assert match["tail_set"] == "S1"
    assert output.stage_linear_steps[3]["project"]["qualifier_key"] == "qual:point in time"


def test_findall_filter_select_count_and_verify_have_supported_lowerings():
    programs = [
        [
            step("FindAll"),
            step("FilterNum", [0], ["population", "10", ">"]),
            step("FilterConcept", [1], ["city"]),
            step("Count", [2]),
        ],
        [
            step("FindAll"),
            step("FilterConcept", [0], ["film"]),
            step("SelectAmong", [1], ["duration", "smallest"]),
        ],
        [
            step("Find", inputs=["Film A"]),
            step("QueryAttr", [0], ["duration"]),
            step("VerifyNum", [1], ["100 minute", "="]),
        ],
    ]
    outputs = [compile_program(program=program) for program in programs]
    assert all(not output.gated_reasons for output in outputs)
    assert outputs[0].stage_linear_steps[-1]["kind"] == "aggregate"
    assert [item["kind"] for item in outputs[1].stage_linear_steps[-3:]] == [
        "sort",
        "topk",
        "project",
    ]
    assert outputs[2].stage_linear_steps[-1]["kind"] == "compare"


def test_repeated_root_projects_reuse_the_same_immutable_handle():
    output = compile_program(
        program=[
            step("FindAll"),
            step("FilterStr", [0], ["TOID", "123"]),
            step("FindAll"),
            step("FilterStr", [2], ["OS grid reference", "SP8778"]),
            step("And", [1, 3]),
            step("What", [4]),
        ]
    )
    assert output.gated_reasons == []
    assert [item["kind"] for item in output.stage_linear_steps] == [
        "project",
        "matchfact",
        "matchfact",
        "intersect",
        "project",
    ]
    assert output.stage_linear_steps[1]["matchfact"]["from_set"] == "S0"
    assert output.stage_linear_steps[2]["matchfact"]["from_set"] == "S0"
