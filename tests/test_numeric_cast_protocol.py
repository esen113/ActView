"""Source -> public action -> shared grounding."""
from copy import deepcopy
from dataclasses import asdict

import pytest

from tot.planner.sql2linear_pipeline import compile_query
from tot.planner.linear_plan_generator import convert_minimal_to_stage_steps
from tot.planner.plan_actions import PlanExecutionView, plan_action_adapter
from tot.protocol.authorization import authorize
from tot.protocol.evidence import EvidenceFrontier
from tot.protocol.grounding import grounding_planner
from tot.protocol.profiles import profile_registry
from tests.test_protocol_authorization import _schema, OBS

FIELD = "test.record.identifier"


@pytest.mark.parametrize("expression,expected_cast,expected_type,expected_value", [
    ('xsd:integer(?number) > 70020295', "xsd:integer", "xsd:integer", "70020295"),
    ('xsd:double(?number) > "70020295"^^xsd:float', "xsd:double", "xsd:float", "70020295"),
    ('xsd:float(?number) > xsd:integer("70020295")', "xsd:float", "xsd:integer", "70020295"),
    ('70020295 < xsd:decimal(?number)', "xsd:decimal", "xsd:integer", "70020295"),
])
def test_source_cast_and_constant_type_survive_sft_grounding(expression, expected_cast, expected_type, expected_value):
    out = compile_query(sparql=f"""
        PREFIX ns: <http://rdf.freebase.com/ns/>
        SELECT DISTINCT ?x WHERE {{
          ns:m.anchor ns:test.records ?x .
          ?x ns:{FIELD} ?number . FILTER ({expression})
        }}
    """, property_range_resolver=lambda predicate: {
        "test.records": "test.record", FIELD: "type.enumeration",
    }.get(predicate))
    assert out.status == "executable", out.reason if hasattr(out, "reason") else out.validation_issues
    step, = [item for item in out.L3b_visible_steps if item.op == "FILTER"]
    assert step.args["field_cast"] == expected_cast and step.args["value_type"] == expected_type
    stage, = convert_minimal_to_stage_steps([asdict(step)])
    converted = plan_action_adapter.materialize(stage, PlanExecutionView(
        resolve_ref=lambda ref: "S0", resolve_member_ref=lambda ref: "S0"))
    action = converted.wire_action
    assert action["args"]["field_cast"] == expected_cast
    assert action["args"]["value_type"] == expected_type
    assert str(action["args"]["value"]) == expected_value
    frontier = EvidenceFrontier(question="Which identifiers exceed 70020295?", sets={"S0": OBS},
        schema_frontiers=_schema("entity_set", "S0", fields=(FIELD,), datatype="type.enumeration"))
    for benchmark in ("CWQ", "WebQSP", "GrailQA"):
        profile = profile_registry.resolve(benchmark)
        decision = authorize(action, frontier, profile=profile)
        assert decision.allowed, decision
        plan = grounding_planner.plan(action, frontier, semantic_intent=converted.semantic_intent, profile=profile)
        assert plan.ready and plan.prerequisites == (), plan
    assert not authorize(action, frontier, profile=profile_registry.resolve("KQAPro")).allowed
    hidden = deepcopy(frontier)
    hidden.schema_frontiers = {}
    assert not authorize(action, hidden, profile=profile_registry.resolve("CWQ")).allowed


@pytest.mark.parametrize("expression", [
    'xsd:integer(?number) > "70020295"',
    'xsd:integer(?number) > xsd:integer("bad")',
    'xsd:integer(str(?number)) > 70020295',
])
def test_unsupported_operand_semantics_are_not_silently_erased(expression):
    out = compile_query(sparql=f"""
        PREFIX ns: <http://rdf.freebase.com/ns/>
        SELECT ?x WHERE {{ ns:m.anchor ns:test.records ?x .
          ?x ns:{FIELD} ?number . FILTER ({expression}) }}
    """, property_range_resolver=lambda predicate: "type.enumeration" if predicate == FIELD else "test.record")
    assert out.status != "executable"


def test_action_dedup_distinguishes_numeric_constant_promotion():
    from tot.agent.GraphAgent import GraphAgent
    agent = GraphAgent.__new__(GraphAgent)
    args = {"from_set": "S0", "attr": FIELD, "op": "==", "value": "16777217", "field_cast": "xsd:float"}
    integer = agent._canon_action_signature("Filter", dict(args, value_type="xsd:integer"), {})
    double = agent._canon_action_signature("Filter", dict(args, value_type="xsd:double"), {})
    assert integer != double


def test_stage_attestation_does_not_accept_dropped_or_changed_conversion():
    from tot.agent.stage_detector import attest_meta
    from tests.test_stage_detector_attestation import StubAgent
    config = {"from_set": "S0", "attr": FIELD, "op": ">", "value": "5",
              "field_cast": "xsd:integer", "value_type": "xsd:integer"}
    source = {"op": "ids", "ids": ["m.a"]}
    step = {"uid": "F1", "kind": "filter", "produces": "S1", "requires": ["S0"], "filter": config}
    meta = {"by_step": "F1", "members": ["m.a"],
            "backend_expr": {"op": "filter", "input": source, "attr": FIELD, "filter_op": ">", "value": "5",
                             "field_cast": "xsd:integer", "value_type": "xsd:integer"},
            "actual": dict(config, kind="filter", members=["m.a"])}
    sets = {"S0": {"members": ["m.a"], "backend_expr": source}}
    assert attest_meta(step, deepcopy(meta), sets, StubAgent())[0]
    for key, reason in (("field_cast", "field_cast_mismatch"), ("value_type", "numeric_constant_type_mismatch")):
        changed = deepcopy(meta)
        changed["actual"].pop(key)
        result = attest_meta(step, changed, sets, StubAgent())
        assert not result[0] and result[1] == reason, result
