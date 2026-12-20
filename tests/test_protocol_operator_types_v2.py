"""Datatype/operator authorization uses public bindings, never a backend probe."""

from copy import deepcopy

import pytest

from tot.protocol.authorization import authorize, authorize_filter_grounding
from tot.protocol.grounding import grounding_planner
from tot.protocol.literals import public_datatype_family
from tests.test_schema_evidence_v2 import evidence, surface


def _action(name="Filter", *, op=">", value="2", scope="attribute", value_type=""):
    args = {"from_set": "S0"}
    if name == "OrderBy":
        args.update(attr="field", dir=op)
    elif name == "MatchFact":
        args.update(scope=scope, key="field", op=op, value=value)
    else:
        args.update(attr="field", op=op, value=value)
    if value_type:
        args["value_type"] = value_type
    return {"name": name, "args": args}


def _frontier(*types, kind="entity_set", capabilities=("filter", "order", "project"), value="2"):
    return evidence(surface(kind, field="field", value_types=types, capabilities=capabilities),
                    question=f"Which objects compare with {value}?")


@pytest.mark.parametrize("datatype,value", [
    ("float", "2"), ("type.int", "2"), ("xsd:decimal", "2"),
    ("http://www.w3.org/2001/XMLSchema#double", "2"),
    ("date", "2000-01-01"), ("type.datetime", "2000-01-01"), ("year", "2000"),
    ("quantity", "2 metre"), ("string", "Beta"), ("type.text", "Beta"),
])
@pytest.mark.parametrize("name", ["Filter", "OrderBy", "MatchFact"])
def test_known_ordered_types_keep_existing_semantics(name, datatype, value):
    action = _action(name, op="DESC" if name == "OrderBy" else ">", value=value)
    result = authorize(action, _frontier(datatype, value=value))
    assert result.allowed, result
    checked = [row for row in result.requirements if row["kind"] == "operator_type"]
    assert len(checked) == 1 and checked[0]["resolved"]
    assert checked[0]["source"]["scope"] == "entity_set:S0"


@pytest.mark.parametrize("name,datatype,op,reason", [
    ("Filter", "entity_reference", ">", "datatype_operator_incompatible"),
    ("OrderBy", "entity_reference", "ASC", "datatype_operator_incompatible"),
    ("OrderBy", "mystery_type", "ASC", "datatype_unknown"),
    ("Filter", "paint", "=", "datatype_unknown"),
    ("Filter", "", "=", "datatype_unknown"),
    ("MatchFact", "boolean", ">", "datatype_operator_incompatible"),
    ("Filter", "float", "contains", "datatype_operator_incompatible"),
    ("Filter", "quantity", "regex", "datatype_operator_incompatible"),
    ("MatchFact", "string", "contains", "operator_invalid"),
    ("Filter", "string", "made_up", "operator_invalid"),
])
def test_structural_type_failures_precede_execution_and_grounding_ready(name, datatype, op, reason):
    action = _action(name, op=op)
    frontier = _frontier(*((datatype,) if datatype else ()))
    original_action, original_frontier = deepcopy(action), deepcopy(frontier.schema_frontiers)
    result = authorize(action, frontier)
    assert not result.allowed and result.reason == reason
    assert result.canonical_action is None
    assert result.unresolved and all("operator_type" in path for path in result.unresolved)
    assert any(row.get("reason") == reason for row in result.requirements)
    calls = []
    plan = grounding_planner.plan(action, frontier, catalog_navigator=lambda candidate: calls.append(candidate))
    assert not plan.ready and not plan.prerequisites and not calls
    assert plan.authorization.reason == reason
    assert action == original_action and frontier.schema_frontiers == original_frontier


@pytest.mark.parametrize("kind,scope", [("entity_set", "attribute"), ("fact_set", "qualifier")])
@pytest.mark.parametrize("datatype,op,allowed", [("quantity", ">", True), ("date", "<=", True),
                                               ("string", ">", True), ("entity_reference", ">", False)])
def test_fact_attribute_and_qualifier_use_same_scoped_gate(kind, scope, datatype, op, allowed):
    value = "2000-01-01" if datatype == "date" else "2"
    frontier = _frontier(datatype, kind=kind, value=value)
    result = authorize(_action("MatchFact", scope=scope, op=op, value=value), frontier)
    assert result.allowed is allowed
    row = next(row for row in result.requirements if row["kind"] == "operator_type")
    assert row["source"]["scope"] == f"{kind}:S0"


@pytest.mark.parametrize("types,capabilities", [
    (("entity_reference",), ("filter", "project")),
    ((), ("filter", "hop", "project")),
])
@pytest.mark.parametrize("op", ["=", "==", "!="])
@pytest.mark.parametrize("value_type", ["", "entity_reference"])
def test_resource_equality_does_not_require_a_primitive_literal_type(types, capabilities, op, value_type):
    frontier = _frontier(*types, capabilities=capabilities, value="City")
    if value_type:
        frontier.entities["m.city"] = {"kind": "observation"}
    action = _action(op=op, value="m.city" if value_type else "City", value_type=value_type)
    assert authorize_filter_grounding(action, frontier)["valid"]
    assert grounding_planner.plan(action, frontier).ready
    action["args"]["op"] = ">"
    assert authorize(action, frontier).reason == "datatype_operator_incompatible"


def test_text_operations_and_boolean_equality_remain_legal():
    for op in ("contains", "icontains", "not_contains", "icontains_any", "regex", "lang"):
        assert authorize(_action(op=op, value="Beta"), _frontier("string", value="Beta")).allowed
    assert authorize(_action(op="=", value="true"), _frontier("boolean", value="true")).allowed


def test_requested_type_cannot_override_the_binding_or_authorize_an_unknown_type():
    for requested, reason in (("string", "datatype_operator_incompatible"), ("mystery_type", "datatype_unknown")):
        result = authorize(_action(value_type=requested), _frontier("float"))
        assert not result.allowed and result.reason == reason
        calls = []
        plan = grounding_planner.plan(_action(value_type=requested), _frontier("float"),
                                      catalog_navigator=lambda action: calls.append(action))
        assert not plan.ready and not calls and plan.reason == reason
    assert authorize(_action(value_type="type.int"), _frontier("xsd:double")).allowed
    assert authorize(_action(value_type="string", value="Beta"),
                     _frontier("float", "string", value="Beta")).allowed


@pytest.mark.parametrize("op", ["=", "==", "!="])
def test_mixed_predicate_can_explicitly_select_its_disclosed_resource_role(op):
    frontier = _frontier("type.float", capabilities=("filter", "hop", "order", "project"), value="City")
    frontier.entities["m.city"] = {"kind": "observation"}
    action = _action(op=op, value="m.city", value_type="entity_reference")
    before = deepcopy(frontier.schema_frontiers)
    result = authorize(action, frontier)
    assert result.allowed, result
    row = next(row for row in result.requirements if row["kind"] == "operator_type")
    assert row["value_types"] == ["type.float", "entity_reference"]
    assert row["source"]["value_types"] == ["type.float"]  # Do not mutate the public receipt.
    assert grounding_planner.plan(action, frontier).ready
    assert frontier.schema_frontiers == before


def test_mixed_resource_selection_does_not_allow_ordering_or_override_literal_only_binding():
    mixed = _frontier("type.float", capabilities=("filter", "hop", "order", "project"), value="City")
    assert authorize(_action(op=">", value="City", value_type="entity_reference"), mixed).reason == "datatype_operator_incompatible"
    assert authorize(_action(op="==", value="City", value_type="string"), mixed).reason == "datatype_operator_incompatible"
    literal = _frontier("type.float", value="City")
    assert authorize(_action(op="==", value="City", value_type="entity_reference"), literal).reason == "datatype_operator_incompatible"
    # A role disclosed on another set cannot be borrowed for this field.
    elsewhere = evidence(surface(scope_id="S1", field="field", value_types=("type.float",),
                                 capabilities=("filter", "hop", "project")),
                         surface(field="field", value_types=("type.float",)), question="Which match City?")
    assert authorize(_action(op="==", value="City", value_type="entity_reference"), elsewhere).reason == "datatype_operator_incompatible"


@pytest.mark.parametrize("requested", ["", "type.float"])
def test_mixed_predicate_retains_existing_literal_comparison_without_guessing_resource(requested):
    frontier = _frontier("type.float", capabilities=("filter", "hop", "order", "project"), value="2")
    assert authorize(_action(op=">", value="2", value_type=requested), frontier).allowed
    assert authorize(_action(name="OrderBy", op="ASC"), frontier).allowed
    # Without an explicit type, a nonnumeric label is not silently turned
    # into a resource comparison merely to make a gold constant usable.
    ambiguous = _frontier("type.float", capabilities=("filter", "hop", "project"), value="City")
    assert not authorize(_action(op="==", value="City"), ambiguous).allowed


def test_missing_capability_or_other_scope_does_not_disclose_datatypes():
    frontier = evidence(surface(scope_id="S1", field="field", value_types=("entity_reference",)),
                        surface(field="other", value_types=("float",)))
    assert authorize(_action(), frontier).reason == "setop_attr_not_visible"
    frontier = _frontier("entity_reference", capabilities=("project",))
    assert authorize(_action(), frontier).reason == "setop_attr_not_visible"


def test_fact_projection_without_comparison_does_not_need_a_literal_datatype():
    action = {"name": "MatchFact", "args": {"from_set": "S0", "scope": "attribute", "key": "field"}}
    assert authorize(action, _frontier()).allowed


def test_unknown_schema_names_are_not_numeric_substring_matches():
    assert public_datatype_family("paint") == ""
    assert public_datatype_family("http://example.org/datatype/printer") == ""


def test_text_ordering_is_backed_by_existing_backend_semantics_without_initialization():
    from tot.agent.fb_graph_funcs import _op_compare
    from tot.agent.kqapro_graph_funcs import KQAProGraphFuncs

    assert _op_compare("Alpha", "<", "Beta")
    # This value comparator has no instance state and performs no I/O.
    assert KQAProGraphFuncs._compare_values(None, {"type": "string", "value": "Alpha"},
                                          {"type": "string", "value": "Beta"}, "<")
