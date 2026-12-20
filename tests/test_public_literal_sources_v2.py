"""Missing provenance cannot invent question-only authority or any new proof."""
import pytest

from tests.test_plan_action_intents_v2 import _filter, _view, _frontier
from tot.planner.plan_actions import plan_action_adapter
from tot.protocol.authorization import authorize
from tot.protocol.grounding import grounding_planner
from tot.protocol.intents import (PublicLiteral, QuestionLiteral, ObservationLiteral,
                                  ClassReference, FilterIntent, UnsupportedGoldOnly)


@pytest.mark.parametrize("question,observed,allowed", [
    ("Which heights exceed 10?", None, True),
    ("Which height is larger?", [10], True),
    ("Which height is larger?", [11], False),
    ("Which height is larger?", None, False),
])
def test_unspecified_source_uses_only_existing_public_authority(question, observed, allowed):
    result = plan_action_adapter.materialize(_filter(), _view())
    frontier = _frontier(question=question, observed=observed)
    assert result.semantic_intent.value_source == PublicLiteral(10)
    assert "value_source" not in result.wire_action["args"]
    direct = authorize(result.wire_action, frontier)
    transition = grounding_planner.plan(result.wire_action, frontier, semantic_intent=result.semantic_intent)
    assert direct.allowed is allowed
    assert transition.ready is allowed
    if allowed:
        assert not transition.prerequisites
    else:
        assert transition.next_action == {"name": "NodeFeature", "args": {"from_set": "S0", "attr": "field.height"}}
        # A prerequisite is a request for evidence, never permission for Filter.
        assert not direct.allowed
    restored = FilterIntent.from_dict(result.semantic_intent.to_dict())
    replay = grounding_planner.plan(result.wire_action, frontier, semantic_intent=restored)
    assert replay.to_dict() == transition.to_dict()


@pytest.mark.parametrize("source,reason", [
    (QuestionLiteral(10), "question_literal_not_visible"),
    (ObservationLiteral(10, scope_kind="set", scope_id="P0", field="field.height"), "observation_literal_source_not_visible"),
    (UnsupportedGoldOnly(10), "unsupported_gold_only_value"),
])
def test_explicit_source_remains_strict_even_if_value_visible_elsewhere(source, reason):
    result = plan_action_adapter.materialize(_filter(value_source=source.to_dict()), _view())
    frontier = _frontier(question="Which height is larger?", observed=[10])
    assert authorize(result.wire_action, frontier).allowed
    transition = grounding_planner.plan(result.wire_action, frontier, semantic_intent=result.semantic_intent)
    assert not transition.ready and transition.reason == reason
    assert not transition.prerequisites


def test_explicit_matching_observation_remains_scoped():
    result = plan_action_adapter.materialize(_filter(value_source=ObservationLiteral(
        10, scope_kind="set", scope_id="P1", field="field.height").to_dict()), _view())
    frontier = _frontier(question="Which height is larger?", observed=[10])
    assert grounding_planner.plan(result.wire_action, frontier, semantic_intent=result.semantic_intent).ready


def test_implicit_typed_action_uses_same_owner():
    result = plan_action_adapter.materialize({"kind": "matchfact", "matchfact": {
        "from_set": "P0", "scope": "attribute", "key": "field.height", "op": ">", "value": 10, "output": "head",
    }}, _view())
    assert result.semantic_intent.value_source == PublicLiteral(10)
    frontier = _frontier(question="Which height is larger?", observed=[10])
    assert authorize(result.wire_action, frontier).allowed
    assert grounding_planner.plan(result.wire_action, frontier, semantic_intent=result.semantic_intent).ready


def test_explicit_class_reference_is_not_generalized():
    result = plan_action_adapter.materialize(_filter("human", attr="pred:instance_of", op="=="), _view())
    assert result.semantic_intent.value_source == ClassReference("human")


def test_origin_annotation_cannot_change_value_or_create_evidence():
    result = plan_action_adapter.materialize(_filter(value_source=PublicLiteral(11).to_dict()), _view())
    transition = grounding_planner.plan(result.wire_action, _frontier(), semantic_intent=result.semantic_intent)
    assert transition.reason == "public_literal_value_mismatch"
    assert not transition.ready and not transition.prerequisites


def test_missing_field_still_cannot_execute():
    result = plan_action_adapter.materialize(_filter(), _view())
    frontier = _frontier(observed=[10])
    frontier.fields = {}
    frontier.schema_frontiers = {}
    assert not authorize(result.wire_action, frontier).allowed
    assert not grounding_planner.plan(result.wire_action, frontier, semantic_intent=result.semantic_intent).ready
