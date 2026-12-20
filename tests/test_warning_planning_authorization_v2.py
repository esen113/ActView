"""Keep failure diagnosis without inventing an executed-action permission."""
import copy

import pytest

from tests.test_plan_action_intents_v2 import _filter, _view, _frontier
from tot.planner.plan_actions import plan_action_adapter
from tot.protocol.intents import QuestionLiteral
from tot.protocol.grounding import grounding_planner
from tot.protocol.schema_transitions import build_schema_transition, complete_schema_transition


@pytest.mark.parametrize("observed,publicly_authorized", [(None, False), ([10], True)])
def test_source_failure_records_whether_public_authorization_already_passed(observed, publicly_authorized):
    result = plan_action_adapter.materialize(_filter(value_source=QuestionLiteral(10).to_dict()), _view())
    frontier = _frontier(question="Which height is larger?", observed=observed)
    plan = grounding_planner.plan(result.wire_action, frontier, semantic_intent=result.semantic_intent)
    assert plan.status == "unresolved" and plan.reason == "question_literal_not_visible"
    envelope = build_schema_transition(plan, semantic_step_id="filter", frontier_before=frontier)
    assert envelope["action"] is None and envelope["authorization"] is None
    assert envelope["planning_authorization"] == plan.authorization.to_dict()
    assert envelope["planning_authorization"]["allowed"] is publicly_authorized
    final = complete_schema_transition(envelope, success=False, error_code=plan.reason)
    assert final["planning_authorization"] == envelope["planning_authorization"]
    assert final["authorization"] is None and final["success"] is False
    # The diagnostic is owned JSON, not an alias into the plan object.
    envelope["planning_authorization"]["requirements"].clear()
    assert plan.authorization.requirements
    damaged = copy.deepcopy(final)
    damaged["planning_authorization"]["allowed"] = not publicly_authorized
    with pytest.raises(ValueError, match="digest_mismatch"):
        complete_schema_transition(damaged)


def test_ready_transition_gets_no_extra_payload():
    result = plan_action_adapter.materialize(_filter(), _view())
    frontier = _frontier()
    plan = grounding_planner.plan(result.wire_action, frontier, semantic_intent=result.semantic_intent)
    assert plan.ready
    envelope = build_schema_transition(plan, semantic_step_id="filter", frontier_before=frontier)
    assert "planning_authorization" not in envelope
    assert envelope["authorization"] is None


def test_explicit_execution_receipt_is_not_overwritten_by_planning_receipt():
    result = plan_action_adapter.materialize(_filter(value_source=QuestionLiteral(10).to_dict()), _view())
    frontier = _frontier(question="Which height is larger?", observed=[10])
    plan = grounding_planner.plan(result.wire_action, frontier, semantic_intent=result.semantic_intent)
    envelope = build_schema_transition(plan, semantic_step_id="filter", frontier_before=frontier)
    execution = {"allowed": False, "reason": "separate_runtime_rejection"}
    final = complete_schema_transition(envelope, success=False, error_code="separate_runtime_rejection", authorization=execution)
    assert final["authorization"] == execution
    assert final["planning_authorization"]["allowed"] is True
