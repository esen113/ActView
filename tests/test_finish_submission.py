"""Terminal submission and offline supervision have different responsibilities."""
import copy

import pytest

from tests.test_linear_history_window import _linear, _expand
from tests.step_fixtures import step_agent, _run
from tests.test_schema_graphagent_v2 import agent_state
from tot.protocol.authorization import authorize
from tot.protocol.evidence import attest_evidence_frontier
from tot.sft.validation_certificate import _action_audit


@pytest.mark.parametrize("policy", ["linear_window_v1", "linear_window_v2"])
def test_finish_ends_real_loop_after_compression_and_tool_error(step_agent, policy):
    agent = _linear(step_agent, policy=policy)
    assert _run(agent, _expand("field.metrics")).err_code is None
    for _ in range(3):
        assert _run(agent, _expand("not.a.category")).err_code
    action = {"name": "Finish", "args": {"final answer": "A model's own answer"}}
    frontier = agent.evidence_frontier()
    assert not authorize(action, frontier).allowed
    state = copy.deepcopy(agent._current.state)
    # No backend read, label lookup, value cache or GT may be needed to Finish.
    agent.gfunc = None
    result = _run(agent, action)
    assert result.done and result.answer == action["args"]["final answer"]
    assert result.err_code is None
    assert agent._current.state["sets_meta"] == state["sets_meta"]
    assert agent._current.state["schema_navigation"] == state["schema_navigation"]
    assert "answer_values" not in frontier.to_dict()


@pytest.mark.parametrize("answer, admitted", [("Alice", True), ("Unobserved", False), ([], False)])
def test_offline_admission_independently_rechecks_a_runtime_finish(answer, admitted):
    from tests.test_validation_certificate import _frontier
    frontier = _frontier()
    action = {"name": "Finish", "args": {"final answer": answer}}
    submission = authorize(action, frontier, require_answer_evidence=False)
    assert submission.allowed
    provenance = {**submission.to_dict(), "grounding_action": action,
                  "frontier": frontier.to_dict(include_sources=False),
                  "frontier_digest": frontier.digest}
    result = _action_audit([{
        "phase": "action", "step_index": 1, "question": frontier.question,
        "action_json": action, "execution_contract": "online",
        "meta": {"authorization": {"valid": True}, "grounding_provenance": provenance,
                 "evidence_attestation": attest_evidence_frontier(frontier)},
    }])
    assert bool(result["independent_authorization_failure_steps"]) is not admitted
    assert bool(result["grounding_contract_failure_steps"]) is not admitted


def test_finish_validation_is_not_blocked_by_large_set_browsing_gate(step_agent):
    agent = step_agent
    agent._last_large_set_gate = lambda _state: ("S0", {}, "pending_bucket_select")
    action = {"name": "Finish", "args": {"final answer": "Proposed answer"}}
    assert agent.authorize_action(action, agent._current.state) == (True, "")
    assert _run(agent, action).done
