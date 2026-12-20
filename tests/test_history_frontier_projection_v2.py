"""The actual StageManager prompt and public authority share one selection."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

from tests.test_schema_graphagent_v2 import agent_state, _publish_set
from tot.agent.search_node import SearchNode
from tot.agent.stage_manager import StageInfo, StageManager
from tot.protocol.answers import answer_contract
from tot.protocol.evidence import ObservationRecord
from tot.agent.GraphAgent import authorize_visible_action


ANSWER = "saffron-evidence"


def _prepare_history(agent, state):
    agent._phase = "action"
    agent._last_thought = ""
    agent._compressed_map = {}
    agent._step_delta = {}
    agent.llm = SimpleNamespace(enc=None, max_len=100_000)
    agent.best_path_hint = None
    agent.entity_hint = None
    agent.detector = None
    agent.stage_budget = 9
    agent.context_compress_window = 0
    agent.context_compress_trigger = 0
    agent.strip_deprecated_phase_blocks = False
    agent.set_registry_all_in_prompt = False
    # Only unrelated fixed action-help boilerplate is shortened. The renderer,
    # StageManager, compression, record projection and answer contract are real.
    agent._build_fixed_head = lambda phase: "Question: " + agent.question + "\n{{PHASE_TAIL}}"
    agent._compose_phase_tail = lambda phase: "System: choose a public action."
    root = SearchNode(copy.deepcopy(state), "", 0)
    agent.root = root
    agent._current = root
    agent.stage_mgr = StageManager(agent)
    agent.stage_mgr._ctx_limit = 100_000
    agent.stage_mgr._avg_chars_per_tok = 1.0
    agent.stage_mgr.stack = [StageInfo(
        k=0, milestone=None, static_backbone="", dynamic_log="", ventry_node=root,
        active_branches=[root],
    )]
    return root


def _attach_record(agent, state, record, *, make_current=True):
    step = record["step_idx"]
    delta = "Action: " + record["action_json"] + "\nObservation: " + record["text"]
    node = SearchNode(state, delta, agent._current.depth + 1, agent._current, step_no=step)
    agent._current.children.append(node)
    agent._step_delta[step] = delta
    agent._obs_by_step[step] = record["text"]
    agent._step_no = step
    if make_current:
        agent._current = node
        agent.stage_mgr.stack[-1].active_branches = [node]
        agent.stage_mgr.stack[-1].dynamic_log = node.scratchpad
    return node


def _feature_record(agent, *, step=1):
    read = {"status": "complete", "complete": True,
            "values": [{"value": ANSWER, "datatype": "string"}]}
    record = ObservationRecord(
        step_idx=step, observation_id=f"O{step}",
        action_json=json.dumps({"name": "NodeFeature", "args": {"from_set": "S0", "attr": "field.f0"}}),
        text="NodeFeature results: " + json.dumps(read),
        shown_sets={"S0": {"feature_reads": {"field.f0": read}}},
        visible_set_ids=["S0"],
    ).to_dict()
    agent._obs_entries.append(record)
    return record


def _add_pinned_schema(agent, state, *, step=2):
    state["last_set_id"] = "S1"
    _publish_set(agent, state, "S1", step)
    record = agent._obs_entries[-1]
    record["action_json"] = json.dumps({"name": "RetrieveNode", "args": {"keyword": "anchor"}})
    node = _attach_record(agent, state, record)
    agent._pinned_steps = {step: {"reason": "schema"}}
    agent._pinned_order = [step]
    return node


def test_final_prompt_budget_hidden_receipt_cannot_authorize_finish(agent_state):
    agent, state = agent_state
    _prepare_history(agent, state)
    receipt = _feature_record(agent)
    _attach_record(agent, state, receipt)
    pinned = _add_pinned_schema(agent, state)
    agent.stage_mgr._ctx_limit = len(pinned.delta) + 8

    prompt = agent.current_prompt()
    assert ANSWER not in prompt
    assert "field.metrics" in prompt
    assert receipt["compressed"] is False  # Clipping is not history mutation.
    frontier = agent.evidence_frontier(st=state)
    assert frontier.resolve_feature_read("set:S0", "field.f0") is None
    assert not answer_contract.authorize(ANSWER, frontier).allowed
    assert "S0" not in frontier.sets  # State alone is not a displayed registry.
    assert "S1" in frontier.sets


def test_visible_receipt_allows_finish_and_budget_changes_do_not_cache_authority(agent_state):
    agent, state = agent_state
    _prepare_history(agent, state)
    _attach_record(agent, state, _feature_record(agent))
    pinned = _add_pinned_schema(agent, state)
    for budget, expected in ((100_000, True), (len(pinned.delta) + 8, False), (100_000, True)):
        agent.stage_mgr._ctx_limit = budget
        assert (ANSWER in agent.current_prompt()) is expected
        frontier = agent.evidence_frontier(st=state)
        assert answer_contract.authorize(ANSWER, frontier).allowed is expected


def test_no_pins_still_uses_whole_observation_selection(agent_state):
    agent, state = agent_state
    _prepare_history(agent, state)
    node = _attach_record(agent, state, _feature_record(agent))
    agent.stage_mgr._ctx_limit = len(node.delta) - 1
    assert ANSWER not in agent.current_prompt()
    assert not answer_contract.authorize(ANSWER, agent.evidence_frontier(st=state)).allowed
    agent.stage_mgr._ctx_limit = len(node.delta)
    assert ANSWER in agent.current_prompt()
    assert answer_contract.authorize(ANSWER, agent.evidence_frontier(st=state)).allowed


def test_thought_reusing_step_id_does_not_reveal_omitted_observation(agent_state):
    agent, state = agent_state
    _prepare_history(agent, state)
    _attach_record(agent, state, _feature_record(agent))
    agent._last_thought = "Review the current choices."
    agent.stage_mgr._ctx_limit = 80
    prompt = agent.current_prompt()
    assert agent._last_thought in prompt and ANSWER not in prompt
    assert not answer_contract.authorize(ANSWER, agent.evidence_frontier(st=state)).allowed


def test_structured_compression_after_render_still_removes_authority(agent_state):
    agent, state = agent_state
    _prepare_history(agent, state)
    _attach_record(agent, state, _feature_record(agent))
    _add_pinned_schema(agent, state)
    agent.context_compress_window = 1
    agent.context_compress_trigger = 1
    prompt = agent.current_prompt()
    assert "[Observation compressed id=c1]" in prompt and ANSWER not in prompt
    assert not answer_contract.authorize(ANSWER, agent.evidence_frontier(st=state)).allowed


def test_collapsed_entire_history_never_falls_back_to_raw_backbone(agent_state):
    agent, state = agent_state
    _prepare_history(agent, state)
    _attach_record(agent, state, _feature_record(agent))
    agent._collapsed_expand_steps = {1}
    assert ANSWER not in agent.current_prompt()
    assert not answer_contract.authorize(ANSWER, agent.evidence_frontier(st=state)).allowed


def test_encoder_budget_uses_tokens_not_character_multiplier(agent_state):
    agent, state = agent_state
    _prepare_history(agent, state)
    node = _attach_record(agent, state, _feature_record(agent))
    agent.llm.enc = SimpleNamespace(encode=list, decode="".join)
    agent.stage_mgr._avg_chars_per_tok = 4.0
    agent.stage_mgr._ctx_limit = len(node.delta) - 1
    assert ANSWER not in agent.current_prompt()
    assert not answer_contract.authorize(ANSWER, agent.evidence_frontier(st=state)).allowed
    agent.stage_mgr._ctx_limit += 1
    assert ANSWER in agent.current_prompt()
    assert answer_contract.authorize(ANSWER, agent.evidence_frontier(st=state)).allowed


def test_hidden_schema_cannot_authorize_filter_even_if_set_registry_is_fixed(agent_state):
    agent, state = agent_state
    _prepare_history(agent, state)
    _publish_set(agent, state, "Ssmall", 1)
    record = agent._obs_entries[-1]
    record["action_json"] = json.dumps({"name": "RetrieveNode", "args": {"keyword": "anchor"}})
    node = _attach_record(agent, state, record)
    agent.set_registry_all_in_prompt = True
    action = {"name": "Filter", "args": {"from_set": "Ssmall", "attr": "field.f0", "op": ">", "value": 120}}
    agent._pinned_steps = {}
    agent.stage_mgr._ctx_limit = len(node.delta) - 1
    assert "type.int" not in agent.current_prompt()
    assert not authorize_visible_action(action, agent.evidence_frontier(st=state)).allowed
    agent.stage_mgr._ctx_limit += 1
    assert "type.int" in agent.current_prompt()
    assert authorize_visible_action(action, agent.evidence_frontier(st=state)).allowed


def test_mandatory_pins_exceeding_model_budget_fail_closed(agent_state):
    agent, state = agent_state
    _prepare_history(agent, state)
    _attach_record(agent, state, _feature_record(agent))
    agent._pinned_steps = {1: {"reason": "schema"}}
    agent.llm.max_len = 50
    agent.llm.measure_prompt_tokens = len
    agent.stage_mgr._ctx_limit = 50
    with pytest.raises(RuntimeError, match="prompt too long"):
        agent.current_prompt()
