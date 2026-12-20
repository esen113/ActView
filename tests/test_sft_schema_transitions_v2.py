"""Clean SFT consumes the same next transition as a real GraphAgent."""

import copy
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.test_schema_graphagent_v2 import agent_state, _publish_set, _commit_observation
from tot.agent.search_node import SearchNode
from tot.protocol.intents import FeatureReference
from tot.protocol.results import projection_source_attestation
from tot.sft.generate_freebase_plan_sft import PlanRollout


def _rollout(agent, state, *, values=(125,), fail_action=""):
    def current_prompt():
        node = SearchNode(state, "", 0)
        for row in agent._obs_entries:
            delta = "Action: " + str(row.get("action_json") or "{}") + "\nObservation: " + str(row.get("raw") or row["text"])
            node = SearchNode(state, delta, node.depth + 1, node, step_no=row["step_idx"])
        agent._current = node
        history = agent._render_history_with_expand(node, 4096) or ""
        return agent._rewrite_observations("Question: " + agent.question + "\n" + history)
    agent.current_prompt = current_prompt
    agent._label_cache = {}
    agent._meta_noop_detection = False
    _publish_set(agent, state, "S0", 1)
    _publish_set(agent, state, "S1", 2)

    class Env:
        def __init__(self):
            self.obs = agent.current_prompt()
            self.info = {"phase": "action"}
            self.done = False
            self.actions = []

        def step(self, action):
            self.actions.append(copy.deepcopy(action))
            agent._step_no += 1
            agent._evidence_reset_for_step(agent._step_no)
            name, args = action["name"], action["args"]
            if name == fail_action:
                text = "Observation: explicit test execution failure"
                err = "test_execution_failed"
            elif name == "SetView":
                control = agent._validate_runtime_control(name, args, state)
                assert control is None, control
                text = agent._handle_set_view_action(action, state)[0]
                err = state.get("last_err_code")
            elif name in {"Expand", "ExpandSeq"}:
                handler = agent._handle_expand_action if name == "Expand" else agent._handle_expandseq_action
                text = handler(action, state)[0]
                err = state.get("last_err_code")
            elif name == "NodeFeature":
                args = (getattr(agent, "_last_action_grounding", {}).get("canonical_action") or action)["args"]
                attr, set_id = args["attr"], args["from_set"]
                receipt = {"status": "complete", "complete": True, "values": [
                    {"value": value, "datatype": "type.int"} for value in values
                ]}
                agent._evidence_record_set_feature(set_id, attr, values)
                agent._pending_step_evidence["shown_sets"][set_id]["feature_reads"] = {attr: receipt}
                state["__last_projection_source__"] = projection_source_attestation(action_name="NodeFeature", from_set=set_id, attr=attr)
                text = "NodeFeature results: " + set_id + "." + attr + " " + json.dumps(receipt)
                err = None
            elif name == "Filter":
                text, err = "Observation: filtered result", None
                self.done = True
                agent._post_action_relation_expand_compress(action, state)
            elif name == "Finish":
                text, err = "Observation: finished", None
                self.done = True
            else:
                raise AssertionError(f"Unexpected action: {action}")
            _commit_observation(agent, state, text, action)
            self.obs = agent.current_prompt()
            return self.obs, 0.0, self.done, {
                "err_code": err, "last_action_json": json.dumps(action),
                "last_observation": text, "meta": {},
            }

    rollout = PlanRollout.__new__(PlanRollout)
    rollout.agent, rollout.env = agent, Env()
    rollout.qid, rollout.question = "schema-transition-test", agent.question
    rollout.records, rollout.warning_events, rollout.expand_diag_events = [], [], []
    rollout.uid_to_set, rollout.plan_goals, rollout.sets, rollout.backend_exprs = {}, {}, {}, {}
    rollout.member_level_set_remap, rollout.plan_set_to_runtime, rollout.declared_plan_sets = {}, {}, set()
    rollout._thought_mode, rollout._history_summaries = "recap_neutral", []
    rollout._ensure_question_dir = lambda: None
    rollout._infer_plan_goal = lambda step: None
    rollout._describe_step_context = lambda: ""
    rollout._compose_recap_neutral_thought = lambda *args, **kwargs: "Thought: choose the next supported action."
    rollout._should_skip_for_prompt_size = lambda **kwargs: False
    return rollout


def _dynamic_step():
    return {"uid": "comparison", "kind": "filter", "produces": "PlanResult", "requires": ["S0", "S1"], "filter": {
        "from_set": "S0", "attr": "field.f0", "op": ">",
        "value_source": FeatureReference(from_set="S1", attr="field.f0").to_dict(),
    }}


def test_clean_sft_executes_disclosures_then_dynamic_filter_once(agent_state):
    agent, state = agent_state
    rollout = _rollout(agent, state)
    rollout.run([_dynamic_step()])
    names = [action["name"] for action in rollout.env.actions]
    assert names == ["Expand", "Expand", "NodeFeature", "Filter"]
    assert rollout.env.actions[-1]["args"]["value"] == 125
    records = [row for row in rollout.records if row["phase"] == "action"]
    assert [row["meta"]["transition_kind"] for row in records] == ["schema_disclosure", "schema_disclosure", "value_disclosure", "semantic_action"]
    assert all(row["meta"]["plan_uid"] == "comparison" for row in records)
    assert not rollout.warning_events
    assert "125" not in records[0]["state"] and "125" not in records[2]["state"]
    assert "125" in records[3]["state"]
    assert all(row["meta"]["grounding_provenance"]["allowed"] for row in records)


@pytest.mark.parametrize("values", [(), (125, 126)])
def test_clean_sft_does_not_retry_empty_or_ambiguous_reference(agent_state, values):
    agent, state = agent_state
    rollout = _rollout(agent, state, values=values)
    rollout.run([_dynamic_step()])
    names = [action["name"] for action in rollout.env.actions]
    assert names.count("NodeFeature") == 1
    assert "Filter" not in names
    assert rollout.warning_events[-1]["err_code"].startswith("grounding_transition_unresolved:feature_reference_value_")


def test_clean_sft_stops_on_failed_prerequisite_without_advancing(agent_state):
    agent, state = agent_state
    rollout = _rollout(agent, state, fail_action="Expand")
    rollout.run([_dynamic_step(), {"uid": "must-not-run", "kind": "filter", "filter": {"from_set": "S0", "attr": "field.f0", "op": ">", "value": 120}}])
    assert [action["name"] for action in rollout.env.actions] == ["Expand"]
    assert not rollout.plan_set_to_runtime


def test_clean_constant_filter_never_adds_nodefeature(agent_state):
    agent, state = agent_state
    rollout = _rollout(agent, state)
    _publish_set(agent, state, "Ssmall", 3)
    rollout.env.obs = agent.current_prompt()
    rollout.run([{"uid": "constant", "kind": "filter", "filter": {
        "from_set": "Ssmall", "attr": "field.f0", "op": ">", "value": 120,
    }}])
    assert [action["name"] for action in rollout.env.actions] == ["Filter"]
    assert not rollout.warning_events


@pytest.mark.parametrize("field", ["field.f0", "Measurement 0"])
@pytest.mark.parametrize("values,expected", [((125,), "125"), ((), [])])
def test_clean_final_projection_finish_uses_public_receipt_without_backend_reread(agent_state, field, values, expected):
    agent, state = agent_state
    taxonomy = agent.gfunc.taxonomy
    agent.gfunc.taxonomy = replace(taxonomy, entries=tuple(
        replace(entry, aliases=("Measurement 0",)) if entry.public_id == "field.f0" else entry
        for entry in taxonomy.entries
    ))
    rollout = _rollout(agent, state, values=values)
    _publish_set(agent, state, "Ssmall", 3)
    rollout.env.obs = agent.current_prompt()
    rollout._wrap_thought = lambda text: text
    def forbidden(*args, **kwargs):
        raise AssertionError("Finish must not re-read backend values")
    agent.gfunc.get_feature = forbidden
    rollout._node_feature_values = forbidden
    rollout.run([{"uid": "answer", "kind": "node_feature_scan", "produces": "Ans", "node_feature_scan": {"from_set": "Ssmall", "attr": field}}])
    assert [action["name"] for action in rollout.env.actions] == ["NodeFeature", "Finish"], json.dumps(rollout.warning_events)
    assert rollout.env.actions[-1]["args"]["final answer"] == expected
    assert not rollout.warning_events
