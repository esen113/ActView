"""Small graph runtime fixture shared by forward execution checks."""
import copy
from types import SimpleNamespace

import pytest

from tests.test_schema_graphagent_v2 import agent_state, _publish_set
from tot.agent.search_node import SearchNode
from tot.agent.stage_manager import StageInfo
from tot.protocol.profiles import profile_registry


@pytest.fixture
def step_agent(agent_state, request):
    agent, state = agent_state
    from tot.runtime_starting_points import StartingPointPolicy
    agent.starting_point_policy = StartingPointPolicy()
    question = agent.question
    agent._init_state()
    agent.question = question
    agent.stage_budget = 50
    agent.analytics = None
    agent.oracle_plan_runtime = False
    agent.enforce_finish_only = False
    agent.allow_duplicate_thought = True
    agent.kg_backend = "freebase_sparql"
    agent.dataset_key = "cwq"
    options = getattr(request, "param", {})
    agent.category_reference_mode = options.get("category_reference_mode", "id")
    agent.dataset_key = options.get("benchmark", "cwq")
    agent.protocol_profile = profile_registry.resolve(agent.dataset_key)
    if options.get("style"):
        from tot.protocol.prompt_contract import ObservationPresentationPolicy
        agent.observation_presentation = ObservationPresentationPolicy(effective=options["style"])
    agent.thought_mode = "neutral"
    agent.thought_include_nonce = False
    agent.thought_placeholder = "I should decide the next action based on the current context."
    agent.args = SimpleNamespace()
    agent.context_compress_window = 0
    agent.context_compress_trigger = 0
    agent._log = lambda *_args, **_kwargs: None

    record = _publish_set(agent, state, "S0", 1)
    root = SearchNode(state, "", 0)
    node = SearchNode(state, "Observation: " + record["text"], 1, root, step_no=1)
    root.children.append(node)
    agent.root, agent._current = root, node
    stage = StageInfo(0, None, "", "", node, [node])
    stage.branch_budget[node] = agent.stage_budget
    agent.stage_mgr.stack = [stage]
    agent.stage_mgr._ctx_limit = 4096
    agent._phase = "action"
    agent._last_observation = record["text"]

    def prompt(_scratchpad, phase, _state, *, branch_point=None):
        # Only the static LLM template is replaced. Production history/pin
        # selection, public evidence and phase contract remain.
        contract = agent._compose_phase_tail(phase)
        history = agent._render_history_with_expand(branch_point or agent._current, 4096)
        return "Question: " + agent.question + "\n" + history + "\n" + contract

    agent._prompt = prompt
    return agent


def _action_phase(agent):
    if agent.current_phase() == "thought":
        agent.step_with_response("I will use the currently disclosed schema.")
    assert agent.current_phase() == "action"


def _run(agent, action):
    _action_phase(agent)
    return agent.step_with_response(copy.deepcopy(action))


def _step(field="field.f0"):
    return {"uid": "comparison", "kind": "filter", "filter": {
        "from_set": "S0", "attr": field, "op": ">", "value": 120,
    }}


def _expected(agent, step):
    _action_phase(agent)
    return agent.plan_next_transition(step, agent._current.state).next_action, {"prompt_text": agent.current_prompt()}
