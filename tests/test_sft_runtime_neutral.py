from types import SimpleNamespace

import pytest

from tot.agent.GraphAgent import GraphAgent
from tot.sft.generate_freebase_plan_sft import PlanRollout


def _rollout(monkeypatch, **overrides):
    monkeypatch.setenv("PLAN_THOUGHT_MODE", "runtime_neutral")
    agent = GraphAgent.__new__(GraphAgent)
    agent.thought_mode = "neutral"
    agent.thought_include_nonce = False
    agent.thought_placeholder = "Use only the visible evidence"
    agent._last_thought = agent.thought_placeholder
    agent.question_only_inputs = True
    agent.runtime_starting_points = {"anchors": [], "classes": [], "entities": []}
    agent.entity_hint = {}
    agent.oracle_plan_runtime = False
    agent.plan_linear = agent.oracle_plan_linear = []
    agent.current_prompt = lambda: "visible prompt"
    for key, value in overrides.items():
        setattr(agent, key, value)
    env = SimpleNamespace(agent=agent, obs="visible prompt", done=False, info={"phase": "thought"})
    return PlanRollout(env, "question", "test", answer="hidden answer")


def test_runtime_thought_uses_shared_owner_and_normal_step(monkeypatch):
    rollout = _rollout(monkeypatch)
    calls = []
    rollout.env.step = lambda response: (calls.append(response) or "next", 0, False, {"phase": "action"})
    thought = rollout._runtime_thought("Reveal hidden answer before Finish.")
    assert thought == "Thought: " + rollout.agent._neutral_thought_text()
    assert "hidden answer" not in thought
    assert rollout._enter_action_phase(thought) == ("next", {"phase": "action"}, False)
    assert calls == [None]  # No sanitizer or LLM-generated Thought branch.


@pytest.mark.parametrize("overrides", [
    {"thought_mode": "model"}, {"thought_include_nonce": True}, {"oracle_plan_runtime": True},
])
def test_runtime_neutral_rejects_incompatible_configuration(monkeypatch, overrides):
    with pytest.raises(ValueError, match="requires_online_fixed_neutral"):
        _rollout(monkeypatch, **overrides)


@pytest.mark.parametrize("field,value,error", [
    ("_last_thought", "Use the hidden plan", "action_thought_mismatch"),
    ("plan_linear", [{"kind": "retrieve"}], "runtime_plan_present"),
    ("entity_hint", {"hidden": "m.hidden"}, "non_public_starting_points"),
    ("runtime_starting_points", {"anchors": [{"id": "m.hidden"}]}, "non_public_starting_points"),
])
def test_receipt_rejects_input_leaks(monkeypatch, field, value, error):
    rollout = _rollout(monkeypatch, **{field: value})
    with pytest.raises(ValueError, match=error):
        rollout._runtime_input_receipt("visible prompt", phase="action")


def test_receipt_checks_exact_runtime_prompt(monkeypatch):
    rollout = _rollout(monkeypatch)
    receipt = rollout._runtime_input_receipt("visible prompt", phase="action")
    assert receipt["question_only_inputs"]
    assert len(receipt["prompt_sha256"]) == 64
    with pytest.raises(ValueError, match="prompt_mismatch"):
        rollout._runtime_input_receipt("visible prompt plus a teacher hint", phase="action")


def test_legacy_thought_remains_explicit(monkeypatch):
    rollout = _rollout(monkeypatch)
    rollout._thought_mode = "recap_neutral"
    assert rollout._runtime_thought("Past observation. Continue.") == "Past observation. Continue."
    assert rollout._runtime_input_receipt("legacy input", phase="action") is None


def test_inference_overflow_can_fail_without_losing_public_evidence(monkeypatch):
    from tot.chat_hf_wrapper import ChatHFWrapper
    wrapper = SimpleNamespace(max_len=20000, _model_ctx_len=lambda _: 32768)
    monkeypatch.setenv("TOT_CLIP_PROMPT_TOKENS", "20000")
    monkeypatch.setenv("TOT_PROMPT_OVERFLOW", "error")
    ids = SimpleNamespace(shape=(1, 19900))
    with pytest.raises(RuntimeError, match="clipping disabled"):
        ChatHFWrapper._clip_input_ids(wrapper, ids, None, guard_tokens=512)
    short = SimpleNamespace(shape=(1, 1000))
    assert ChatHFWrapper._clip_input_ids(wrapper, short, None, guard_tokens=512) is short


def test_synthesis_default_is_fixed_runtime_thought(monkeypatch):
    rollout = _rollout(monkeypatch)
    monkeypatch.delenv("PLAN_THOUGHT_MODE")
    default = PlanRollout(rollout.env, "question", "test", answer="hidden")
    assert default._thought_mode == "runtime_neutral"
    assert default._runtime_thought("hidden") == "Thought: " + default.agent._neutral_thought_text()


def test_scripted_synthesis_has_no_model_context_limit(monkeypatch):
    from tot.sft.generate_freebase_plan_sft import ConstantLLM
    rollout = _rollout(monkeypatch)
    rollout.agent.llm = ConstantLLM()
    huge = "public result " * 200000
    assert rollout._prompt_budget_info(huge) == (None, None)
    rollout.agent._enforce_prebuild_prompt_budget(huge, where="test")
