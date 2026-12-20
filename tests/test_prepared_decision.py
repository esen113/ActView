"""Repeated readers share one decision; real execution invalidates it."""
from tests.test_linear_history_window import _linear, _expand
from tests.step_fixtures import step_agent, _run
from tests.test_schema_graphagent_v2 import agent_state


def test_decision_reads_reuse_render_and_phase_changes_invalidate(step_agent, monkeypatch):
    agent = _linear(step_agent, policy="linear_window_v2")
    original, calls = agent._prompt, []
    def prompt(*args, **kwargs):
        calls.append(args[1])
        return original(*args, **kwargs)
    monkeypatch.setattr(agent, "_prompt", prompt)
    state = agent.current_prompt()
    assert agent.current_prompt() == state and calls == ["action"]
    outcome = _run(agent, _expand("field.metrics"))
    assert outcome.err_code is None and agent.current_prompt() != state
    count = len(calls)
    assert agent.current_prompt() == outcome.prompt
    assert len(calls) == count
    agent.step_with_response(None)
    assert agent.current_phase() == "action"
    count = len(calls)
    assert agent.current_prompt() == agent.current_prompt()
    assert len(calls) == count


def test_custom_step_callback_invalidates_prepared_input(step_agent):
    agent = _linear(step_agent)
    def callback(outcome):
        agent._current.state["callback_edit"] = True
    agent.on_step = callback
    _run(agent, _expand("field.metrics"))
    assert agent._prepared_decision is None


def test_budget_change_cannot_hit_a_prepared_input(step_agent, monkeypatch):
    import pytest
    from types import SimpleNamespace
    agent = _linear(step_agent)
    agent.llm = SimpleNamespace(max_len=10000, max_new_tokens=0,
                                measure_prompt_tokens=lambda text: 500)
    original = agent._prompt
    def checked(*args, **kwargs):
        text = original(*args, **kwargs)
        agent._enforce_prebuild_prompt_budget(text, where="fixture")
        return text
    agent._prompt = checked
    agent.current_prompt()
    monkeypatch.setenv("TOT_CLIP_PROMPT_TOKENS", "499")
    with pytest.raises(RuntimeError, match="prompt too long"):
        agent.current_prompt()
