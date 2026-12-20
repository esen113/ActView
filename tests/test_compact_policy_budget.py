from dataclasses import replace
from types import SimpleNamespace

import pytest

from tot.agent.GraphAgent import GraphAgent
from tot.protocol.dataset_identity import DatasetIdentityGuard, with_schema_dataset_identity
from tot.protocol.profiles import profile_registry
from tot.protocol.prompt_contract import ObservationPresentationPolicy, PromptContractRenderer


@pytest.mark.parametrize("benchmark", ["cwq", "webqsp", "grailqa", "kqapro"])
def test_accepted_default_matches_explicit_compact_and_allows_legacy(monkeypatch, benchmark):
    monkeypatch.delenv("TOT_OBSERVATION_STYLE", raising=False)
    profile = profile_registry.resolve(benchmark)
    automatic = ObservationPresentationPolicy.resolve(profile)
    explicit = ObservationPresentationPolicy.resolve(profile, requested="compact_v1")
    assert automatic.requested == "auto"
    assert automatic.effective == "compact_v1"
    assert automatic.to_dict()["digest"] == explicit.to_dict()["digest"]
    renderer = PromptContractRenderer()
    source = renderer.render_schema_disclosure_help()
    assert renderer.with_observation_style(source, automatic, profile=profile) == renderer.with_observation_style(
        source, explicit, profile=profile)
    monkeypatch.setenv("TOT_OBSERVATION_STYLE", "legacy")
    legacy = ObservationPresentationPolicy.resolve(profile)
    assert legacy.effective == "legacy"
    assert renderer.with_observation_style(source, legacy, profile=profile) == source
    assert automatic.restore(legacy.to_dict()).effective == "legacy"
    assert automatic.restore(None).effective == "legacy"


@pytest.mark.parametrize("benchmark", ["lcquad2", None])
def test_default_keeps_schema_v1_and_unknown_profiles_legacy(monkeypatch, benchmark):
    monkeypatch.delenv("TOT_OBSERVATION_STYLE", raising=False)
    profile = profile_registry.resolve(benchmark) if benchmark else None
    assert ObservationPresentationPolicy.resolve(profile).effective == "legacy"
    with pytest.raises(ValueError, match="observation_style_unsupported"):
        ObservationPresentationPolicy.resolve(profile, requested="compact_v1")


def test_pinned_policy_resume_and_old_unmarked_episode():
    policy = ObservationPresentationPolicy.resolve(profile_registry.resolve("cwq"), requested="compact_v1")
    assert policy.restore(policy.to_dict()) == policy
    with pytest.raises(ValueError, match="resume_style_mismatch"):
        policy.restore(None)
    assert replace(policy, requested="auto").restore(None).effective == "legacy"
    with pytest.raises(ValueError, match="resume_settings_mismatch"):
        replace(policy, member_max_chars=300).restore(policy.to_dict())
    assert replace(policy, requested="auto").to_dict()["digest"] == policy.to_dict()["digest"]
    with pytest.raises(ValueError, match="observation_style_unsupported"):
        policy.assert_supported(profile_registry.resolve("lcquad2"))


def test_converted_rows_preserve_policy_and_reject_mixed_display():
    policy = ObservationPresentationPolicy(requested="compact_v1", effective="compact_v1")
    source = {"schema_disclosure_protocol": "tot.schema_disclosure.v2", "provider_id": "test",
              "taxonomy_digest": "taxonomy", "observation_presentation": policy.to_dict()}
    row = with_schema_dataset_identity(source, {"conversations": []})
    assert row["dataset_identity"]["observation_presentation"] == policy.to_dict()
    guard = DatasetIdentityGuard()
    guard.observe(row)
    guard.observe(with_schema_dataset_identity(
        {**source, "observation_presentation": replace(policy, requested="auto").to_dict()}, {}))
    with pytest.raises(ValueError, match="dataset_observation_presentation_mismatch"):
        guard.observe({k: v for k, v in source.items() if k != "observation_presentation"})


def test_final_template_budget_follows_observation_rewrite():
    agent = GraphAgent.__new__(GraphAgent)
    seen = []
    agent.llm = SimpleNamespace(measure_prompt_tokens=lambda text: seen.append(text) or len(text))
    agent._prompt_budget_thresholds = lambda: (20000, 17872, 4)
    agent._rewrite_observations = lambda _: "final public state"
    original = "duplicated menu" * 20000
    assert agent._finalize_decision_prompt(original, "action") == "final public state"
    assert seen == ["final public state"]
    agent._rewrite_observations = lambda _: "x" * 17873
    with pytest.raises(RuntimeError, match="template tokens 17873 > 17872"):
        agent._finalize_decision_prompt(original, "thought")


def test_character_density_cannot_reject_token_fitting_state():
    agent = GraphAgent.__new__(GraphAgent)
    agent.llm = SimpleNamespace(measure_prompt_tokens=lambda text: 16380)
    agent._prompt_budget_thresholds = lambda: (20000, 17872, 4)
    agent._enforce_prebuild_prompt_budget("a" * 200000, where="test")
    agent.llm.context_unlimited = True
    agent.llm.measure_prompt_tokens = lambda text: pytest.fail("unlimited synthesis cannot reject length")
    agent._enforce_prebuild_prompt_budget("a" * 200000, where="test")
