"""The public GraphAgent loop, immutable window and public authority together."""
import copy
import json

import pytest

from tests.step_fixtures import step_agent, _run
from tests.test_schema_graphagent_v2 import agent_state
from tot.runtime_contract import HistoryPolicy, resolve_history_policy
from tot.protocol.evidence import ObservationRecord
from tot.protocol.prompt_contract import ObservationPresentationPolicy


def _linear(agent, window=2, policy="linear_window_v1"):
    agent.observation_presentation = ObservationPresentationPolicy(effective="compact_v1")
    agent.history_policy = HistoryPolicy(policy, window)
    agent.context_compress_window = window
    agent.context_compress_trigger = 0
    agent.set_registry_all_in_prompt = True
    node = agent._current
    node.last_action = {"name": "RetrieveNode", "args": {"keyword": "entity.a"}}
    agent._obs_entries[-1]["action_json"] = json.dumps(node.last_action)
    agent._record_public_observation(node)
    return agent


def _expand(category):
    return {"name": "Expand", "args": {"from_set": "S0", "category_ids": [category]}}


def test_v2_readonly_summary_uses_public_completeness_not_hidden_empty_members():
    from tot.agent.history import HistoryRecord
    record = HistoryRecord(1, None, {"typed_results": [{"display_id": "S2", "kind": "entity_set",
        "size_exact": False, "exact_size": 0, "private_key": "private_handle"}]}, None)
    assert "size=unknown" in record.summary()
    assert "private_handle" not in record.summary()


@pytest.mark.parametrize("window", [1, 2, 3])
def test_window_counts_real_failures_and_atomic_expand_and_ignores_pins(step_agent, window):
    agent = _linear(step_agent, window)
    assert _run(agent, _expand("field.metrics")).err_code is None
    steps = [
        {"from_set": "S0", "category_ids": ["relation.people"]},
        {"from_set": "S0", "category_ids": ["relation.places"]},
    ] if window > 1 else [{"from_set": "S0", "category_ids": ["field.metrics.p02"]}]
    assert _run(agent, {"name": "ExpandSeq", "args": {"steps": steps}}).err_code is None
    _run(agent, _expand("not.public"))
    view = agent._history_view(agent._current)
    assert len(view.path) == 4
    agent._pinned_steps = {1: {}, 2: {}, 3: {}, 4: {}}
    rendered, steps = agent._select_history_with_expand(agent._current, 1)
    assert steps == {entry["step_idx"] for entry in view.entries}
    assert len(view.entries) == window
    for entry in view.entries:
        assert entry["text"] in rendered


def test_hidden_receipt_is_not_authority_and_old_set_handles_remain(step_agent):
    agent = _linear(step_agent)
    assert _run(agent, _expand("field.metrics")).err_code is None
    before = copy.deepcopy(agent._history_view(agent._current).path[1].entry)
    assert _run(agent, _expand("relation.people")).err_code is None
    frontier = agent.evidence_frontier()
    assert "field.f0" in frontier.schema_frontiers["entity_set:S0"]["visible_entry_ids"]
    _run(agent, _expand("not.public"))
    frontier = agent.evidence_frontier()
    assert "S0" in frontier.sets
    assert "field.f0" not in frontier.schema_frontiers["entity_set:S0"]["visible_entry_ids"]
    assert agent._history_view(agent._current).path[1].entry == before
    with pytest.raises(TypeError, match="immutable"):
        agent._history_view(agent._current).path[1].entry["text"] = "rewrite"


def test_linear_policy_rejects_zero_window():
    with pytest.raises(ValueError, match="invalid_window"):
        resolve_history_policy("linear_window_v1", window=0)


@pytest.mark.parametrize("name", ["Union", "Intersect", "Diff"])
def test_old_handles_authorize_set_operations_without_old_schema(step_agent, name):
    from tot.agent.GraphAgent import authorize_visible_action
    agent = _linear(step_agent)
    for _ in range(3):
        _run(agent, _expand("not.public"))
    frontier = agent.evidence_frontier()
    assert not frontier.schema_frontiers
    args = {"sets": ["S0", "S1"]}
    decision = authorize_visible_action({"name": name, "args": args}, frontier, profile=agent.protocol_profile)
    assert decision.allowed, decision.to_dict()


def test_runtime_configuration_v1_is_legacy_even_under_strict_environment(monkeypatch):
    from types import SimpleNamespace
    from tot.runtime_contract import capture_runtime_configuration, source_runtime_environment, _configuration_digest
    source = capture_runtime_configuration(SimpleNamespace(context_compress_window=0))
    source["version"] = "public_runtime_configuration_v1"
    source.pop("history_policy")
    source["environment"].pop("TOT_HISTORY_POLICY")
    source["environment"].pop("TOT_RESOURCE_REFERENCE_MODE")
    source["environment"].pop("TOT_CATEGORY_REFERENCE_MODE")
    source["environment"].pop("TOT_STARTING_POINT_POLICY")
    source.pop("digest")
    source["digest"] = _configuration_digest(source)
    monkeypatch.setenv("TOT_HISTORY_POLICY", "linear_window_v1")
    monkeypatch.setenv("CONTEXT_COMPRESS_WINDOW", "2")
    with source_runtime_environment(source):
        assert resolve_history_policy().name == "legacy"
    assert resolve_history_policy().linear


def test_identity_completeness_can_project_immutable_history_receipts():
    from tot.protocol.identity import disclosed_identity_candidates
    from tot.utils.immutable_json import freeze_json
    source = freeze_json([{"public_id": "entity.a", "label": "A", "canonical_name_count": 1}])
    result = disclosed_identity_candidates(source)
    assert result[0]["name_lookup_complete"] is True
    assert "name_lookup_complete" not in source[0]


def test_history_identity_survives_manifest_and_chat_and_rejects_mixed_windows():
    from tot.protocol.dataset_identity import DatasetIdentityGuard, with_schema_dataset_identity
    from tot.runtime_contract import history_policy_from_record
    from tests.test_dataset_identity_v2 import _identity
    history = HistoryPolicy("linear_window_v1", 2).to_dict()
    source = {"schema_disclosure": {**_identity(), "history_policy": history}}
    converted = with_schema_dataset_identity(source, {"conversations": []})
    assert converted["history_policy"] == history
    guard = DatasetIdentityGuard()
    guard.observe(source)
    guard.observe(converted)
    with pytest.raises(ValueError, match="history_policy_mismatch"):
        guard.observe(_identity())
    with pytest.raises(ValueError, match="history_policy_mismatch"):
        guard.observe({**converted, "history_policy": HistoryPolicy("linear_window_v1", 3).to_dict()})
    with pytest.raises(ValueError, match="history_policy_mismatch"):
        history_policy_from_record({**converted, "metadata": {"history_policy": HistoryPolicy().to_dict()}})
    with pytest.raises(ValueError, match="history_policy_output_mismatch"):
        with_schema_dataset_identity(_identity(), converted)
