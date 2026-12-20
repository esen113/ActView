"""Retrieve-tree integration through real GraphAgent, Env, KG, and index owners.

Only model generation is scripted. Search, schema projection/navigation,
authorization, graph operations, use their production paths.
"""
from __future__ import annotations

import copy
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tot.agent.GraphAgent import GraphAgent
from tot.agent.entity_retrieval import build_index_from_source
from tot.agent.schema_catalog_provider_v2 import KQAProSchemaCatalogProviderV2
from tot.env.graph_agent_env import GraphAgentEnv
from tot.prompts.graph_prompts import graph_agent_prompt_zeroshot
from tot.protocol.authorization import authorize
from tot.protocol.catalog import SCHEMA_DIRECT_DISPLAY_THRESHOLD, SchemaView
from tot.runtime_contract import RUNTIME_ENV_KEYS


class NoInference:
    """Supplied actions should never trigger an implicit model/linker call."""

    context_unlimited = True
    max_len = 200_000
    enc = None

    def __init__(self):
        self.calls = []

    def invoke(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        raise AssertionError("supplied actions unexpectedly invoked model generation")


@pytest.fixture
def runtime_factory(tmp_path, monkeypatch):
    for key in RUNTIME_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TOT_QUIET_RUN", "1")
    monkeypatch.setenv("TOT_FINAL_GUESS_ON_BUDGET", "0")
    # Enough real ontology predicates to require progressive tree disclosure.
    taxonomy = KQAProSchemaCatalogProviderV2().taxonomy()
    relation_keys = sorted(entry.public_id for entry in taxonomy.entries
                           if entry.public_id.startswith("rel:"))[:SCHEMA_DIRECT_DISPLAY_THRESHOLD + 3]
    relation_keys = sorted(set(relation_keys) | {"rel:country"})
    entities = {
        f"Q{i:03}": {"name": "Alex Jordan", "instanceOf": ["Q900"],
                     "attributes": [{"key": "height", "value": {"type": "quantity", "value": i,
                                                                               "unit": "metre"}, "qualifiers": {}}],
                     "relations": []}
        for i in range(1, 13)
    }
    # All distinguishing structure is outside the member preview.
    entities["Q012"]["attributes"].append({
        "key": "duration", "value": {"type": "quantity", "value": 100, "unit": "minute"},
        "qualifiers": {},
    })
    entities["Q012"]["relations"] = [
        {"predicate": key.removeprefix("rel:"), "object": "Q200", "direction": "forward", "qualifiers": {}}
        for key in relation_keys
    ]
    entities["Q200"] = {"name": "Nimbus Republic", "instanceOf": ["Q901"], "attributes": [], "relations": []}
    entities["Q201"] = {"name": "Quasar Award", "instanceOf": ["Q901"], "attributes": [], "relations": []}
    kb = {"entities": entities, "concepts": {
        "Q900": {"name": "person", "instanceOf": []},
        "Q901": {"name": "place", "instanceOf": []},
    }}
    kb_path = tmp_path / "kb.json"
    kb_path.write_text(json.dumps(kb), encoding="utf-8")
    index_dir = tmp_path / "index"
    build_index_from_source(kb_path, index_dir, kind="kqapro")
    created = []

    def create(policy="retrieve_tree", *, reset=True, sample=None, index_override=None, kb_override=None):
        monkeypatch.setenv("TOT_STARTING_POINT_POLICY", policy)
        args = SimpleNamespace(
            kg_backend="kqapro", dataset="KQAPro", path=str(tmp_path), index_dir=str(index_override or index_dir),
            kqapro_kb_path=str(kb_override or kb_path), max_steps=100, stage_budget=100,
            context_compress_window=0, relation_filter_mode="off", allow_duplicate_thought=True,
        )
        model = NoInference()
        agent = GraphAgent(model, args, graph_agent_prompt_zeroshot)
        env = GraphAgentEnv(agent, dataset=[])
        created.append(agent)
        if reset:
            if sample is None:
                env.reset(question="Where is Alex Jordan?", answer="Nimbus Republic", qid="tiny")
            else:
                env.reset(sample_obj=sample)
        return env

    yield create
    for agent in created:
        if agent.entity_retrieval is not None:
            agent.entity_retrieval.close()


def _step(env, name, **args):
    if env.agent.current_phase() == "thought":
        _, _, done, info = env.step("Thought: I will inspect the available graph structure.")
        assert not done and info["err_code"] is None, info
    assert env.agent.current_phase() == "action"
    return env.step({"name": name, "args": args})[-1]


def _success(env, name, **args):
    info = _step(env, name, **args)
    assert info["err_code"] is None, info
    return info


def _last_set(env):
    state = env.agent._current.state
    internal = state["last_set_id"]
    display = env.agent._display_set_id_for_llm(state, internal)
    return internal, display, state["sets_meta"][internal]


def _members(env, meta):
    return tuple(env.agent.gfunc.complete_result_snapshot(meta["backend_expr"])["items"])


def _disclose(env, action):
    expansions = []
    for _ in range(30):
        probe = env.agent.build_catalog_navigation_probe(action)
        assert probe["ok"], probe
        if probe["all_ready"]:
            return expansions
        next_action = probe["next_expand_action"]
        assert next_action and next_action["name"] == "Expand", probe
        expansions.append(next_action)
        _success(env, next_action["name"], **next_action["args"])
    pytest.fail("tree disclosure did not converge")


def test_complete_ambiguous_scope_exceeds_preview_and_tree_contains_tail_structure(runtime_factory):
    env = runtime_factory()
    _success(env, "RetrieveNode", query="Alex Jordan")
    internal, display, meta = _last_set(env)
    expected = tuple(f"Q{i:03}" for i in range(1, 13))
    assert _members(env, meta) == expected
    assert len(meta["members"]) < len(expected)
    assert "Q012" not in meta["members"]
    assert meta["exact_size"] == 12
    assert meta["retrieval_receipt"]["candidate_count"] == 12
    view = SchemaView.from_dict(env.agent._current.state["schema_navigation"]["entity_set:" + internal]["view"])
    assert view.inventory_complete
    observed = {binding.entry_id for binding in view.bindings if binding.availability != "empty"}
    assert {"rel:country", "attr:duration", "attr:height"} <= observed
    hop = {"name": "ForwardHop", "args": {"from_set": display, "rel": "rel:country", "k": 1}}
    assert _disclose(env, hop), "wide scoped relation inventory should require actual Expand actions"
    _success(env, hop["name"], **hop["args"])
    assert _members(env, _last_set(env)[2]) == ("Q200",)


def test_multiple_queries_keep_independent_complete_roots(runtime_factory):
    env = runtime_factory()
    _success(env, "RetrieveNode", query="Alex Jordan")
    first_internal, first_display, first_meta = _last_set(env)
    first_receipt = copy.deepcopy(first_meta["retrieval_receipt"])
    _success(env, "RetrieveNode", query="Nimbus Republic")
    second_internal, second_display, second_meta = _last_set(env)
    assert second_internal != first_internal and second_display != first_display
    assert _members(env, second_meta) == ("Q200",)
    retained = env.agent._current.state["sets_meta"][first_internal]
    assert len(_members(env, retained)) == 12
    assert retained["retrieval_receipt"] == first_receipt
    _success(env, "Intersect", sets=[first_display, second_display])
    assert _members(env, _last_set(env)[2]) == ()


def test_count_sees_all_ambiguous_candidates_instead_of_hidden_gt_or_preview(runtime_factory):
    env = runtime_factory()
    env.reset(question="How many targets does the selected Alex Jordan represent?", answer="1", qid="count-pollution")
    _success(env, "RetrieveNode", query="Alex Jordan")
    internal, display, meta = _last_set(env)
    assert len(meta["members"]) < 12
    info = _success(env, "Count", from_set=display)
    # A single GT start would count 1 and the display preview would count 3.
    # Real Count must expose the complete, potentially answer-polluting scope.
    assert env.agent._current.state["last_count_value"] == 12
    assert _members(env, env.agent._current.state["sets_meta"][internal]) == tuple(f"Q{i:03}" for i in range(1, 13))
    assert "12" in info["last_observation"]
    final = _success(env, "Finish", **{"final answer": "12"})
    assert env.done and final["score"] == 0.0


def test_empty_retrieval_is_complete_and_countable(runtime_factory):
    env = runtime_factory()
    _success(env, "RetrieveNode", query="zzzzzzzzzzzzzz")
    _, display, meta = _last_set(env)
    assert _members(env, meta) == ()
    assert meta["retrieval_receipt"]["complete"] is True
    assert meta["exact_size"] == 0
    _success(env, "Count", from_set=display)
    assert env.agent._current.state["last_count_value"] == 0


def test_reset_hides_real_offline_gt_and_does_not_auto_link(runtime_factory, monkeypatch):
    env = runtime_factory(reset=False)
    calls = []
    original = env.agent.gfunc.public_identity_candidates

    def tracked_lookup(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(env.agent.gfunc, "public_identity_candidates", tracked_lookup)
    sample = {"id": "has-real-teacher", "question": "Where is Alex Jordan?", "answer": "Nimbus Republic",
              "program": [{"function": "Find", "dependencies": [], "inputs": ["Nimbus Republic"]},
                          {"function": "What", "dependencies": [0], "inputs": []}]}
    prompt, _, _, _ = env.reset(sample_obj=sample)
    assert env._last_plan_bundle and env._last_plan_bundle["linear"]
    assert env.agent.plan_linear == [] and env.agent.oracle_plan_linear == []
    assert not env.agent.runtime_starting_points["anchors"]
    assert not env.agent.runtime_starting_points["entities"]
    assert not env.agent.runtime_starting_points["classes"]
    assert env.agent.entity_hint == {}
    assert not env.agent._anchor_pool_entries and not env.agent._public_identity_candidates
    assert env.agent.question_interpretation is None
    assert not calls and not env.agent.llm.calls
    assert "Q200" not in prompt and "Nimbus Republic" not in prompt


def test_query_authority_is_mode_scoped_and_keyword_cannot_bypass_it(runtime_factory):
    env = runtime_factory()
    query = {"name": "RetrieveNode", "args": {"query": "arbitrary undisclosed name"}}
    assert authorize(query, env.agent.evidence_frontier(), profile=env.agent.protocol_profile).allowed
    rejected = _step(env, "RetrieveNode", keyword="Q200")
    assert rejected["err_code"] is not None
    assert not env.agent._current.state["sets_meta"]
    old = runtime_factory("provided_roots_v1")
    assert old.agent.entity_retrieval is None
    assert not authorize(query, old.agent.evidence_frontier(), profile=old.agent.protocol_profile).allowed
    rejected = _step(old, "RetrieveNode", query="Alex Jordan")
    assert rejected["err_code"] is not None
    assert not old.agent._current.state["sets_meta"]


def test_tree_failure_rolls_back_set_namespace_receipt_and_public_evidence(runtime_factory, monkeypatch):
    env = runtime_factory()
    _success(env, "RetrieveNode", query="Nimbus Republic")
    state = env.agent._current.state
    preserved = {key: copy.deepcopy(state[key]) for key in (
        "sets_meta", "set_internal_to_display", "set_display_to_internal", "schema_navigation",
        "_auto_set_counter", "_set_update_counter",
    )}

    def fail_inventory(*args, **kwargs):
        raise RuntimeError("injected_schema_inventory_failure")

    module = importlib.import_module("tot.agent.GraphAgent")
    with monkeypatch.context() as fault:
        fault.setattr(module, "schema_inventory_for_backend", fail_inventory)
        rejected = _step(env, "RetrieveNode", query="Alex Jordan")
    assert rejected["err_code"] == "retrieve_tree_failed"
    for key, value in preserved.items():
        assert env.agent._current.state[key] == value, key
    failed = env.agent._obs_entries[-1]
    assert env.agent._current.failed
    assert not failed.get("shown_nodes")
    assert not failed.get("shown_sets")
    assert not failed.get("visible_set_ids")
    assert not failed.get("typed_results")
    _success(env, "RetrieveNode", query="Alex Jordan")
    _, display, meta = _last_set(env)
    assert display == "S1"
    assert meta["retrieval_receipt"]["candidate_count"] == 12
