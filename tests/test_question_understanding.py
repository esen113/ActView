import copy
import json

import pytest

from tot import question_understanding as owner
from tot.protocol.identity import (question_identity_mentions, collect_identity_candidates,
                                   PublicIdentity, resolve_public_identity)
from tot.protocol.literals import question_has_current_intent, extract_question_time_mentions
from tot.runtime_starting_points import project_runtime_starting_points
from tot.agent.kqapro_graph_funcs import KQAProGraphFuncs


QUESTION = "Where in Georgia does the artist who recorded At Ya Own Risk live?"
READING = {
    "mentions": [{"text": "Georgia", "role": "entity", "search_terms": []},
                 {"text": "At Ya Own Risk", "role": "entity", "search_terms": []}],
    "answer_type": "place",
    "constraints": ["Residence must be in Georgia"],
    "time": {"mode": "current", "text": QUESTION},
}


@pytest.fixture
def reader(monkeypatch, tmp_path):
    monkeypatch.setenv("TOT_QUESTION_UNDERSTANDING", "llm")
    monkeypatch.setenv("TOT_QUESTION_LLM_MODEL_PATH", "/test/model")
    monkeypatch.setenv("TOT_QUESTION_LLM_SERVER_URL", "http://localhost:30000")
    monkeypatch.setenv("TOT_QUESTION_LLM_REVISION", "test_revision")
    monkeypatch.setenv("TOT_QUESTION_LLM_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("TOT_QUESTION_LLM_CACHE_ONLY", raising=False)
    owner._read.cache_clear()
    class Reader:
        calls = []
        response = READING
        def invoke(self, prompt, **kwargs):
            self.calls.append((prompt, kwargs))
            return json.dumps(self.response)
    fake = Reader()
    monkeypatch.setattr(owner, "_client", lambda *_: fake)
    yield fake
    owner._read.cache_clear()


def test_shared_semantics_and_cache_without_gold_inputs(reader, monkeypatch):
    assert question_identity_mentions(QUESTION) == {"Georgia", "At Ya Own Risk"}
    assert question_has_current_intent(QUESTION)
    original = owner.question_reading(QUESTION)
    original["reading"]["mentions"].clear()
    assert owner.question_reading(QUESTION)["reading"]["mentions"]
    gold = {"linear": [{"kind": "retrieve", "retrieve": {"anchor_id": "m.hidden", "keyword": "hidden answer"}}]}
    for sample in [{"TopicEntityMid": "m.gold", "answer": "hidden answer"}, {}]:
        result = project_runtime_starting_points(gold, sample)
        assert result["anchors"] == result["classes"] == result["entities"] == []
    assert len(reader.calls) == 1
    assert "hidden answer" not in reader.calls[0][0] and "m.gold" not in reader.calls[0][0]
    assert reader.calls[0][1]["do_sample"] is False
    owner._read.cache_clear()
    monkeypatch.setenv("TOT_QUESTION_LLM_CACHE_ONLY", "1")
    assert owner.question_reading(QUESTION)["input_scope"] == "question_only"
    assert len(reader.calls) == 1


def test_revision_separates_receipts(reader, monkeypatch):
    first = owner.question_reading(QUESTION)
    monkeypatch.setenv("TOT_QUESTION_LLM_REVISION", "other_revision")
    assert owner.question_reading(QUESTION)["cache_key"] != first["cache_key"]
    assert len(reader.calls) == 2


def test_malformed_reader_does_not_fall_back_or_cache_success(reader):
    reader.response = {**READING, "answer": "not permitted"}
    with pytest.raises(ValueError, match="invalid_after_retry"):
        owner.question_reading(QUESTION)
    assert len(reader.calls) == 2


@pytest.mark.parametrize("change", [
    lambda r: r["mentions"][0].update(text="unmentioned person"),
    lambda r: r["mentions"][0].update(search_terms=["m.invented"]),
    lambda r: r["time"].update(mode="current", text="currently"),
    lambda r: r.update(plan=["RetrieveNode"]),
])
def test_unsupported_provenance_rejected(change):
    result = copy.deepcopy(READING)
    change(result)
    with pytest.raises(ValueError):
        owner.validate_reading(QUESTION, result)


def test_semantic_name_candidate_does_not_create_alias(reader):
    question = "Who has a doctorate?"
    reader.response = {"mentions": [{"text": "doctorate", "role": "value", "search_terms": ["PhD"]}],
                       "answer_type": "person", "constraints": [],
                       "time": {"mode": "none", "text": ""}}
    backend = KQAProGraphFuncs(kb_data={"concepts": {"C": {"name": "degree", "instanceOf": []}}, "entities": {
        "Q1": {"name": "PhD", "instanceOf": ["C"], "attributes": [], "relations": []}}})
    receipt = backend.public_identity_candidates(question, limit=8)
    assert receipt["candidates"] == []
    records = collect_identity_candidates(backend, question, receipt)
    assert [r["public_id"] for r in records] == ["Q1"]
    row = records[0]
    assert any(p["basis"] == "llm_question_proposal" for p in row["proposals"])
    identity = PublicIdentity(row["public_id"], row["label"], tuple(row["aliases"]))
    assert resolve_public_identity("doctorate", [identity]).status == "not_found"
    assert resolve_public_identity("PhD", [identity]).public_id == "Q1"


def test_numeric_date_ambiguity_does_not_become_model_authorized(reader):
    question = "Which film was released on 08/06/2008?"
    reader.response = {"mentions": [], "answer_type": "entity", "constraints": [],
                       "time": {"mode": "uncertain", "text": "08/06/2008"}}
    assert not question_has_current_intent(question)
    mentions = extract_question_time_mentions(question)
    assert not any(m["start"] in {"2008-08-06", "2008-06-08"} for m in mentions)


def test_case_alignment_returns_original_span_but_inferred_name_is_rejected():
    question = "Where is georgia?"
    reading = {"mentions": [{"text": "Georgia", "role": "entity", "search_terms": []}],
               "answer_type": "place", "constraints": [], "time": {"mode": "none", "text": ""}}
    assert owner.validate_reading(question, reading)["mentions"][0]["text"] == "georgia"
    reading["mentions"][0]["text"] = "the United States"
    with pytest.raises(ValueError, match="unsupported_quote"):
        owner.validate_reading(question, reading)


@pytest.mark.parametrize("mode", [None, "legacy"])
def test_legacy_does_not_call_model(monkeypatch, mode):
    if mode is None:
        monkeypatch.delenv("TOT_QUESTION_UNDERSTANDING", raising=False)
    else:
        monkeypatch.setenv("TOT_QUESTION_UNDERSTANDING", mode)
    monkeypatch.setattr(owner, "_client", lambda *_: pytest.fail("legacy model call"))
    assert owner.question_reading(QUESTION) is None
    assert not owner.question_only_enabled()
    assert "Where in Georgia" in question_identity_mentions(QUESTION)
    # The shared deterministic parser now covers this present-tense surface.
    assert question_has_current_intent(QUESTION)
    assert project_runtime_starting_points({}, {"TopicEntityMid": "m.topic"})["anchors"][0]["id"] == "m.topic"


def test_public_rule_arm_has_identical_non_gold_identity_contract(monkeypatch):
    from tot.protocol.actions import action_registry
    action = {"name": "RetrieveNode", "args": {"keyword": "m.unseen"}}
    monkeypatch.setenv("TOT_QUESTION_UNDERSTANDING", "public_rules")
    assert owner.question_reading(QUESTION) is None
    assert not project_runtime_starting_points({}, {"TopicEntityMid": "m.topic"})["anchors"]
    rules = action_registry.schema_requirements_for(action)
    assert len(rules) == 1 and rules[0].kind == "identity"
    monkeypatch.setenv("TOT_QUESTION_UNDERSTANDING", "llm")
    assert action_registry.schema_requirements_for(action) == rules
    monkeypatch.setenv("TOT_QUESTION_UNDERSTANDING", "legacy")
    assert not action_registry.schema_requirements_for(action)


def test_public_new_identity_is_not_limited_to_initial_anchor_pool():
    from types import SimpleNamespace
    from tot.agent.GraphAgent import GraphAgent
    agent = GraphAgent.__new__(GraphAgent)
    agent.oracle_plan_runtime = False
    agent.question_only_inputs = True
    agent._anchor_pool_entries = [{"id": "m.initial", "keyword": "Old anchor"}]
    agent.evidence_frontier = lambda **_: SimpleNamespace(entities={"m.public": {}})
    state = {"retrieved_anchors": {"m.initial": True}}
    assert agent._matching_visible_anchor_entry({"keyword": "m.public"}, state)["id"] == "m.public"
    assert agent._matching_visible_anchor_entry({"keyword": "m.hidden"}, state) is None
    assert agent._matching_visible_anchor_entry({"keyword": "m.initial"}, {"retrieved_anchors": {}}) is None
    state["retrieved_anchors"]["m.public"] = True
    assert agent._matching_visible_anchor_entry({"keyword": "m.public"}, state) is None


def test_disclosed_catalog_identity_does_not_require_native_candidate_record(monkeypatch):
    from tot.agent.GraphAgent import GraphAgent
    from tot.protocol.catalog import SchemaEntry
    from tot.protocol.evidence import EvidenceFrontier
    monkeypatch.setenv("TOT_QUESTION_UNDERSTANDING", "public_rules")
    entry = SchemaEntry("m.catalog", ("identity_select",), label="Public catalog identity", scope_kinds=("catalog",))
    frontier = EvidenceFrontier(schema_frontiers={"catalog:identities": {
        "entries": [entry.to_dict()], "bindings": [{"entry_id": "m.catalog", "capabilities": ["identity_select"]}],
        "inventory_complete": True, "taxonomy_digest": "test-catalog", "view_digest": "test-view"}})
    agent = GraphAgent.__new__(GraphAgent)
    agent.evidence_frontier = lambda **_: frontier
    assert not frontier.entities
    assert agent._visible_retrieve_identity("m.catalog", {}) == "m.catalog"
    assert agent._visible_retrieve_identity("m.hidden", {}) is None
