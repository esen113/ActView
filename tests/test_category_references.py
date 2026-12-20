"""Name navigation cannot widen the current public schema frontier."""
from copy import deepcopy
from dataclasses import replace

import pytest

from tests.test_schema_evidence_v2 import surface, evidence, observation
from tests.test_schema_graphagent_v2 import agent_state, _publish_set
from tot.protocol.actions import action_registry, ActionSchemaError
from tot.protocol.authorization import authorize
from tot.protocol.category_references import public_category_action, resolve_category_action, publish_category_labels
from tot.protocol.evidence import EvidenceFrontierBuilder, attest_evidence_frontier, load_evidence_attestation
from tot.protocol.evidence import schema_frontier_observation, ObservationRecord
from tot.protocol.catalog import SchemaPageCursor
from tot.protocol.schema_display import render_schema_frontier
from tests.step_fixtures import step_agent, _run, _expected, _step
from tests.test_linear_history_window import _linear


def menu(*, kind="entity_set", identifier="S0", pairs=(("hidden.hash", "film"),), next_page=""):
    f = surface(kind, identifier, categories=[cid for cid, _ in pairs], entries=False, next_page=next_page)
    return replace(f, category_reference_mode="label_v1", categories=tuple(
        {**row, "selector": label, "label": label} for row, (_, label) in zip(f.categories, pairs)))


def expand(label="film", **scope):
    return {"name": "Expand", "args": {**(scope or {"from_set": "S0"}), "category_labels": [label]}}


def test_public_name_roundtrip_and_attestation():
    f = evidence(menu())
    action = expand(" FILM \t")
    result = authorize(action, f)
    assert result.allowed, result
    assert result.canonical_action == {"name": "Expand", "args": {"from_set": "S0", "category_ids": ["hidden.hash"]}}
    assert any(row["kind"] == "category_label" and row["source"]["scope"] == "entity_set:S0" for row in result.requirements)
    assert public_category_action(result.canonical_action, f) == expand()
    replayed = authorize(action, load_evidence_attestation(attest_evidence_frontier(f)))
    assert replayed.allowed and replayed.canonical_action == result.canonical_action


@pytest.mark.parametrize("action", [expand("hidden film"), expand(from_set="S1"), expand(catalog_scope="classes")])
def test_no_hidden_or_cross_scope_lookup(action):
    assert not authorize(action, evidence(menu())).allowed


def test_compressed_menu_is_not_recovered_from_label_or_backend_id():
    row = observation([menu()], compressed=True)
    f = EvidenceFrontierBuilder.from_observation_records(entries=[row], visible_set_ids=["S0"])
    assert not authorize(expand(), f).allowed


def test_entity_and_fact_scopes_are_resolved_without_priority():
    f = evidence(menu(), menu(kind="fact_set", pairs=(("qual.hash", "facts / film"),)))
    result = authorize(expand("facts / film"), f)
    assert result.allowed
    assert result.canonical_action["args"]["category_ids"] == ["qual.hash"]
    ambiguous = evidence(menu(), menu(kind="fact_set", pairs=(("qual.hash", "film"),)))
    assert authorize(expand(), ambiguous).reason == "expand_category_label_ambiguous"


def test_catalog_label_and_named_identity_query_are_distinct():
    f = evidence(menu(kind="catalog", identifier="classes"))
    assert authorize(expand(catalog_scope="classes"), f).allowed
    with pytest.raises(ActionSchemaError):
        action_registry.validate_structure({"name": "Expand", "args": {"catalog_scope": "classes", "name": "Author", "category_labels": ["film"]}})


@pytest.mark.parametrize("bad", [[], "film", [""], [1]])
def test_label_argument_shape_is_strict(bad):
    a = expand(); a["args"]["category_labels"] = bad
    assert not authorize(a, evidence(menu())).allowed


def test_id_and_name_cannot_conflict():
    a = expand(); a["args"]["category_ids"] = ["different"]
    assert not authorize(a, evidence(menu())).allowed


def test_only_current_next_page_is_selectable():
    f = evidence(menu(pairs=(("group.p2", "film / page 2"), ("group.p3", "film / page 3")), next_page="group.p2"))
    assert authorize(expand("film / page 2"), f).allowed
    assert not authorize(expand("film / page 3"), f).allowed


def test_expandseq_resolves_against_one_pre_action_frontier():
    f = evidence(menu(), menu(identifier="S1", pairs=(("other", "people"),)))
    action = {"name": "ExpandSeq", "args": {"steps": [expand()["args"], expand("people", from_set="S1")["args"]]}}
    assert authorize(action, f).allowed
    action["args"]["steps"][1] = expand("hidden child")["args"]
    assert not authorize(action, f).allowed


def test_multi_node_lookup_checks_every_target():
    f = evidence(menu(kind="entity", identifier="m.a"),
                 menu(kind="entity", identifier="m.b", pairs=(("other", "film"),)))
    result = authorize(expand(node_ids=["m.a", "m.b"]), f)
    assert result.allowed
    assert result.canonical_action == {"name": "ExpandSeq", "args": {"steps": [
        {"node_ids": ["m.a"], "category_ids": ["hidden.hash"]},
        {"node_ids": ["m.b"], "category_ids": ["other"]}]}}
    assert not authorize(expand(node_ids=["m.a", "m.missing"]), f).allowed


def test_repeated_node_target_is_one_expand_like_id_mode():
    # The existing ID executor trims/deduplicates node_ids. A name must not
    # turn this into two dependent substeps, where the second is already gone.
    result = authorize(expand(node_ids=[" m.a ", "m.a"]), evidence(menu(kind="entity", identifier="m.a")))
    assert result.allowed, result.reason
    assert result.canonical_action == {"name": "Expand", "args": {
        "node_ids": ["m.a"], "category_ids": ["hidden.hash"]}}


def test_id_mode_cannot_silently_authorize_unpublished_labels():
    f = evidence(surface(categories=["hidden.hash"], entries=False))
    assert not authorize(expand(), f).allowed
    a = {"name": "Expand", "args": {"from_set": "S0", "category_ids": ["hidden.hash"]}}
    assert public_category_action(a, f) == a
    assert authorize(a, f).allowed


def test_navigation_and_teacher_use_the_same_published_choice(agent_state):
    agent, state = agent_state
    agent.category_reference_mode = "label_v1"
    _publish_set(agent, state, "S0", step=1)
    target = {"name": "Filter", "args": {"from_set": "S0", "attr": "field.f4", "value": 120}}
    probe = agent.build_catalog_navigation_probe(target, st=state)
    a = probe["next_expand_action"]
    assert a["args"]["category_labels"] == ["Measurements"]
    frontier = agent.evidence_frontier(st=state)
    canonical, _ = resolve_category_action(a, frontier)
    output = agent._handle_expand_action(canonical, state)[0]
    assert "Measurements / page 2" in output
    assert "field.metrics.p02" not in output


@pytest.mark.parametrize("style", ["legacy", "compact_v1"])
def test_named_cursor_labels_survive_public_projection_and_attestation(style):
    raw = menu(pairs=(("group.p2", "film / page 2"),), next_page="group.p2").to_runtime_dict()
    raw["presentation_style"] = style
    raw["category_display_names"] = {
        "group": "film", "group.p1": "film / page 1", "group.p2": "film / page 2",
        "hidden": "not a public choice",
    }
    projected = schema_frontier_observation(raw)
    payload = projected["schema_frontier"]
    assert payload["category_display_names"] == {
        key: value for key, value in raw["category_display_names"].items() if key != "hidden"
    }
    text = "\n".join(render_schema_frontier(payload))
    assert "film / page 2" in text and "group.p2" not in text
    assert "not a public choice" not in text
    record = ObservationRecord(1, "O1", "{}", text, shown_sets={"S0": projected}).to_dict()
    frontier = EvidenceFrontierBuilder.from_observation_records(entries=[record])
    restored = load_evidence_attestation(attest_evidence_frontier(frontier))
    assert restored.schema_frontiers["entity_set:S0"]["category_display_names"] == payload["category_display_names"]
    assert authorize(expand("film / page 2"), restored).allowed


def test_delta_preserves_labels_for_other_still_public_page_cursors():
    first = replace(menu(pairs=(("group.p2", "film / page 2"),), next_page="group.p2"),
                    category_display_names=(("group", "film"), ("group.p1", "film / page 1"),
                                            ("group.p2", "film / page 2")))
    second = replace(menu(pairs=(("other.p2", "people / page 2"),)),
                     page_cursors=(SchemaPageCursor("other", "other.p1", "other.p2", ("other.p1",)),),
                     category_display_names=(("other", "people"), ("other.p1", "people / page 1"),
                                             ("other.p2", "people / page 2")))
    delta = second.to_runtime_dict()
    delta.update(disclosure_mode="delta", retired_category_ids=[])
    records = [observation([first]), ObservationRecord(
        1, "O1", "{}", "Public delta", shown_sets={"S0": {"schema_frontier": delta}},
    ).to_dict()]
    frontier = EvidenceFrontierBuilder.from_observation_records(entries=records)
    payload = frontier.schema_frontiers["entity_set:S0"]
    text = "\n".join(render_schema_frontier(payload))
    for label in ("film / page 2", "people / page 2"):
        assert label in text
        assert authorize(expand(label), frontier).allowed
    assert "group.p2" not in text and "other.p2" not in text


@pytest.mark.parametrize("step_agent", [
    {"benchmark": benchmark, "style": "compact_v1", "category_reference_mode": "label_v1"}
    for benchmark in ("cwq", "webqsp", "grailqa", "kqapro")
], indirect=True)
@pytest.mark.parametrize("history", ["legacy", "linear_window_v1"])
def test_runtime_next_page_teacher_choice_is_copyable_from_current_prompt(step_agent, history):
    from tot.runtime_contract import HistoryPolicy
    agent = step_agent
    if history == "legacy":
        agent.history_policy = HistoryPolicy("legacy", 0)
    else:
        agent = _linear(agent)
    action, _ = _expected(agent, _step("field.f2"))
    assert _run(agent, action).err_code is None
    next_action, event = _expected(agent, _step("field.f2"))
    assert next_action == expand("Measurements / page 2")
    assert next_action["args"]["category_labels"][0] in event["prompt_text"]
    assert "next_page=field.metrics.p02" not in event["prompt_text"]
    assert "Next page: field.metrics.p02" not in event["prompt_text"]
    assert _run(agent, next_action).err_code is None


def test_frozen_label_collision_has_no_answer_or_count_dependency(agent_state):
    agent, _ = agent_state
    taxonomy = agent.gfunc.taxonomy
    rows = [taxonomy.category(cid).to_dict() for cid in ("relation.people", "relation.places")]
    for row in rows:
        row["label"] = "same"
    result = publish_category_labels(rows, taxonomy, scope_kind="entity_set")
    assert len({row["selector"] for row in result}) == 2
    before = [row["selector"] for row in result]
    for row in rows:
        row["entry_count"] = 1000000
    assert [row["selector"] for row in publish_category_labels(rows, taxonomy, scope_kind="entity_set")] == before


def test_two_film_levels_keep_distinct_canonical_actions():
    first = authorize(expand(), evidence(menu(pairs=(("root", "film"),))))
    second = authorize(expand(), evidence(menu(pairs=(("child", "film"),))))
    assert first.allowed and second.allowed
    assert first.canonical_action != second.canonical_action


def test_dataset_conversion_preserves_mode_and_rejects_mixing():
    from tot.protocol.dataset_identity import with_schema_dataset_identity, DatasetIdentityGuard
    row = with_schema_dataset_identity({"category_reference_mode": "label_v1"}, {})
    assert row["category_reference_mode"] == "label_v1"
    guard = DatasetIdentityGuard(); guard.observe(row)
    with pytest.raises(ValueError, match="category_reference_mode_mismatch"):
        guard.observe({})


def test_receipt_comparison_uses_scoped_resolution_not_wire_spelling():
    from types import SimpleNamespace
    from tot.protocol.category_references import category_resolution_matches
    repeated = {"name": "ExpandSeq", "args": {"steps": [expand()["args"], expand()["args"]]}}
    lowered, proof = resolve_category_action(repeated, evidence(menu()))
    assert category_resolution_matches(repeated, lowered, proof)


def test_new_default_and_legacy_records_remain_distinct(monkeypatch):
    from tot.runtime_contract import category_reference_mode, category_reference_mode_from_record
    monkeypatch.delenv("TOT_CATEGORY_REFERENCE_MODE", raising=False)
    assert category_reference_mode() == "label_v1"
    assert category_reference_mode_from_record({}) == "id"
    monkeypatch.setenv("TOT_CATEGORY_REFERENCE_MODE", "id")
    assert category_reference_mode() == "id"
