"""Short schema trajectories through real GraphAgent navigation and pin owners."""

from __future__ import annotations

import copy
import json
from dataclasses import replace

import pytest

from tot.agent.GraphAgent import GraphAgent, authorize_visible_action
from tot.protocol.catalog import (
    SchemaBinding,
    SchemaCategory,
    SchemaEntry,
    SchemaInventory,
    SchemaNavigationPolicy,
    SchemaScope,
    SchemaTaxonomy,
)
from tot.protocol.evidence import ObservationRecord, schema_frontier_observation
from tot.protocol.schema_display import render_schema_frontier


FIELD_CAPS = ("filter", "order", "project")


def _taxonomy() -> SchemaTaxonomy:
    fields = tuple(
        SchemaEntry(f"field.f{index}", FIELD_CAPS, label=f"Measurement {index}", value_types=("type.int",))
        for index in range(5)
    )
    relations = tuple(
        SchemaEntry(f"rel.r{index}", ("hop",), label=f"Relation {index}", directions=("forward", "reverse"))
        for index in range(3)
    )
    classes = tuple(
        SchemaEntry(f"class.c{index}", ("class_select",), label=f"Class {index}", scope_kinds=("catalog",))
        for index in range(3)
    )
    qualifier = SchemaEntry("qual.year", ("filter", "qualify"), label="Qualification year",
                            value_types=("year",), scope_kinds=("fact_set",))
    return SchemaTaxonomy(
        provider_id="explicit-test-schema-backend",
        entries=(*fields, *relations, *classes, qualifier),
        categories=(
            SchemaCategory("field", FIELD_CAPS, "Fields", child_ids=("field.metrics",)),
            SchemaCategory("field.metrics", FIELD_CAPS, "Measurements", parent_id="field",
                           page_ids=("field.metrics.p01", "field.metrics.p02", "field.metrics.p03")),
            *(SchemaCategory(
                f"field.metrics.p0{index + 1}", FIELD_CAPS, f"Measurement page {index + 1}",
                parent_id="field.metrics", entry_ids=tuple(entry.public_id for entry in fields[index * 2:index * 2 + 2]),
                is_page=True, page_index=index + 1,
            ) for index in range(3)),
            SchemaCategory("relation", ("hop",), "Relations", child_ids=("relation.people", "relation.places")),
            SchemaCategory("relation.people", ("hop",), "People", parent_id="relation",
                           child_ids=("relation.people.roles",)),
            SchemaCategory("relation.people.roles", ("hop",), "Roles", parent_id="relation.people",
                           entry_ids=("rel.r0", "rel.r1")),
            SchemaCategory("relation.places", ("hop",), "Places", parent_id="relation", entry_ids=("rel.r2",)),
            SchemaCategory("classes", ("class_select",), "Classes", child_ids=("classes.people", "classes.places")),
            SchemaCategory("classes.people", ("class_select",), "People classes", parent_id="classes",
                           entry_ids=("class.c0", "class.c1")),
            SchemaCategory("classes.places", ("class_select",), "Place classes", parent_id="classes",
                           entry_ids=("class.c2",)),
            SchemaCategory("qualifier", ("filter", "qualify"), "Qualifiers", entry_ids=("qual.year",)),
        ),
        root_ids=("field", "relation", "classes", "qualifier"),
        policy=SchemaNavigationPolicy(direct_display_threshold=2, leaf_entry_budget=2, page_size=2),
    )


class ExplicitSchemaBackend:
    """The supported backend extension protocol, not a module-dependency mock."""

    def __init__(self):
        self.taxonomy = _taxonomy()
        self.inventory_calls = []
        self.secret_values = {"field.f0": [981273, 451237]}

    def schema_taxonomy(self):
        return self.taxonomy

    def schema_inventory(self, *, scope, member_ids=(), member_ids_complete=False, backend_expr=None):
        self.inventory_calls.append((scope, tuple(member_ids), member_ids_complete))
        if scope.kind == "catalog":
            ids = tuple(f"class.c{index}" for index in range(3))
        elif scope.kind == "fact_set":
            ids = ("qual.year",)
        elif scope.id == "Ssmall":
            ids = ("field.f0", "field.f1", "rel.r0")
        else:
            ids = (*tuple(f"field.f{index}" for index in range(5)),
                   *tuple(f"rel.r{index}" for index in range(3)))
        entries = tuple(self.taxonomy.entry(entry_id) for entry_id in ids)
        return SchemaInventory(
            scope=scope, entries=entries,
            bindings=tuple(SchemaBinding(
                entry.public_id, entry.capabilities,
                direction="forward" if "hop" in entry.capabilities else "",
                value_types=entry.value_types,
            ) for entry in entries),
            complete=True, mode="fixed_snapshot", source_digest="fixed-schema-test-snapshot",
        )

    def materialize_backend_expr(self, *args, **kwargs):
        raise AssertionError("schema disclosure must not materialize a backend expression")

    def node_feature(self, *args, **kwargs):
        raise AssertionError("schema disclosure must not read values")


@pytest.fixture
def agent_state():
    agent = GraphAgent.__new__(GraphAgent)
    agent.gfunc = ExplicitSchemaBackend()
    agent.set_id_remap = False
    agent._step_no = 1
    agent._pending_step_evidence = {"step_idx": 1, "shown_nodes": {}, "shown_sets": {}}
    agent._pending_action_meta = {}
    agent._pinned_steps = {}
    agent._pinned_order = []
    agent._obs_entries = []
    agent._obs_by_step = {}
    agent.question = "Which measurements exceed 120 in 2000?"
    agent._ensure_expand_runtime_attrs()
    state = {"sets_meta": {
        set_id: {"handle_kind": "entity_set", "members": ["entity.a"], "size": 1,
                 "exact_size": 1, "members_limited": False}
        for set_id in ("S0", "S1", "Ssmall")
    }}
    return agent, state


def _expand(agent, state, category, **source):
    action = {"name": "Expand", "args": {**(source or {"from_set": "S0"}), "category_ids": [category]}}
    return agent._handle_expand_action(action, state)[0]


def test_small_fields_render_types_and_no_values_without_expand(agent_state):
    agent, state = agent_state
    surface = agent._ensure_set_relation_surface(state, "Ssmall")
    lines = agent._format_set_relation_surface_lines(state, "Ssmall", state["sets_meta"]["Ssmall"])
    text = "\n".join(lines)
    assert "field.f0" in text and "type.int" in text
    assert "rel.r0" in text
    assert "981273" not in text and "451237" not in text
    assert surface["state_machine"] == "schema_disclosure_v2"
    assert surface["visible_category_ids"] == []
    probe = agent.build_catalog_navigation_probe(
        {"name": "Filter", "args": {"from_set": "Ssmall", "attr": "field.f0", "op": ">", "value": 120}}, st=state,
    )
    assert probe["all_ready"] is True
    assert probe["next_expand_action"] is None
    assert len(agent.gfunc.inventory_calls) == 1


@pytest.mark.parametrize("member_count", [1, 1_000_000])
def test_schema_menu_size_depends_on_scoped_entries_not_member_count(agent_state, member_count):
    agent, state = agent_state
    for set_id in ("Ssmall", "S0"):
        state["sets_meta"][set_id].update(
            size=member_count, exact_size=member_count,
            members_limited=member_count > 1,
            backend_expr={"op": "class", "type": "fixture.class"},
        )

    small = agent._ensure_set_relation_surface(state, "Ssmall")
    large = agent._ensure_set_relation_surface(state, "S0")

    assert small["visible_category_ids"] == []
    assert set(small["schema_frontier"]["visible_entry_ids"]) == {"field.f0", "field.f1", "rel.r0"}
    assert set(large["visible_category_ids"]) == {"field.metrics", "relation.people", "relation.places"}
    assert large["schema_frontier"]["visible_entry_ids"] == []
    assert len(agent.gfunc.inventory_calls) == 2
    assert all(complete == (member_count == 1) for _, _, complete in agent.gfunc.inventory_calls)


def test_relation_and_field_share_scope_state_and_immutable_navigator(agent_state):
    agent, state = agent_state
    surface = agent._ensure_set_relation_surface(state, "S0", rel_hint="hidden-gold-field")
    assert set(surface["visible_category_ids"]) == {"field.metrics", "relation.people", "relation.places"}
    assert set(state["schema_navigation"]) == {"entity_set:S0"}
    navigator = agent._schema_navigator()
    assert "field.f0" in _expand(agent, state, "field.metrics")
    disclosed = _expand(agent, state, "relation.people")
    assert "rel.r0" in disclosed and "rel.r1" in disclosed
    assert "relation.people.roles" not in disclosed
    assert "relation.people.roles" in state["schema_navigation"]["entity_set:S0"]["state"]["expanded_category_ids"]
    assert agent._schema_navigator() is navigator
    assert len(agent.gfunc.inventory_calls) == 1
    assert set(state["schema_navigation"]) == {"entity_set:S0"}


def test_hidden_page_is_rejected_and_only_next_page_can_advance(agent_state):
    agent, state = agent_state
    agent._schema_surface(state, SchemaScope("entity_set", "S0"))
    before = copy.deepcopy(state["schema_navigation"])
    assert "page_not_next" in _expand(agent, state, "field.metrics.p03")
    assert state["schema_navigation"] == before
    assert "field.metrics.p02" in _expand(agent, state, "field.metrics")
    page_one = copy.deepcopy(state["schema_navigation"])
    assert "page_not_next" in _expand(agent, state, "field.metrics.p03")
    assert state["schema_navigation"] == page_one
    assert "field.f2" in _expand(agent, state, "field.metrics.p02")
    assert "last_err_code" not in state


def test_expandseq_cannot_reveal_then_select_hidden_child_and_rolls_back(agent_state):
    agent, state = agent_state
    agent._ensure_set_relation_surface(state, "S0")
    before_nav = copy.deepcopy(state["schema_navigation"])
    before_runtime = agent._snapshot_expand_runtime_state()
    before_evidence = copy.deepcopy(agent._pending_step_evidence)
    action = {"name": "ExpandSeq", "args": {"steps": [
        {"from_set": "S0", "category_ids": ["relation.people"]},
        {"from_set": "S0", "category_ids": ["relation.people.roles"]},
    ]}}
    observation = agent._handle_expand_seq_action(action, state)[0]
    assert "category_not_visible" in observation
    assert state["schema_navigation"] == before_nav
    assert agent._snapshot_expand_runtime_state() == before_runtime
    assert agent._pending_step_evidence == before_evidence


def test_expandseq_accepts_independent_previsible_scopes(agent_state):
    agent, state = agent_state
    for set_id in ("S0", "S1"):
        agent._ensure_set_relation_surface(state, set_id)
    observation = agent._handle_expand_seq_action({"name": "ExpandSeq", "args": {"steps": [
        {"from_set": "S0", "category_ids": ["field.metrics"]},
        {"from_set": "S1", "category_ids": ["relation.places"]},
    ]}}, state)[0]
    assert "last_err_code" not in state
    assert "field.f0" in observation and "rel.r2" in observation


def test_expandseq_execution_failure_rolls_back_the_already_executed_substep(agent_state):
    agent, state = agent_state
    agent._ensure_set_relation_surface(state, "S0")
    before_state = copy.deepcopy(state)
    before_runtime = agent._snapshot_expand_runtime_state()
    before_evidence = copy.deepcopy(agent._pending_step_evidence)
    # Both choices are public in the pre-state. Executing the first consumes
    # that choice, so the duplicate second substep must not partially commit.
    step = {"from_set": "S0", "category_ids": ["relation.places"]}
    observation = agent._handle_expand_seq_action(
        {"name": "ExpandSeq", "args": {"steps": [step, copy.deepcopy(step)]}}, state,
    )[0]
    assert "category_not_visible" in observation
    assert state["schema_navigation"] == before_state["schema_navigation"]
    assert state["sets_meta"] == before_state["sets_meta"]
    assert agent._snapshot_expand_runtime_state() == before_runtime
    assert agent._pending_step_evidence == before_evidence


def test_consuming_one_scope_retains_a_shared_observation_needed_by_another(agent_state):
    agent, state = agent_state
    for set_id in ("S0", "S1"):
        agent._ensure_set_relation_surface(state, set_id)
    agent._step_no = 2
    observation = agent._handle_expand_seq_action({"name": "ExpandSeq", "args": {"steps": [
        {"from_set": "S0", "category_ids": ["field.metrics"]},
        {"from_set": "S1", "category_ids": ["relation.places"]},
    ]}}, state)[0]
    agent._obs_entries.append({"step_idx": 2, "text": observation, "compressed": False})
    agent._obs_by_step[2] = observation
    agent._step_no = 3
    agent._post_action_relation_expand_compress(
        {"name": "Filter", "args": {"from_set": "S0", "attr": "field.f0", "op": ">", "value": 120}}, state,
    )
    assert 2 in agent._pinned_steps
    assert 2 not in agent._collapsed_expand_steps
    assert "rel.r2" in agent._schema_surface(state, SchemaScope("entity_set", "S1"))["visible_rels"]
    agent._step_no = 4
    agent._post_action_relation_expand_compress(
        {"name": "ForwardHop", "args": {"from_set": "S1", "rel": "rel.r2", "k": 1}}, state,
    )
    assert 2 not in agent._pinned_steps
    assert 2 in agent._collapsed_expand_steps


@pytest.mark.parametrize(("category", "action"), [
    ("field.metrics", {"name": "Filter", "args": {"from_set": "S0", "attr": "field.f0", "op": ">", "value": 120}}),
    ("relation.places", {"name": "ForwardHop", "args": {"from_set": "S0", "rel": "rel.r2", "k": 1}}),
])
def test_expand_consumption_and_restoration_preserve_navigation_and_pins(agent_state, category, action):
    agent, state = agent_state
    agent._ensure_set_relation_surface(state, "S0")
    agent._step_no = 2
    observation = _expand(agent, state, category)
    agent._obs_entries.append({"step_idx": 2, "text": observation, "compressed": False})
    agent._obs_by_step[2] = observation
    snapshot_state = copy.deepcopy(state)
    snapshot_runtime = agent._snapshot_expand_runtime_state()
    disclosed = agent._schema_surface(state, SchemaScope("entity_set", "S0"))
    assert agent._pinned_steps
    agent._step_no = 3
    agent._post_action_relation_expand_compress(action, state)
    assert 2 in agent._collapsed_expand_steps
    assert 2 not in agent._pinned_steps
    # Re-offered categories can legitimately be reopened after consumption.
    current = agent._schema_surface(state, SchemaScope("entity_set", "S0"))
    assert category in current["visible_category_ids"]
    state.clear()
    state.update(copy.deepcopy(snapshot_state))
    agent._restore_expand_runtime_state(snapshot_runtime)
    assert agent._snapshot_expand_runtime_state() == snapshot_runtime
    assert agent._schema_surface(state, SchemaScope("entity_set", "S0")) == disclosed


def _repeated_schema_observations(agent, state, *, second_scope="S0"):
    for step, scope_id in ((2, "S0"), (3, second_scope)):
        surface = agent._schema_surface(state, SchemaScope("entity_set", scope_id))
        record = schema_frontier_observation(surface["schema_frontier"], public_scope_id=scope_id)
        agent._obs_entries.append(ObservationRecord(
            step_idx=step, observation_id=f"O{step}",
            action_json=json.dumps({"name": "Expand", "args": {"from_set": scope_id,
                                                                    "category_ids": [f"ancestor{step}"]}}),
            text=f"original {step}", raw=f"original {step}", shown_sets={scope_id: record},
        ).to_dict())
        agent._pin_relation_expand_category_observation((1, "entity_set:" + scope_id), f"ancestor{step}", step)


def test_identical_refreshed_schema_copies_share_latest_pin_and_restore(agent_state):
    agent, state = agent_state
    _repeated_schema_observations(agent, state)
    # Prior refresh used to rewrite the nested frontier/text but leave these
    # compatibility projections describing a different, older menu.
    agent._obs_entries[0]["shown_sets"]["S0"]["visible_category_ids"] = ["stale.category"]
    agent._obs_entries[0]["shown_sets"]["S0"]["fields"] = ["stale.field"]
    before = agent._snapshot_expand_runtime_state()
    agent._refresh_schema_expand_observations(state, [SchemaScope("entity_set", "S0")])
    assert [entry["step_idx"] for entry in agent._obs_entries] == [3]
    assert 2 in agent._collapsed_expand_steps and 3 not in agent._collapsed_expand_steps
    assert set(agent._relation_expand_category_pin_steps.values()) == {3}
    assert agent._relation_expand_auto_pin_refcnt == {3: 2}
    assert "S0 field_groups=" in agent._obs_entries[0]["text"]
    assert agent._obs_entries[0]["shown_sets"]["S0"]["schema_frontier"]
    record = agent._obs_entries[0]["shown_sets"]["S0"]
    assert record["visible_category_ids"] == record["schema_frontier"]["visible_category_ids"]
    assert "stale.field" not in record["fields"]
    # Consuming only one ancestor must not hide the other one's public menu.
    agent._release_relation_expand_category_observation((1, "entity_set:S0"), "ancestor2")
    assert 3 in agent._pinned_steps and agent._obs_entries
    agent._release_relation_expand_category_observation((1, "entity_set:S0"), "ancestor3")
    assert not agent._obs_entries and 3 in agent._collapsed_expand_steps
    agent._restore_expand_runtime_state(before)
    assert agent._snapshot_expand_runtime_state() == before


@pytest.mark.parametrize("difference", ["scope", "visible_ids", "typed_values", "manual_pin", "other_pin"])
def test_schema_copy_coalescing_keeps_other_evidence_and_retention(agent_state, difference):
    agent, state = agent_state
    _repeated_schema_observations(agent, state, second_scope="S1" if difference == "scope" else "S0")
    if difference == "visible_ids":
        agent._obs_entries[0]["visible_set_ids"] = ["S1"]
    elif difference == "typed_values":
        agent._obs_entries[0]["typed_results"] = [{"value": "public proof"}]
    elif difference == "manual_pin":
        agent._manual_pinned_steps.add(2)
    elif difference == "other_pin":
        agent._increment_auto_pin_ref(2)
    agent._refresh_schema_expand_observations(state, [SchemaScope("entity_set", "S0"), SchemaScope("entity_set", "S1")])
    assert len(agent._obs_entries) == 2 and 2 not in agent._collapsed_expand_steps


def test_classset_disclosure_starts_from_catalog_without_a_set(agent_state):
    agent, _ = agent_state
    state = {"sets_meta": {}}
    action = {"name": "ClassSet", "args": {"type": "class.c0"}}
    probe = agent.build_catalog_navigation_probe(action, st=state)
    assert probe["next_expand_action"] == {
        "name": "Expand", "args": {"catalog_scope": "classes", "category_ids": ["classes.people"]},
    }
    observation = _expand(agent, state, "classes.people", catalog_scope="classes")
    assert "class.c0" in observation and "Class 0" in observation
    assert state["sets_meta"] == {}
    assert set(state["schema_navigation"]) == {"catalog:classes"}
    assert agent.build_catalog_navigation_probe(action, st=state)["all_ready"] is True


@pytest.mark.parametrize("name", ("Diff", "Intersect"))
def test_set_algebra_never_invents_a_schema_prerequisite(agent_state, name):
    agent, state = agent_state
    probe = agent.build_catalog_navigation_probe({"name": name, "args": {"sets": ["S0", "S1"]}}, st=state)
    assert probe["all_ready"] is True and probe["required"] is False
    assert probe["next_expand_action"] is None
    assert not agent.gfunc.inventory_calls
    assert "schema_navigation" not in state


def _commit_observation(agent, state, text, action=None):
    """The production finalizer and record shape, without fabricating authority."""
    evidence = agent._consume_step_evidence_for_observation(state)
    record = ObservationRecord(
        step_idx=agent._step_no,
        observation_id=f"O{agent._step_no}",
        action_json=json.dumps(action or {}, sort_keys=True),
        text=text,
        **evidence,
    ).to_dict()
    agent._obs_entries.append(record)
    agent._obs_by_step[agent._step_no] = text
    return record


def _publish_set(agent, state, set_id, step):
    agent._step_no = step
    agent._evidence_reset_for_step(step)
    text = "\n".join(agent._format_set_relation_surface_lines(state, set_id, state["sets_meta"][set_id]))
    return _commit_observation(agent, state, text)


def _authorization(agent, state, action):
    frontier = agent._build_evidence_frontier(phase="action", st=state)
    return authorize_visible_action(action, frontier)


def test_progressive_schema_pages_share_latest_observation_and_restore_prior_authority(agent_state):
    agent, state = agent_state
    _publish_set(agent, state, "S0", 1)
    first = {"name": "Expand", "args": {"from_set": "S0", "category_ids": ["field.metrics"]}}
    second = {"name": "Expand", "args": {"from_set": "S0", "category_ids": ["field.metrics.p02"]}}
    agent._step_no = 2
    agent._evidence_reset_for_step(2)
    _commit_observation(agent, state, agent._handle_expand_action(first, state)[0], first)
    agent._post_action_relation_expand_compress(first, state)
    before_runtime = agent._snapshot_expand_runtime_state()
    before_state = copy.deepcopy(state)
    agent._step_no = 3
    agent._evidence_reset_for_step(3)
    _commit_observation(agent, state, agent._handle_expand_action(second, state)[0], second)
    before_frontier = agent.evidence_frontier(st=state)
    agent._post_action_relation_expand_compress(second, state)
    assert 2 in agent._collapsed_expand_steps
    assert [entry["step_idx"] for entry in agent._obs_entries] == [1, 3]
    assert set(agent._relation_expand_category_pin_steps.values()) == {3}
    for field in ("field.f0", "field.f2"):
        action = {"name": "NodeFeature", "args": {"from_set": "S0", "attr": field}}
        assert authorize_visible_action(action, before_frontier).allowed
        assert _authorization(agent, state, action).allowed
    hidden = {"name": "NodeFeature", "args": {"from_set": "S0", "attr": "field.f4"}}
    assert not _authorization(agent, state, hidden).allowed
    assert _authorization(agent, state, {"name": "Expand", "args": {
        "from_set": "S0", "category_ids": ["field.metrics.p03"]}}).allowed
    state.clear()
    state.update(before_state)
    agent._restore_expand_runtime_state(before_runtime)
    assert agent._snapshot_expand_runtime_state() == before_runtime
    assert not _authorization(agent, state, {"name": "NodeFeature", "args": {
        "from_set": "S0", "attr": "field.f2"}}).allowed


@pytest.mark.parametrize("retained", ["manual", "feature_read", "independent_value"])
def test_schema_refresh_does_not_rewrite_independent_public_evidence(agent_state, retained):
    agent, state = agent_state
    _repeated_schema_observations(agent, state)
    entry = agent._obs_entries[0]
    if retained == "manual":
        agent._manual_pinned_steps.add(2)
    elif retained == "feature_read":
        entry["shown_sets"]["S0"]["feature_reads"] = {"field.f0": {
            "status": "complete", "complete": True, "values": [{"value": 120, "datatype": "type.int"}]}}
        entry["text"] += "\nfield.f0 = 120"
    else:
        entry["shown_sets"]["S0"]["feat_values"] = {"name": ["independent proof"]}
        entry["text"] += "\nindependent proof"
    before = copy.deepcopy(entry)
    agent._refresh_schema_expand_observations(state, [SchemaScope("entity_set", "S0")])
    assert entry == before and entry in agent._obs_entries
    assert 2 not in agent._collapsed_expand_steps


@pytest.mark.parametrize("value_count", [1, 500])
@pytest.mark.parametrize("block_guard", ["", "manual_pin", "invalid_text", "different_view", "different_scope"])
def test_structured_initial_menu_retires_only_schema_and_restores_all_values(agent_state, monkeypatch, value_count, block_guard):
    from tot.protocol.answers import answer_contract
    agent, state = agent_state
    values = [f"public value {i}" for i in range(value_count)]
    monkeypatch.setattr(agent, "_stage_progress_line", lambda state: "")
    monkeypatch.setattr(agent, "_large_set_observation_lines", lambda state: [])
    monkeypatch.setattr(agent, "_render_set_registry", lambda *a, **kw: [])
    monkeypatch.setattr(agent, "_format_set_creator_for_display", lambda *a: "fixture")
    agent.set_id_remap = False
    state['last_set_id'] = 'S0'
    state['sets_meta']['S0']['relation_surface_observation_step'] = 1
    agent._step_no = 1
    agent._evidence_reset_for_step(1)
    agent._pending_step_evidence['shown_sets']['S0'] = {
        'feat_keys': ['name'], 'feat_values': {'name': values}}
    facts = 'Public values: ' + json.dumps(values)
    text = agent._compose_observation(state, fallback_lines=[facts])
    first = _commit_observation(agent, state, text, {'name': 'RetrieveNode', 'args': {'keyword': 'fixture'}})
    assert first['presentation_blocks'] and facts in first['text']
    saved_state, saved_runtime = copy.deepcopy(state), agent._snapshot_expand_runtime_state()
    assert answer_contract.authorize(values, agent.evidence_frontier(st=state)).allowed
    if block_guard == "manual_pin":
        agent._manual_pinned_steps.add(1)
    elif block_guard == "invalid_text":
        first["text"] += "\nIndependent annotation"
    elif block_guard == "different_view":
        first["shown_sets"]["S0"]["schema_frontier"]["view_digest"] = "different-view"
    elif block_guard == "different_scope":
        next(block for block in first["presentation_blocks"] if block["kind"] == "schema")["scope_id"] = "S9"
    guarded_before = copy.deepcopy(first)
    expand = {'name': 'Expand', 'args': {'from_set': 'S0', 'category_ids': ['field.metrics']}}
    agent._step_no = 2
    agent._evidence_reset_for_step(2)
    _commit_observation(agent, state, agent._handle_expand_action(expand, state)[0], expand)
    agent._post_action_relation_expand_compress(expand, state)
    if block_guard:
        assert first == guarded_before
        return
    assert facts in first['text'] and 'Initial relation surface:' not in first['text']
    assert 'schema_frontier' not in first['shown_sets']['S0']
    assert first['shown_sets']['S0']['feat_values']['name'] == values
    assert answer_contract.authorize(values, agent.evidence_frontier(st=state)).allowed
    assert _authorization(agent, state, {'name': 'NodeFeature', 'args': {'from_set': 'S0', 'attr': 'field.f0'}}).allowed
    assert not _authorization(agent, state, {'name': 'NodeFeature', 'args': {'from_set': 'S0', 'attr': 'field.f4'}}).allowed
    state.clear()
    state.update(saved_state)
    agent._restore_expand_runtime_state(saved_runtime)
    assert agent._snapshot_expand_runtime_state() == saved_runtime
    assert 'Initial relation surface:' in agent._obs_entries[0]['text']
    assert answer_contract.authorize(values, agent.evidence_frontier(st=state)).allowed


def test_rendered_observations_authorize_exact_fields_and_revoke_consumed_pages(agent_state):
    agent, state = agent_state
    _publish_set(agent, state, "S0", 1)
    actions = (
        {"name": "Filter", "args": {"from_set": "S0", "attr": "field.f0", "op": ">", "value": 120}},
        {"name": "OrderBy", "args": {"from_set": "S0", "attr": "field.f0", "dir": "DESC"}},
        {"name": "NodeFeature", "args": {"from_set": "S0", "attr": "field.f0"}},
    )
    assert all(not _authorization(agent, state, action).allowed for action in actions)
    expand = {"name": "Expand", "args": {"from_set": "S0", "category_ids": ["field.metrics"]}}
    assert _authorization(agent, state, expand).allowed
    agent._step_no = 2
    agent._evidence_reset_for_step(2)
    text = agent._handle_expand_action(expand, state)[0]
    record = _commit_observation(agent, state, text, expand)
    assert "field.f0" in record["text"]
    assert record["shown_sets"]["S0"]["schema_frontier"]["entries"]
    for action in actions:
        result = _authorization(agent, state, action)
        assert result.allowed, result
    next_page = {"name": "Expand", "args": {"from_set": "S0", "category_ids": ["field.metrics.p02"]}}
    hidden_page = {"name": "Expand", "args": {"from_set": "S0", "category_ids": ["field.metrics.p03"]}}
    assert _authorization(agent, state, next_page).allowed
    assert not _authorization(agent, state, hidden_page).allowed
    agent._step_no = 3
    agent._post_action_relation_expand_compress(actions[0], state)
    _publish_set(agent, state, "S0", 3)
    assert all(not _authorization(agent, state, action).allowed for action in actions)
    assert not _authorization(agent, state, next_page).allowed
    assert _authorization(agent, state, expand).allowed


@pytest.mark.parametrize("style", ["legacy", "compact_v1"])
@pytest.mark.parametrize("mixed", [False, True])
def test_consumed_field_keeps_public_reopen_menu_and_read_value(agent_state, monkeypatch, style, mixed):
    from tot.protocol.prompt_contract import ObservationPresentationPolicy

    agent, state = agent_state
    agent.observation_presentation = ObservationPresentationPolicy(requested=style, effective=style)
    monkeypatch.setattr(agent, "_compact_identity_metadata", lambda value: {"id": value})
    monkeypatch.setattr(agent, "_format_set_creator_for_display", lambda *args: "fixture")
    monkeypatch.setattr(agent, "_stage_progress_line", lambda *args: "")
    monkeypatch.setattr(agent, "_large_set_observation_lines", lambda *args: [])
    monkeypatch.setattr(agent, "_render_set_registry", lambda *args, **kwargs: [])
    state["last_set_id"] = "S0"
    state["sets_meta"]["S0"]["relation_surface_observation_step"] = 1
    agent._evidence_reset_for_step(1)
    if mixed:
        text = agent._compose_observation(state, fallback_lines=["Independent public result"])
        initial = _commit_observation(agent, state, text)
    else:
        initial = _publish_set(agent, state, "S0", 1)
    independent_blocks = copy.deepcopy([block for block in initial.get("presentation_blocks", ())
                                       if block["kind"] not in {"schema", "retired_schema"}])
    independent_results = copy.deepcopy(initial.get("typed_results", []))
    expand = {"name": "Expand", "args": {"from_set": "S0", "category_ids": ["field.metrics"]}}
    agent._step_no = 2
    agent._evidence_reset_for_step(2)
    _commit_observation(agent, state, agent._handle_expand_action(expand, state)[0], expand)
    agent._post_action_relation_expand_compress(expand, state)
    if mixed:
        assert any(block["kind"] == "retired_schema" for block in initial["presentation_blocks"])
    read = {"name": "NodeFeature", "args": {"from_set": "S0", "attr": "field.f0"}}
    assert _authorization(agent, state, read).allowed
    saved_state, saved_runtime = copy.deepcopy(state), agent._snapshot_expand_runtime_state()
    inventory_calls = len(agent.gfunc.inventory_calls)
    agent._step_no = 3
    agent._evidence_reset_for_step(3)
    agent._evidence_record_set_feature("S0", "field.f0", [1234])
    _commit_observation(agent, state, "S0.field.f0 = 1234", read)
    agent._post_action_relation_expand_compress(read, state)

    # Consuming the field still revokes its capability. Its publicly printed
    # remaining menu, rather than private navigation state, permits reopening.
    assert not _authorization(agent, state, read).allowed
    assert _authorization(agent, state, expand).allowed
    assert not _authorization(agent, state, {"name": "NodeFeature", "args": {
        "from_set": "S0", "attr": "field.f4"}}).allowed
    target = {"name": "Filter", "args": {"from_set": "S0", "attr": "field.f0", "op": ">", "value": 1234}}
    grounding = agent.offline_grounding_plan(target, st=state)
    assert grounding.status == "prerequisites" and grounding.next_action == expand
    assert len(agent.gfunc.inventory_calls) == inventory_calls
    assert [block for block in initial.get("presentation_blocks", ())
            if block["kind"] not in {"schema", "retired_schema"}] == independent_blocks
    assert initial.get("typed_results", []) == independent_results
    if mixed:
        assert initial["text"] == ObservationRecord.render_blocks(initial["presentation_blocks"])
    agent._step_no = 4
    agent._evidence_reset_for_step(4)
    _commit_observation(agent, state, agent._handle_expand_action(expand, state)[0], expand)
    agent._post_action_relation_expand_compress(expand, state)
    assert _authorization(agent, state, target).allowed
    assert not _authorization(agent, state, {"name": "NodeFeature", "args": {
        "from_set": "S0", "attr": "field.f4"}}).allowed
    assert len(agent.gfunc.inventory_calls) == inventory_calls

    state.clear()
    state.update(saved_state)
    agent._restore_expand_runtime_state(saved_runtime)
    assert _authorization(agent, state, read).allowed
    assert not _authorization(agent, state, target).allowed  # The future read value was restored away.


def test_entity_schema_payload_survives_observation_finalization(agent_state):
    agent, state = agent_state
    agent._step_no = 1
    agent._evidence_reset_for_step(1)
    surface = agent._schema_surface(state, SchemaScope("entity", "entity.a"))
    agent._record_schema_surface(surface)
    _commit_observation(agent, state, "\n".join(render_schema_frontier(surface["schema_frontier"])))
    action = {"name": "NodeFeature", "args": {"id": "entity.a", "attr": "field.f0"}}
    assert not _authorization(agent, state, action).allowed
    agent._step_no = 2
    agent._evidence_reset_for_step(2)
    text = _expand(agent, state, "field.metrics", node_ids=["entity.a"])
    record = _commit_observation(agent, state, text)
    payload = record["shown_nodes"]["entity.a"]["schema_frontier"]
    assert payload["scope"] == {"kind": "entity", "id": "entity.a"}
    assert "field.f0" in {entry["public_id"] for entry in payload["entries"]}
    assert agent._pending_step_evidence is None
    assert _authorization(agent, state, action).allowed


def test_identity_only_observation_does_not_fabricate_an_empty_schema_frontier(agent_state):
    agent, state = agent_state
    agent._evidence_reset_for_step(1)
    agent._evidence_add_feat_value("entity.a", "name", ["A"])
    record = _commit_observation(agent, state, '[entity.a] name="A"')
    assert "schema_frontier" not in record["shown_nodes"]["entity.a"]
    frontier = agent._build_evidence_frontier(phase="action", st=state)
    assert "entity.a" in frontier.entities
    assert "entity:entity.a" not in frontier.schema_frontiers


def test_member_preview_does_not_implicitly_read_or_publish_filter_values(agent_state):
    agent, state = agent_state
    agent._label_for = lambda node_id: "Entity A"
    agent._safe_node_type = lambda node_id: "class.c0"
    agent.gfunc.get_feature = lambda *args: pytest.fail("identity preview read a feature")
    agent._evidence_reset_for_step(1)
    text = "\n".join(agent._sample_member_lines(
        ["entity.a"], attr_hint="field.f0", record_evidence=True,
    ))
    assert "Entity A" in text and "field.f0" not in text
    record = _commit_observation(agent, state, text)
    assert "field.f0" not in record["shown_nodes"]["entity.a"]["feat_values"]


def test_member_schema_menu_does_not_fetch_values_or_relation_counts(agent_state):
    agent, state = agent_state
    agent._current_state_for_evidence = lambda: state
    agent._label_for = lambda node_id: "Entity A"
    agent._safe_node_type = lambda node_id: "class.c0"
    agent.gfunc._get_node_data = lambda *args: pytest.fail("preview fetched complete node data")
    agent.gfunc.list_relations_with_counts = lambda *args: pytest.fail("preview queried relation counts")
    text = "\n".join(agent._render_set_op_member_details(["entity.a"], st=state))
    assert "Entity A" in text and "field.metrics" in text and "relation.people" in text
    assert "schema=[" not in text


@pytest.mark.parametrize("extra", [{}, {"hidden_parameter": True}])
def test_finish_submission_keeps_structure_validation_and_offline_evidence_audit(agent_state, extra):
    agent, state = agent_state
    agent.evidence_finish_gate = False
    agent.debug_log = []
    action = {"name": "Finish", "args": {"final answer": "secret_not_observed", **extra}}
    assert not _authorization(agent, state, action).allowed
    result = agent._exec_single(action, state)
    if extra:
        assert result[1] is False
        assert state["last_err_code"] == "action_unknown_argument:Finish:hidden_parameter"
    else:
        assert result[1] is True and result[2] == "secret_not_observed"
        assert "last_err_code" not in state
        assert state["__last_action_grounding__"]["requirements_complete"] is False


def test_finish_rejects_extra_arguments_even_with_an_observed_answer(agent_state):
    agent, state = agent_state
    agent.evidence_finish_gate = False
    agent.debug_log = []
    agent._evidence_reset_for_step(1)
    agent._evidence_add_feat_value("entity.a", "name", ["Public answer"])
    _commit_observation(agent, state, '[entity.a] name="Public answer"')
    action = {"name": "Finish", "args": {"final answer": "Public answer"}}
    assert _authorization(agent, state, action).allowed
    action["args"]["hidden_parameter"] = True
    result = agent._exec_single(action, state)
    assert result[1] is False
    assert state["last_err_code"] == "action_unknown_argument:Finish:hidden_parameter"
    assert state["__last_action_grounding__"]["allowed"] is False
    assert state["__last_action_grounding__"]["grounding_action"] == action


def test_initial_catalog_and_expanded_catalog_authorize_classset_without_set(agent_state):
    agent, _ = agent_state
    state = {"sets_meta": {}}
    initial = agent._schema_surface(state, SchemaScope("catalog", "classes"))
    # These are the actual constructor's public initial-catalog inputs, both
    # produced by shared render/projection owners, not hand-authored evidence.
    agent._class_catalog_initial_record = schema_frontier_observation(initial["schema_frontier"])
    agent._class_pool_prompt_block = "\n".join(render_schema_frontier(initial["schema_frontier"]))
    class_action = {"name": "ClassSet", "args": {"type": "class.c0"}}
    expand = {"name": "Expand", "args": {"catalog_scope": "classes", "category_ids": ["classes.people"]}}
    assert not _authorization(agent, state, class_action).allowed
    assert _authorization(agent, state, expand).allowed
    agent._step_no = 2
    agent._evidence_reset_for_step(2)
    text = agent._handle_expand_action(expand, state)[0]
    record = _commit_observation(agent, state, text, expand)
    assert "classes" in record["shown_catalogs"]
    assert _authorization(agent, state, class_action).allowed
    assert not state["sets_meta"]


def test_fixed_catalog_view_reused_across_episodes_but_navigation_is_fresh(agent_state):
    agent, _ = agent_state
    first = {"sets_meta": {}}
    scope = SchemaScope("catalog", "classes")
    navigator, view, state, record, _frontier = agent._schema_context(first, scope)
    initial = navigator.frontier(view, state).to_runtime_dict()
    expanded = navigator.apply_expand(view, state, "classes.people")
    assert expanded.ok
    record["state"] = expanded.state.to_dict()
    agent._step_no = 7
    agent.question = "A different question must not change the fixed catalog."
    second = {"sets_meta": {}}
    _, reused, fresh_state, fresh_record, _frontier = agent._schema_context(second, scope)
    assert len(agent.gfunc.inventory_calls) == 1
    assert reused is view
    assert navigator.frontier(reused, fresh_state).to_runtime_dict() == initial
    assert fresh_record["source_step"] == 7
    assert fresh_record["state"] is not record["state"]
    assert fresh_state.expanded_category_ids == ()
    assert record["state"]["expanded_category_ids"] == ["classes.people"]


def test_incomplete_catalog_and_dynamic_sets_are_not_cached_across_contexts(agent_state, monkeypatch):
    agent, template = agent_state
    read = agent.gfunc.schema_inventory
    monkeypatch.setattr(agent.gfunc, "schema_inventory", lambda **kw: replace(read(**kw), complete=False))
    for _ in range(2):
        _, view, _, _, _frontier = agent._schema_context({"sets_meta": {}}, SchemaScope("catalog", "classes"))
        assert not view.inventory_complete
    assert len(agent.gfunc.inventory_calls) == 2
    assert getattr(agent, "_schema_catalog_projection", None) is None
    monkeypatch.setattr(agent.gfunc, "schema_inventory", read)
    for _ in range(2):
        agent._schema_context(copy.deepcopy(template), SchemaScope("entity_set", "Ssmall"))
    assert len(agent.gfunc.inventory_calls) == 4
    assert getattr(agent, "_schema_catalog_projection", None) is None


def test_catalog_cache_pins_backend_taxonomy_and_scope_identity(agent_state):
    agent, _ = agent_state
    scope = SchemaScope("catalog", "classes")
    _, old_view, _, _, _frontier = agent._schema_context({"sets_meta": {}}, scope)
    old_backend = agent.gfunc
    replacement = ExplicitSchemaBackend()
    replacement.taxonomy = old_backend.taxonomy
    agent.gfunc = replacement
    _, other_view, _, _, _frontier = agent._schema_context({"sets_meta": {}}, scope)
    assert len(replacement.inventory_calls) == 1 and other_view is not old_view
    replacement.taxonomy = replace(replacement.taxonomy, source_digest="new snapshot")
    agent._schema_navigator_instance = None
    _, new_view, _, _, _frontier = agent._schema_context({"sets_meta": {}}, scope)
    assert len(replacement.inventory_calls) == 2
    assert new_view.taxonomy_digest != old_view.taxonomy_digest
    other_scope = SchemaScope("catalog", "other-fixed-catalog")
    agent._schema_context({"sets_meta": {}}, other_scope)
    assert len(replacement.inventory_calls) == 3
    assert agent._schema_catalog_projection[other_scope.id][2] == other_scope
    agent._schema_context({"sets_meta": {}}, scope)
    assert len(replacement.inventory_calls) == 3  # Alternating catalogs do not evict each other.


def test_real_kqa_snapshot_preserves_complete_members_and_fact_scopes(agent_state):
    from tot.agent.kqapro_graph_funcs import KQAProGraphFuncs

    agent, _ = agent_state
    agent.gfunc = KQAProGraphFuncs(kb_data={
        "concepts": {"Q10": {"name": "Person", "instanceOf": []}},
        "entities": {
            "Q1": {"name": "A", "instanceOf": ["Q10"], "relations": [], "attributes": [
                {"key": "date of birth", "value": {"type": "year", "value": 1912},
                 "qualifiers": {"point in time": [{"type": "year", "value": 2000}]}},
                {"key": "area", "value": {"type": "quantity", "value": 72591, "unit": "square kilometre"},
                 "qualifiers": {"start time": [{"type": "year", "value": 1999}]}},
            ]},
            "Q2": {"name": "B", "instanceOf": ["Q10"], "relations": [], "attributes": [
                {"key": "date of death", "value": {"type": "year", "value": 1965}, "qualifiers": {}},
            ]},
        },
    })
    state = {"sets_meta": {"S0": {
        "handle_kind": "entity_set", "members": ["Q1"], "members_limited": True,
        "size": 2, "exact_size": 2,
        "backend_expr": {"op": "snapshot", "kind": "entity_set", "items": ["Q1", "Q2"],
                         "item_facts": {"Q1": ["a:Q1:0"]}},
    }}}
    record = _publish_set(agent, state, "S0", 1)
    assert "attr:date of death" in record["text"]  # Q2 is not in the preview.
    assert "qual:point in time" in record["text"]
    assert "qual:start time" not in record["text"]  # Unmatched sibling fact.
    assert "72591" not in record["text"] and "1965" not in record["text"]
    frontiers = record["shown_sets"]["S0"]["schema_frontiers"]
    assert {surface["scope"]["kind"] for surface in frontiers} == {"entity_set", "fact_set"}
    assert state["schema_navigation"]["entity_set:S0"]["view"]["inventory_complete"] is True
    assert state["schema_navigation"]["fact_set:S0"]["view"]["inventory_complete"] is True
    action = {"name": "MatchFact", "args": {
        "from_set": "S0", "scope": "qualifier", "qualifier_key": "qual:point in time",
        "op": "=", "value": "2000", "value_type": "year", "output": "current",
    }}
    result = _authorization(agent, state, action)
    assert result.allowed, result
    wrong_scope = {"name": "MatchFact", "args": {
        "from_set": "S0", "scope": "attribute", "key": "qual:point in time", "value": "2000", "op": "=",
    }}
    assert not _authorization(agent, state, wrong_scope).allowed
    assert _authorization(agent, state, {
        "name": "NodeFeature", "args": {"from_set": "S0", "attr": "attr:date of death"},
    }).allowed


def test_catalog_disclosure_does_not_claim_an_unrendered_set_registry(agent_state, monkeypatch):
    from tot.protocol.evidence import EvidenceFrontierBuilder, ObservationRecord
    agent, state = agent_state
    agent.set_id_remap = False
    agent._evidence_reset_for_step(1)
    public = agent._schema_surface(state, SchemaScope('catalog', 'classes'))
    agent._record_schema_surface(public)
    evidence = agent._consume_step_evidence_for_observation(state)
    assert evidence['visible_set_ids'] == []
    record = ObservationRecord(1, 'O1', '{}', 'Public catalog', shown_catalogs=evidence['shown_catalogs']).to_dict()
    assert not EvidenceFrontierBuilder.from_observation_records(entries=[record], question='Which class?').sets
    monkeypatch.setattr(agent, '_next_stage_target', lambda: None)
    monkeypatch.setattr(agent, '_format_set_creator_for_display', lambda *args: 'public creator')
    agent._evidence_reset_for_step(2)
    lines = agent._render_set_registry(state, highlight='S0', show_preview=False)
    assert any('S0 :=' in line for line in lines)
    assert agent._consume_step_evidence_for_observation(state)['visible_set_ids'] == ['S0']
