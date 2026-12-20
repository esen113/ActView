"""Consumed schema must describe the authorized action, not its original aliases."""

import copy

import pytest

from tot.protocol.catalog import (
    SchemaBinding, SchemaCategory, SchemaEntry, SchemaInventory,
    SchemaNavigationPolicy, SchemaScope, SchemaTaxonomy,
)
from tot.protocol.evidence import schema_frontier_observation
from tot.protocol.schema_display import render_schema_frontier
from tests.test_schema_graphagent_v2 import agent_state, _authorization, _commit_observation, _publish_set


class _TypeAliasBackend:
    def __init__(self):
        fields = (
            SchemaEntry("pred:instance_of", ("filter", "project"), label="Class membership", aliases=("type",), value_types=("entity",)),
            SchemaEntry("field.other", ("filter", "project"), label="Other field", value_types=("string",)),
        )
        classes = tuple(SchemaEntry(key, ("class_select",), label=label, scope_kinds=("catalog",))
                        for key, label in (("class.c0", "City"), ("class.c1", "Region"), ("class.c2", "Country")))
        self.taxonomy = SchemaTaxonomy(
            provider_id="public-type-alias-lifecycle-fixture", entries=(*fields, *classes), root_ids=("field", "classes"),
            categories=(
                SchemaCategory("field", ("filter", "project"), "Fields", child_ids=("field.types", "field.other")),
                SchemaCategory("field.types", ("filter", "project"), "Class fields", parent_id="field", entry_ids=("pred:instance_of",)),
                SchemaCategory("field.other", ("filter", "project"), "Other fields", parent_id="field", entry_ids=("field.other",)),
                SchemaCategory("classes", ("class_select",), "Classes", child_ids=("classes.places", "classes.other")),
                SchemaCategory("classes.places", ("class_select",), "Place classes", parent_id="classes", entry_ids=("class.c0", "class.c1")),
                SchemaCategory("classes.other", ("class_select",), "Other classes", parent_id="classes", entry_ids=("class.c2",)),
            ),
            policy=SchemaNavigationPolicy(direct_display_threshold=1, leaf_entry_budget=2, page_size=2),
        )

    def schema_taxonomy(self):
        return self.taxonomy

    def schema_inventory(self, *, scope, **kwargs):
        entries = tuple(entry for entry in self.taxonomy.entries
                        if ("class_select" in entry.capabilities) == (scope.kind == "catalog"))
        return SchemaInventory(scope, entries,
                               tuple(SchemaBinding(entry.public_id, entry.capabilities, value_types=entry.value_types) for entry in entries),
                               complete=True, mode="fixed_snapshot", source_digest="alias-lifecycle-fixture")


@pytest.mark.parametrize("use_alias", [False, True], ids=["canonical-wire", "public-type-alias"])
def test_consumption_releases_field_and_class_paths_of_the_authorized_filter(agent_state, use_alias):
    agent, state = agent_state
    agent.gfunc = _TypeAliasBackend()
    _publish_set(agent, state, "S0", 1)
    catalog = agent._schema_surface(state, SchemaScope("catalog", "classes"))
    agent._class_catalog_initial_record = schema_frontier_observation(catalog["schema_frontier"])
    agent._class_pool_prompt_block = "\n".join(render_schema_frontier(catalog["schema_frontier"]))

    expansions = (
        {"name": "Expand", "args": {"from_set": "S0", "category_ids": ["field.types"]}},
        {"name": "Expand", "args": {"catalog_scope": "classes", "category_ids": ["classes.places"]}},
    )
    for step, action in enumerate(expansions, start=2):
        agent._step_no = step
        agent._evidence_reset_for_step(step)
        assert _authorization(agent, state, action).allowed
        text = agent._handle_expand_action(action, state)[0]
        _commit_observation(agent, state, text, action)

    wire = {"name": "Filter", "args": {"from_set": "S0", "attr": "type" if use_alias else "pred:instance_of",
                                          "value": "City" if use_alias else "class.c0", "op": "=="}}
    decision = _authorization(agent, state, wire)
    assert decision.allowed
    assert decision.canonical_action["args"]["attr"] == "pred:instance_of"
    assert decision.canonical_action["args"]["value"] == "class.c0"
    assert agent.check_action_grounding(wire, phase="action", st=state) == (True, "")
    assert state["__last_action_grounding__"]["grounding_action"] == wire
    assert {2, 3}.issubset(agent._pinned_steps)
    before_state = copy.deepcopy(state)
    before_runtime = agent._snapshot_expand_runtime_state()
    agent._step_no = 4
    agent._post_action_relation_expand_compress(wire, state)

    assert {2, 3}.issubset(agent._collapsed_expand_steps)
    assert 2 not in agent._pinned_steps and 3 not in agent._pinned_steps
    assert "field.types" in agent._schema_surface(state, SchemaScope("entity_set", "S0"))["visible_category_ids"]
    assert "classes.places" in agent._schema_surface(state, SchemaScope("catalog", "classes"))["visible_category_ids"]
    state.clear()
    state.update(before_state)
    agent._restore_expand_runtime_state(before_runtime)
    assert {2, 3}.issubset(agent._pinned_steps)
    assert "pred:instance_of" in agent._schema_surface(state, SchemaScope("entity_set", "S0"))["schema_frontier"]["visible_entry_ids"]
    assert "class.c0" in agent._schema_surface(state, SchemaScope("catalog", "classes"))["schema_frontier"]["visible_entry_ids"]
    # Another action must not borrow the restored Filter attestation.
    agent._post_action_relation_expand_compress({"name": "Intersect", "args": {"sets": ["S0", "S1"]}}, state)
    assert {2, 3}.issubset(agent._pinned_steps)
    assert not {2, 3}.intersection(agent._collapsed_expand_steps)
