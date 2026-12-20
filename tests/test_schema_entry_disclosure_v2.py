from dataclasses import replace

import pytest

from tot.ontology.schema_taxonomy import SchemaPathPart, build_schema_taxonomy
from tot.protocol.authorization import authorize
from tot.protocol.catalog import (
    SchemaBinding, SchemaEntry, SchemaInventory, SchemaNavigator, SchemaScope,
)
from tot.protocol.evidence import EvidenceFrontierBuilder, schema_frontier_observation
from tot.protocol.grounding import grounding_planner


def _mixed_schema():
    fields = tuple(
        SchemaEntry(f"field.number{index:02d}", ("filter", "order", "project"),
                    label=f"Numeric field {index}", value_types=("type.int",),
                    directions=("forward",))
        for index in range(15)
    )
    relations = tuple(
        SchemaEntry(f"resource.link{index:02d}", ("filter", "hop", "project"),
                    label=f"Resource relation {index}", directions=("forward", "reverse"))
        for index in range(21)
    )
    entries = fields + relations
    taxonomy = build_schema_taxonomy(
        entries, provider_id="mixed-fixture", namespace="mixed-fixture",
        paths={entry.public_id: (SchemaPathPart("measurements", "Measurements"),)
               if entry in fields else (SchemaPathPart("references", "Resource references"),)
               for entry in entries},
    )
    bindings = tuple(SchemaBinding(entry.public_id, entry.capabilities, "forward", entry.value_types)
                     for entry in entries)
    inventory = SchemaInventory(SchemaScope("entity_set", "S0"), entries, bindings,
                                complete=True, mode="fixture")
    return taxonomy, inventory.schema_view(taxonomy.digest)


def _evidence(*frontiers):
    return EvidenceFrontierBuilder.from_observation_records(
        entries=[{"observation_id": "O1", "shown_sets": {
            frontier.scope_id: schema_frontier_observation(frontier) for frontier in frontiers
        }}], question="Which items have a value greater than 2?",
    )


def _filter(field="field.number00", scope="S0"):
    return {"name": "Filter", "args": {"from_set": scope, "attr": field, "op": ">", "value": "2"}}


def test_direct_order_entry_discloses_all_its_scoped_capabilities_without_another_expand():
    taxonomy, view = _mixed_schema()
    navigator = SchemaNavigator(taxonomy)
    state = navigator.initial_state(view)
    frontier = navigator.frontier(view, state)

    # Only order has a small inventory. The same exact fields must already be
    # usable by Filter and NodeFeature despite the larger filter/project pool.
    assert len(frontier.direct_entry_ids) == 15
    assert len(frontier.visible_entry_ids) == 15
    assert frontier.visible_category_ids
    entry = next(entry for entry in frontier.entries if entry.public_id == "field.number00")
    assert entry.capabilities == ("filter", "order", "project")
    assert entry.value_types == ("type.int",)
    assert all(binding == next(original for original in view.bindings
                               if original.entry_id == binding.entry_id
                               and original.direction == binding.direction)
               for binding in frontier.bindings)
    evidence = _evidence(frontier)
    for action, capability in (
        (_filter(), "filter"),
        ({"name": "OrderBy", "args": {"from_set": "S0", "attr": entry.public_id}}, "order"),
        ({"name": "NodeFeature", "args": {"from_set": "S0", "attr": entry.public_id}}, "project"),
    ):
        assert navigator.next_disclosure(view, state, entry.public_id, capability).status == "ready"
        plan = grounding_planner.plan(
            action, evidence,
            catalog_navigator=lambda _: pytest.fail("an exact public entry must not be redisclosed"),
        )
        assert plan.ready and not plan.prerequisites
        assert plan.authorization == authorize(action, evidence)
        assert plan.authorization.allowed


def test_disclosing_one_entry_never_discloses_hidden_entries_or_gold_values():
    taxonomy, view = _mixed_schema()
    navigator = SchemaNavigator(taxonomy)
    state = navigator.initial_state(view)
    frontier = navigator.frontier(view, state)
    hidden = "resource.link20"
    assert hidden not in frontier.visible_entry_ids
    assert not any(binding.entry_id == hidden for binding in frontier.bindings)
    assert navigator.next_disclosure(view, state, hidden, "filter").status == "expand"
    evidence = _evidence(frontier)
    assert authorize(_filter(hidden), evidence).reason == "setop_attr_not_visible"
    assert authorize(_filter(), evidence).allowed
    hidden_value = _filter()
    hidden_value["args"]["value"] = "314159"
    assert authorize(hidden_value, evidence).reason == "setop_value_not_visible"


def test_disclosed_entry_uses_view_capabilities_not_global_ones_or_another_scope():
    taxonomy, full_view = _mixed_schema()
    # This scope exposes the numeric field only for ordering; the taxonomy's
    # filter/project capabilities describe other scopes, not additional rights.
    binding = replace(full_view.bindings[0], capabilities=("order",))
    view = replace(full_view, set_id="Slimited", reachable_entry_ids=(binding.entry_id,),
                   bindings=(binding,))
    navigator = SchemaNavigator(taxonomy)
    frontier = navigator.frontier(view, navigator.initial_state(view))
    full_frontier = navigator.frontier(full_view, navigator.initial_state(full_view))
    assert frontier.bindings == (binding,)
    assert frontier.entries[0].capabilities == ("order",)
    evidence = _evidence(frontier, full_frontier)
    assert authorize(_filter(binding.entry_id), evidence).allowed
    assert authorize(_filter(binding.entry_id, "Slimited"), evidence).reason == "setop_attr_not_visible"


def test_reverse_scoped_binding_does_not_inherit_forward_filter_or_project():
    taxonomy, full_view = _mixed_schema()
    field = "resource.link00"
    binding = SchemaBinding(field, ("hop",), direction="reverse")
    reverse_view = replace(full_view, set_id="Sreverse", reachable_entry_ids=(field,), bindings=(binding,))
    navigator = SchemaNavigator(taxonomy)
    state = navigator.initial_state(reverse_view)
    frontier = navigator.frontier(reverse_view, state)
    assert frontier.bindings == (binding,)
    assert frontier.entries[0].capabilities == ("hop",)
    evidence = _evidence(frontier)
    assert authorize({"name": "ReverseHop", "args": {"from_set": "Sreverse", "rel": field}}, evidence).allowed
    assert not authorize({"name": "ForwardHop", "args": {"from_set": "Sreverse", "rel": field}}, evidence).allowed
    assert not authorize(_filter(field, "Sreverse"), evidence).allowed
    assert not authorize({"name": "NodeFeature", "args": {"from_set": "Sreverse", "attr": field}}, evidence).allowed
    assert navigator.next_disclosure(reverse_view, state, field, "filter").reason == "schema_capability_mismatch"


def test_all_bindings_of_a_visible_entry_keep_their_own_direction_and_capabilities():
    taxonomy, full_view = _mixed_schema()
    field = "resource.link00"
    bindings = tuple(
        SchemaBinding(binding.entry_id, ("hop",), direction="reverse")
        for binding in full_view.bindings if binding.entry_id.startswith("resource.")
    ) + (SchemaBinding(field, ("filter",), direction="forward"),)
    view = replace(full_view, reachable_entry_ids=tuple(binding.entry_id for binding in bindings), bindings=bindings)
    navigator = SchemaNavigator(taxonomy)
    frontier = navigator.frontier(view, navigator.initial_state(view))
    assert frontier.visible_entry_ids == (field,)
    assert set(frontier.bindings) == {binding for binding in view.bindings if binding.entry_id == field}
    assert not any(binding.supports("filter", direction="reverse") for binding in frontier.bindings)
    assert not any(binding.supports("project") for binding in frontier.bindings)
