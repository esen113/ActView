"""Behavioral checks for compact disclosure, using real navigation/authority."""
from dataclasses import replace
from functools import lru_cache

import pytest

from tot.ontology.schema_taxonomy import SchemaPathPart, build_schema_taxonomy
from tot.protocol.authorization import authorize
from tot.protocol.catalog import (
    SchemaBinding, SchemaEntry, SchemaInventory, SchemaNavigationState,
    SchemaNavigator, SchemaScope, schema_frontier_delta,
)
from tot.protocol.evidence import EvidenceFrontierBuilder, schema_frontier_observation
from tot.protocol.profiles import profile_registry
from tot.protocol.prompt_contract import ObservationPresentationPolicy
from tot.protocol.schema_display import render_schema_frontier


@lru_cache
def _taxonomy():
    entries = tuple(
        SchemaEntry(f"relation.{i:02}", ("hop", "filter", "project"),
                    label=f"Relation {i}", directions=("forward", "reverse"))
        for i in range(21)
    ) + tuple(
        SchemaEntry(f"feature.{i:02}", ("filter", "order", "project"),
                    label=f"Feature {i}", value_types=("type.int",))
        for i in range(21)
    )
    return build_schema_taxonomy(
        entries, provider_id="compact-fixture", namespace="compact",
        paths={entry.public_id: (SchemaPathPart("public", "Public schema"),) for entry in entries},
    )


def _view(relations=21, features=21):
    taxonomy = _taxonomy()
    entries = tuple(taxonomy.entry(f"relation.{i:02}") for i in range(relations))
    entries += tuple(taxonomy.entry(f"feature.{i:02}") for i in range(features))
    bindings = []
    for entry in entries:
        bindings.append(SchemaBinding(entry.public_id, entry.capabilities,
                                      "forward" if "hop" in entry.capabilities else "",
                                      entry.value_types))
        if "hop" in entry.capabilities:
            bindings.append(SchemaBinding(entry.public_id, ("hop",), "reverse"))
    return SchemaInventory(SchemaScope("entity_set", "S0"), entries, tuple(bindings),
                           complete=True, mode="fixture", source_digest="fixture").schema_view(taxonomy.digest)


def _frontier(view):
    navigator = SchemaNavigator(_taxonomy(), presentation_style="compact_v1")
    state = navigator.initial_state(view)
    return navigator, state, navigator.frontier(view, state)


def _evidence(frontier):
    return EvidenceFrontierBuilder.from_observation_records(
        entries=[{"observation_id": "O1", "shown_sets": {
            "S0": schema_frontier_observation(frontier),
        }}], question="Which items have a value greater than 2?",
    )


@pytest.mark.parametrize("members", [0, 1, 8, 9, 500])
@pytest.mark.parametrize("relations", [0, 1, 20, 21])
@pytest.mark.parametrize("features", [0, 1, 20, 21])
def test_member_size_and_unique_schema_groups_are_independent(members, relations, features):
    view = _view(relations, features)
    _, _, frontier = _frontier(view)
    expected = ({f"relation.{i:02}" for i in range(relations)} if relations <= 20 else set())
    expected |= {f"feature.{i:02}" for i in range(features)} if features <= 20 else set()
    assert set(frontier.visible_entry_ids) == expected
    evidence = _evidence(frontier)
    if features:
        action = {"name": "Filter", "args": {"from_set": "S0", "attr": "feature.00", "op": ">", "value": "2"}}
        assert authorize(action, evidence).allowed == (features <= 20)
    policy = ObservationPresentationPolicy(effective="compact_v1")
    assert policy.show_members(count=members, complete=True, text_chars=members * 20) == (members <= 8)
    assert policy.show_members(count=members, complete=True, text_chars=members * 20, explicit=True)
    text = "\n".join(render_schema_frontier(frontier))
    assert "mixed_schema" not in text
    assert all(text.count(identifier + " |") == 1 for identifier in expected)
    # Each direction retains its own rights, even when the entry is printed once.
    if relations and relations <= 20:
        assert "reverse: hop" in text
        assert "reverse: filter" not in text


def test_group_heavy_even_when_each_capability_is_small():
    full = _view(0, 21)
    bindings = tuple(replace(binding, capabilities=("order",) if i < 11 else ("project",))
                     for i, binding in enumerate(full.bindings))
    view = replace(full, bindings=bindings)
    navigator, state, frontier = _frontier(view)
    assert not frontier.entries and frontier.visible_category_ids
    assert navigator.next_disclosure(view, state, "feature.00", "order").status == "expand"


def test_all_capabilities_use_the_same_public_primary_path_and_consume_it():
    view = _view(21, 1)
    navigator, state, before = _frontier(view)
    relation = "relation.20"
    for _ in range(len(_taxonomy().categories) + 1):
        hop = navigator.next_disclosure(view, state, relation, "hop", direction="forward")
        filt = navigator.next_disclosure(view, state, relation, "filter", direction="forward")
        assert (hop.status, hop.category_id) == (filt.status, filt.category_id)
        if hop.status == "ready":
            break
        assert hop.category_id in navigator.frontier(view, state).visible_category_ids
        transition = navigator.apply_expand(view, state, hop.category_id)
        assert transition.ok
        state = transition.state
    else:
        pytest.fail("primary path is not reachable")
    after = navigator.frontier(view, state)
    assert relation in after.visible_entry_ids
    assert navigator.next_disclosure(view, state, relation, "filter", direction="reverse").reason == "schema_capability_mismatch"
    delta = schema_frontier_delta(before.to_runtime_dict(), after.to_runtime_dict())
    assert "feature.00" not in {entry["public_id"] for entry in delta["entries"]}
    assert "feature.00" in after.visible_entry_ids
    consumed = navigator.consume(view, state, relation, "filter", direction="forward")
    assert consumed.ok
    assert navigator.next_disclosure(view, consumed.state, relation, "hop", direction="forward").status == "expand"


def test_same_id_empty_direction_is_a_real_delta_and_requires_public_root():
    view = _view(1, 0)
    view = replace(view, bindings=tuple(replace(binding, availability="empty")
                                       if binding.direction == "reverse" else binding for binding in view.bindings))
    navigator, state, before = _frontier(view)
    assert before.visible_entry_ids == ("relation.00",)
    assert {binding.direction for binding in before.bindings} == {"forward"}
    decision = navigator.next_disclosure(view, state, "relation.00", "hop", direction="reverse")
    assert decision.status == "expand" and decision.category_id in before.visible_category_ids
    transition = navigator.apply_expand(view, state, decision.category_id)
    assert transition.ok
    after = navigator.frontier(view, transition.state)
    delta = schema_frontier_delta(before.to_runtime_dict(), after.to_runtime_dict())
    assert [entry["public_id"] for entry in delta["entries"]] == ["relation.00"]
    assert any(binding.get("availability") == "empty" for binding in delta["bindings"])
    text = "\n".join(render_schema_frontier(delta))
    assert "reverse: hop | proven_empty" in text
    schema_frontier_observation(after)
    with pytest.raises(ValueError):
        schema_frontier_observation(delta)


def test_catalog_roots_are_real_navigable_and_style_is_pinned():
    entry = SchemaEntry("class.particle", ("class_select",), label="Particle", scope_kinds=("catalog",))
    taxonomy = build_schema_taxonomy((entry,), provider_id="classes", namespace="classes",
                                    paths={entry.public_id: (SchemaPathPart("physics", "Physics"),)})
    inventory = SchemaInventory(SchemaScope("catalog", "classes"), (entry,),
                                (SchemaBinding(entry.public_id, entry.capabilities),), complete=True)
    view = inventory.schema_view(taxonomy.digest)
    navigator = SchemaNavigator(taxonomy, presentation_style="compact_v1")
    state = navigator.initial_state(view)
    before = navigator.frontier(view, state)
    assert not before.entries
    assert set(before.visible_category_ids) <= set(taxonomy.root_ids)
    decision = navigator.next_disclosure(view, state, entry.public_id, "class_select")
    assert decision.category_id in before.visible_category_ids
    after = navigator.apply_expand(view, state, decision.category_id)
    assert after.ok and navigator.frontier(view, after.state).visible_entry_ids == (entry.public_id,)
    assert SchemaNavigationState.from_dict(state.to_dict()) == state
    with pytest.raises(ValueError, match="presentation_style_mismatch"):
        SchemaNavigator(taxonomy).frontier(view, state)
    legacy = SchemaNavigator(taxonomy).initial_state(view).to_dict()
    assert "presentation_style" not in legacy


def test_policy_rejects_unsupported_profile_and_does_not_read_env_after_resolution(monkeypatch):
    monkeypatch.setenv("TOT_OBSERVATION_STYLE", "compact_v1")
    policy = ObservationPresentationPolicy.resolve(profile_registry.resolve("cwq", backend="freebase_sparql"))
    assert policy.compact
    monkeypatch.setenv("TOT_OBSERVATION_STYLE", "legacy")
    assert policy.compact
    with pytest.raises(ValueError, match="observation_style_unsupported"):
        ObservationPresentationPolicy.resolve(None, requested="compact_v1")
    assert not policy.show_members(count=1, complete=False, text_chars=1, explicit=True)
    assert not policy.show_members(count=1, complete=True, text_chars=12001)


def test_entity_and_fact_scopes_keep_distinct_children_of_shared_ancestor():
    # Both scopes legitimately use project and share the same frozen root.
    # Only global catalogs may fold to that root: Expand(from_set=S0) has no
    # scope-kind argument with which to resolve a duplicated root ID.
    entries = tuple(SchemaEntry(f"{kind}.{i}", ("project",), label=f"Field {i}",
                               scope_kinds=(kind,))
                    for kind in ("entity_set", "fact_set") for i in range(21))
    taxonomy = build_schema_taxonomy(entries, provider_id="dual", namespace="dual",
        paths={e.public_id: (SchemaPathPart(e.scope_kinds[0], e.scope_kinds[0]),)
               for e in entries})
    for style in ("legacy", "compact_v1"):
        navigator = SchemaNavigator(taxonomy, presentation_style=style)
        frontiers = []
        for kind in ("entity_set", "fact_set"):
            scoped = tuple(e for e in entries if kind in e.scope_kinds)
            view = SchemaInventory(SchemaScope(kind, "S0"), scoped,
                tuple(SchemaBinding(e.public_id, e.capabilities) for e in scoped),
                complete=True).schema_view(taxonomy.digest)
            state = navigator.initial_state(view)
            frontier = navigator.frontier(view, state)
            assert frontier.visible_category_ids
            assert not set(frontier.visible_category_ids).intersection(taxonomy.root_ids)
            for category in frontier.visible_category_ids:
                assert navigator.apply_expand(view, state, category).ok
            frontiers.append(frontier)
        assert not set(frontiers[0].visible_category_ids).intersection(frontiers[1].visible_category_ids)
