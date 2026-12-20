from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Mapping

import pytest

from tot.agent.schema_catalog_provider_v2 import (
    KQAPRO_CAPABILITY_MAPPING_VERSION,
    KQAPRO_SCHEMA_PROVIDER_ID,
    KQAProSchemaCatalogProviderV2,
    kqapro_schema_inventory,
    kqapro_schema_taxonomy,
)
from tot.protocol.catalog import SchemaNavigator, SchemaScope


ATOMIC_PAGE_PARENTS = {
    "kqapro.rel.biographical-relationships-1aa07fd5."
    "identifiers-and-attributes-2c64a546": 2,
    "kqapro.attr.media-and-content-metadata-103ad47a."
    "media-and-content-types-b02513a0": 3,
    "kqapro.qual.academic-and-educational-information-9581254d": 2,
}

FORBIDDEN_PUBLIC_KEYS = {
    "example",
    "examples",
    "value",
    "values",
    "value_example",
    "value_examples",
    "frequency",
    "frequencies",
    "occurrence_count",
}


@pytest.fixture(scope="module")
def provider() -> KQAProSchemaCatalogProviderV2:
    return KQAProSchemaCatalogProviderV2()


def _mapping_keys(value: Any) -> set[str]:
    if isinstance(value, Mapping):
        output = {str(key) for key in value}
        for child in value.values():
            output.update(_mapping_keys(child))
        return output
    if isinstance(value, (list, tuple)):
        output: set[str] = set()
        for child in value:
            output.update(_mapping_keys(child))
        return output
    return set()


def test_kqapro_v2_imports_all_frozen_keys_once_with_role_capabilities(
    provider: KQAProSchemaCatalogProviderV2,
) -> None:
    taxonomy = provider.taxonomy()
    public_ids = tuple(entry.public_id for entry in taxonomy.entries)

    assert taxonomy.provider_id == KQAPRO_SCHEMA_PROVIDER_ID
    assert len(public_ids) == 1269
    assert len(public_ids) == len(set(public_ids))
    assert sum(public_id.startswith("rel:") for public_id in public_ids) == 363
    assert sum(public_id.startswith("attr:") for public_id in public_ids) == 629
    assert sum(public_id.startswith("qual:") for public_id in public_ids) == 275
    assert sum(public_id.startswith("pred:") for public_id in public_ids) == 2

    for entry in taxonomy.entries:
        role = entry.public_id.split(":", 1)[0]
        if role == "rel":
            assert entry.capabilities == ("hop", "project")
        elif role == "attr":
            assert entry.capabilities == ("filter", "order", "project")
        elif role == "qual":
            assert entry.capabilities == ("filter", "project", "qualify")

    assert taxonomy.entry("pred:name").capabilities == ("project",)
    assert taxonomy.entry("pred:instance_of").capabilities == (
        "filter",
        "project",
    )
    assert provider.artifact_metadata["capability_mapping_version"] == (
        KQAPRO_CAPABILITY_MAPPING_VERSION
    )
    assert provider.artifact_metadata["schema_slice"] == [
        "attr",
        "pred",
        "qual",
        "rel",
    ]
    assert provider.artifact_metadata["class_taxonomy_included"] is False


def test_kqapro_v2_digest_and_views_are_stable(
    provider: KQAProSchemaCatalogProviderV2,
) -> None:
    taxonomy = provider.taxonomy()
    second = KQAProSchemaCatalogProviderV2().taxonomy()

    assert taxonomy.digest == second.digest
    assert len(taxonomy.digest) == 64
    assert taxonomy.source_digest == second.source_digest
    assert len(taxonomy.source_digest) == 64
    artifact_digests = provider.artifact_metadata["artifact_digests"]
    assert set(artifact_digests) == {
        "audit.json",
        "inventory.jsonl",
        "manifest.json",
        "relations.jsonl",
        "taxonomy.json",
    }
    assert all(
        len(digest) == 64 and set(digest) <= set("0123456789abcdef")
        for digest in artifact_digests.values()
    )

    first_view = provider.view(
        "S1",
        ("pred:name", "attr:title", "pred:instance_of"),
    )
    reordered_view = provider.view(
        "S1",
        ("pred:instance_of", "pred:name", "attr:title"),
    )
    assert first_view == reordered_view
    assert first_view.reachable_entry_ids == (
        "attr:title",
        "pred:instance_of",
        "pred:name",
    )

    with pytest.raises(ValueError, match="kqapro_schema_view_entry_unknown"):
        provider.view("S1", ("attr:not-in-the-frozen-artifact",))


def test_kqapro_attr_has_one_entry_and_one_shared_capability_path(
    provider: KQAProSchemaCatalogProviderV2,
) -> None:
    taxonomy = provider.taxonomy()
    public_id = "attr:title"

    assert sum(entry.public_id == public_id for entry in taxonomy.entries) == 1
    paths = {
        taxonomy.path_for(public_id, capability)
        for capability in ("filter", "order", "project")
    }
    assert paths == {
        (
            "kqapro.attr",
            "kqapro.attr.media-and-content-metadata-103ad47a",
            "kqapro.attr.media-and-content-metadata-103ad47a."
            "media-and-content-types-b02513a0",
            "kqapro.attr.media-and-content-metadata-103ad47a."
            "media-and-content-types-b02513a0.p03",
        )
    }

    # Both built-ins retain one canonical entry. Their shared projection path
    # stays on the frozen root, while instance_of's additional semantics use
    # the deterministic v2 supplemental root.
    assert sum(
        entry.public_id == "pred:instance_of" for entry in taxonomy.entries
    ) == 1
    assert taxonomy.path_for("pred:instance_of", "project") == (
        "kqapro.pred",
    )
    assert taxonomy.path_for("pred:instance_of", "filter") == (
        "kqapro.pred.instance-of-filter-v2",
    )
    assert taxonomy.path_for("pred:instance_of", "class_select") == ()


def test_kqapro_atomic_fallbacks_are_fixed_bounded_pages(
    provider: KQAProSchemaCatalogProviderV2,
) -> None:
    taxonomy = provider.taxonomy()

    assert taxonomy.policy.leaf_entry_budget == 8
    assert taxonomy.policy.page_size == 8
    assert taxonomy.policy.max_children_per_category == 18
    assert provider.artifact_metadata["artifact_max_children"] == 18
    assert provider.artifact_metadata["derived_atomic_page_count"] == 7

    page_ids: list[str] = []
    for parent_id, expected_page_count in ATOMIC_PAGE_PARENTS.items():
        parent = taxonomy.category(parent_id)
        assert parent is not None
        assert len(parent.page_ids) == expected_page_count
        assert parent.child_ids == ()
        assert parent.entry_ids == ()
        assert parent.page_ids == tuple(
            f"{parent_id}.p{index:02d}"
            for index in range(1, expected_page_count + 1)
        )
        page_ids.extend(parent.page_ids)

        flattened: list[str] = []
        for index, page_id in enumerate(parent.page_ids, 1):
            page = taxonomy.category(page_id)
            assert page is not None
            assert page.is_page is True
            assert page.page_index == index
            assert 1 <= len(page.entry_ids) <= 8
            assert page.entry_ids == tuple(sorted(page.entry_ids))
            flattened.extend(page.entry_ids)
        assert flattened == sorted(flattened)

    assert {
        category.category_id
        for category in taxonomy.categories
        if category.is_page
    } == set(page_ids)
    assert max(
        len(category.entry_ids)
        for category in taxonomy.categories
        if category.is_page
    ) <= 8


def test_kqapro_paged_disclosure_exposes_only_one_next_page(
    provider: KQAProSchemaCatalogProviderV2,
) -> None:
    taxonomy = provider.taxonomy()
    view = provider.view(
        "S-full",
        (entry.public_id for entry in taxonomy.entries if "entity_set" in entry.scope_kinds),
    )
    navigator = SchemaNavigator(taxonomy)
    state = navigator.initial_state(view)
    target = "attr:title"

    while True:
        frontier = navigator.frontier(view, state)
        assert len(frontier.next_page_ids) <= 1
        decision = navigator.next_disclosure(view, state, target, "filter")
        if decision.status == "ready":
            break
        assert decision.ok is True
        assert decision.status == "expand"
        transition = navigator.apply_expand(view, state, decision.category_id)
        assert transition.ok is True
        state = transition.state

    assert target in navigator.frontier(view, state).visible_entry_ids


def test_kqapro_public_observation_metadata_never_leaks_values(
    provider: KQAProSchemaCatalogProviderV2,
) -> None:
    taxonomy = provider.taxonomy()
    view = provider.view("S-unknown")
    navigator = SchemaNavigator(taxonomy)
    frontier = navigator.frontier(view, navigator.initial_state(view))
    public_payload = {
        "artifact": provider.artifact_metadata,
        "view": view.to_dict(),
        "frontier": frontier.to_runtime_dict(),
        "entries": [entry.to_public_dict() for entry in taxonomy.entries],
        "categories": [
            {
                "category_id": category.category_id,
                "capabilities": list(category.capabilities),
                "label": category.label,
                "description": category.description,
                "is_page": category.is_page,
                "page_index": category.page_index,
            }
            for category in taxonomy.categories
        ],
    }

    assert not (_mapping_keys(public_payload) & FORBIDDEN_PUBLIC_KEYS)
    serialized = json.dumps(public_payload, ensure_ascii=False, sort_keys=True)
    # Representative concrete examples present only in frozen inventory's
    # private value_examples field must never enter a public observation.
    for concrete_value in ("4204", "U-0570", "B001RU311W"):
        assert concrete_value not in serialized


def test_missing_inventory_is_unknown_not_global_complete(provider) -> None:
    view = provider.view("S-unknown")
    assert view.reachable_entry_ids == ()
    assert view.inventory_complete is False
    with pytest.raises(ValueError, match="complete_inventory_missing"):
        provider.view("S-unknown", inventory_complete=True)
    with pytest.raises(ValueError, match="scope_mismatch"):
        provider.view("S-entity", ("qual:point in time",))


def test_schema_preserves_joint_types_units_dimensions_and_directions(provider) -> None:
    taxonomy = provider.taxonomy()
    birth = taxonomy.entry("attr:date of birth")
    assert birth.value_types == ("date", "year")
    area = taxonomy.entry("attr:area")
    assert "square kilometre" in area.units
    assert "square metre" in area.units
    assert "area_m2" in area.unit_families
    assert "square kilometre" not in area.unit_families
    assert all(
        set(entry.directions) <= {"forward", "reverse"}
        for entry in taxonomy.entries
    )
    assert any("reverse" in entry.directions for entry in taxonomy.entries)
    assert taxonomy.entry("qual:point in time").scope_kinds == ("fact_set",)


@pytest.fixture
def scoped_graph():
    return SimpleNamespace(
        canonical_id=str,
        concepts={
            "Q10": {"name": "Person", "instanceOf": []},
            "Q20": {"name": "Actor", "instanceOf": ["Q10"]},
        },
        entities={"Q1": {"name": "A"}, "Q2": {"name": "B"}},
        _attribute_facts={"Q1": ["a:Q1:0", "a:Q1:1"], "Q2": ["a:Q2:0"]},
        _relation_facts={"Q1": ["r:Q1:0"], "Q2": ["r:Q2:0"]},
        _facts={
            "a:Q1:0": {
                "kind": "attribute", "head": "Q1", "key": "date of birth",
                "value": {"type": "year", "value": 1912},
                "qualifiers": {"point in time": [{"type": "year", "value": 2000}]},
            },
            "a:Q1:1": {
                "kind": "attribute", "head": "Q1", "key": "area",
                "value": {"type": "quantity", "value": 72591, "unit": "square kilometre"},
                "qualifiers": {"unrelated qualifier": [{"type": "string", "value": "private"}]},
            },
            "a:Q2:0": {
                "kind": "attribute", "head": "Q2", "key": "date of birth",
                "value": {"type": "date", "value": "1930/2/3"}, "qualifiers": {},
            },
            "r:Q1:0": {
                "kind": "relation", "head": "Q1", "key": "spouse",
                "direction": "forward", "other": "Q2", "qualifiers": {},
            },
            "r:Q2:0": {
                "kind": "relation", "head": "Q2", "key": "spouse",
                "direction": "backward", "other": "Q1", "qualifiers": {},
            },
        },
    )


def test_entity_inventory_is_scoped_without_owner_qualifiers(scoped_graph) -> None:
    scope = SchemaScope(kind="entity_set", id="S1")
    inventory = kqapro_schema_inventory(
        scoped_graph, scope=scope, member_ids=("Q1", "Q2"), member_ids_complete=True,
    )
    assert inventory.complete is True
    entries = {entry.public_id: entry for entry in inventory.entries}
    assert set(entries) == {
        "attr:date of birth", "attr:area", "rel:spouse", "pred:name", "pred:instance_of",
    }
    assert entries["attr:date of birth"].value_types == ("date", "year")
    assert entries["attr:area"].unit_families == ("area_m2",)
    spouse = [binding for binding in inventory.bindings if binding.entry_id == "rel:spouse"]
    assert {binding.direction for binding in spouse} == {"forward", "reverse"}
    assert all(binding.capabilities == ("hop",) for binding in spouse)
    payload = json.dumps([entry.to_public_dict() for entry in inventory.entries])
    assert "72591" not in payload
    assert "1930/2/3" not in payload
    reordered = kqapro_schema_inventory(
        scoped_graph, scope=scope, member_ids=("Q2", "Q1", "Q1"), member_ids_complete=True,
    )
    assert inventory == reordered


def test_repeated_facts_reuse_representation_but_preserve_source_receipt(scoped_graph, monkeypatch):
    scope = SchemaScope("entity_set", "S1")
    original = kqapro_schema_inventory(scoped_graph, scope=scope,
        member_ids=("Q1", "Q2"), member_ids_complete=True)
    for index in (scoped_graph._attribute_facts, scoped_graph._relation_facts):
        for member, facts in index.items():
            index[member] = facts * 500
    calls = []
    build = KQAProSchemaCatalogProviderV2._schema_entry
    def counted(row, **kwargs):
        calls.append(row)
        return build(row, **kwargs)
    monkeypatch.setattr(KQAProSchemaCatalogProviderV2, "_schema_entry", staticmethod(counted))
    repeated = kqapro_schema_inventory(scoped_graph, scope=scope,
        member_ids=("Q1", "Q2"), member_ids_complete=True)
    assert len(calls) == 7  # Two public predicates and five distinct scoped fact shapes.
    assert repeated.entries == original.entries
    assert repeated.bindings == original.bindings
    assert repeated.complete == original.complete
    assert repeated.source_digest != original.source_digest


def test_builtin_public_aliases_resolve_to_one_static_and_scoped_entry(provider, scoped_graph) -> None:
    taxonomy = provider.taxonomy()
    inventory = kqapro_schema_inventory(scoped_graph, scope=SchemaScope("entity", "Q1"))
    entries = {entry.public_id: entry for entry in inventory.entries}
    expected = {
        "pred:name": ("name", "type.object.name", "fb:type.object.name"),
        "pred:instance_of": ("node_type", "type"),
    }
    for public_id, aliases in expected.items():
        entry = taxonomy.entry(public_id)
        assert entry is not None
        assert set(entry.aliases) == set(aliases)
        assert entries[public_id].aliases == entry.aliases
        for reference in aliases:
            assert entry.matches_public_reference(reference)
            assert taxonomy.entry(reference) is None
        assert "fact_set" not in entry.scope_kinds
    assert not taxonomy.entry("attr:title").matches_public_reference("title")


def test_qualifier_projection_shares_one_disclosure_path_and_fact_scope(provider, scoped_graph) -> None:
    taxonomy = provider.taxonomy()
    entry = taxonomy.entry("qual:point in time")
    assert entry.scope_kinds == ("fact_set",)
    assert len({taxonomy.path_for(entry.public_id, capability) for capability in entry.capabilities}) == 1
    inventory = kqapro_schema_inventory(
        scoped_graph, scope=SchemaScope("fact_set", "F1"),
        member_ids=("a:Q1:0",), member_ids_complete=True,
    )
    binding = next(binding for binding in inventory.bindings if binding.entry_id == entry.public_id)
    assert binding.capabilities == ("filter", "project", "qualify")
    entity = kqapro_schema_inventory(scoped_graph, scope=SchemaScope("entity", "Q1"))
    assert entry.public_id not in entity.reachable_entry_ids
    assert "pred:name" not in inventory.reachable_entry_ids


def test_fact_inventory_does_not_expand_to_entity_owner(scoped_graph) -> None:
    inventory = kqapro_schema_inventory(
        scoped_graph, scope=SchemaScope(kind="fact_set", id="F1"),
        member_ids=("a:Q1:0",), member_ids_complete=True,
    )
    assert inventory.complete is True
    assert {entry.public_id for entry in inventory.entries} == {
        "attr:date of birth", "qual:point in time",
    }
    assert all("hop" not in binding.capabilities for binding in inventory.bindings)
    relation = kqapro_schema_inventory(
        scoped_graph, scope=SchemaScope(kind="fact_set", id="F2"),
        member_ids=("r:Q1:0",), member_ids_complete=True,
    )
    assert relation.bindings[0].capabilities == ("project",)


def test_class_catalog_contains_real_concepts_not_membership_predicate(scoped_graph) -> None:
    inventory = kqapro_schema_inventory(
        scoped_graph, scope=SchemaScope(kind="catalog", id="classes"),
    )
    assert inventory.complete is True
    assert {entry.public_id for entry in inventory.entries} == {"Q10", "Q20"}
    assert all(entry.capabilities == ("class_select",) for entry in inventory.entries)
    assert all(entry.scope_kinds == ("catalog",) for entry in inventory.entries)


def test_partial_empty_unknown_and_single_entity_inventory(scoped_graph) -> None:
    scope = SchemaScope(kind="entity_set", id="S1")
    partial = kqapro_schema_inventory(scoped_graph, scope=scope, member_ids=("Q1",))
    assert partial.complete is False
    assert partial.mode == "partial_members_additive"
    unknown = kqapro_schema_inventory(
        scoped_graph, scope=scope, member_ids=("not-a-member",), member_ids_complete=True,
    )
    assert unknown.complete is False
    empty = kqapro_schema_inventory(scoped_graph, scope=scope, member_ids_complete=True)
    assert empty.complete is True
    assert set(empty.reachable_entry_ids) == {"pred:name", "pred:instance_of"}
    single = kqapro_schema_inventory(scoped_graph, scope=SchemaScope(kind="entity", id="Q1"))
    assert single.complete is True
    with pytest.raises(ValueError, match="scope_members_mismatch"):
        kqapro_schema_inventory(
            scoped_graph, scope=SchemaScope(kind="entity", id="Q1"), member_ids=("Q2",),
        )
    missing_indexes = SimpleNamespace(entities={"Q1": {}}, concepts={})
    incomplete = kqapro_schema_inventory(
        missing_indexes, scope=scope, member_ids=("Q1",), member_ids_complete=True,
    )
    assert incomplete.complete is False


def test_inventory_uses_real_graph_fact_index_without_evaluating_expression(monkeypatch) -> None:
    from tot.agent.kqapro_graph_funcs import KQAProGraphFuncs

    graph = KQAProGraphFuncs(kb_data={
        "concepts": {"Q10": {"name": "Person", "instanceOf": []}},
        "entities": {
            "Q1": {
                "name": "A", "instanceOf": ["Q10"], "relations": [],
                "attributes": [{
                    "key": "date of birth", "value": {"type": "year", "value": 1912},
                    "qualifiers": {"point in time": [{"type": "year", "value": 2000}]},
                }],
            },
        },
    })

    def forbidden(*args, **kwargs):
        raise AssertionError("inventory must not evaluate an expression or use unscoped menus")

    monkeypatch.setattr(graph, "_eval_expr", forbidden)
    monkeypatch.setattr(graph, "list_relations", forbidden)
    entity = kqapro_schema_inventory(graph, scope=SchemaScope(kind="entity", id="Q1"))
    assert entity.complete is True
    assert "qual:point in time" not in entity.reachable_entry_ids
    fact = kqapro_schema_inventory(
        graph, scope=SchemaScope(kind="fact_set", id="F1"),
        member_ids=("a:Q1:0",), member_ids_complete=True,
    )
    assert fact.reachable_entry_ids == ("attr:date of birth", "qual:point in time")
    assert next(binding for binding in fact.bindings if binding.entry_id == "qual:point in time").capabilities == (
        "filter", "project", "qualify",
    )
    read = graph.read_feature_values(
        {"op": "ids", "ids": ["a:Q1:0"]}, "qual:point in time", member_ids_complete=True,
    )
    assert read["complete"] is True
    assert read["values"] == [{"value": 2000, "datatype": "year"}]


def test_complete_taxonomy_adds_real_concepts_without_rebuilding_feature_tree(provider, scoped_graph) -> None:
    complete = KQAProSchemaCatalogProviderV2(concepts=scoped_graph.concepts)
    taxonomy = complete.taxonomy()
    original = provider.taxonomy()
    assert len(taxonomy.entries) == len(original.entries) + len(scoped_graph.concepts)
    assert taxonomy.entry("Q20").label == "Actor"
    assert taxonomy.entry("Q20").capabilities == ("class_select",)
    for category in original.categories:
        assert taxonomy.category(category.category_id) == category
    assert taxonomy.path_for("attr:title", "filter") == original.path_for("attr:title", "filter")
    assert complete.artifact_metadata["class_taxonomy_included"] is True
    assert complete.artifact_metadata["concept_policy"]["max_children_per_category"] == 6
    assert complete.artifact_metadata["feature_policy"]["max_children_per_category"] == 18
    assert complete.artifact_metadata["feature_policy_source"] == "frozen_artifact_topology"
    assert len(complete.artifact_metadata["concept_snapshot_digest"]) == 64
    inventory = kqapro_schema_inventory(scoped_graph, scope=SchemaScope("catalog", "classes"))
    view = inventory.schema_view(taxonomy.digest)
    navigator = SchemaNavigator(taxonomy)
    frontier = navigator.frontier(view, navigator.initial_state(view))
    assert frontier.visible_entry_ids == ("Q10", "Q20")
    assert {entry.label for entry in frontier.entries} == {"Person", "Actor"}
    assert not any(entry.public_id.startswith("pred:") for entry in frontier.entries)


def test_concept_snapshot_digest_determinism_and_runtime_cache(monkeypatch, scoped_graph) -> None:
    taxonomy = kqapro_schema_taxonomy(scoped_graph)
    reordered = SimpleNamespace(concepts=dict(reversed(tuple(scoped_graph.concepts.items()))))
    assert kqapro_schema_taxonomy(reordered).digest == taxonomy.digest
    changed = SimpleNamespace(concepts={**scoped_graph.concepts, "Q20": {"name": "Performer", "instanceOf": ["Q10"]}})
    assert kqapro_schema_taxonomy(changed).digest != taxonomy.digest

    def forbidden(*args, **kwargs):
        raise AssertionError("the same immutable snapshot must not rebuild taxonomy")

    monkeypatch.setattr(KQAProSchemaCatalogProviderV2, "_build_taxonomy", forbidden)
    assert kqapro_schema_taxonomy(scoped_graph) is taxonomy


def test_class_bootstrap_categories_have_public_labels_and_legal_steps() -> None:
    names = (
        "Actor", "Architect", "Astronaut", "Athlete", "Author", "Baker", "Biologist",
        "Chemist", "Composer", "Dancer", "Designer", "Director", "Doctor", "Engineer",
        "Farmer", "Historian", "Journalist", "Lawyer", "Librarian", "Mathematician",
        "Musician", "Nurse", "Painter", "Photographer", "Physicist", "Pilot", "Poet",
        "Scientist", "Singer", "Teacher", "Writer",
    )
    concepts = {"Q1": {"name": "Person", "instanceOf": []}}
    concepts.update({
        f"Q{index}": {"name": name, "instanceOf": ["Q1"]}
        for index, name in enumerate(names, 2)
    })
    graph = SimpleNamespace(concepts=concepts)
    taxonomy = kqapro_schema_taxonomy(graph)
    inventory = kqapro_schema_inventory(graph, scope=SchemaScope("catalog", "classes"))
    view = inventory.schema_view(taxonomy.digest)
    navigator = SchemaNavigator(taxonomy)
    state = navigator.initial_state(view)
    target = "Q25"
    for _ in range(20):
        frontier = navigator.frontier(view, state)
        for category in frontier.categories:
            assert category["label"]
            assert not category["label"].startswith("Q")
        decision = navigator.next_disclosure(view, state, target, "class_select")
        if decision.status == "ready":
            break
        assert decision.category_id in frontier.visible_category_ids
        if taxonomy.category(decision.category_id).is_page:
            assert decision.category_id in frontier.next_page_ids
        transition = navigator.apply_expand(view, state, decision.category_id)
        assert transition.ok
        state = transition.state
    else:
        pytest.fail("class disclosure did not converge within its bounded hierarchy")
    assert target in navigator.frontier(view, state).visible_entry_ids


@pytest.mark.parametrize("concepts,reason", [
    ({"Q1": {"name": "Person", "instanceOf": ["Q2"]}}, "parent_unknown"),
    ({"Q1": {"name": "Person", "instanceOf": ["Q1"]}}, "hierarchy_cycle"),
    ({"Q1": {"name": "", "instanceOf": []}}, "label_missing"),
])
def test_invalid_concept_hierarchy_fails_closed(concepts, reason) -> None:
    with pytest.raises(ValueError, match=reason):
        KQAProSchemaCatalogProviderV2(concepts=concepts).taxonomy()


def test_complete_scope_empty_relations_require_public_navigation(scoped_graph, monkeypatch):
    from dataclasses import replace
    from tot.protocol.catalog import SchemaBinding, SchemaNavigationState
    from tot.protocol.evidence import schema_frontier_observation
    from tot.protocol.schema_display import render_schema_frontier
    from tests.test_schema_evidence_v2 import evidence
    from tot.protocol.authorization import authorize
    from tot.protocol.profiles import profile_registry
    # A global definition is evidence of the predicate, never of an edge on Q1.
    scoped_graph.frozen_relation_inventory = lambda: ("rel:spouse", "rel:child")
    scope = SchemaScope("entity_set", "S0")
    inventory = kqapro_schema_inventory(scoped_graph, scope=scope, member_ids=("Q1",), member_ids_complete=True)
    taxonomy = kqapro_schema_taxonomy(scoped_graph)
    view = inventory.schema_view(taxonomy.digest)
    navigator = SchemaNavigator(taxonomy)
    state = navigator.initial_state(view)
    initial = navigator.frontier(view, state)
    assert "rel:spouse" in initial.visible_entry_ids
    assert "rel:child" not in initial.visible_entry_ids
    assert not any(binding.availability for binding in initial.bindings)
    assert any(row["label"] == "Proven empty paths" for row in initial.categories)
    original = state.to_dict()
    action = {"name": "ForwardHop", "args": {"from_set": "S0", "rel": "rel:child", "k": 1}}
    assert not authorize(action, evidence(initial), profile=profile_registry.resolve("kqapro")).allowed
    seen = []
    for _ in range(30):
        decision = navigator.next_disclosure(view, state, "rel:child", "hop", direction="forward")
        assert decision.ok, decision
        if decision.status == "ready":
            break
        seen.append(decision.category_id)
        assert decision.category_id in navigator.frontier(view, state).visible_category_ids
        transition = navigator.apply_expand(view, state, decision.category_id)
        assert transition.ok
        state = transition.state
    else:
        pytest.fail("empty path disclosure did not terminate")
    final = navigator.frontier(view, state)
    assert seen and "proven_empty=forward" in "\n".join(render_schema_frontier(final))
    assert schema_frontier_observation(final)["schema_frontier"]["inventory_complete"] is True
    assert authorize(action, evidence(final), profile=profile_registry.resolve("kqapro")).allowed
    wrong_scope = {**action, "args": {**action["args"], "from_set": "S1"}}
    assert not authorize(wrong_scope, evidence(final), profile=profile_registry.resolve("kqapro")).allowed
    unknown = {**action, "args": {**action["args"], "rel": "rel:unregistered typo"}}
    assert not authorize(unknown, evidence(final), profile=profile_registry.resolve("kqapro")).allowed
    restored = navigator.frontier(view, SchemaNavigationState.from_dict(original))
    assert restored.to_runtime_dict() == initial.to_runtime_dict()
    assert not authorize(action, evidence(restored), profile=profile_registry.resolve("kqapro")).allowed
    malformed = final.to_runtime_dict()
    malformed.pop("inventory_complete")
    with pytest.raises(ValueError, match="complete_entity_scope"):
        schema_frontier_observation(malformed)
    partial = kqapro_schema_inventory(scoped_graph, scope=scope, member_ids=("Q1",), member_ids_complete=False)
    assert not partial.complete and not any(binding.availability for binding in partial.bindings)
    unknown_member = kqapro_schema_inventory(scoped_graph, scope=scope, member_ids=("Q404",), member_ids_complete=True)
    assert not unknown_member.complete and not any(binding.availability for binding in unknown_member.bindings)
    fact = kqapro_schema_inventory(scoped_graph, scope=SchemaScope("fact_set", "S2"), member_ids=("r:Q1:0",), member_ids_complete=True)
    assert fact.complete and not any(binding.availability for binding in fact.bindings)


def test_proven_empty_entity_set_keeps_universal_predicates_but_unknown_members_do_not(scoped_graph):
    empty = kqapro_schema_inventory(scoped_graph, scope=SchemaScope("entity_set", "S0"),
                                   member_ids=(), member_ids_complete=True)
    assert empty.complete
    assert set(empty.reachable_entry_ids) == {"pred:name", "pred:instance_of"}
    partial = kqapro_schema_inventory(scoped_graph, scope=SchemaScope("entity_set", "S0"),
                                     member_ids=(), member_ids_complete=False)
    assert not partial.complete and not partial.reachable_entry_ids
    unknown = kqapro_schema_inventory(scoped_graph, scope=SchemaScope("entity_set", "S0"),
                                     member_ids=("Q404",), member_ids_complete=True)
    assert not unknown.complete and not unknown.reachable_entry_ids
