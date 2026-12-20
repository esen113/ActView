from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from tot.agent.catalog_provider import freebase_schema_entries, freebase_schema_taxonomy
from tot.ontology.freebase_schema import load_freebase_schema
from tot.ontology.freebase_schema_taxonomy import freebase_schema_paths
from tot.ontology.schema_taxonomy import SchemaPathPart, build_schema_taxonomy
from tot.protocol.catalog import SchemaBinding, SchemaEntry, SchemaNavigationPolicy, SchemaNavigator, SchemaView


def field(index, *, prefix="film.runtime", capabilities=("filter", "order", "project")):
    return SchemaEntry(
        public_id=f"{prefix}.{index:04d}",
        label=f"Runtime measure {index:04d}",
        capabilities=capabilities,
        value_types=("type.float",),
    )


def test_builder_small_schema_has_one_owner_for_all_field_capabilities():
    entries = tuple(field(index) for index in range(10))
    taxonomy = build_schema_taxonomy(entries, paths={}, provider_id="fixture", namespace="fixture")
    assert len(taxonomy.root_ids) == 1
    for entry in entries:
        paths = {taxonomy.path_for(entry.public_id, capability) for capability in entry.capabilities}
        assert len(paths) == 1
    view = SchemaView(
        "S0", taxonomy.digest, tuple(entry.public_id for entry in entries),
        bindings=tuple(SchemaBinding(entry.public_id, entry.capabilities) for entry in entries),
    )
    navigator = SchemaNavigator(taxonomy)
    frontier = navigator.frontier(view, navigator.initial_state(view))
    assert set(frontier.visible_entry_ids) == set(view.reachable_entry_ids)
    assert frontier.visible_category_ids == ()


@pytest.mark.parametrize("capabilities", [("class_select",), ("hop",), ("filter", "order", "project")])
def test_namespace_only_entries_follow_the_same_direct_and_expand_rules(capabilities):
    # A source name need not imply a semantic topic. It is still a public,
    # stable navigation label, not a benchmark-specific or hidden-page route.
    entries = []
    for namespace in ("base.wutwut", "base.bbbase", "film"):
        for index in range(7):
            class_id = f"{namespace}.topic" if index == 0 else f"{namespace}.type_{index}"
            class_select = capabilities == ("class_select",)
            entries.append(SchemaEntry(
                class_id if class_select else f"{namespace}.topic.field_{index}",
                capabilities, label="topic" if class_select else f"field {index}",
                domain_types=() if class_select else (f"{namespace}.topic",),
                value_types=("type.int",) if "order" in capabilities else (),
            ))
    taxonomy = build_schema_taxonomy(
        entries, paths=freebase_schema_paths(entries, {}),
        provider_id="fixture", namespace="fixture",
    )
    navigator = SchemaNavigator(taxonomy)

    def view(selected):
        return SchemaView(
            "S0", taxonomy.digest, tuple(entry.public_id for entry in selected),
            bindings=tuple(SchemaBinding(
                entry.public_id, entry.capabilities, value_types=entry.value_types,
            ) for entry in selected),
        )

    small = view(entries[:20])
    small_state = navigator.initial_state(small)
    direct = navigator.frontier(small, small_state)
    assert direct.visible_category_ids == ()
    assert set(direct.direct_entry_ids) == set(small.reachable_entry_ids)
    assert navigator.next_disclosure(small, small_state, entries[0].public_id, capabilities[0]).status == "ready"

    large = view(entries)
    state = navigator.initial_state(large)
    frontier = navigator.frontier(large, state)
    assert {category["label"] for category in frontier.categories} == {"base / bbbase", "base / wutwut", "film"}
    assert frontier.visible_entry_ids == ()
    decision = navigator.next_disclosure(large, state, entries[0].public_id, capabilities[0])
    assert decision.status == "expand"
    assert decision.category_id in frontier.visible_category_ids
    assert taxonomy.category(decision.category_id).label == "base / wutwut"
    opened = navigator.apply_expand(large, state, decision.category_id)
    assert opened.ok
    after = navigator.frontier(large, opened.state)
    assert set(after.visible_entry_ids) == {entry.public_id for entry in entries[:7]}
    assert navigator.next_disclosure(large, opened.state, entries[0].public_id, capabilities[0]).status == "ready"
    assert taxonomy.digest == build_schema_taxonomy(
        reversed(entries), paths=freebase_schema_paths(reversed(entries), {}),
        provider_id="fixture", namespace="fixture",
    ).digest


def test_builder_prefers_semantic_categories_and_stable_input_order():
    entries = tuple(field(index) for index in range(21))
    paths = {
        entry.public_id: (SchemaPathPart(f"topic:{index // 7}", ("Duration", "Release dates", "Budget")[index // 7]),)
        for index, entry in enumerate(entries)
    }
    first = build_schema_taxonomy(entries, paths=paths, provider_id="fixture", namespace="fixture")
    second = build_schema_taxonomy(reversed(entries), paths=dict(reversed(list(paths.items()))), provider_id="fixture", namespace="fixture")
    assert first.digest == second.digest
    root = first.category(first.root_ids[0])
    assert {first.category(key).label for key in root.child_ids} == {"Duration", "Release dates", "Budget"}
    assert all(len(category.entry_ids) <= 8 for category in first.categories)


def test_builder_parent_class_remains_selectable_alongside_children():
    entries = (SchemaEntry("Qperson", ("class_select",), label="Person"),) + tuple(
        SchemaEntry(f"Qoccupation{index}", ("class_select",), label=f"Occupation {index:02d}")
        for index in range(30)
    )
    paths = {entry.public_id: (SchemaPathPart("Qperson", "Person"),) for entry in entries[1:]}
    taxonomy = build_schema_taxonomy(entries, paths=paths, provider_id="fixture", namespace="fixture")
    assert all(taxonomy.path_for(entry.public_id, "class_select") for entry in entries)
    counts = Counter(entry_id for category in taxonomy.categories for entry_id in category.entry_ids)
    assert counts == Counter(entry.public_id for entry in entries)
    assert all(not (category.entry_ids and category.child_ids) for category in taxonomy.categories)


def test_builder_opaque_ids_use_public_label_ranges_not_qid_ranges():
    entries = tuple(SchemaEntry(f"Q{index}", ("class_select",), label=f"Animal {index:03d}") for index in range(100))
    taxonomy = build_schema_taxonomy(entries, paths={}, provider_id="fixture", namespace="fixture")
    assert all("Q" not in category.label for category in taxonomy.categories)
    assert all(len(category.child_ids) <= 6 for category in taxonomy.categories)


def test_freebase_opaque_identity_navigation_uses_public_names_not_mid_ranges():
    entries = tuple(SchemaEntry(f"m.opaque{index}", ("identity_select",), label=f"Public name {index:03d}",
                                semantic_source_id=f"m.opaque{index}", scope_kinds=("catalog",))
                    for index in range(100))
    paths = freebase_schema_paths(entries, {})
    assert all(not path for path in paths.values())
    taxonomy = build_schema_taxonomy(entries, paths=paths, provider_id="fixture", namespace="fixture")
    assert all("opaque" not in category.label for category in taxonomy.categories)
    assert any("Public name" in category.label for category in taxonomy.categories)


def test_builder_keeps_semantic_groups_intact_at_range_boundaries():
    entries = tuple(field(index) for index in range(65))
    paths = {
        entry.public_id: (SchemaPathPart(f"topic:{index // 5}", f"Topic {index // 5:02d}"),)
        for index, entry in enumerate(entries)
    }
    taxonomy = build_schema_taxonomy(entries, paths=paths, provider_id="fixture", namespace="fixture")
    for index in range(13):
        first_level = {taxonomy.path_for(entries[entry].public_id, "filter")[1] for entry in range(index * 5, index * 5 + 5)}
        assert len(first_level) == 1


def test_builder_promotes_intact_semantic_groups_out_of_range_fallback():
    entries = tuple(field(index) for index in range(70))
    paths = {
        entry.public_id: (SchemaPathPart(f"topic:{index // 10}", f"Topic {index // 10:02d}"),)
        for index, entry in enumerate(entries)
    }
    taxonomy = build_schema_taxonomy(entries, paths=paths, provider_id="fixture", namespace="fixture")
    root = taxonomy.category(taxonomy.root_ids[0])
    # Seven semantic domains cannot all be direct children of a six-item menu.
    # Most still fit as intact domains, not ranges named after endpoint fields.
    assert sum(taxonomy.category(key).label.startswith("Topic ") and " — " not in taxonomy.category(key).label for key in root.child_ids) >= 4
    assert all("Runtime measure" not in taxonomy.category(key).label for key in root.child_ids)


def test_builder_rejects_conflicting_metadata_even_in_compressed_prefix():
    entries = tuple(field(index) for index in range(10))
    paths = {
        entry.public_id: (SchemaPathPart("topic", "Film" if index else "Music"),)
        for index, entry in enumerate(entries)
    }
    with pytest.raises(ValueError, match="schema_path_metadata_conflict:topic"):
        build_schema_taxonomy(entries, paths=paths, provider_id="fixture", namespace="fixture")


def test_builder_terminal_pages_are_short_and_sequential():
    entries = tuple(field(index) for index in range(45))
    policy = SchemaNavigationPolicy(max_semantic_depth=1, max_children_per_category=2)
    taxonomy = build_schema_taxonomy(entries, paths={}, provider_id="fixture", namespace="fixture", policy=policy)
    assert any(category.page_ids for category in taxonomy.categories)
    for category in taxonomy.categories:
        if category.page_ids:
            assert len(category.page_ids) <= 4
            assert [taxonomy.category(key).page_index for key in category.page_ids] == list(range(1, len(category.page_ids) + 1))
        if category.is_page:
            assert len(category.entry_ids) <= 8


def test_builder_rejects_impossible_policy_instead_of_huge_page_chain():
    entries = tuple(field(index) for index in range(65))
    with pytest.raises(ValueError, match="capacity_exceeded"):
        build_schema_taxonomy(
            entries, paths={}, provider_id="fixture", namespace="fixture",
            policy=SchemaNavigationPolicy(max_semantic_depth=1, max_children_per_category=2),
        )


def test_required_semantic_prefix_cannot_be_erased_to_fit_capacity():
    entries = tuple(field(index) for index in range(30))
    paths = {
        entry.public_id: (SchemaPathPart("large" if index < 25 else "small", "Film" if index < 25 else "Music"),)
        for index, entry in enumerate(entries)
    }
    kwargs = dict(
        entries=entries, paths=paths, provider_id="fixture", namespace="fixture",
        policy=SchemaNavigationPolicy(max_semantic_depth=2, max_children_per_category=2),
        max_pages_per_leaf=1,
    )
    # The overall inventory fits, but keeping Film intact does not. The old
    # range strategy is still valid for unreviewed/index-only paths.
    assert build_schema_taxonomy(**kwargs)
    with pytest.raises(ValueError, match="schema_semantic_prefix_capacity_exceeded"):
        build_schema_taxonomy(**kwargs, required_semantic_prefix_levels=1)


def test_mixed_semantic_and_namespace_prefixes_have_explicit_per_entry_protection():
    entries = tuple(field(index) for index in range(24))
    paths = {
        entry.public_id: (
            (SchemaPathPart("source-namespaces", "Original ontology namespaces"),)
            if index >= 16 else (
                SchemaPathPart("culture", "Culture"),
                SchemaPathPart("culture/film" if index < 8 else "culture/music", "Film" if index < 8 else "Music"),
            )
        ) for index, entry in enumerate(entries)
    }
    protection = {key: len(value) for key, value in paths.items()}
    taxonomy = build_schema_taxonomy(
        entries, paths=paths, provider_id="fixture", namespace="fixture",
        required_semantic_prefix_levels=protection,
    )
    for entry in entries:
        labels = [taxonomy.category(key).label for key in taxonomy.path_for(entry.public_id, "filter")]
        assert paths[entry.public_id][-1].label in " / ".join(labels)
    with pytest.raises(ValueError, match="prefix_policy_coverage_invalid"):
        build_schema_taxonomy(entries, paths=paths, provider_id="fixture", namespace="fixture", required_semantic_prefix_levels={})


def test_required_semantic_prefix_may_compress_but_never_leak_to_other_topic():
    entries = tuple(field(index) for index in range(60))
    paths = {entry.public_id: (
        SchemaPathPart("culture", "Culture"),
        SchemaPathPart("culture/film", "Film"),
        SchemaPathPart(f"declaring:{index // 5}", f"Type {index // 5:02d}"),
    ) for index, entry in enumerate(entries)}
    taxonomy = build_schema_taxonomy(
        entries, paths=paths, provider_id="fixture", namespace="fixture",
        required_semantic_prefix_levels=2,
    )
    root = taxonomy.category(taxonomy.root_ids[0])
    assert all(taxonomy.category(key).label.startswith("Culture / Film / ") for key in root.child_ids)
    with pytest.raises(ValueError, match="schema_semantic_prefix_missing"):
        build_schema_taxonomy(
            entries, paths={}, provider_id="fixture", namespace="fixture",
            required_semantic_prefix_levels=2,
        )


def test_terminal_pagination_cannot_bypass_required_semantic_level():
    entries = tuple(field(index) for index in range(32))
    paths = {entry.public_id: (
        SchemaPathPart(f"root:{index // 16}", f"Root {index // 16}"),
        SchemaPathPart(f"topic:{index // 8}", f"Topic {index // 8}"),
    ) for index, entry in enumerate(entries)}
    with pytest.raises(ValueError, match="schema_semantic_prefix_depth_exceeded"):
        build_schema_taxonomy(
            entries, paths=paths, provider_id="fixture", namespace="fixture",
            policy=SchemaNavigationPolicy(max_semantic_depth=1, max_children_per_category=2),
            required_semantic_prefix_levels=2,
        )


def test_builder_separates_capability_tuples_without_duplicating_mixed_entry():
    entries = (field(1), field(2, capabilities=("hop", "project")), field(3, capabilities=("hop", "filter", "project")))
    taxonomy = build_schema_taxonomy(entries, paths={}, provider_id="fixture", namespace="fixture")
    assert len(taxonomy.root_ids) == 3
    assert Counter(key for category in taxonomy.categories for key in category.entry_ids) == Counter(entry.public_id for entry in entries)


def test_real_freebase_ontology_is_covered_once_with_bounded_categories_and_pages():
    graph = load_freebase_schema(Path(__file__).resolve().parents[1] / "tot" / "ontology")
    taxonomy = freebase_schema_taxonomy(graph)
    assert len(taxonomy.entries) > 10000
    assert freebase_schema_taxonomy(graph) is taxonomy
    assert freebase_schema_entries(graph) is freebase_schema_entries(graph)
    memberships = Counter(entry_id for category in taxonomy.categories for entry_id in category.entry_ids)
    assert memberships == Counter(entry.public_id for entry in taxonomy.entries)
    assert max(len(category.child_ids) for category in taxonomy.categories) <= taxonomy.policy.max_children_per_category
    assert max(len(category.page_ids) for category in taxonomy.categories) <= 4
    assert max(len(category.entry_ids) for category in taxonomy.categories) <= 8
    assert max(len(category.category_id) for category in taxonomy.categories) <= 64
    assert all(category.label.casefold() not in {"other", "misc", "unknown", "general"} for category in taxonomy.categories)
    # Structural coverage is not the only acceptance criterion: actual public
    # ontology domains must survive as readable menus, rather than turning
    # every level into a broad range of complete field paths.
    for public_id, domain in (
        ("film.film.initial_release_date", "film"),
        ("people.person.date_of_birth", "people"),
        ("music.recording.length", "music"),
        ("type.object.name", "type"),
    ):
        labels = [taxonomy.category(key).label for key in taxonomy.path_for(public_id, "filter")]
        assert domain in labels
        assert all(len(label) < 100 for label in labels)
    for entry in taxonomy.entries:
        for capability in entry.capabilities:
            path = taxonomy.path_for(entry.public_id, capability)
            assert path
            semantic_depth = sum(not taxonomy.category(key).is_page for key in path[1:])
            assert semantic_depth <= taxonomy.policy.max_semantic_depth
