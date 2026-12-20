from __future__ import annotations

import json
from dataclasses import replace

import pytest

from tot.protocol.catalog import (
    SchemaCategory,
    SchemaBinding,
    SchemaEntry,
    SchemaNavigationPolicy,
    SchemaNavigationState,
    SchemaNavigator,
    SchemaTaxonomy,
    SchemaView,
)


FIELD_CAPABILITIES = ("filter", "order", "project")


def test_frontier_reuses_only_identical_view_and_equal_state_without_output_aliases(monkeypatch):
    taxonomy = _semantic_taxonomy()
    navigator = SchemaNavigator(taxonomy)
    view = _view(taxonomy, [entry.public_id for entry in taxonomy.entries])
    state = navigator.initial_state(view)
    builds = []
    build = navigator._build_frontier
    def counted(*args):
        builds.append(args)
        return build(*args)
    monkeypatch.setattr(navigator, "_build_frontier", counted)
    first = navigator.frontier(view, state)
    expected = json.loads(json.dumps(first.to_runtime_dict()))
    first.categories[0]["label"] = "caller mutation"
    first.categories[0]["capabilities"].clear()
    restored_state = SchemaNavigationState.from_dict(state.to_dict())
    second = navigator.frontier(view, restored_state)
    assert second.to_runtime_dict() == expected and len(builds) == 1
    second.categories[0]["capabilities"].append("caller mutation")
    assert navigator.frontier(view, state).to_runtime_dict() == expected
    # An equivalent deserialized view is not trusted by identity; validate it.
    restored_view = SchemaView.from_dict(view.to_dict())
    assert navigator.frontier(restored_view, state).to_runtime_dict() == expected
    assert len(builds) == 2


def test_frontier_cache_rechecks_changes_and_invalid_state():
    taxonomy = _semantic_taxonomy()
    navigator = SchemaNavigator(taxonomy)
    view = _view(taxonomy, [entry.public_id for entry in taxonomy.entries])
    state = navigator.initial_state(view)
    initial = navigator.frontier(view, state).to_runtime_dict()
    expanded = navigator.apply_expand(view, state, initial["visible_category_ids"][0])
    assert expanded.ok
    after = navigator.frontier(view, expanded.state)
    assert after.visible_entry_ids
    assert navigator.frontier(view, state).to_runtime_dict() == initial
    with pytest.raises(ValueError, match="schema_view_digest_mismatch"):
        navigator.frontier(view, replace(state, view_digest="invalid"))
    with pytest.raises(ValueError, match="schema_state_category_unknown"):
        navigator.frontier(view, replace(state, expanded_category_ids=("hidden",)))
    with pytest.raises(TypeError, match="schema_navigation_state_invalid"):
        navigator.frontier(view, state.to_dict())
    other = _view(taxonomy, [entry.public_id for entry in taxonomy.entries], set_id="S1")
    navigator.frontier(other, navigator.initial_state(other))
    assert navigator.frontier(view, state).to_runtime_dict() == initial


def test_projection_cache_reuses_interleaved_scopes_and_evicts_old_views(monkeypatch):
    taxonomy = _semantic_taxonomy()
    navigator = SchemaNavigator(taxonomy)
    builds = []
    build = navigator._build_frontier
    def counted(view, state):
        builds.append(view.set_id)
        return build(view, state)
    monkeypatch.setattr(navigator, "_build_frontier", counted)
    views = [_view(taxonomy, [entry.public_id for entry in taxonomy.entries], set_id=f"S{i}")
             for i in range(navigator._PROJECTION_CACHE_SIZE + 1)]
    states = [navigator.initial_state(view) for view in views[:2]]
    expected = [navigator.frontier(view, state).to_runtime_dict()
                for view, state in zip(views, states)]
    for _ in range(3):
        for view, state, output in zip(views, states, expected):
            assert navigator.frontier(view, state).to_runtime_dict() == output
    assert builds == ["S0", "S1"]
    for view in views[2:]:
        navigator.frontier(view, navigator.initial_state(view))
    assert len(navigator._projections) == navigator._PROJECTION_CACHE_SIZE
    assert navigator.frontier(views[0], states[0]).to_runtime_dict() == expected[0]
    assert builds.count("S0") == 2
    assert len(navigator._projections) == navigator._PROJECTION_CACHE_SIZE


def test_projection_cache_never_reuses_other_bindings_or_scope():
    taxonomy = _semantic_taxonomy()
    navigator = SchemaNavigator(taxonomy)
    original = _view(taxonomy, [entry.public_id for entry in taxonomy.entries])
    navigator.frontier(original, navigator.initial_state(original))
    for view in (
        replace(original, bindings=tuple(replace(b, capabilities=("hop",)) for b in original.bindings)),
        replace(original, scope_kind="fact_set"),
    ):
        with pytest.raises(ValueError, match="schema_binding_(capability|scope)_mismatch"):
            navigator.initial_state(view)


def test_frontier_cache_does_not_reuse_a_changed_taxonomy():
    taxonomy = _semantic_taxonomy()
    navigator = SchemaNavigator(taxonomy)
    view = _view(taxonomy, [entry.public_id for entry in taxonomy.entries])
    state = navigator.initial_state(view)
    navigator.frontier(view, state)
    navigator.taxonomy = replace(taxonomy, source_digest="changed")
    with pytest.raises(ValueError, match="taxonomy_digest_mismatch"):
        navigator.frontier(view, state)


def _entry(index: int, *capabilities: str) -> SchemaEntry:
    return SchemaEntry(
        public_id=f"field.f{index:02d}",
        capabilities=tuple(capabilities or ("filter",)),
        value_types=("type.int",),
    )


def _view(taxonomy: SchemaTaxonomy, entry_ids, *, set_id: str = "S0") -> SchemaView:
    entry_ids = tuple(entry_ids)
    return SchemaView(
        set_id=set_id,
        taxonomy_digest=taxonomy.digest,
        reachable_entry_ids=tuple(entry_ids),
        inventory_mode="type_capability_upper_bound",
        inventory_complete=True,
        source_digest="fixture-source",
        bindings=tuple(
            SchemaBinding(entry_id, taxonomy.entry(entry_id).capabilities,
                          value_types=taxonomy.entry(entry_id).value_types)
            for entry_id in entry_ids
        ),
    )


def _direct_taxonomy(count: int) -> SchemaTaxonomy:
    entries = tuple(_entry(index, *FIELD_CAPABILITIES) for index in range(count))
    return SchemaTaxonomy(
        provider_id="fixture",
        entries=entries,
        categories=(
            SchemaCategory(
                category_id="fixture.field",
                capabilities=FIELD_CAPABILITIES,
                label="Fields",
                entry_ids=tuple(entry.public_id for entry in entries),
            ),
        ),
        root_ids=("fixture.field",),
    )


def _semantic_taxonomy() -> SchemaTaxonomy:
    entries = tuple(_entry(index, *FIELD_CAPABILITIES) for index in range(21))
    buckets = (
        tuple(entry.public_id for entry in entries[:7]),
        tuple(entry.public_id for entry in entries[7:14]),
        tuple(entry.public_id for entry in entries[14:]),
    )
    children = tuple(f"fixture.field.group{index}" for index in range(1, 4))
    return SchemaTaxonomy(
        provider_id="fixture",
        entries=entries,
        categories=(
            SchemaCategory(
                category_id="fixture.field",
                capabilities=FIELD_CAPABILITIES,
                label="Fields",
                child_ids=children,
            ),
            *(
                SchemaCategory(
                    category_id=category_id,
                    capabilities=FIELD_CAPABILITIES,
                    label=f"Group {index}",
                    parent_id="fixture.field",
                    entry_ids=buckets[index - 1],
                )
                for index, category_id in enumerate(children, 1)
            ),
        ),
        root_ids=("fixture.field",),
    )


def _paged_taxonomy(*, reverse: bool = False) -> SchemaTaxonomy:
    entries = tuple(_entry(index, *FIELD_CAPABILITIES) for index in range(29))
    page_01 = tuple(entry.public_id for entry in entries[:8])
    page_07 = tuple(entry.public_id for entry in entries[8:16])
    page_12 = tuple(entry.public_id for entry in entries[16:24])
    other = tuple(entry.public_id for entry in entries[24:])
    categories = [
        SchemaCategory(
            category_id="fixture.field",
            capabilities=FIELD_CAPABILITIES,
            label="Fields",
            child_ids=("fixture.field.other", "fixture.field.temporal"),
        ),
        SchemaCategory(
            category_id="fixture.field.temporal",
            capabilities=FIELD_CAPABILITIES,
            label="Temporal fields",
            parent_id="fixture.field",
            page_ids=(
                "fixture.field.temporal.p12",
                "fixture.field.temporal.p01",
                "fixture.field.temporal.p07",
            ),
        ),
        SchemaCategory(
            category_id="fixture.field.temporal.p01",
            capabilities=FIELD_CAPABILITIES,
            label="Page 1",
            parent_id="fixture.field.temporal",
            entry_ids=page_01,
            is_page=True,
            page_index=1,
        ),
        SchemaCategory(
            category_id="fixture.field.temporal.p07",
            capabilities=FIELD_CAPABILITIES,
            label="Page 7",
            parent_id="fixture.field.temporal",
            entry_ids=page_07,
            is_page=True,
            page_index=7,
        ),
        SchemaCategory(
            category_id="fixture.field.temporal.p12",
            capabilities=FIELD_CAPABILITIES,
            label="Page 12",
            parent_id="fixture.field.temporal",
            entry_ids=page_12,
            is_page=True,
            page_index=12,
        ),
        SchemaCategory(
            category_id="fixture.field.other",
            capabilities=FIELD_CAPABILITIES,
            label="Other typed fields",
            parent_id="fixture.field",
            entry_ids=other,
        ),
    ]
    return SchemaTaxonomy(
        provider_id="fixture",
        entries=tuple(reversed(entries)) if reverse else entries,
        categories=tuple(reversed(categories)) if reverse else tuple(categories),
        root_ids=("fixture.field",),
    )


def _reference_full_tree_projection(taxonomy, view):
    """Previous traversal as a test oracle, never a runtime navigation owner."""
    allowed = {}
    for binding in view.bindings:
        allowed.setdefault(binding.entry_id, set()).update(binding.capabilities)
    projected = {}

    def collect(category_id):
        if category_id not in projected:
            category = taxonomy.category(category_id)
            members = {entry_id for entry_id in category.entry_ids
                       if allowed.get(entry_id, set()).intersection(category.capabilities)}
            for child in (*category.child_ids, *category.page_ids):
                members.update(collect(child))
            projected[category_id] = tuple(sorted(members))
        return projected[category_id]

    for category in taxonomy.categories:
        collect(category.category_id)
    return projected


@pytest.mark.parametrize("factory", [lambda: _direct_taxonomy(20), _semantic_taxonomy, _paged_taxonomy])
@pytest.mark.parametrize("selection", ["empty", "sparse", "skip_first_page", "full"])
@pytest.mark.parametrize("filter_only", [False, True])
def test_indexed_projection_matches_full_tree_through_every_visible_expand(factory, selection, filter_only):
    taxonomy = factory()
    entry_ids = [entry.public_id for entry in taxonomy.entries]
    entry_ids = {"empty": [], "sparse": entry_ids[::7],
                 "skip_first_page": entry_ids[8:], "full": entry_ids}[selection]
    view = _view(taxonomy, entry_ids)
    if filter_only:
        view = replace(view, bindings=tuple(replace(binding, capabilities=("filter",))
                                            for binding in view.bindings))
    actual = SchemaNavigator(taxonomy)
    reference = SchemaNavigator(taxonomy)
    reference._reachable_ids_by_category = lambda current, **_: _reference_full_tree_projection(taxonomy, current)
    expected_projection = _reference_full_tree_projection(taxonomy, view)
    assert actual._reachable_ids_by_category(view) == {
        key: members for key, members in expected_projection.items() if members
    }
    state = actual.initial_state(view)
    for _ in range(len(taxonomy.categories) + 1):
        observed = actual.frontier(view, state)
        expected = reference.frontier(view, state)
        assert json.dumps(observed.to_runtime_dict(), sort_keys=True) == json.dumps(expected.to_runtime_dict(), sort_keys=True)
        if not observed.visible_category_ids:
            break
        category_id = observed.visible_category_ids[0]
        transition = actual.apply_expand(view, state, category_id)
        expected_transition = reference.apply_expand(view, state, category_id)
        assert transition == expected_transition
        assert transition.ok
        state = transition.state
    else:
        pytest.fail("visible expansion did not terminate")


def test_indexed_projection_prunes_unrelated_paths_without_cross_scope_cache():
    taxonomy = _paged_taxonomy()
    navigator = SchemaNavigator(taxonomy)
    left = _view(taxonomy, [taxonomy.entries[0].public_id])
    right = _view(taxonomy, [taxonomy.entries[-1].public_id], set_id="S1")
    first = navigator._reachable_ids_by_category(left)
    assert set(first) == set(taxonomy.path_for(taxonomy.entries[0].public_id, "filter"))
    assert navigator._reachable_ids_by_category(right) != first
    assert navigator._reachable_ids_by_category(left) == first


def test_v2_direct_displays_at_most_twenty_exact_entries() -> None:
    taxonomy = _direct_taxonomy(20)
    view = _view(taxonomy, (entry.public_id for entry in taxonomy.entries))
    navigator = SchemaNavigator(taxonomy)

    frontier = navigator.frontier(view, navigator.initial_state(view))

    assert frontier.visible_category_ids == ()
    assert frontier.visible_entry_ids == tuple(
        f"field.f{index:02d}" for index in range(20)
    )
    assert frontier.direct_entry_ids == frontier.visible_entry_ids
    assert navigator.next_disclosure(
        view,
        navigator.initial_state(view),
        "field.f19",
        "filter",
    ).status == "ready"


def test_direct_display_counts_unique_scoped_entries_not_direction_bindings() -> None:
    source = _semantic_taxonomy()
    taxonomy = replace(
        source,
        entries=tuple(replace(
            entry, capabilities=("hop",), directions=("forward", "reverse"),
        ) for entry in source.entries),
        categories=tuple(replace(category, capabilities=("hop",)) for category in source.categories),
    )
    navigator = SchemaNavigator(taxonomy)

    for count in (20, 21):
        entries = taxonomy.entries[:count]
        view = SchemaView(
            "S0", taxonomy.digest, tuple(entry.public_id for entry in entries),
            bindings=tuple(
                SchemaBinding(entry.public_id, ("hop",), direction=direction)
                for entry in entries for direction in ("forward", "reverse")
            ),
        )
        frontier = navigator.frontier(view, navigator.initial_state(view))
        assert len(view.bindings) == 2 * count
        if count == 20:
            assert frontier.visible_category_ids == ()
            assert set(frontier.direct_entry_ids) == set(view.reachable_entry_ids)
            assert len(frontier.bindings) == 40
        else:
            assert frontier.visible_entry_ids == ()
            assert [category["entry_count"] for category in frontier.categories] == [7, 7, 7]


def test_v2_large_view_auto_projects_virtual_root_and_opens_one_layer() -> None:
    taxonomy = _semantic_taxonomy()
    view = _view(taxonomy, (entry.public_id for entry in taxonomy.entries))
    navigator = SchemaNavigator(taxonomy)
    initial = navigator.initial_state(view)

    frontier = navigator.frontier(view, initial)

    expected_path = ("fixture.field", "fixture.field.group2")
    assert taxonomy.path_for("field.f10", "filter") == expected_path
    assert taxonomy.path_for("field.f10", "order") == expected_path
    assert taxonomy.path_for("field.f10", "project") == expected_path
    assert "fixture.field" not in frontier.visible_category_ids
    assert frontier.visible_category_ids == (
        "fixture.field.group1",
        "fixture.field.group2",
        "fixture.field.group3",
    )
    assert frontier.visible_entry_ids == ()
    assert frontier.categories[1]["capabilities"] == list(FIELD_CAPABILITIES)

    decision = navigator.next_disclosure(
        view, initial, "field.f10", "filter"
    )
    assert decision.to_dict() == {
        "ok": True,
        "status": "expand",
        "reason": "",
        "category_id": "fixture.field.group2",
        "entry_id": "field.f10",
        "capability": "filter",
    }
    opened = navigator.apply_expand(view, initial, decision.category_id)
    assert opened.ok is True
    after = navigator.frontier(view, opened.state)
    assert set(after.visible_entry_ids) == {
        f"field.f{index:02d}" for index in range(7, 14)
    }
    assert navigator.next_disclosure(
        view, opened.state, "field.f10", "filter"
    ).status == "ready"


def test_v2_rejects_unseen_semantic_category() -> None:
    taxonomy = _semantic_taxonomy()
    view = _view(taxonomy, (entry.public_id for entry in taxonomy.entries))
    navigator = SchemaNavigator(taxonomy)
    state = navigator.initial_state(view)

    result = navigator.apply_expand(view, state, "fixture.field")

    assert result.ok is False
    assert result.reason == "category_not_visible"
    assert result.state == state


def _nested_taxonomy(*, paged=False):
    taxonomy = _paged_taxonomy() if paged else _semantic_taxonomy()
    # One extra semantic container, within the unchanged depth budget.
    children = taxonomy.category("fixture.field").child_ids
    categories = tuple(
        replace(category, child_ids=("selected",)) if category.category_id == "fixture.field"
        else replace(category, parent_id="selected") if category.category_id in children
        else category
        for category in taxonomy.categories
    )
    return replace(taxonomy, categories=(*categories, SchemaCategory(
        category_id="selected", capabilities=FIELD_CAPABILITIES,
        label="Selected", parent_id="fixture.field", child_ids=children,
    )))


def test_selected_small_branch_discloses_fields_and_records_compressed_path():
    taxonomy = _nested_taxonomy()
    # Keep another root branch large enough to require navigation overall.
    categories = tuple(
        replace(node, child_ids=("selected", "fixture.field.group3"))
        if node.category_id == "fixture.field"
        else replace(node, child_ids=("fixture.field.group1", "fixture.field.group2"))
        if node.category_id == "selected"
        else replace(node, parent_id="fixture.field")
        if node.category_id == "fixture.field.group3" else node
        for node in taxonomy.categories
    )
    taxonomy = replace(taxonomy, categories=categories)
    navigator = SchemaNavigator(taxonomy)
    view = _view(taxonomy, [entry.public_id for entry in taxonomy.entries])
    state = navigator.initial_state(view)
    assert navigator.frontier(view, state).visible_entry_ids == ()
    opened = navigator.apply_expand(view, state, "selected")
    assert opened.ok
    assert set(opened.state.expanded_category_ids) == {
        "selected", "fixture.field.group1", "fixture.field.group2",
    }
    after = navigator.frontier(view, opened.state)
    assert len(after.visible_entry_ids) == 14
    assert after.visible_category_ids == ("fixture.field.group3",)
    assert navigator.next_disclosure(view, opened.state, "field.f10", "filter").status == "ready"
    restored = SchemaNavigationState.from_dict(opened.state.to_dict())
    assert navigator.frontier(view, restored) == after
    consumed = navigator.consume(view, restored, "field.f10", "filter")
    assert consumed.ok
    # Existing consumption semantics still use the recorded branches.
    assert "field.f10" not in navigator.frontier(view, consumed.state).visible_entry_ids
    assert navigator.frontier(view, restored) == after


def test_selected_large_branch_keeps_choices_and_does_not_flatten_small_siblings():
    taxonomy = _nested_taxonomy()
    navigator = SchemaNavigator(taxonomy)
    view = _view(taxonomy, [entry.public_id for entry in taxonomy.entries])
    opened = navigator.apply_expand(view, navigator.initial_state(view), "selected")
    after = navigator.frontier(view, opened.state)
    assert len(after.visible_category_ids) == 3
    assert after.visible_entry_ids == ()


def test_selected_unary_branch_opens_only_first_page_and_cannot_jump():
    taxonomy = _nested_taxonomy(paged=True)
    navigator = SchemaNavigator(taxonomy)
    # Prune the other child: the selected branch has exactly one valid choice.
    view = _view(taxonomy, [entry.public_id for entry in taxonomy.entries[:24]])
    state = navigator.initial_state(view)
    opened = navigator.apply_expand(view, state, "selected")
    after = navigator.frontier(view, opened.state)
    assert len(after.visible_entry_ids) == 8
    assert after.next_page_ids == ("fixture.field.temporal.p07",)
    assert set(opened.state.expanded_category_ids) == {
        "selected", "fixture.field.temporal", "fixture.field.temporal.p01",
    }
    jumped = navigator.apply_expand(view, opened.state, "fixture.field.temporal.p12")
    assert not jumped.ok and jumped.reason == "page_not_next"
    second = navigator.apply_expand(view, opened.state, after.next_page_ids[0])
    assert second.ok
    assert len(navigator.frontier(view, second.state).visible_entry_ids) == 16


def test_v2_semantic_depth_budget_excludes_virtual_root() -> None:
    entry = _entry(1, "filter")
    policy = SchemaNavigationPolicy(max_semantic_depth=2)
    accepted = SchemaTaxonomy(
        provider_id="fixture",
        entries=(entry,),
        categories=(
            SchemaCategory(
                category_id="fixture.field",
                capabilities=("filter",),
                label="Fields",
                child_ids=("fixture.field.numeric",),
            ),
            SchemaCategory(
                category_id="fixture.field.numeric",
                capabilities=("filter",),
                label="Numeric",
                parent_id="fixture.field",
                child_ids=("fixture.field.numeric.measurement",),
            ),
            SchemaCategory(
                category_id="fixture.field.numeric.measurement",
                capabilities=("filter",),
                label="Measurement",
                parent_id="fixture.field.numeric",
                entry_ids=(entry.public_id,),
            ),
        ),
        root_ids=("fixture.field",),
        policy=policy,
    )

    assert accepted.path_for(entry.public_id, "filter") == (
        "fixture.field",
        "fixture.field.numeric",
        "fixture.field.numeric.measurement",
    )

    with pytest.raises(ValueError, match="schema_category_depth_over_budget"):
        SchemaTaxonomy(
            provider_id="fixture",
            entries=(entry,),
            categories=(
                SchemaCategory(
                    category_id="fixture.field",
                    capabilities=("filter",),
                    label="Fields",
                    child_ids=("fixture.field.numeric",),
                ),
                SchemaCategory(
                    category_id="fixture.field.numeric",
                    capabilities=("filter",),
                    label="Numeric",
                    parent_id="fixture.field",
                    child_ids=("fixture.field.numeric.measurement",),
                ),
                SchemaCategory(
                    category_id="fixture.field.numeric.measurement",
                    capabilities=("filter",),
                    label="Measurement",
                    parent_id="fixture.field.numeric",
                    child_ids=("fixture.field.numeric.measurement.physical",),
                ),
                SchemaCategory(
                    category_id="fixture.field.numeric.measurement.physical",
                    capabilities=("filter",),
                    label="Physical",
                    parent_id="fixture.field.numeric.measurement",
                    entry_ids=(entry.public_id,),
                ),
            ),
            root_ids=("fixture.field",),
            policy=policy,
        )


def test_v2_paged_leaf_skips_empty_fixed_page_and_exposes_only_next() -> None:
    taxonomy = _paged_taxonomy()
    # p01 is empty for this set. p07, p12, and the other leaf keep the
    # projected capability above the direct-display threshold.
    reachable = tuple(
        [f"field.f{index:02d}" for index in range(8, 24)]
        + [f"field.f{index:02d}" for index in range(24, 29)]
    )
    view = _view(taxonomy, reachable)
    navigator = SchemaNavigator(taxonomy)
    initial = navigator.initial_state(view)

    assert navigator.frontier(view, initial).visible_category_ids == (
        "fixture.field.other",
        "fixture.field.temporal",
    )
    opened = navigator.apply_expand(
        view, initial, "fixture.field.temporal"
    )
    assert opened.ok is True
    frontier = navigator.frontier(view, opened.state)

    assert frontier.next_page_ids == ("fixture.field.temporal.p12",)
    assert "fixture.field.temporal.p01" not in frontier.visible_category_ids
    assert "fixture.field.temporal.p07" not in frontier.visible_category_ids
    assert "fixture.field.temporal.p12" in frontier.visible_category_ids
    assert frontier.page_cursors[0].current_page_id == (
        "fixture.field.temporal.p07"
    )
    assert set(frontier.visible_entry_ids) == {
        f"field.f{index:02d}" for index in range(8, 16)
    }

    skipped = navigator.apply_expand(
        view, opened.state, "fixture.field.temporal.p01"
    )
    assert skipped.ok is False
    assert skipped.reason == "page_not_next"
    assert skipped.state == opened.state


def test_v2_page_browse_is_sequential_and_keeps_prior_exact_authority() -> None:
    taxonomy = _paged_taxonomy()
    reachable = tuple(f"field.f{index:02d}" for index in range(8, 29))
    view = _view(taxonomy, reachable)
    navigator = SchemaNavigator(taxonomy)
    state = navigator.initial_state(view)

    first = navigator.next_disclosure(view, state, "field.f20", "filter")
    assert first.category_id == "fixture.field.temporal"
    state = navigator.apply_expand(view, state, first.category_id).state

    second = navigator.next_disclosure(view, state, "field.f20", "filter")
    assert second.category_id == "fixture.field.temporal.p12"
    state = navigator.apply_expand(view, state, second.category_id).state
    frontier = navigator.frontier(view, state)

    assert frontier.next_page_ids == ()
    assert frontier.page_cursors[0].current_page_id == (
        "fixture.field.temporal.p12"
    )
    assert set(frontier.visible_entry_ids) == {
        f"field.f{index:02d}" for index in range(8, 24)
    }
    assert navigator.next_disclosure(
        view, state, "field.f10", "filter"
    ).status == "ready"
    assert navigator.next_disclosure(
        view, state, "field.f20", "filter"
    ).status == "ready"


def test_consumption_clears_page_session_and_snapshot_restores_it():
    taxonomy = _paged_taxonomy()
    view = _view(taxonomy, (f"field.f{index:02d}" for index in range(8, 29)))
    navigator = SchemaNavigator(taxonomy)
    state = navigator.apply_expand(view, navigator.initial_state(view),
                                   "fixture.field.temporal").state
    state = navigator.apply_expand(view, state, "fixture.field.temporal.p12").state
    before = navigator.frontier(view, state).to_runtime_dict()
    consumed = navigator.consume(view, state, "field.f20", "filter")
    assert consumed.ok
    assert consumed.state.page_sessions == ()
    assert navigator.next_disclosure(view, consumed.state, "field.f20", "filter").status == "expand"
    assert navigator.frontier(view, state).to_runtime_dict() == before
    reopened = navigator.apply_expand(view, consumed.state, "fixture.field.temporal")
    assert reopened.ok
    assert navigator.frontier(view, reopened.state).page_cursors[0].current_page_id.endswith("p07")


def test_current_scope_capability_not_global_entry_controls_disclosure():
    source = _semantic_taxonomy()
    entries = tuple(replace(entry, capabilities=(*FIELD_CAPABILITIES, "hop"),
                            directions=("forward", "reverse")) for entry in source.entries)
    relation_categories = tuple(replace(
        category,
        category_id=category.category_id.replace(".field", ".relation"),
        parent_id=category.parent_id.replace(".field", ".relation"),
        child_ids=tuple(child.replace(".field", ".relation") for child in category.child_ids),
        capabilities=("hop",),
    ) for category in source.categories)
    taxonomy = replace(source, entries=entries,
                       categories=(*source.categories, *relation_categories),
                       root_ids=(*source.root_ids, "fixture.relation"))
    bindings = tuple(SchemaBinding(entry.public_id, ("hop",), direction="forward")
                     for entry in entries) + (SchemaBinding(entries[0].public_id, ("filter",)),)
    view = SchemaView("S0", taxonomy.digest, tuple(entry.public_id for entry in entries), bindings=bindings)
    navigator = SchemaNavigator(taxonomy)
    state = navigator.initial_state(view)
    frontier = navigator.frontier(view, state)
    assert frontier.visible_entry_ids == (entries[0].public_id,)
    # A canonical exact entry publishes all *scoped* bindings, even when its
    # first disclosure came from the small filter list. Global order/project
    # capabilities absent from this view are still not granted.
    assert frontier.entries[0].capabilities == ("filter", "hop")
    assert navigator.next_disclosure(view, state, entries[0].public_id, "filter").status == "ready"
    assert navigator.next_disclosure(view, state, entries[0].public_id, "hop", direction="forward").status == "ready"
    assert navigator.next_disclosure(view, state, entries[0].public_id, "order").reason == "schema_capability_mismatch"
    assert navigator.next_disclosure(view, state, entries[1].public_id, "hop", direction="forward").status == "expand"
    assert navigator.next_disclosure(view, state, entries[0].public_id, "hop", direction="reverse").reason == "schema_capability_mismatch"


def test_restored_page_state_cannot_claim_an_unvisited_hidden_page():
    taxonomy = _paged_taxonomy()
    view = _view(taxonomy, (entry.public_id for entry in taxonomy.entries))
    navigator = SchemaNavigator(taxonomy)
    state = navigator.apply_expand(view, navigator.initial_state(view), "fixture.field.temporal").state
    session = replace(state.page_sessions[0], current_page_id="fixture.field.temporal.p12",
                      seen_page_ids=("fixture.field.temporal.p12",))
    forged = replace(state, page_sessions=(session,))
    with pytest.raises(ValueError, match="page_history_invalid"):
        navigator.frontier(view, forged)


def test_v2_taxonomy_and_runtime_are_independent_of_input_order() -> None:
    left = _paged_taxonomy(reverse=False)
    right = _paged_taxonomy(reverse=True)

    assert left.digest == right.digest
    assert left.to_dict() == right.to_dict()

    left_view = _view(left, (entry.public_id for entry in left.entries))
    right_view = _view(right, reversed([entry.public_id for entry in right.entries]))
    left_nav = SchemaNavigator(left)
    right_nav = SchemaNavigator(right)

    assert left_nav.frontier(
        left_view, left_nav.initial_state(left_view)
    ).to_runtime_dict() == right_nav.frontier(
        right_view, right_nav.initial_state(right_view)
    ).to_runtime_dict()


def test_v2_runtime_payload_contains_schema_metadata_but_no_data_values() -> None:
    taxonomy = _paged_taxonomy()
    view = _view(taxonomy, (entry.public_id for entry in taxonomy.entries))
    navigator = SchemaNavigator(taxonomy)
    payload = navigator.frontier(
        view, navigator.initial_state(view)
    ).to_runtime_dict()

    banned_keys = {
        "value",
        "values",
        "frequency",
        "frequencies",
        "value_frequency",
        "hit_count",
        "node_hit_count",
    }

    def keys(value):
        if isinstance(value, dict):
            for key, nested in value.items():
                yield str(key).casefold()
                yield from keys(nested)
        elif isinstance(value, list):
            for nested in value:
                yield from keys(nested)

    assert banned_keys.isdisjoint(set(keys(payload)))
    assert "type.int" not in json.dumps(payload)  # no exact entry opened yet


def test_v2_mixed_capabilities_use_one_canonical_entry() -> None:
    entry = SchemaEntry(
        public_id="mixed.predicate",
        capabilities=("filter", "hop"),
        value_types=("type.float",),
    )
    taxonomy = SchemaTaxonomy(
        provider_id="fixture",
        entries=(entry,),
        categories=(
            SchemaCategory(
                category_id="fixture.field",
                capabilities=("filter",),
                label="Fields",
                entry_ids=(entry.public_id,),
            ),
            SchemaCategory(
                category_id="fixture.relation",
                capabilities=("hop",),
                label="Relations",
                entry_ids=(entry.public_id,),
            ),
        ),
        root_ids=("fixture.relation", "fixture.field"),
    )
    view = _view(taxonomy, (entry.public_id,))
    frontier = SchemaNavigator(taxonomy).frontier(
        view, SchemaNavigator(taxonomy).initial_state(view)
    )

    assert len(taxonomy.entries) == 1
    assert frontier.visible_entry_ids == (entry.public_id,)
    assert frontier.entries[0].capabilities == ("filter", "hop")

    with pytest.raises(ValueError, match="schema_taxonomy_entry_duplicate"):
        SchemaTaxonomy(
            provider_id="fixture",
            entries=(entry, entry),
            categories=taxonomy.categories,
            root_ids=taxonomy.root_ids,
        )


def test_v2_taxonomy_rejects_duplicate_capability_membership() -> None:
    entry = _entry(1, "filter")
    with pytest.raises(
        ValueError,
        match="schema_entry_capability_duplicate_path",
    ):
        SchemaTaxonomy(
            provider_id="fixture",
            entries=(entry,),
            categories=(
                SchemaCategory(
                    category_id="fixture.field.a",
                    capabilities=("filter",),
                    label="A",
                    entry_ids=(entry.public_id,),
                ),
                SchemaCategory(
                    category_id="fixture.field.b",
                    capabilities=("filter",),
                    label="B",
                    entry_ids=(entry.public_id,),
                ),
            ),
            root_ids=("fixture.field.a", "fixture.field.b"),
        )
