from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import tot.protocol.catalog as catalog_protocol
from tot.agent.catalog_provider import (
    catalog_additions,
    freebase_catalog_snapshot,
    kqapro_catalog_snapshot,
    scoped_backend_catalog_view,
)
from tot.ontology.schema_taxonomy import build_schema_taxonomy
from tot.protocol.catalog import (
    CatalogEntry,
    CatalogSnapshot,
    CatalogView,
    SchemaBinding,
    SchemaEntry,
    SchemaInventory,
    SchemaNavigator,
    SchemaScope,
    StaticCatalogProvider,
    visible_catalog_entry_delta,
)
from tot.protocol.profiles import profile_registry


def test_catalog_snapshot_is_order_independent_and_round_trips() -> None:
    first = CatalogEntry(
        public_id="rel:z", kind="relation", source_id="fixture"
    )
    second = CatalogEntry(
        public_id="attr:a",
        kind="field",
        datatype_or_range="String",
        source_id="fixture",
    )
    left = StaticCatalogProvider(
        provider_id="fixture",
        profile_key="CWQ",
        entries=[first, second],
        source_ids=["b", "a"],
    ).snapshot()
    right = StaticCatalogProvider(
        provider_id="fixture",
        profile_key="cwq",
        entries=[second, first],
        source_ids=["a", "b"],
    ).snapshot()

    assert left == right
    assert left.digest == right.digest
    assert CatalogSnapshot.from_dict(left.to_dict()) == left
    assert left.entry("field", "attr:a") == second


def test_visible_catalog_entry_delta_is_typed_and_stable() -> None:
    delta = visible_catalog_entry_delta(
        {"rel:old": {"kind": "relation"}},
        {
            "rel:old": {"kind": "relation"},
            "attr:opened": {"kind": "field"},
            "Q1": {"kind": "class", "aliases": ["human"]},
        },
    )

    assert [(entry.kind, entry.public_id) for entry in delta] == [
        ("class", "Q1"),
        ("field", "attr:opened"),
    ]
    assert delta[0].aliases == ("human",)


def test_catalog_rejects_duplicate_or_tampered_entries() -> None:
    entry = CatalogEntry(public_id="rel:x", kind="relation")
    with pytest.raises(ValueError, match="catalog_entry_duplicate"):
        CatalogSnapshot(
            provider_id="fixture",
            profile_key="cwq",
            entries=(entry, entry),
        )
    payload = CatalogSnapshot(
        provider_id="fixture",
        profile_key="cwq",
        entries=(entry,),
    ).to_dict()
    payload["digest"] = "tampered"
    with pytest.raises(ValueError, match="catalog_snapshot_digest_mismatch"):
        CatalogSnapshot.from_dict(payload)


def test_freebase_adapter_uses_public_ontology_only() -> None:
    gfunc = SimpleNamespace(
        roles={"people.person.parents", "people.person.height_meters"},
        property_domain_map={
            "people.person.parents": "people.person",
            "people.person.height_meters": "people.person",
        },
        property_range_map={
            "people.person.parents": "people.person",
            "people.person.height_meters": "type.float",
        },
    )
    snapshot = freebase_catalog_snapshot(gfunc, profile_registry.resolve("CWQ"))

    assert snapshot.entry("relation", "people.person.parents") is not None
    field = snapshot.entry("field", "people.person.height_meters")
    assert field is not None and field.datatype_or_range == "type.float"
    assert field.stable_category_path == (
        "field",
        "people",
        "person",
    )
    assert field.source_digest
    assert snapshot.entry("class", "people.person") is not None
    assert snapshot.summary()["kind_counts"] == {
        "class": 1,
        "field": 1,
        "qualifier": 0,
        "relation": 1,
    }

    gfunc.question = "changed question"
    gfunc.qid = "changed-qid"
    gfunc.gold_plan = {"answer": "changed gold"}
    assert freebase_catalog_snapshot(
        gfunc, profile_registry.resolve("CWQ")
    ).digest == snapshot.digest


def test_kqapro_adapter_publishes_relation_field_qualifier_and_class() -> None:
    gfunc = SimpleNamespace(
        frozen_relation_inventory=lambda: [
            "rel:child",
            "attr:height",
            "qual:point in time",
            "pred:name",
            "pred:instance_of",
        ],
        _key_types={"height": "quantity", "point in time": "date"},
        concepts={"Q1": {"name": "human"}},
    )
    snapshot = kqapro_catalog_snapshot(gfunc, profile_registry.resolve("KQAPro"))

    assert snapshot.entry("relation", "rel:child") is not None
    assert snapshot.entry("field", "attr:height").datatype_or_range == "quantity"
    assert snapshot.entry("qualifier", "qual:point in time").datatype_or_range == "date"
    assert snapshot.entry("class", "Q1").aliases == ("human",)
    assert "question" not in str(snapshot.to_dict()).lower()
    assert "gold" not in str(snapshot.to_dict()).lower()

    gfunc.question = "changed question"
    gfunc.qid = "changed-qid"
    gfunc.gold_plan = {"answer": "changed gold"}
    assert kqapro_catalog_snapshot(
        gfunc, profile_registry.resolve("KQAPro")
    ).digest == snapshot.digest


def test_scoped_catalog_merges_static_and_member_schema_without_filtering() -> None:
    class Backend:
        roles = {"people.person.parents"}
        property_domain_map = {"people.person.parents": "people.person"}
        property_range_map = {"people.person.parents": "people.person"}

        @staticmethod
        def relation_surface_inventory_for_backend_expr(expr):
            assert expr == {"op": "ids", "ids": ["m.1"]}
            return {"relations": ["people.person.parents"]}

        @staticmethod
        def list_relations(member_id):
            assert member_id == "m.1"
            return ["people.person.parents"]

        @staticmethod
        def list_features(member_id):
            assert member_id == "m.1"
            return ["topic_server.population_number"]

    first = scoped_backend_catalog_view(
        backend="freebase_sparql",
        gfunc=Backend(),
        profile=profile_registry.resolve("CWQ"),
        set_id="S0",
        member_ids=("m.1",),
        member_ids_complete=True,
        backend_expr={"op": "ids", "ids": ["m.1"]},
    )
    second = scoped_backend_catalog_view(
        backend="freebase_sparql",
        gfunc=Backend(),
        profile=profile_registry.resolve("CWQ"),
        set_id="S0",
        member_ids=("m.1",),
        member_ids_complete=True,
        backend_expr={"op": "ids", "ids": ["m.1"]},
        static_snapshot=freebase_catalog_snapshot(
            Backend(), profile_registry.resolve("CWQ")
        ),
    )

    assert first == second
    assert first.reachable_public_ids == (
        "people.person.parents",
        "topic_server.population_number",
    )
    assert CatalogView.from_dict(first.to_dict()) == first


def test_set_schema_does_not_delete_properties_from_inherited_domains() -> None:
    snapshot = CatalogSnapshot(
        provider_id="freebase",
        profile_key="cwq",
        entries=(
            CatalogEntry(
                public_id="travel.travel_destination.tourist_attractions",
                kind="relation",
                domains=("travel.travel_destination",),
                applicable_set_kinds=("entity_set",),
            ),
        ),
    )

    selected = snapshot.entries_for_set_schema(
        set_kind="entity_set",
        set_types=("location.citytown",),
        entry_kinds=("relation",),
    )

    assert [entry.public_id for entry in selected] == [
        "travel.travel_destination.tourist_attractions",
    ]


def test_complete_freebase_members_use_one_aggregate_catalog_query() -> None:
    class Backend:
        roles = set()
        property_domain_map = {}
        property_range_map = {}
        aggregate_calls = []
        member_calls = []

        @classmethod
        def catalog_inventory_for_backend_expr(cls, expr):
            cls.aggregate_calls.append(expr)
            return {
                "status": "ok",
                "relations": ["topic_server.population_number"],
                "predicate_kinds": {
                    "topic_server.population_number": ["field"],
                },
            }

        @classmethod
        def list_relations(cls, member_id):
            cls.member_calls.append(("relations", member_id))
            return []

        @classmethod
        def list_features(cls, member_id):
            cls.member_calls.append(("features", member_id))
            return []

    view = scoped_backend_catalog_view(
        backend="freebase_sparql",
        gfunc=Backend(),
        profile=profile_registry.resolve("WebQSP"),
        set_id="S2",
        member_ids=("m.2", "m.1"),
        member_ids_complete=True,
        backend_expr={"op": "expensive_nested_expression"},
    )

    assert Backend.aggregate_calls == [
        {"op": "ids", "ids": ["m.1", "m.2"]}
    ]
    assert Backend.member_calls == []
    assert view.reachable_public_ids == (
        "topic_server.population_number",
    )


def test_aggregate_catalog_preserves_resource_relation_kind() -> None:
    class Backend:
        roles = set()
        property_domain_map = {}
        property_range_map = {}

        @staticmethod
        def catalog_inventory_for_backend_expr(_expr):
            return {
                "status": "ok",
                "relations": ["business.employment_tenure.company"],
                "predicate_kinds": {
                    "business.employment_tenure.company": ["relation"],
                },
            }

    view = scoped_backend_catalog_view(
        backend="freebase_sparql",
        gfunc=Backend(),
        profile=profile_registry.resolve("WebQSP"),
        set_id="S0",
        member_ids=("m.1",),
        member_ids_complete=True,
    )

    entry = next(
        item
        for item in view.entries
        if item.public_id == "business.employment_tenure.company"
    )
    assert entry.kind == "relation"


def test_aggregate_catalog_kind_overrides_unknown_static_range() -> None:
    class Backend:
        roles = {"architecture.museum.established"}
        property_domain_map = {
            "architecture.museum.established": "architecture.museum",
        }
        property_range_map = {}

        @staticmethod
        def catalog_inventory_for_backend_expr(_expr):
            return {
                "status": "ok",
                "relations": ["architecture.museum.established"],
                "predicate_kinds": {
                    "architecture.museum.established": ["field"],
                },
            }

    view = scoped_backend_catalog_view(
        backend="freebase_sparql",
        gfunc=Backend(),
        profile=profile_registry.resolve("CWQ"),
        set_id="S1",
        member_ids=("m.1",),
        member_ids_complete=True,
    )

    matching = [
        entry
        for entry in view.entries
        if entry.public_id == "architecture.museum.established"
    ]
    assert [(entry.kind, entry.public_id) for entry in matching] == [
        ("field", "architecture.museum.established")
    ]


def test_catalog_additions_keep_typed_field_hidden_by_legacy_relation_id() -> None:
    view = CatalogView(
        set_id="S1",
        provider_id="fixture",
        static_catalog_digest="digest",
        entries=(
            CatalogEntry(
                public_id="architecture.museum.established",
                kind="field",
            ),
        ),
    )

    additions = catalog_additions(
        ["architecture.museum.established"],
        view,
    )

    assert [(entry.kind, entry.public_id) for entry in additions] == [
        ("field", "architecture.museum.established")
    ]


def test_catalog_additions_do_not_reorder_or_retype_legacy_surface() -> None:
    view = CatalogView(
        set_id="S0",
        provider_id="fixture",
        static_catalog_digest="digest",
        entries=(
            CatalogEntry(public_id="attr:height", kind="field"),
            CatalogEntry(public_id="rel:parent", kind="relation"),
            CatalogEntry(public_id="qual:point in time", kind="qualifier"),
        ),
    )

    additions = catalog_additions(
        ["qual:point in time", "rel:parent"],
        view,
    )

    assert [(entry.kind, entry.public_id) for entry in additions] == [
        ("field", "attr:height")
    ]


def test_scoped_catalog_omits_intrinsic_observation_fields() -> None:
    class Backend:
        roles = set()
        property_domain_map = {}
        property_range_map = {}

        @staticmethod
        def frozen_relation_inventory():
            return ["name", "node_type", "pred:name", "attr:height"]

        @staticmethod
        def list_relations(_member_id):
            return ["name", "node_type", "pred:name", "attr:height"]

        @staticmethod
        def list_features(_member_id):
            return ["name", "node_type", "pred:name", "attr:height"]

    view = scoped_backend_catalog_view(
        backend="kqapro",
        gfunc=Backend(),
        profile=profile_registry.resolve("KQAPro"),
        set_id="S0",
        member_ids=("Q1",),
        member_ids_complete=True,
    )

    assert "name" not in view.reachable_public_ids
    assert "node_type" not in view.reachable_public_ids
    assert "pred:name" in view.reachable_public_ids
    assert "attr:height" in view.reachable_public_ids


def _current_navigation(count, *, reverse=False):
    entries = tuple(
        SchemaEntry(public_id=f"attr:f{index:04d}", capabilities=("filter", "order", "project"), value_types=("type.int",))
        for index in range(count)
    )
    taxonomy = build_schema_taxonomy(
        tuple(reversed(entries)) if reverse else entries,
        paths={}, provider_id="fixture", namespace="fixture",
    )
    inventory = SchemaInventory(
        SchemaScope("entity_set", "S0"), entries,
        tuple(SchemaBinding(entry.public_id, entry.capabilities, value_types=entry.value_types) for entry in entries),
        complete=True,
    )
    return SchemaNavigator(taxonomy), inventory.schema_view(taxonomy.digest)


def test_schema_navigator_is_the_only_exported_navigation_owner() -> None:
    assert {name for name in catalog_protocol.__all__ if name.endswith("Navigator")} == {"SchemaNavigator"}
    for name in ("CatalogNavigation", "CatalogCategory", "build_catalog_navigation", "CATALOG_NAVIGATION_PAGE_SIZE"):
        assert name not in catalog_protocol.__all__
        assert not hasattr(catalog_protocol, name)


def test_current_navigation_is_bounded_and_stable_without_flat_kind_pages() -> None:
    navigator, view = _current_navigation(23)
    reordered, reordered_view = _current_navigation(23, reverse=True)
    state = navigator.initial_state(view)
    initial = navigator.frontier(view, state)
    assert navigator.taxonomy.digest == reordered.taxonomy.digest
    assert initial.to_runtime_dict() == reordered.frontier(reordered_view, reordered.initial_state(reordered_view)).to_runtime_dict()
    assert initial.visible_entry_ids == ()
    assert len(initial.visible_category_ids) <= navigator.taxonomy.policy.max_children_per_category
    assert all(not category.startswith("schema_field") for category in initial.visible_category_ids)
    for _ in range(8):
        decision = navigator.next_disclosure(view, state, "attr:f0022", "filter")
        if decision.status == "ready":
            break
        frontier = navigator.frontier(view, state)
        assert decision.category_id in frontier.visible_category_ids
        transition = navigator.apply_expand(view, state, decision.category_id)
        assert transition.ok
        after = navigator.frontier(view, transition.state)
        assert len(set(after.visible_entry_ids) - set(frontier.visible_entry_ids)) <= navigator.taxonomy.policy.page_size
        assert len(after.next_page_ids) <= 1
        state = transition.state
    else:
        pytest.fail("public target must be reachable through current bounded navigation")
    assert "attr:f0022" in navigator.frontier(view, state).visible_entry_ids


def test_current_runtime_state_contains_only_visible_navigation_delta() -> None:
    navigator, view = _current_navigation(1000)
    frontier = navigator.frontier(view, navigator.initial_state(view))
    runtime = frontier.to_runtime_dict()

    assert runtime["taxonomy_digest"] == navigator.taxonomy.digest
    assert set(runtime["visible_category_ids"]) == {item["category_id"] for item in runtime["categories"]}
    assert len(runtime["categories"]) <= navigator.taxonomy.policy.max_children_per_category
    assert sum(category["entry_count"] for category in runtime["categories"]) == 1000
    assert "entry_paths" not in runtime
    assert all("child_ids" not in category for category in runtime["categories"])
    assert runtime["entries"] == []
    # Public label ranges can name their endpoints; only exact disclosed
    # entries and bindings convey field authority, never category labels.
    assert runtime["visible_entry_ids"] == runtime["bindings"] == []
    assert all("entry_ids" not in category for category in runtime["categories"])
    assert len(json.dumps(runtime, sort_keys=True)) < 4000
