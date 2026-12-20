"""Provider input contracts; no model, backend process, or value queries."""

from types import SimpleNamespace

import pytest

from tot.agent.catalog_provider import (
    freebase_schema_entries, freebase_schema_inventory, freebase_schema_taxonomy,
    schema_inventory_for_backend, schema_taxonomy_for_backend, SchemaInventoryBackendError,
)
from tot.protocol.catalog import SchemaInventory, SchemaScope


class FreebaseSchemaFixture:
    property_domain_map = {
        "film.film.runtime": "film.film",
        "film.film.genre": "film.film",
        "film.director.film": "film.director",
    }
    property_range_map = {
        "film.film.runtime": "type.float",
        "film.film.genre": "type.enumeration",
        "film.director.film": "film.film",
    }
    roles = set(property_domain_map)
    type_parents = {
        "film.film": ["type.object"],
        "unreferenced.child": ["unreferenced.parent"],
    }
    reverse_map = {}

    def __init__(self, aggregate=None):
        self.aggregate = aggregate or {"status": "empty", "predicate_kinds": {}}
        if "bindings" not in self.aggregate:
            self.aggregate["bindings"] = []
            for key, kinds in self.aggregate.get("predicate_kinds", {}).items():
                capabilities = set()
                if "field" in kinds:
                    capabilities.update(("filter", "order", "project"))
                if "relation" in kinds:
                    capabilities.update(("hop", "project"))
                self.aggregate["bindings"].append({
                    "entry_id": key, "direction": "forward", "capabilities": sorted(capabilities),
                })
        self.aggregate.setdefault("complete", self.aggregate["status"] in {"ok", "empty"} and not self.aggregate.get("limited"))
        self.queries = []

    def _backend_expr_output_type(self, expr):
        return expr.get("type") if expr.get("op") == "class" else None

    def _schema_type_lineage(self, type_id):
        return [type_id, *self.type_parents.get(type_id, ())]

    def catalog_inventory_for_backend_expr(self, expr):
        assert expr.get("op") == "ids", "must not scan an unbounded backend expression"
        self.queries.append(expr)
        return self.aggregate

    def get_feature(self, *args):
        pytest.fail("schema disclosure must not read feature values")

    def list_relations(self, *args):
        pytest.fail("complete IDs should use one aggregate, not N member probes")

    def list_features(self, *args):
        pytest.fail("complete IDs should use one aggregate, not N member probes")


def test_freebase_entries_are_canonical_and_include_all_loaded_classes():
    entries = freebase_schema_entries(FreebaseSchemaFixture())
    by_id = {entry.public_id: entry for entry in entries}
    assert len(by_id) == len(entries)
    assert by_id["film.film.runtime"].value_types == ("type.float",)
    assert set(by_id["film.film.runtime"].capabilities) == {"filter", "order", "project"}
    assert by_id["film.film.genre"].value_types == ("type.enumeration",)
    assert by_id["unreferenced.child"].supports("class_select")
    assert by_id["unreferenced.parent"].supports("class_select")
    assert "type.float" not in by_id
    assert all("fact_set" not in entry.scope_kinds for entry in entries)


def test_static_index_reuses_only_frozen_metadata_and_still_queries_each_scope(monkeypatch):
    from tot.agent import catalog_provider as provider
    graph = FreebaseSchemaFixture()
    index = provider._freebase_schema_index(graph)
    assert index.entries is freebase_schema_entries(graph)
    assert index.by_id == {entry.public_id: entry for entry in index.entries}
    expected_digest = provider._entry_source_digest({entry.public_id: entry.source_digest for entry in index.entries})
    calls = []
    digest = provider._entry_source_digest
    def counted(payload):
        calls.append(payload)
        return digest(payload)
    monkeypatch.setattr(provider, '_entry_source_digest', counted)
    first = freebase_schema_inventory(graph, scope=SchemaScope('entity', 'm.first'))
    graph.aggregate = {'status': 'ok', 'complete': True, 'bindings': [{
        'entry_id': 'film.film.runtime', 'direction': 'forward', 'capabilities': ['filter'],
    }]}
    second = freebase_schema_inventory(graph, scope=SchemaScope('entity', 'm.second'))
    assert first.source_digest == second.source_digest == expected_digest
    assert calls.count({entry.public_id: entry.source_digest for entry in index.entries}) == 1
    assert not first.bindings and second.bindings
    assert len(graph.queries) == 2
    with pytest.raises(TypeError):
        index.by_id['injected'] = index.entries[0]


def test_static_index_is_per_backend_and_does_not_retain_backend_objects():
    import gc
    import weakref
    from tot.agent import catalog_provider as provider
    first, second = FreebaseSchemaFixture(), FreebaseSchemaFixture()
    second.property_range_map = {**second.property_range_map, 'film.film.runtime': 'type.int'}
    left, right = provider._freebase_schema_index(first), provider._freebase_schema_index(second)
    assert left is not right and left.source_digest != right.source_digest
    reference = weakref.ref(first)
    del first
    gc.collect()
    assert reference() is None


def test_freebase_resource_predicate_has_one_entry_with_filter_but_no_order():
    graph = FreebaseSchemaFixture()
    canonical = {entry.public_id: entry for entry in freebase_schema_entries(graph)}
    relation = canonical["film.director.film"]
    assert relation.capabilities == ("filter", "hop", "project")
    assert relation.value_types == () and relation.range_types == ("film.film",)
    inventory = freebase_schema_inventory(
        graph, scope=SchemaScope("entity_set", "S0"),
        backend_expr={"op": "class", "type": "film.director"},
    )
    binding = next(binding for binding in inventory.bindings if binding.entry_id == relation.public_id)
    assert binding.direction == "forward" and binding.capabilities == relation.capabilities


def test_freebase_public_name_alias_keeps_one_scoped_canonical_entry():
    graph = FreebaseSchemaFixture({
        "status": "ok", "predicate_kinds": {"type.object.name": ["field"]},
    })
    graph.property_domain_map = {**graph.property_domain_map, "type.object.name": "type.object"}
    graph.property_range_map = {**graph.property_range_map, "type.object.name": "type.text"}
    taxonomy = freebase_schema_taxonomy(graph)
    canonical = taxonomy.entry("type.object.name")
    assert canonical is not None
    assert taxonomy.entry("name") is None
    for reference in ("name", "type.object.name", "fb:type.object.name", "ns:type.object.name"):
        assert canonical.matches_public_reference(reference)
    assert not canonical.matches_public_reference("film name")
    inventory = freebase_schema_inventory(graph, scope=SchemaScope("entity", "m.film"))
    assert inventory.complete
    assert inventory.entries[0].aliases == canonical.aliases
    assert inventory.bindings[0].entry_id == "type.object.name"
    assert "project" in inventory.bindings[0].capabilities


def test_freebase_class_catalog_is_available_before_any_set():
    graph = FreebaseSchemaFixture()
    inventory = freebase_schema_inventory(graph, scope=SchemaScope(kind="catalog", id="classes"))
    assert inventory.complete
    assert inventory.mode == "ontology_class_catalog"
    assert all(entry.supports("class_select") for entry in inventory.entries)
    assert {binding.entry_id for binding in inventory.bindings} == {entry.public_id for entry in inventory.entries}
    assert graph.queries == []


def test_freebase_lineage_keeps_direction_and_does_not_claim_completeness():
    graph = FreebaseSchemaFixture()
    inventory = freebase_schema_inventory(
        graph,
        scope=SchemaScope(kind="entity_set", id="S0"),
        backend_expr={"op": "class", "type": "film.film"},
    )
    assert not inventory.complete
    assert inventory.mode == "type_lineage_candidates"
    bindings = {(binding.entry_id, binding.direction): binding for binding in inventory.bindings}
    assert bindings[("film.film.runtime", "forward")].value_types == ("type.float",)
    assert bindings[("film.director.film", "reverse")].capabilities == ("hop",)
    assert ("film.director.film", "forward") not in bindings
    assert graph.queries == []


def test_freebase_thousand_members_with_ten_shared_fields_disclose_ten_fields():
    fields = {f"domain.type.field_{index}": ["field"] for index in range(10)}
    graph = FreebaseSchemaFixture({"status": "ok", "predicate_kinds": fields})
    ids = [f"m.{index}" for index in range(1000)]
    inventory = freebase_schema_inventory(
        graph,
        scope=SchemaScope(kind="entity_set", id="S0"),
        member_ids=ids + ids,
        member_ids_complete=True,
    )
    assert len(inventory.entries) == 10
    assert {entry.public_id for entry in inventory.entries} == set(fields)
    assert len(graph.queries) == 1
    assert len(graph.queries[0]["ids"]) == 1000
    assert inventory.complete
    assert inventory.mode == "complete_members_directional"


def test_freebase_observed_mixed_predicate_has_one_entry_and_both_capabilities():
    graph = FreebaseSchemaFixture({
        "status": "ok",
        "predicate_kinds": {"film.film.runtime": ["field", "relation"]},
    })
    inventory = freebase_schema_inventory(
        graph,
        scope=SchemaScope(kind="entity", id="m.film"),
    )
    assert len(inventory.entries) == 1
    assert set(inventory.entries[0].capabilities) == {"hop", "filter", "order", "project"}
    assert inventory.entries[0].value_types == ("type.float",)
    assert all(binding.direction == "forward" for binding in inventory.bindings)
    assert graph.queries == [{"op": "ids", "ids": ["m.film"]}]


def test_freebase_partial_members_are_additive_and_never_trigger_full_expr_query():
    graph = FreebaseSchemaFixture()
    graph.list_features = lambda member: ["film.film.runtime"]
    graph.list_relations = lambda member: []
    inventory = freebase_schema_inventory(
        graph,
        scope=SchemaScope(kind="entity_set", id="S0"),
        member_ids=["m.sample"],
        member_ids_complete=False,
        backend_expr={"op": "class", "type": "film.film"},
    )
    assert not inventory.complete
    assert "partial_members_additive" in inventory.mode
    assert graph.queries == [{"op": "ids", "ids": ["m.sample"]}]
    assert {entry.public_id for entry in inventory.entries} >= {"film.film.runtime"}


@pytest.mark.parametrize("status,limited", [("limited", True), ("failed", False), ("ok", True)])
def test_freebase_failed_or_limited_aggregate_does_not_claim_complete(status, limited):
    graph = FreebaseSchemaFixture({
        "status": status,
        "limited": limited,
        "predicate_kinds": {"film.film.runtime": ["field"]},
    })
    inventory = freebase_schema_inventory(
        graph,
        scope=SchemaScope(kind="entity", id="m.film"),
    )
    assert not inventory.complete
    # Partial reads can still contribute valid positive schema observations.
    assert all(entry.public_id == "film.film.runtime" for entry in inventory.entries)
    assert inventory.mode.startswith("member_schema_")


def test_freebase_failed_empty_schema_surfaces_backend_reason_and_digests():
    graph = FreebaseSchemaFixture({
        "status": "failed", "bindings": [], "reason": "SP031 compiler failure",
        "query_digests": ["query-digest"], "backend_expression_digest": "expression-digest",
    })
    with pytest.raises(SchemaInventoryBackendError, match="schema_inventory_backend_failed") as error:
        freebase_schema_inventory(graph, scope=SchemaScope("entity", "m.film"))
    assert "SP031" in str(error.value)
    assert "query-digest" in str(error.value)
    assert error.value.backend_expression_digest == "expression-digest"
    assert error.value.query_digests == ("query-digest",)


def test_freebase_schema_query_exception_is_not_reported_as_empty_or_unsupported():
    graph = FreebaseSchemaFixture()

    def fail(_):
        raise RuntimeError("Connect failed")

    graph.catalog_inventory_for_backend_expr = fail
    with pytest.raises(SchemaInventoryBackendError, match="Connect failed"):
        freebase_schema_inventory(graph, scope=SchemaScope("entity", "m.film"))


def test_freebase_successful_empty_schema_remains_a_complete_empty_inventory():
    graph = FreebaseSchemaFixture({"status": "empty", "bindings": []})
    inventory = freebase_schema_inventory(graph, scope=SchemaScope("entity", "m.film"))
    assert inventory.complete and not inventory.bindings
    assert inventory.mode == "complete_members_directional"


def test_freebase_empty_complete_set_requires_no_backend_read():
    graph = FreebaseSchemaFixture()
    inventory = freebase_schema_inventory(
        graph,
        scope=SchemaScope(kind="entity_set", id="S0"),
        member_ids=(),
        member_ids_complete=True,
    )
    assert inventory.complete
    assert inventory.entries == inventory.bindings == ()
    assert graph.queries == []


def test_freebase_rejects_fact_scope_and_mismatched_entity_members():
    graph = FreebaseSchemaFixture()
    with pytest.raises(ValueError, match="freebase_schema_scope_unsupported"):
        freebase_schema_inventory(graph, scope=SchemaScope(kind="fact_set", id="F0"))
    with pytest.raises(ValueError, match="members_mismatch"):
        freebase_schema_inventory(graph, scope=SchemaScope(kind="entity", id="m.a"), member_ids=["m.b"])


def test_freebase_unknown_type_is_not_a_complete_empty_inventory():
    inventory = freebase_schema_inventory(
        FreebaseSchemaFixture(),
        scope=SchemaScope(kind="entity_set", id="S0"),
        backend_expr={"op": "class", "type": "unlisted.type"},
    )
    assert not inventory.complete
    assert inventory.entries == ()


def test_freebase_ontology_changes_affect_source_digest_without_reading_values():
    graph = FreebaseSchemaFixture()
    first = freebase_schema_inventory(graph, scope=SchemaScope(kind="catalog", id="classes"))
    changed_graph = SimpleNamespace(**{
        key: getattr(graph, key)
        for key in ("property_domain_map", "property_range_map", "roles", "type_parents", "reverse_map")
    })
    changed_graph.type_parents = dict(changed_graph.type_parents, new_child=["new_parent"])
    second = freebase_schema_inventory(changed_graph, scope=SchemaScope(kind="catalog", id="classes"))
    assert first.source_digest != second.source_digest


def test_schema_backend_dispatch_uses_freebase_capabilities_not_benchmark_name():
    graph = FreebaseSchemaFixture()
    assert schema_taxonomy_for_backend(graph) is freebase_schema_taxonomy(graph)
    scope = SchemaScope("catalog", "classes")
    assert schema_inventory_for_backend(graph, scope=scope) == freebase_schema_inventory(graph, scope=scope)


def test_schema_backend_explicit_extension_takes_precedence_and_receives_public_scope():
    graph = FreebaseSchemaFixture()
    taxonomy = freebase_schema_taxonomy(graph)
    scope = SchemaScope("entity_set", "S9")
    inventory = SchemaInventory(scope, (), (), complete=False)
    calls = []
    graph.schema_taxonomy = lambda: taxonomy
    graph.schema_inventory = lambda **kwargs: calls.append(kwargs) or inventory
    assert schema_taxonomy_for_backend(graph) is taxonomy
    assert schema_inventory_for_backend(
        graph, scope=scope, member_ids=["m.sample"], member_ids_complete=False,
        backend_expr={"op": "class", "type": "people.person"},
    ) is inventory
    assert calls == [{
        "scope": scope, "member_ids": ["m.sample"], "member_ids_complete": False,
        "backend_expr": {"op": "class", "type": "people.person"},
    }]
    assert graph.queries == []


def test_schema_backend_unknown_or_invalid_extension_does_not_fall_back():
    with pytest.raises(ValueError, match="schema_backend_unsupported"):
        schema_taxonomy_for_backend(object())
    with pytest.raises(TypeError, match="schema_backend_taxonomy_invalid"):
        schema_taxonomy_for_backend(SimpleNamespace(schema_taxonomy=lambda: None))
    with pytest.raises(TypeError, match="schema_backend_inventory_invalid"):
        schema_inventory_for_backend(
            SimpleNamespace(schema_inventory=lambda **kwargs: SchemaInventory(SchemaScope("entity_set", "wrong"), (), ())),
            scope=SchemaScope("entity_set", "S0"),
        )


def test_schema_backend_kqa_dispatch_does_not_materialize_backend_expression(monkeypatch):
    from tot.agent import schema_catalog_provider_v2 as kqa

    graph = SimpleNamespace(concepts={}, frozen_relation_inventory=lambda: ())
    scope = SchemaScope("fact_set", "F0")
    inventory = SchemaInventory(scope, (), (), complete=False)
    calls = []
    monkeypatch.setattr(kqa, "kqapro_schema_inventory", lambda gfunc, **kwargs: calls.append((gfunc, kwargs)) or inventory)
    assert schema_inventory_for_backend(graph, scope=scope, member_ids=["fact1"], backend_expr={"op": "unsafe"}) is inventory
    assert calls == [(graph, {"scope": scope, "member_ids": ["fact1"], "member_ids_complete": False})]
