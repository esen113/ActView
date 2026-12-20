from dataclasses import replace
import json

import pytest

from tot.protocol.catalog import SchemaBinding, SchemaEntry, SchemaInventory, SchemaScope


def field(index=0):
    return SchemaEntry(
        public_id=f"field.{index}", capabilities=("filter", "order", "project"),
        value_types=("type.float",), source_id="fixture",
    )


def test_thousand_members_share_ten_schema_entries():
    entries = tuple(field(index) for _ in range(1000) for index in range(10))
    bindings = tuple(SchemaBinding(item.public_id, item.capabilities) for item in entries)
    inventory = SchemaInventory(SchemaScope("entity_set", "S0"), entries, bindings,
                                complete=True, mode="complete_members")
    assert len(inventory.entries) == len(inventory.bindings) == 10
    assert inventory.complete
    assert inventory.digest == SchemaInventory(
        inventory.scope, tuple(reversed(entries)), tuple(reversed(bindings)),
        complete=True, mode="complete_members",
    ).digest


def test_mixed_predicate_has_one_entry_but_scoped_directional_capabilities():
    common = dict(public_id="mixed.p", source_id="fixture")
    literal = SchemaEntry(**common, capabilities=("filter",), value_types=("type.int",))
    relation = SchemaEntry(**common, capabilities=("hop",), directions=("reverse",))
    bindings = (SchemaBinding("mixed.p", ("filter",)),
                SchemaBinding("mixed.p", ("hop",), direction="reverse"))
    inventory = SchemaInventory(SchemaScope("entity_set", "S0"),
                                (literal, relation, literal), bindings)
    assert len(inventory.entries) == 1
    assert inventory.entries[0].capabilities == ("filter", "hop")
    assert inventory.digest == SchemaInventory(inventory.scope, (relation, literal), bindings).digest
    assert not inventory.complete
    assert not bindings[1].supports("hop", direction="forward")


def test_shared_immutable_facts_preserve_union_and_source_order():
    first = field()
    second = replace(first, value_types=("type.int",), source_id="other")
    a = SchemaBinding(first.public_id, ("filter",), source_id="A")
    b = SchemaBinding(first.public_id, ("project",), source_id="B")
    entries = (first, first, second, second, first)
    bindings = (a, a, b, b, a, a)
    shared = SchemaInventory(SchemaScope("entity_set", "S0"), entries, bindings)
    copied = SchemaInventory(shared.scope, tuple(replace(e) for e in entries),
                             tuple(replace(b) for b in bindings))
    assert shared.to_dict() == copied.to_dict()
    assert shared.digest == copied.digest
    assert shared.entries[0].value_types == ("type.float", "type.int")
    assert shared.bindings[0].source_id == "A;A;A;B;B"


def test_entry_canonical_key_preserves_wire_content_and_replace_invalidates_it():
    entry = replace(field(), label="測試", aliases=("alias",))
    expected = json.dumps(entry.to_dict(), ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    assert entry._canonical_key == expected
    output = entry.to_dict()
    output['capabilities'].clear()
    output['aliases'].append('mutation')
    assert entry._canonical_key == expected
    changed = replace(entry, label="updated")
    assert changed._canonical_key != expected
    assert changed._canonical_key == json.dumps(changed.to_dict(), ensure_ascii=True,
                                               sort_keys=True, separators=(",", ":"))


def test_inventory_reuses_key_across_scopes_but_validates_each_binding(monkeypatch):
    entry = field()
    serialized = []
    original = SchemaEntry.to_dict
    def counted(self):
        serialized.append(self.public_id)
        return original(self)
    monkeypatch.setattr(SchemaEntry, 'to_dict', counted)
    for scope_id in ('S0', 'S1'):
        result = SchemaInventory(SchemaScope('entity_set', scope_id), (entry,),
                                 (SchemaBinding(entry.public_id, ('filter',)),))
        assert result.scope.id == scope_id
    assert serialized == [entry.public_id]
    with pytest.raises(ValueError, match='schema_binding_capability_mismatch'):
        SchemaInventory(SchemaScope('entity_set', 'S2'), (entry,),
                        (SchemaBinding(entry.public_id, ('hop',)),))


def test_qualifier_cannot_be_bound_to_entity_scope():
    entry = SchemaEntry("qual:since", ("filter", "qualify"),
                        value_types=("date", "year"), scope_kinds=("fact_set",))
    binding = SchemaBinding(entry.public_id, ("filter",))
    with pytest.raises(ValueError, match="scope_mismatch"):
        SchemaInventory(SchemaScope("entity_set", "S0"), (entry,), (binding,))
    inventory = SchemaInventory(SchemaScope("fact_set", "F0"), (entry,), (binding,))
    assert inventory.entries[0].value_types == ("date", "year")


def test_class_catalog_does_not_require_an_entity_set():
    entry = SchemaEntry("film.film", ("class_select",), scope_kinds=("catalog",))
    inventory = SchemaInventory(SchemaScope("catalog", "classes"), (entry,),
                                (SchemaBinding(entry.public_id, ("class_select",)),),
                                complete=True, mode="ontology_catalog")
    view = inventory.schema_view("taxonomy-digest")
    assert view.scope_kind == "catalog"
    assert view.set_id == "classes"
    assert view.reachable_entry_ids == ("film.film",)
    assert view.bindings == inventory.bindings
    with pytest.raises(ValueError, match="binding_coverage"):
        replace(view, reachable_entry_ids=())


@pytest.mark.parametrize("binding,reason", [
    (SchemaBinding("missing", ("filter",)), "entry_missing"),
    (SchemaBinding("field.0", ("hop",)), "capability_mismatch"),
    (SchemaBinding("field.0", ("filter",), direction="reverse"), "direction_mismatch"),
    (SchemaBinding("field.0", ("filter",), value_types=("date",)), "type_mismatch"),
])
def test_invalid_binding_is_rejected(binding, reason):
    with pytest.raises(ValueError, match=reason):
        SchemaInventory(SchemaScope("entity_set", "S0"), (field(),), (binding,))
