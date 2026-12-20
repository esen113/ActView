"""Declared schema survives an empty denotation; fake transport only."""
import pytest

from tests.test_schema_provider_inputs import FreebaseSchemaFixture
from tests.test_schema_deferred_execution_v2 import _fixture, _run, _last_meta, FIELD, CLASS
from tot.agent.catalog_provider import freebase_schema_inventory
from tot.protocol.catalog import SchemaScope


def test_typed_empty_members_keep_declared_schema_and_direction_without_io():
    graph = FreebaseSchemaFixture()
    inventory = freebase_schema_inventory(
        graph, scope=SchemaScope("entity_set", "S0"),
        backend_expr={"op": "class", "type": "film.film"},
        member_ids=(), member_ids_complete=True,
    )
    bindings = {(b.entry_id, b.direction): b for b in inventory.bindings}
    assert graph.queries == []
    assert inventory.complete  # Complete empty denotation; schema may be an upper bound.
    assert set(bindings) == {
        ("film.film.runtime", "forward"),
        ("film.film.genre", "forward"),
        ("film.director.film", "reverse"),
    }
    assert bindings[("film.film.runtime", "forward")].value_types == ("type.float",)
    assert bindings[("film.director.film", "reverse")].capabilities == ("hop",)


@pytest.mark.parametrize("expr", [None, {"op": "class", "type": "unlisted.type"}])
def test_empty_without_declared_schema_does_not_invent_entries_or_query(expr):
    graph = FreebaseSchemaFixture()
    inventory = freebase_schema_inventory(
        graph, scope=SchemaScope("entity_set", "S0"), backend_expr=expr,
        member_ids=(), member_ids_complete=True,
    )
    assert inventory.complete
    assert not inventory.entries and not inventory.bindings
    assert graph.queries == []


def test_empty_filter_keeps_hop_type_for_scoped_schema():
    agent, state, graph = _fixture(rows=())
    graph.property_domain_map["test.owner.items"] = "test.owner"
    graph.property_range_map["test.owner.items"] = CLASS
    graph.roles.add("test.owner.items")
    source = {"op": "hop", "rel": "test.owner.items", "src_ids": ["m.owner"],
              "reverse": False, "k": 1}
    state["sets_meta"]["Ssource"] = {
        "members": ["m.item"], "size": 1, "exact_size": 1,
        "members_limited": False, "backend_expr": source,
    }
    _run(agent, state, "Filter", from_set="Ssource", attr=FIELD, op=">", value=2.2)
    meta = _last_meta(state)
    assert meta["members"] == []
    assert meta["backend_expr"]["input"] == source
    assert graph._backend_expr_output_type(meta["backend_expr"]) == CLASS
    scope = SchemaScope("entity_set", state["last_set_id"])
    inputs = agent._schema_scope_inputs(state, scope)
    assert inputs["member_ids_complete"]
    before = len(graph.queries)
    inventory = freebase_schema_inventory(graph, scope=scope, **inputs)
    assert len(graph.queries) == before
    assert FIELD in {entry.public_id for entry in inventory.entries}
