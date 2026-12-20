"""Use checked-in ontology rows to distinguish a numeric CVT from its fields."""

from pathlib import Path

import pytest

from tests.test_schema_provider_inputs import FreebaseSchemaFixture
from tot.agent.catalog_provider import freebase_schema_entries, freebase_schema_inventory, freebase_schema_taxonomy
from tot.protocol.authorization import authorize
from tot.protocol.catalog import SchemaNavigator, SchemaScope
from tot.protocol.evidence import EvidenceFrontierBuilder, schema_frontier_observation


@pytest.mark.parametrize("relation,cvt,number_type", [
    ("education.university.number_of_postgraduates", "measurement_unit.dated_integer", "type.int"),
    ("location.statistical_region.arithmetic_population_density", "measurement_unit.dated_float", "type.float"),
])
def test_numeric_cvt_range_remains_hoppable_and_its_number_field_is_numeric(relation, cvt, number_type):
    roles = Path(__file__).resolve().parents[1] / "tot" / "ontology" / "fb_roles.tsv"
    selected = [parts for line in roles.read_text(encoding="utf-8").splitlines()
                if len(parts := line.split()) == 3 and (parts[1] == relation or parts[0] == cvt)]
    graph = FreebaseSchemaFixture()
    graph.property_domain_map = {prop: domain for domain, prop, _ in selected}
    graph.property_range_map = {prop: range_id for _, prop, range_id in selected}
    graph.roles = set(graph.property_domain_map)
    graph.type_parents = {}
    number = cvt + ".number"
    assert graph.property_range_map[relation] == cvt
    assert graph.property_range_map[number] == number_type

    entries = {entry.public_id: entry for entry in freebase_schema_entries(graph)}
    assert entries[relation].supports("hop")
    assert not entries[relation].supports("order")
    assert entries[relation].value_types == ()
    assert entries[relation].range_types == (cvt,)
    assert entries[cvt].supports("class_select")
    assert entries[number].value_types == (number_type,)
    assert entries[number].supports("filter") and entries[number].supports("order")
    assert not entries[number].supports("hop")
    assert number_type not in entries

    taxonomy = freebase_schema_taxonomy(graph)
    navigator = SchemaNavigator(taxonomy)
    shown_sets = {}
    for set_id, type_id in (("S0", graph.property_domain_map[relation]), ("S1", cvt)):
        inventory = freebase_schema_inventory(graph, scope=SchemaScope("entity_set", set_id),
                                              backend_expr={"op": "class", "type": type_id})
        view = inventory.schema_view(taxonomy.digest)
        frontier = navigator.frontier(view, navigator.initial_state(view))
        shown_sets[set_id] = schema_frontier_observation(frontier)
    evidence = EvidenceFrontierBuilder.from_observation_records(
        entries=[{"observation_id": "O1", "shown_sets": shown_sets}], question="Which measurement exceeds 100?",
    )
    assert authorize({"name": "ForwardHop", "args": {"from_set": "S0", "rel": relation}}, evidence).allowed
    assert authorize({"name": "Filter", "args": {"from_set": "S1", "attr": number, "op": ">", "value": 100}}, evidence).allowed
    assert authorize({"name": "OrderBy", "args": {"from_set": "S1", "attr": number, "dir": "DESC"}}, evidence).allowed
    assert graph.queries == []
