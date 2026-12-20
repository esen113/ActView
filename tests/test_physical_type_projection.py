"""One loader/provider consumes frozen occurrence types without a class scan."""
import pytest

from tot.agent.catalog_provider import freebase_schema_inventory, freebase_schema_taxonomy
from tot.ontology.freebase_schema import freebase_schema_input_paths, load_freebase_schema
from tot.protocol.authorization import authorize
from tot.protocol.catalog import SchemaNavigator, SchemaScope
from tot.protocol.evidence import EvidenceFrontierBuilder, schema_frontier_observation
from tot.scripts.export_freebase_schema_declarations import export_physical_types
from tests.test_physical_type_export import dictionary, backend


def loaded_index(path, *, typed_objects=True, common_parent=False):
    path.mkdir()
    dictionary(path / "fb_physical_predicates")
    (path / "fb_roles.tsv").write_text("test.country test.b type.float\n" + (
        "common.topic test.inherited type.text\n" if common_parent else ""))
    graph = backend()
    read = graph.schema_physical_predicate_types
    def types(ids):
        result = read(ids)
        for row in result["predicates"]:
            if row["public_id"] == "test.a":
                row["subject_types"] = ["test.city"]
            elif row["public_id"] == "test.b":
                row.update(subject_types=["test.country"], object_types=["test.city"] if typed_objects else [],
                           resource_objects=True, literal_datatypes=[])
            else:
                row["subject_types"] = ["test.person"]
            if common_parent:
                row["subject_types"] = sorted(set(row["subject_types"]) | {"common.topic"})
                if row.get("object_types"):
                    row["object_types"] = sorted(set(row["object_types"]) | {"common.topic"})
        return result
    graph.schema_physical_predicate_types = types
    export_physical_types(graph, dictionary_dir=path / "fb_physical_predicates",
                          output_dir=path / "fb_physical_types", source_id="fixture", batch_size=2)
    schema = load_freebase_schema(path)
    schema._backend_expr_output_type = lambda expr: expr.get("type", "test.city")
    schema._schema_type_lineage = lambda kind: [kind, "common.topic"] if common_parent else [kind]
    def forbidden(expr):
        pytest.fail("A frozen ClassSet projection must not scan online instances")
    schema.catalog_inventory_for_backend_expr = forbidden
    return schema


@pytest.mark.parametrize("preview_ids", [(), ("m.preview",)])
def test_large_class_has_scoped_forward_and_reverse_candidates_without_query(tmp_path, preview_ids):
    path = tmp_path / "ontology"
    schema = loaded_index(path)
    observed = freebase_schema_inventory(schema, scope=SchemaScope("entity_set", "S0"),
                                         member_ids=preview_ids, member_ids_complete=False,
                                         backend_expr={"op": "class", "type": "test.city"})
    assert observed.complete and "frozen_type_capability_upper_bound" in observed.mode
    assert {(row.entry_id, row.direction) for row in observed.bindings} == {
        ("test.a", "forward"), ("test.b", "reverse"),
    }
    assert "test.c" not in {row.entry_id for row in observed.bindings}
    # Observed object types do not overwrite explicit scalar execution types.
    assert schema.property_range_map == {"test.b": "type.float"}
    assert schema.property_domain_map == {"test.b": "test.country"}
    assert schema.property_declarations["test.a"].domain_types == ()
    taxonomy = freebase_schema_taxonomy(schema)
    assert taxonomy.entry("test.b").supports("hop")
    assert taxonomy.entry("test.a").value_types == ("http://www.w3.org/2001/XMLSchema#string",)
    assert taxonomy.entry("test.city").supports("class_select")
    assert set(freebase_schema_input_paths(path)) >= {
        path / "fb_physical_types" / "manifest.json", path / "fb_physical_types" / "predicate_types.jsonl",
    }
    navigator = SchemaNavigator(taxonomy)
    view = observed.schema_view(taxonomy.digest)
    surface = schema_frontier_observation(navigator.frontier(view, navigator.initial_state(view)))
    frontier = EvidenceFrontierBuilder.from_observation_records(entries=[{
        "observation_id": "O1", "shown_sets": {"S0": surface},
    }], question="Which cities have value 6100?")
    action = {"name": "Filter", "args": {"from_set": "S0", "attr": "test.a",
        "op": "==", "value": "6100", "value_type": "string"}}
    assert authorize(action, frontier).allowed
    action["args"].update(op=">", value_type="type.int")
    assert not authorize(action, frontier).allowed


def test_declared_hop_range_is_not_proof_of_actual_node_type_membership(tmp_path):
    schema = loaded_index(tmp_path / "ontology")
    inventory = freebase_schema_inventory(schema, scope=SchemaScope("entity_set", "S0"),
                                          backend_expr={"op": "hop", "rel": "test.b"})
    assert not inventory.complete
    assert "test.a" in {binding.entry_id for binding in inventory.bindings}


def test_observed_common_parent_does_not_import_unrelated_class_fields(tmp_path):
    schema = loaded_index(tmp_path / "ontology", common_parent=True)
    inventory = freebase_schema_inventory(schema, scope=SchemaScope("entity_set", "S0"),
                                          backend_expr={"op": "class", "type": "test.city"})
    assert inventory.complete
    assert {(row.entry_id, row.direction) for row in inventory.bindings} == {
        ("test.a", "forward"), ("test.b", "reverse"), ("test.inherited", "forward"),
    }
    # ClassSet(common.topic) itself may use the complete topic occurrences.
    topic = freebase_schema_inventory(schema, scope=SchemaScope("entity_set", "S1"),
                                      backend_expr={"op": "class", "type": "common.topic"})
    assert "test.c" in {row.entry_id for row in topic.bindings}


@pytest.mark.parametrize("kind", ["test.city", "test.country", "test.person", "common.topic", "unknown"])
def test_indexed_lineage_matches_full_scan_including_physical_directions(tmp_path, monkeypatch, kind):
    from tot.agent.catalog_provider import _FreebaseSchemaIndex
    schema = loaded_index(tmp_path / "ontology", common_parent=True)
    kwargs = dict(scope=SchemaScope("entity_set", "S0"),
                  backend_expr={"op": "class", "type": kind})
    indexed = freebase_schema_inventory(schema, **kwargs)
    # Run the same normalization/authority owner over its original full input.
    monkeypatch.setattr(_FreebaseSchemaIndex, "lineage_candidates",
                        lambda self, lineage, output_type: self.entries)
    scanned = freebase_schema_inventory(schema, **kwargs)
    assert indexed.to_dict() == scanned.to_dict()
    assert indexed.digest == scanned.digest


@pytest.mark.parametrize("case", ["complete_members", "hop", "no_frozen_index"])
def test_only_frozen_class_upper_bound_skips_additive_preview_query(tmp_path, case):
    schema = loaded_index(tmp_path / "ontology")
    calls = []
    def inventory(expr):
        calls.append(expr)
        return {"status": "ok", "complete": True, "bindings": []}
    schema.catalog_inventory_for_backend_expr = inventory
    if case == "no_frozen_index":
        schema.physical_type_source = None
        schema.physical_type_occurrences = {}
    expression = {"op": "hop", "rel": "test.b"} if case == "hop" else {
        "op": "class", "type": "test.city",
    }
    result = freebase_schema_inventory(schema, scope=SchemaScope("entity_set", "S0"),
        backend_expr=expression, member_ids=("m.preview",),
        member_ids_complete=case == "complete_members")
    assert calls == [{"op": "ids", "ids": ["m.preview"]}]
    assert result.complete is (case == "complete_members")


def test_resource_occurrence_without_object_type_still_exposes_forward_hop(tmp_path):
    schema = loaded_index(tmp_path / "ontology", typed_objects=False)
    inventory = freebase_schema_inventory(schema, scope=SchemaScope("entity_set", "S0"),
                                          backend_expr={"op": "class", "type": "test.country"})
    entry, = [row for row in inventory.entries if row.public_id == "test.b"]
    assert entry.supports("hop")
    assert schema.property_range_map["test.b"] == "type.float"


def test_type_directory_requires_complete_matching_dictionary(tmp_path):
    (tmp_path / "fb_physical_types").mkdir()
    with pytest.raises(ValueError, match="dictionary_required"):
        load_freebase_schema(tmp_path)
    dictionary(tmp_path / "fb_physical_predicates")
    with pytest.raises(FileNotFoundError):
        load_freebase_schema(tmp_path)
