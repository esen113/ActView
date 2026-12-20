"""Frozen physical IDs extend the same schema input, never a per-QID overlay."""
from dataclasses import asdict
import hashlib
import json

import pytest

from tot.agent.catalog_provider import freebase_schema_entries, freebase_schema_inventory, freebase_schema_taxonomy
from tot.protocol.catalog import SchemaNavigator, SchemaScope
from tot.protocol.evidence import EvidenceFrontierBuilder, schema_frontier_observation
from tot.protocol.authorization import authorize
from tot.ontology.freebase_schema import (
    FreebaseDeclarationSource, FreebasePhysicalPredicateSource,
    FreebasePropertyDeclaration, FreebaseSchemaSnapshot,
    freebase_schema_input_paths, load_freebase_physical_predicates,
    load_freebase_schema, merge_freebase_schema_sources,
)


def write_source(directory, ids=("example.numeric", "example.undeclared")):
    directory.mkdir(parents=True)
    data = "".join(json.dumps({"public_id": identifier}) + "\n" for identifier in ids).encode()
    (directory / "predicates.jsonl").write_bytes(data)
    manifest = {
        "schema_version": "tot.freebase_physical_predicate_export.v1",
        "traversal_complete": True,
        "coverage": "default_dataset_freebase_predicate_ids",
        "source_id": "fixture-snapshot",
        "snapshot_consistency": "not_transaction_verified",
        "counts": {"predicates": len(ids)},
        "files": {"predicates": {"path": "predicates.jsonl", "sha256": hashlib.sha256(data).hexdigest()}},
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def test_loader_merges_physical_ids_without_fabricating_a_numeric_datatype(tmp_path):
    (tmp_path / "fb_roles.tsv").write_text("example.item example.numeric type.int\n")
    directory = tmp_path / "fb_physical_predicates"
    manifest = write_source(directory)
    schema = load_freebase_schema(tmp_path)
    assert schema.declaration_source is None
    assert schema.physical_predicate_source.source_digest == manifest["files"]["predicates"]["sha256"]
    assert schema.roles == {"example.numeric", "example.undeclared"}
    assert schema.property_range_map == {"example.numeric": "type.int"}
    assert schema.property_domain_map == {"example.numeric": "example.item"}
    unknown = schema.property_declarations["example.undeclared"]
    assert unknown.domain_types == unknown.range_types == unknown.reverse_properties == ()
    entry, = [entry for entry in freebase_schema_entries(schema) if entry.public_id == "example.undeclared"]
    assert not entry.value_types and not entry.domain_types
    assert set(entry.capabilities) == {"filter", "order", "project", "hop"}
    assert set(freebase_schema_input_paths(tmp_path)) == {
        tmp_path / "fb_roles.tsv", directory / "manifest.json", directory / "predicates.jsonl",
    }


def test_both_sources_merge_once_without_overwriting_declarations_or_baseline():
    baseline = FreebaseSchemaSnapshot(roles={"example.old"}, type_parents={"example.item": ["common.topic"]})
    before = asdict(baseline)
    declared = FreebaseDeclarationSource((FreebasePropertyDeclaration(
        "example.mixed", ("example.item",), ("example.target", "type.float"), (),
    ),), "declarations", "a" * 64, "not_transaction_verified")
    physical = FreebasePhysicalPredicateSource(("example.mixed", "example.undeclared"),
                                               "physical", "b" * 64, "not_transaction_verified")
    result = merge_freebase_schema_sources(baseline, declarations=declared, physical=physical)
    assert asdict(baseline) == before
    assert result.declaration_source is declared and result.physical_predicate_source is physical
    assert result.property_declarations["example.mixed"] == declared.properties[0]
    assert "example.mixed" not in result.property_range_map
    assert result.properties_by_range["type.float"] == ["example.mixed"]
    result.type_parents["example.item"].append("example.other")
    assert asdict(baseline) == before
    with pytest.raises(ValueError, match="source_already_bound"):
        merge_freebase_schema_sources(result, declarations=declared, physical=physical)


@pytest.mark.parametrize("mutation,reason", [
    (lambda m: m.update(traversal_complete=False), "incomplete"),
    (lambda m: m.update(coverage="sampled_question_fields"), "incomplete"),
    (lambda m: m.update(snapshot_consistency="verified"), "source_invalid"),
    (lambda m: m["files"]["predicates"].update(path="../elsewhere.jsonl"), "path_invalid"),
    (lambda m: m["files"]["predicates"].update(sha256="0" * 64), "digest_mismatch"),
    (lambda m: m["counts"].update(predicates=99), "count_mismatch"),
    (lambda m: m["counts"].pop("predicates"), "count_invalid"),
])
def test_bad_manifest_cannot_silently_fall_back_to_old_ontology(tmp_path, mutation, reason):
    directory = tmp_path / "fb_physical_predicates"
    manifest = write_source(directory)
    mutation(manifest)
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=reason):
        load_freebase_schema(tmp_path)


@pytest.mark.parametrize("ids", [("example.z", "example.a"), ("example.a", "example.a")])
def test_input_order_is_validated_not_silently_repaired(tmp_path, ids):
    write_source(tmp_path / "source", ids)
    with pytest.raises(ValueError, match="order_invalid"):
        load_freebase_physical_predicates(tmp_path / "source")


def test_incomplete_publication_stays_visible_to_provenance_and_fails_load(tmp_path):
    directory = tmp_path / "fb_physical_predicates"
    directory.mkdir()
    assert set(freebase_schema_input_paths(tmp_path)) == {
        directory / "manifest.json", directory / "predicates.jsonl",
    }
    with pytest.raises(FileNotFoundError):
        load_freebase_schema(tmp_path)


def test_complete_member_schema_discloses_physical_type_without_relabelling_frozen_entry(tmp_path):
    write_source(tmp_path / "fb_physical_predicates", ids=("example.undeclared",))
    schema = load_freebase_schema(tmp_path)
    calls = []
    def inventory(expr):
        calls.append(expr)
        return {"status": "ok", "complete": True, "bindings": [{
            "entry_id": "example.undeclared", "direction": "forward",
            "capabilities": ["filter", "order", "project"], "value_types": ["string"],
        }]}
    schema.catalog_inventory_for_backend_expr = inventory
    observed = freebase_schema_inventory(schema, scope=SchemaScope("entity_set", "S0"),
                                         member_ids=["m.fixture"], member_ids_complete=True)
    taxonomy = freebase_schema_taxonomy(schema)
    frozen = taxonomy.entry("example.undeclared")
    assert frozen is not None and not frozen.value_types
    navigator = SchemaNavigator(taxonomy)
    view = observed.schema_view(taxonomy.digest)
    surface = schema_frontier_observation(navigator.frontier(view, navigator.initial_state(view)))
    frontier = EvidenceFrontierBuilder.from_observation_records(entries=[{
        "observation_id": "O1", "shown_sets": {"S0": surface},
    }], question="Which objects have the value 6100?")
    text_filter = {"name": "Filter", "args": {
        "from_set": "S0", "attr": "example.undeclared", "op": "==",
        "value": "6100", "value_type": "string",
    }}
    assert authorize(text_filter, frontier).allowed
    numeric_filter = {"name": "Filter", "args": {**text_filter["args"], "op": ">", "value_type": "type.int"}}
    assert not authorize(numeric_filter, frontier).allowed
    assert calls == [{"op": "ids", "ids": ["m.fixture"]}]
    assert observed.complete and "complete_members" in observed.mode
    assert not schema.property_range_map and taxonomy.entry("example.undeclared") == frozen


def test_physical_ids_alone_do_not_certify_large_class_coverage(tmp_path):
    write_source(tmp_path / "fb_physical_predicates", ids=("example.undeclared",))
    schema = load_freebase_schema(tmp_path)
    schema._backend_expr_output_type = lambda expr: "example.item"
    schema._schema_type_lineage = lambda kind: [kind]
    def forbidden(expr):
        pytest.fail("Known large class must not be scanned to repair a missing offline domain index")
    schema.catalog_inventory_for_backend_expr = forbidden
    observed = freebase_schema_inventory(schema, scope=SchemaScope("entity_set", "S0"),
                                         backend_expr={"op": "class", "type": "example.item"})
    # The separate type-to-capability coverage gap must remain explicit. An
    # ID dictionary cannot establish the domain of an undeclared predicate.
    assert not observed.complete and not observed.bindings
