"""Lossless schema facts and conservative execution maps share one input owner."""
from dataclasses import asdict

import pytest

from tot.agent.catalog_provider import freebase_schema_entries, freebase_schema_inventory, freebase_schema_taxonomy
from tot.ontology.freebase_schema import (
    FreebaseDeclarationSource, FreebasePropertyDeclaration, FreebaseSchemaSnapshot,
    load_freebase_schema, merge_freebase_property_declarations,
)
from tot.ontology.freebase_schema_taxonomy import freebase_semantic_source
from tot.protocol.authorization import authorize
from tot.protocol.catalog import SchemaNavigator, SchemaScope
from tot.protocol.evidence import EvidenceFrontierBuilder, schema_frontier_observation


def _declaration(identifier, domains=(), ranges=(), inverses=()):
    return FreebasePropertyDeclaration.from_dict({"public_id": identifier,
        "domain_types": sorted(domains), "range_types": sorted(ranges),
        "reverse_properties": sorted(inverses)})


def _source(*records):
    return FreebaseDeclarationSource(tuple(sorted(records, key=lambda row: row.public_id)),
                                    "fixture", "a" * 64, "not_transaction_verified")


def test_merge_retains_alternatives_and_only_projects_singleton_execution_types():
    baseline = FreebaseSchemaSnapshot(roles={"base.old"}, property_domain_map={"base.old": "base.item"},
                                     property_range_map={"base.old": "type.int"},
                                     type_parents={"base.item": ["common.topic"]})
    before = asdict(baseline)
    source = _source(_declaration("new.mixed", ("new.a", "new.b"), ("new.object", "type.float")),
                     _declaration("new.known", ("new.a",), ("type.int",)),
                     _declaration("new.unknown", ("new.a",)))
    schema = merge_freebase_property_declarations(baseline, source)
    assert asdict(baseline) == before and schema.declaration_source is source
    assert schema.property_range_map == {"base.old": "type.int", "new.known": "type.int"}
    assert "new.mixed" not in schema.property_domain_map
    assert schema.properties_by_domain["new.b"] == ["new.mixed"]
    assert schema.properties_by_domain["new.a"] == ["new.known", "new.mixed", "new.unknown"]
    assert schema.property_declarations["new.mixed"].range_types == ("new.object", "type.float")
    assert schema.type_parents == baseline.type_parents
    assert schema.type_parents["base.item"] is not baseline.type_parents["base.item"]
    with pytest.raises(ValueError, match="source_already_bound"):
        merge_freebase_property_declarations(schema, source)


def test_conflicting_baseline_is_not_overwritten_and_added_alternatives_are_not_collapsed():
    baseline = FreebaseSchemaSnapshot(roles={"example.p"}, property_range_map={"example.p": "type.int"})
    with pytest.raises(ValueError, match="baseline_conflict:example.p:range_types"):
        merge_freebase_property_declarations(baseline, _source(_declaration("example.p", ranges=("type.text",))))
    merged = merge_freebase_property_declarations(baseline, _source(
        _declaration("example.p", ranges=("type.float", "type.int"))))
    assert "example.p" not in merged.property_range_map
    assert merged.property_declarations["example.p"].range_types == ("type.float", "type.int")
    assert baseline.property_range_map == {"example.p": "type.int"}


def test_inverse_projection_requires_unique_reciprocal_pairs():
    schema = merge_freebase_property_declarations(FreebaseSchemaSnapshot(), _source(
        _declaration("example.p", inverses=("example.q", "example.r")),
        _declaration("example.single", inverses=("example.back",)),
    ))
    assert schema.reverse_map == {"example.single": "example.back", "example.back": "example.single"}
    assert schema.property_declarations["example.p"].reverse_properties == ("example.q", "example.r")


def test_mixed_and_unknown_predicates_have_one_canonical_entry_and_one_category_path():
    schema = merge_freebase_property_declarations(FreebaseSchemaSnapshot(), _source(
        _declaration("example.mixed", ("example.left", "example.right"), ("example.object", "type.float")),
        _declaration("example.unknown", ("example.left",)),
    ))
    entries = freebase_schema_entries(schema)
    mixed, = [row for row in entries if row.public_id == "example.mixed"]
    assert set(mixed.capabilities) == {"filter", "order", "project", "hop"}
    assert mixed.domain_types == ("example.left", "example.right")
    assert mixed.range_types == ("example.object", "type.float") and mixed.value_types == ("type.float",)
    assert freebase_semantic_source(mixed) == "example"
    unknown, = [row for row in entries if row.public_id == "example.unknown"]
    assert not unknown.value_types and not unknown.range_types
    taxonomy = freebase_schema_taxonomy(schema)
    assert taxonomy.entry("example.mixed") == mixed
    for capability in mixed.capabilities:
        assert (mixed.public_id, capability) in taxonomy._terminal_by_entry_capability


def _public_frontier(schema):
    schema._backend_expr_output_type = lambda expr: "example.item"
    schema._schema_type_lineage = lambda name: [name]
    inventory = freebase_schema_inventory(schema, scope=SchemaScope("entity_set", "S0"),
                                         member_ids_complete=True, backend_expr={"op": "class", "type": "example.item"})
    navigator = SchemaNavigator(freebase_schema_taxonomy(schema))
    view = inventory.schema_view(navigator.taxonomy.digest)
    public = schema_frontier_observation(navigator.frontier(view, navigator.initial_state(view)))
    return EvidenceFrontierBuilder.from_observation_records(entries=[{
        "observation_id": "O1", "shown_sets": {"S0": public},
    }], question="Which objects match City or have a value greater than 2?")


def test_unknown_range_cannot_authorize_numeric_ordering_despite_candidate_capability():
    schema = merge_freebase_property_declarations(FreebaseSchemaSnapshot(), _source(
        _declaration("example.unknown", ("example.item",))))
    frontier = _public_frontier(schema)
    for action in (
        {"name": "OrderBy", "args": {"from_set": "S0", "attr": "example.unknown", "dir": "ASC"}},
        {"name": "Filter", "args": {"from_set": "S0", "attr": "example.unknown", "op": ">", "value": 2, "value_type": "type.float"}},
    ):
        decision = authorize(action, frontier)
        assert not decision.allowed
        assert decision.reason in {"datatype_unknown", "datatype_operator_incompatible"}


def test_imported_mixed_range_supports_both_explicit_filter_roles_from_public_surface():
    from tot.agent.fb_graph_funcs import FBGraphFuncs
    from tot.protocol.grounding import grounding_planner

    schema = merge_freebase_property_declarations(FreebaseSchemaSnapshot(), _source(
        _declaration("example.mixed", ("example.item",), ("example.object", "type.float"))))
    frontier = _public_frontier(schema)
    frontier.entities["m.city"] = {"kind": "observation"}
    backend = FBGraphFuncs.__new__(FBGraphFuncs)
    backend.property_range_map = schema.property_range_map
    def unexpected_query(*args, **kwargs):
        pytest.fail("Public Filter composition must not query values to infer a type")
    backend._sparql_rows = unexpected_query
    for datatype, op, value in (("entity_reference", "==", "m.city"), ("type.float", ">", 2)):
        action = {"name": "Filter", "args": {"from_set": "S0", "attr": "example.mixed",
                                               "value_type": datatype, "op": op, "value": value}}
        assert authorize(action, frontier).allowed
        plan = grounding_planner.plan(action, frontier)
        assert plan.ready and not plan.prerequisites
        compiled = backend.compose_setop_expr("Filter", action["args"],
                                             [{"op": "ids", "ids": ["m.source"]}])
        assert compiled["status"] == "deferred", compiled
        assert compiled["backend_expr"]["value_type"] == datatype
        where = backend._backend_expr_where(compiled["backend_expr"])
        assert "fb:example.mixed" in where
        if datatype == "entity_reference":
            assert "fb:type.object.name" not in where and "fb:m.city" in where
            assert "isNumeric(" not in where
        else:
            assert "isNumeric(" in where and "> 2" in where
            assert "fb:type.object.name" not in where
            assert "REPLACE(" not in where and "xsd:double(" not in where
    assert "example.mixed" not in schema.property_range_map  # No invented singleton storage type.


def test_published_declarations_are_loaded_through_the_same_ontology_entrypoint(tmp_path):
    from tests.test_export_freebase_schema_declarations import _graph, _page, _record
    from tot.scripts.export_freebase_schema_declarations import export_declarations

    roles = tmp_path / "fb_roles.tsv"
    original = "example.item example.old type.int\n"
    roles.write_text(original)
    output = tmp_path / "fb_property_declarations"
    export_declarations(_graph(_page(_record("example.new", ranges=("type.float",)))),
                        output_dir=output, ontology_dir=tmp_path, source_id="fixture")
    schema = load_freebase_schema(tmp_path)
    assert schema.roles == {"example.old", "example.new"}
    assert schema.property_range_map == {"example.old": "type.int", "example.new": "type.float"}
    assert schema.declaration_source.source_id == "fixture"
    assert roles.read_text() == original
    (output / "manifest.json").rename(output / "manifest.json.partial")
    with pytest.raises(FileNotFoundError):
        load_freebase_schema(tmp_path)  # Never silently fall back to the old subset.
