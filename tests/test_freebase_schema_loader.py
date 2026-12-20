from __future__ import annotations

import json
import subprocess
import sys
from collections import defaultdict
from dataclasses import fields
from pathlib import Path

import pytest

from tot.ontology.freebase_schema import FreebaseSchemaError, FreebaseSchemaSnapshot, load_freebase_schema


@pytest.mark.parametrize("suffix", (".tsv", ".txt", ""))
def test_loader_preserves_table_fallback_and_record_semantics(tmp_path, suffix):
    (tmp_path / ("fb_roles" + suffix)).write_text(
        "# public properties\n\n"
        "example.item\texample.item.score\ttype.float\n"
        "other.item example.item.score type.int\n"
        "example.item example.item.related example.item\n"
        "example.item example.item.untyped\n",
        encoding="utf-8",
    )
    (tmp_path / ("fb_types" + suffix)).write_text(
        "ns:example.item meta.subclassOf fb:example.root.\n"
        "example.item\tmeta.subclassOf\texample.root\n"
        "fb:example.item meta.subclassOf ns:example.base .\n"
        "example.item ignored example.unused\n",
        encoding="utf-8",
    )
    (tmp_path / ("reverse_properties" + suffix)).write_text(
        "example.item.related example.item.back\n"
        "example.item.related\texample.item.inverse\n",
        encoding="utf-8",
    )
    # A lower-priority file must not merge extra records into the chosen table.
    if suffix:
        (tmp_path / "fb_roles").write_text("other.item other.item.extra type.text\n", encoding="utf-8")

    schema = load_freebase_schema(tmp_path)

    assert schema.roles == {"example.item.score", "example.item.related", "example.item.untyped"}
    assert schema.property_domain_map == {
        "example.item.score": "example.item", "example.item.related": "example.item",
    }
    assert schema.property_range_map == {
        "example.item.score": "type.float", "example.item.related": "example.item",
    }
    assert schema.properties_by_domain == {"example.item": ["example.item.score", "example.item.related"]}
    assert schema.properties_by_range == {
        "type.float": ["example.item.score"], "example.item": ["example.item.related"],
    }
    assert schema.type_parents == {"example.item": ["example.root", "example.base"]}
    assert schema.reverse_map == {
        "example.item.related": "example.item.inverse",
        "example.item.back": "example.item.related",
        "example.item.inverse": "example.item.related",
    }


@pytest.mark.parametrize(
    ("record", "reason"),
    (
        (
            "base.cyclocross.bicycle_wheel base.cyclocross.bicycle_wheel.holes "
            "type.intbase.litcentral.financial_support_provider "
            "base.litcentral.financial_support_provider.financing_government_agency government.government_agency",
            "column_count",
        ),
        ("example.item", "column_count"),
        ("example.item\t\ttype.float", "invalid_identifier"),
        ("example.item\texample.item.score extra\ttype.float", "invalid_identifier"),
    ),
)
def test_loader_rejects_invalid_roles_with_source_location(tmp_path, record, reason):
    roles_path = tmp_path / "fb_roles.tsv"
    roles_path.write_text(
        "# public properties\nexample.item example.item.valid type.text\n" + record + "\n",
        encoding="utf-8",
    )

    with pytest.raises(FreebaseSchemaError) as error:
        load_freebase_schema(tmp_path)

    assert error.value.details["code"] == "freebase_role_structure_invalid"
    assert error.value.details["reason"] == reason
    assert error.value.details["source_path"] == str(roles_path)
    assert error.value.details["line_number"] == 3


def test_public_roles_match_verified_property_schema():
    schema = load_freebase_schema(Path(__file__).resolve().parents[1] / "tot" / "ontology")
    expected = {
        "base.cyclocross.bicycle_wheel.holes": ("base.cyclocross.bicycle_wheel", "type.int"),
        "base.litcentral.financial_support_provider.financing_government_agency": (
            "base.litcentral.financial_support_provider", "government.government_agency",
        ),
        "biology.breed_temperament.breeds": ("biology.breed_temperament", "biology.animal_breed"),
        "music.album.supporting_tours": ("music.album", "music.concert_tour"),
    }
    for prop, (domain, target) in expected.items():
        assert prop in schema.roles
        assert schema.property_domain_map[prop] == domain
        assert schema.property_range_map[prop] == target
        assert prop in schema.properties_by_domain[domain]
        assert prop in schema.properties_by_range[target]


@pytest.mark.parametrize("record", [
    "example.first meta.subclassOf common.topexample.second meta.subclassOf common.topic",
    "example.first meta.subclassOf common.topic .example.second meta.subclassOf common.topic",
    "example.first meta.subclassOf",
    "example.first\tmeta.subclassOf\t",
])
def test_loader_rejects_joined_or_incomplete_subclass_records(tmp_path, record):
    source = tmp_path / "fb_types.tsv"
    source.write_text("# types\n" + record + "\n", encoding="utf-8")
    with pytest.raises(FreebaseSchemaError) as error:
        load_freebase_schema(tmp_path)
    assert error.value.details["code"] == "freebase_type_structure_invalid"
    assert error.value.details["source_path"] == str(source)
    assert error.value.details["line_number"] == 2


def test_public_subclass_records_do_not_contain_joined_identifiers():
    schema = load_freebase_schema(Path(__file__).resolve().parents[1] / "tot" / "ontology")
    for child in (
        "base.concepts.topic", "base.digitalformatpolicies.significant_characteristics",
        "biology.breed_temperament", "government.government_office_category",
    ):
        assert "common.topic" in schema.type_parents[child]
    assert "common.topicbase.digitalformatpolicies.significant_characteristics" not in {
        parent for parents in schema.type_parents.values() for parent in parents
    }


def test_loader_keeps_empty_preferred_file_and_independent_optional_snapshots(tmp_path):
    (tmp_path / "fb_roles.tsv").write_text("# intentionally empty\n", encoding="utf-8")
    (tmp_path / "fb_roles.txt").write_text("example.item example.item.score type.float\n", encoding="utf-8")
    first = load_freebase_schema(tmp_path)
    second = load_freebase_schema(tmp_path / "missing")

    assert all(not getattr(first, item.name) for item in fields(first))
    assert all(not getattr(second, item.name) for item in fields(second))
    first.roles.add("example.item.score")
    first.properties_by_domain["example.item"].append("example.item.score")
    assert not second.roles
    assert not second.properties_by_domain


def test_public_schema_builds_catalog_without_importing_database_backend():
    ontology_dir = Path(__file__).resolve().parents[1] / "tot" / "ontology"
    script = """
import builtins
import json
import sys

original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name in {"pyodbc", "tot.agent.fb_graph_funcs"}:
        raise AssertionError("offline schema imported database backend: " + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import

from tot.ontology.freebase_schema import load_freebase_schema
from tot.agent.catalog_provider import freebase_schema_entries

schema = load_freebase_schema(sys.argv[1])
entries = freebase_schema_entries(schema)
assert freebase_schema_entries(schema) is entries
assert "pyodbc" not in sys.modules
assert "tot.agent.fb_graph_funcs" not in sys.modules
print(json.dumps({"roles": len(schema.roles), "entries": len(entries)}))
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(ontology_dir)],
        check=False, capture_output=True, text=True, timeout=30,
    )

    assert result.returncode == 0, result.stderr
    counts = json.loads(result.stdout)
    assert counts["roles"] > 10000
    assert counts["entries"] > counts["roles"]


@pytest.fixture
def offline_backend(monkeypatch):
    from tot.agent import fb_graph_funcs as backend

    class Cursor:
        def execute(self, query):
            assert query.startswith("set result_timeout = ")

        def close(self):
            pass

    class Connection:
        def cursor(self):
            return Cursor()

    def reject_connection(*args, **kwargs):
        pytest.fail("schema wiring must not open a database connection")

    monkeypatch.setattr(backend.FBGraphFuncs, "_ODBC", Connection(), raising=False)
    monkeypatch.setattr(backend.pyodbc, "connect", reject_connection)
    monkeypatch.delenv("FREEBASE_SPARQL_URL", raising=False)
    return backend


def test_graph_constructor_reuses_pure_schema_loader(monkeypatch, tmp_path, offline_backend):
    schema = FreebaseSchemaSnapshot(roles={"example.item.related"})
    calls = []

    def load(ontology_dir):
        calls.append(ontology_dir)
        return schema

    monkeypatch.setattr(offline_backend, "load_freebase_schema", load)
    graph = offline_backend.FBGraphFuncs(ontology_dir=str(tmp_path))

    assert calls == [str(tmp_path)]
    for item in fields(schema):
        assert getattr(graph, item.name) is getattr(schema, item.name)
    assert graph._backend_expr_type_id(" fb:example.item ") == "example.item"


@pytest.fixture
def planner_schema_cache():
    from tot.planner import sql2linear_pipeline as planner

    cached = (
        planner._load_ontology_schema, planner._load_property_range_map,
        planner._load_property_domain_range_map, planner._load_type_parent_map,
        planner._type_ancestors,
    )
    for function in cached:
        function.cache_clear()
    yield planner
    for function in cached:
        function.cache_clear()


@pytest.mark.parametrize("source", ("public", "fixture"))
def test_planner_and_graph_share_schema_with_first_declaration_precedence(
    source, tmp_path, monkeypatch, offline_backend, planner_schema_cache,
):
    planner = planner_schema_cache
    if source == "public":
        ontology_dir = Path(__file__).resolve().parents[1] / "tot" / "ontology"
    else:
        ontology_dir = tmp_path
        (ontology_dir / "fb_roles.tsv").write_text(
            "example.item example.item.score type.float\n"
            "other.item example.item.score type.int\n"
            "example.item example.item.untyped\n",
            encoding="utf-8",
        )
        (ontology_dir / "fb_types.tsv").write_text(
            "ns:example.item meta.subclassOf fb:example.root.\n"
            "example.item meta.subclassOf example.root\n",
            encoding="utf-8",
        )
    calls = []

    def load(directory):
        calls.append(directory)
        return load_freebase_schema(directory)

    monkeypatch.setattr(planner, "_ONTOLOGY_DIR", ontology_dir)
    monkeypatch.setattr(planner, "load_freebase_schema", load)
    graph = offline_backend.FBGraphFuncs(ontology_dir=str(ontology_dir))
    ranges = planner._load_property_range_map()
    pairs = planner._load_property_domain_range_map()
    parents = planner._load_type_parent_map()

    assert type(ranges) is dict
    assert ranges == graph.property_range_map
    assert type(pairs) is dict
    assert pairs == {
        prop: (domain, graph.property_range_map[prop])
        for prop, domain in graph.property_domain_map.items()
        # Mixed or missing declared ranges remain in the lossless schema,
        # but cannot appear in this scalar-only execution projection.
        if prop in graph.property_range_map
    }
    assert isinstance(parents, defaultdict) and parents.default_factory is set
    assert parents == {child: set(values) for child, values in graph.type_parents.items()}
    assert planner._load_property_range_map() is ranges
    assert planner._load_property_domain_range_map() is pairs
    assert planner._load_type_parent_map() is parents
    assert calls == [ontology_dir]
    if source == "fixture":
        assert ranges == {"example.item.score": "type.float"}
        assert pairs == {"example.item.score": ("example.item", "type.float")}
        assert parents == {"example.item": {"example.root"}}
        assert graph.roles == {"example.item.score", "example.item.untyped"}


def test_public_reverse_maps_and_stage_canonicalization_share_schema():
    from tot.agent.stage_detector import _build_rel_canonical_map
    from tot.planner import linear_plan_generator as linear
    from tot.planner import sql2linear_pipeline as planner

    schema = load_freebase_schema(Path(__file__).resolve().parents[1] / "tot" / "ontology")
    reverse = schema.reverse_map
    assert reverse
    assert linear._load_reverse_map() == reverse
    assert planner.GraphCatalog().reverse_map == reverse
    assert linear._load_property_types() == schema.property_range_map
    # Every inverse declaration in this public snapshot is reciprocal, so
    # the canonical form is the same physical edge in its forward direction.
    assert all(reverse[inverse] == relation for relation, inverse in reverse.items())
    expected = {
        **{(relation, False): (relation, False) for relation in reverse},
        **{(relation, True): (inverse, False) for relation, inverse in reverse.items()},
    }
    assert _build_rel_canonical_map() == expected


def test_stage_canonicalization_retains_connected_component_semantics(monkeypatch):
    from tot.agent import stage_detector

    schema = FreebaseSchemaSnapshot(reverse_map={
        "example.a": "example.b", "example.b": "example.c", "example.c": "example.b",
    })
    calls = []

    def load(directory):
        calls.append(directory)
        return schema

    monkeypatch.setattr(stage_detector, "load_freebase_schema", load)
    canonical = stage_detector._build_rel_canonical_map()

    assert len(calls) == 1
    assert canonical[("example.a", False)] == canonical[("example.c", False)] == ("example.a", False)
    assert canonical[("example.b", True)] == ("example.a", False)
    assert canonical[("example.a", True)] == canonical[("example.c", True)] == ("example.b", False)
    assert canonical[("example.b", False)] == ("example.b", False)


def test_linear_builder_uses_schema_datatypes_without_adding_query_type_constraints():
    from tot.planner import linear_plan_generator as linear

    assert linear._load_property_types()["people.person.parents"] == "people.person"
    assert linear._is_literal_property_name("people.person.height_meters")
    assert not linear._is_literal_property_name("type.object.type")
    builder = linear.PlanBuilder({
        "sparql": "SELECT DISTINCT ?x WHERE { ns:m.anchor ns:people.person.parents ?x . }",
    })
    root = builder._emit_retrieve("m.anchor")
    plain_hop = builder._emit_hop(root, "people.person.parents", False, None)
    constrained = builder._emit_filter_type(root, "m.query_type")
    typed_hop = builder._emit_hop(constrained, "people.person.parents", False, None)

    assert builder.alias_type_chain[plain_hop] == []
    assert builder.alias_type[plain_hop] is None
    assert builder.alias_type_chain[typed_hop] == ["m.query_type"]
    assert builder.alias_type[typed_hop] == "m.query_type"
