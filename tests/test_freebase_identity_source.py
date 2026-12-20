from dataclasses import asdict
import json
from types import SimpleNamespace

import pytest

from tot.agent.fb_graph_funcs import FBGraphFuncs, NS
from tot.agent.catalog_provider import freebase_schema_entries, freebase_schema_inventory
from tot.ontology.freebase_schema import load_freebase_schema, load_freebase_identities
from tot.protocol.catalog import SchemaScope, SchemaEntry
from tot.scripts.export_freebase_schema_declarations import export_identities, publish_declarations


def identity(identifier):
    return {"public_id": identifier, "types": ["type.type"], "label": "College/University",
            "aliases": [], "ontology_keys": ["/education/university"]}


def graph():
    g = SimpleNamespace(property_declarations={}, property_range_map={"p": "test.large"},
                        _schema_inventory_batch_size=2)
    def members(type_id, *, limit):
        return ({"complete": True, "members": ["m.college"]} if type_id == "type.type" else
                {"complete": False, "reason": "identity_range_overflow", "members": []})
    g.schema_identity_members = members
    g.public_identity_metadata = lambda ids: [identity(identifier) for identifier in ids]
    return g


def test_export_loader_provider_preserves_id_and_native_key_without_label_aliasing(tmp_path):
    manifest = export_identities(graph(), output_dir=tmp_path / "fb_identities", source_id="fixed-kb",
                                 range_limit=20, ontology_limit=100)
    assert manifest["ranges"]["test.large"]["complete"] is False
    schema = load_freebase_schema(tmp_path)
    schema.type_parents["education.university"] = []
    entry = next(row for row in freebase_schema_entries(schema) if row.public_id == "m.college")
    assert entry.public_id == "m.college" and entry.label == "College/University"
    assert entry.semantic_source_id == "education.university"
    assert "education.university" not in entry.aliases  # Path is not identity equivalence.
    assert SchemaEntry.from_dict(entry.to_dict()) == entry
    inventory = freebase_schema_inventory(schema, scope=SchemaScope("catalog", "identities"))
    assert inventory.complete and inventory.bindings[0].capabilities == ("identity_select",)
    assert entry.source_digest
    assert schema.identity_source == load_freebase_identities(tmp_path / "fb_identities")
    assert entry.supports("class_select")  # The KB explicitly declares type.type.


def test_mandatory_ontology_overflow_cannot_publish_a_partial_identity_menu(tmp_path):
    g = graph()
    g.schema_identity_members = lambda *args, **kw: {"complete": False, "reason": "identity_range_overflow", "members": []}
    with pytest.raises(ValueError, match="range_incomplete"):
        export_identities(g, output_dir=tmp_path / "bad", source_id="kb", range_limit=20, ontology_limit=100)
    assert not (tmp_path / "bad" / "manifest.json").exists()


def test_backend_range_overflow_discards_all_candidates():
    g = FBGraphFuncs.__new__(FBGraphFuncs)
    queries = []
    def query(text):
        queries.append(text)
        return [(NS + "m.one",), (NS + "m.two",)]
    g._sparql_rows = query
    assert g.schema_identity_members("test.kind", limit=1) == {
        "complete": False, "reason": "identity_range_overflow", "members": []}
    assert "type.object.type" in queries[0] and "ORDER BY" not in queries[0]
    assert g.schema_identity_members("test.kind", limit=2)["members"] == ["m.one", "m.two"]


def test_backend_identity_metadata_only_reads_native_names_aliases_types_and_keys():
    g = FBGraphFuncs.__new__(FBGraphFuncs)
    g._schema_inventory_batch_size, g._schema_inventory_row_limit = 2, 20
    queries = []
    rows = [(NS + "m.college", NS + p, v, kind) for p, v, kind in [
        ("type.object.name", "College/University", "literal"),
        ("type.object.type", NS + "type.type", "iri"),
        ("type.object.key", "/education/university", "literal")]]
    def query(text):
        queries.append(text)
        return rows
    g._sparql_rows = query
    assert g.public_identity_metadata(["m.college"]) == [identity("m.college")]
    assert "VALUES ?s" in queries[0] and "common.topic.alias" in queries[0]
    rows[0] = (*rows[0][:3], "iri")
    with pytest.raises(ValueError, match="text_invalid"):
        g.public_identity_metadata(["m.college"])


def test_native_long_identity_uses_complete_iri_not_virtuoso_prefixed_name():
    g = FBGraphFuncs.__new__(FBGraphFuncs)
    g._schema_inventory_batch_size, g._schema_inventory_row_limit = 2, 20
    queries = []
    g._sparql_rows = lambda query: queries.append(query) or []
    identifier = "user.example." + "very_long_public_type_" * 40
    g.public_identity_metadata([identifier])
    assert "<" + NS + identifier + ">" in queries[0]
    assert "fb:" + identifier not in queries[0]


@pytest.mark.parametrize("mutation", ["mandatory", "count", "reason"])
def test_loader_rejects_unproven_range_coverage(tmp_path, mutation):
    path = tmp_path / "export"
    manifest = export_identities(graph(), output_dir=path, source_id="kb", range_limit=20, ontology_limit=100)
    if mutation == "mandatory":
        del manifest["ranges"]["type.type"]
    elif mutation == "count":
        manifest["ranges"]["type.type"]["count"] = 0
    else:
        manifest["ranges"]["test.large"]["reason"] = "timeout"
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="freebase_identity_export_"):
        load_freebase_identities(path)
    with pytest.raises(ValueError, match="freebase_identity_export_"):
        publish_declarations(path, tmp_path / "active", identities=True)
    assert not (tmp_path / "active").exists()


def test_identity_publication_uses_shared_loader(tmp_path):
    path = tmp_path / "export"
    export_identities(graph(), output_dir=path, source_id="kb", range_limit=20, ontology_limit=100)
    assert publish_declarations(path, tmp_path / "active", identities=True)["identities"] == 1
    assert load_freebase_identities(tmp_path / "active") == load_freebase_identities(path)


def test_native_lookup_keeps_short_phrase_after_popular_long_name_overflows():
    g = FBGraphFuncs.__new__(FBGraphFuncs)
    g._schema_inventory_batch_size = 2
    queries = []
    def query(text):
        queries.append(text)
        if "SELECT DISTINCT ?name" in text:
            return [("iPhone model",), ("model",)]
        if '"iPhone model"' in text:
            return [(NS + "m.a",), (NS + "m.b",), (NS + "m.c",)]
        return [(NS + "m.z",)]
    g._sparql_rows = query
    g.public_identity_metadata = lambda ids: [{**identity(identifier), "label": "model" if identifier == "m.z" else "iPhone model"} for identifier in ids]
    result = g.public_identity_candidates("What iPhone model?", limit=2)
    assert [row["public_id"] for row in result["candidates"]] == ["m.a", "m.z"]
    assert result["groups"][0]["has_more"] and result["has_more"]
    assert '"iPhone model"' in queries[0]
    assert "FILTER EXISTS" not in queries[0]
    assert "?s ?p ?name" in queries[0]
    assert all("VALUES ?name" in query and "REGEX" not in query and "LCASE" not in query for query in queries)
    assert "ontology_keys" not in result["candidates"][0]
    with pytest.raises(ValueError, match="limit_invalid"):
        g.public_identity_candidates("test", limit=0)
    assert len(queries) == 3


@pytest.mark.parametrize("reverse", [False, True])
def test_native_lookup_keeps_all_case_language_variants_and_public_homonyms(reverse):
    from rdflib import Graph, Literal, URIRef

    kb = Graph()
    records = {
        "m.upper": {**identity("m.upper"), "label": "College"},
        "m.lower": {**identity("m.lower"), "label": "college"},
        "m.alias": {**identity("m.alias"), "label": "School", "aliases": ["College"]},
    }
    kb.add((URIRef(NS + "m.upper"), URIRef(NS + "type.object.name"), Literal("College", lang="en")))
    kb.add((URIRef(NS + "m.lower"), URIRef(NS + "type.object.name"), Literal("college")))
    kb.add((URIRef(NS + "m.alias"), URIRef(NS + "common.topic.alias"), Literal("College", lang="en")))
    g = FBGraphFuncs.__new__(FBGraphFuncs)
    g._schema_inventory_batch_size = 20
    def query(text):
        rows = [tuple(str(cell) for cell in row) for row in kb.query(text)]
        return rows[::-1] if reverse else rows
    g._sparql_rows = query
    g.public_identity_metadata = lambda ids: [records[identifier] for identifier in ids]
    candidates = g.public_identity_candidates("college", limit=3)["candidates"]
    assert [record["public_id"] for record in candidates] == sorted(records)
    assert all(record["name_lookup_complete"] is False for record in candidates)
    # A smaller budget cannot turn one of these three equal-priority names
    # into a supposedly unique concrete entity.
    receipt = g.public_identity_candidates("college", limit=2)
    assert len(receipt["candidates"]) == 2 and receipt["has_more"]
    assert not any(record["name_lookup_complete"] for record in receipt["candidates"])
    page = g.public_identity_candidate_page(receipt["groups"][0]["native_names"], limit=2,
                                            after_id=receipt["groups"][0]["next_after"])
    assert page["complete"] and not page["has_more"]
    assert {record["public_id"] for record in receipt["candidates"] + page["candidates"]} == set(records)


def test_native_lookup_batches_large_questions_without_dropping_coverage():
    from tot.protocol.identity import question_identity_mentions, identity_name_variants
    g = FBGraphFuncs.__new__(FBGraphFuncs)
    queries = []
    g._sparql_rows = lambda query: queries.append(query) or []
    question = " ".join(f"word{i}" for i in range(50))
    receipt = g.public_identity_candidates(question, limit=20)
    assert receipt["complete"] and receipt["query_batches"] > 1
    terms = {g._sparql_lit(variant) + suffix for name in question_identity_mentions(question)
             for variant in identity_name_variants(name) for suffix in ("", "@en")}
    for term in terms:
        assert any(term in query for query in queries)
    assert all(len(query.encode()) < 66000 for query in queries)
