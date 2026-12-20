import hashlib
import json
from types import SimpleNamespace

import pytest

from tot.scripts.export_freebase_schema_declarations import export_declarations, publish_declarations


def _record(identifier, domain="example.item", ranges=("type.int",)):
    return {"public_id": identifier, "domain_types": [domain] if domain else [],
            "range_types": sorted(ranges), "reverse_properties": []}


def _page(*records, next_cursor=None):
    return {"schema_version": "tot.freebase_property_declarations.v1", "complete": True,
            "properties": list(records), "has_more": next_cursor is not None, "next_cursor": next_cursor}


def _graph(*pages):
    remaining = iter(pages)
    calls = []
    def read(*, after_id):
        calls.append(after_id)
        page = next(remaining)
        if isinstance(page, Exception):
            raise page
        return page
    return SimpleNamespace(schema_property_declarations_page=read, calls=calls)


def test_export_is_complete_hashed_exclusive_and_does_not_modify_baseline(tmp_path):
    ontology = tmp_path / "ontology"
    ontology.mkdir()
    roles = ontology / "fb_roles.tsv"
    original = "example.item example.a type.int\nexample.item example.z type.text\n"
    roles.write_text(original)
    graph = _graph(_page(_record("example.a", ranges=("type.float",)), next_cursor="example.a"),
                   _page(_record("example.b", domain=None, ranges=("type.int", "type.float"))))
    output = tmp_path / "export"
    result = export_declarations(graph, output_dir=output, ontology_dir=ontology, source_id="fixture")
    assert graph.calls == ["", "example.a"] and roles.read_text() == original
    assert result["traversal_complete"] and result["snapshot_consistency"] == "not_transaction_verified"
    assert result["counts"]["properties"] == 2 and result["counts"]["pages"] == 2
    assert result["baseline_roles_not_declared_count"] == 1
    assert result["counts"]["absent_from_baseline_roles"] == 1
    assert result["counts"]["baseline_conflict_range_types"] == 1
    assert result["counts"]["multiple_range_types"] == 1
    assert result["counts"]["missing_domain_types"] == 1
    assert json.loads((output / "manifest.json").read_text()) == result
    for value in result["files"].values():
        assert hashlib.sha256((output / value["path"]).read_bytes()).hexdigest() == value["sha256"]
    assert not list(output.glob("*.partial"))
    with pytest.raises(FileExistsError):
        export_declarations(graph, output_dir=output, ontology_dir=ontology, source_id="fixture")
    assert graph.calls == ["", "example.a"]


def test_public_text_survives_export_loader_provider_and_shared_rendering(tmp_path):
    from tot.ontology.freebase_schema import load_freebase_schema
    from tot.agent.catalog_provider import freebase_schema_entries
    from tot.protocol.catalog import SchemaEntry
    from tot.protocol.schema_display import render_schema_frontier

    ontology = tmp_path / "ontology"
    ontology.mkdir()
    record = {**_record("example.rooms"), "label": "Guest Rooms",
              "aliases": ["Room count"], "description": "Public schema definition."}
    export_declarations(_graph(_page(record)), output_dir=ontology / "fb_property_declarations",
                        ontology_dir=ontology, source_id="fixed-test-ontology")
    schema = load_freebase_schema(ontology)
    entry = next(row for row in freebase_schema_entries(schema) if row.public_id == "example.rooms")
    assert entry.label == "Guest Rooms" and entry.aliases == ("Room count",)
    assert entry.description == "Public schema definition." and entry.value_types == ("type.int",)
    assert entry.source_digest
    public = entry.to_public_dict()
    assert SchemaEntry.from_dict(public).description == entry.description
    rendered = "\n".join(render_schema_frontier({"scope": {"kind": "entity_set", "id": "S0"},
                                               "entries": [public]}))
    assert "Guest Rooms" in rendered and "Room count" in rendered
    assert "Public schema definition." in rendered and "type.int" in rendered
    assert "fixed-test-ontology" not in rendered


@pytest.mark.parametrize("last", [TimeoutError("incomplete"),
    {**_page(), "complete": False}, _page(_record("example.a"), next_cursor="example.a")])
def test_interruption_or_bad_cursor_never_publishes_completion(tmp_path, last):
    graph = _graph(_page(_record("example.a"), next_cursor="example.a"), last)
    output = tmp_path / "failed"
    with pytest.raises((ValueError, TimeoutError)):
        export_declarations(graph, output_dir=output, ontology_dir=tmp_path, source_id="fixture")
    assert not (output / "manifest.json").exists()
    assert not (output / "properties.jsonl").exists()
    assert (output / "properties.jsonl.partial").exists()


def test_empty_complete_export_and_missing_source(tmp_path):
    output = tmp_path / "empty"
    graph = _graph(_page())
    with pytest.raises(ValueError, match="source_id_required"):
        export_declarations(graph, output_dir=output, ontology_dir=tmp_path, source_id="")
    assert not output.exists() and not graph.calls
    result = export_declarations(graph, output_dir=output, ontology_dir=tmp_path, source_id="fixture")
    assert result["traversal_complete"] and result["counts"]["pages"] == 1
    assert (output / "properties.jsonl").read_bytes() == b""


def test_publish_validated_declarations_is_readable_and_never_overwrites(tmp_path):
    source = tmp_path / "export"
    export_declarations(_graph(_page(_record("example.a"))), output_dir=source,
                        ontology_dir=tmp_path, source_id="fixture")
    target = tmp_path / "ontology" / "fb_property_declarations"
    receipt = publish_declarations(source, target)
    assert receipt["properties"] == 1
    assert receipt["snapshot_consistency"] == "not_transaction_verified"
    assert target.stat().st_mode & 0o777 == 0o755
    assert (target / "properties.jsonl").read_bytes() == (source / "properties.jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        publish_declarations(source, target)
    (source / "properties.jsonl").write_text("corrupt\n")
    with pytest.raises(ValueError):
        publish_declarations(source, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
