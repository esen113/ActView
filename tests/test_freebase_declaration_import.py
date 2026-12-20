"""The ontology input owner must retain every alternative, without execution."""
from dataclasses import FrozenInstanceError, asdict
import hashlib
import json

import pytest

from tests.test_export_freebase_schema_declarations import _graph, _page, _record
from tot.ontology.freebase_schema import (
    FreebasePropertyDeclaration, load_freebase_property_declarations, load_freebase_schema,
)
from tot.scripts.export_freebase_schema_declarations import export_declarations


def _export(tmp_path):
    output = tmp_path / "export"
    first = _record("example.a", domain=None, ranges=("type.float", "type.text"))
    second = _record("example.b", ranges=())
    second["domain_types"] = ["example.left", "example.right"]
    second["reverse_properties"] = ["example.inverse1", "example.inverse2"]
    export_declarations(_graph(_page(first, second)), output_dir=output,
                        ontology_dir=tmp_path, source_id="fixture-live-read")
    return output


def _manifest(output, update):
    path = output / "manifest.json"
    value = json.loads(path.read_text())
    update(value)
    path.write_text(json.dumps(value))


def test_import_is_lossless_immutable_and_does_not_activate_or_certify_snapshot(tmp_path):
    before = asdict(load_freebase_schema(tmp_path))
    output = _export(tmp_path)
    source = load_freebase_property_declarations(output)
    assert source.source_id == "fixture-live-read"
    assert source.snapshot_consistency == "not_transaction_verified"
    assert source.source_digest == hashlib.sha256((output / "properties.jsonl").read_bytes()).hexdigest()
    a, b = source.properties
    assert a.domain_types == () and a.range_types == ("type.float", "type.text")
    assert b.domain_types == ("example.left", "example.right") and b.range_types == ()
    assert b.reverse_properties == ("example.inverse1", "example.inverse2")
    with pytest.raises(FrozenInstanceError):
        a.range_types = ("type.float",)
    with pytest.raises(FrozenInstanceError):
        source.properties = ()
    assert asdict(load_freebase_schema(tmp_path)) == before
    assert load_freebase_property_declarations(output) == source


@pytest.mark.parametrize("update,reason", [
    (lambda m: m.update(traversal_complete=False), "export_incomplete"),
    (lambda m: m.update(coverage="sampled_instance_predicates"), "export_incomplete"),
    (lambda m: m.update(source_id=""), "source_invalid"),
    (lambda m: m.update(snapshot_consistency="verified_without_evidence"), "source_invalid"),
    (lambda m: m.update(files=[]), "structure_invalid"),
    (lambda m: m["files"].update(properties=[]), "structure_invalid"),
    (lambda m: m.update(counts=[]), "structure_invalid"),
    (lambda m: m["files"]["properties"].update(path="../properties.jsonl"), "path_invalid"),
    (lambda m: m["files"]["properties"].update(sha256="bad"), "digest_invalid"),
    (lambda m: m["counts"].update(properties=True), "count_invalid"),
    (lambda m: m["counts"].update(properties=1), "count_mismatch"),
])
def test_import_rejects_invalid_manifest(tmp_path, update, reason):
    output = _export(tmp_path)
    _manifest(output, update)
    with pytest.raises(ValueError, match=reason):
        load_freebase_property_declarations(output)


def test_mutated_data_duplicate_rows_and_partial_export_never_return_a_source(tmp_path):
    output = _export(tmp_path)
    path = output / "properties.jsonl"
    original = path.read_bytes()
    path.write_bytes(original.replace(b"type.text", b"type.time"))
    with pytest.raises(ValueError, match="digest_mismatch"):
        load_freebase_property_declarations(output)
    first = original.splitlines(keepends=True)[0]
    path.write_bytes(first + first)
    with pytest.raises(ValueError, match="order_invalid"):
        load_freebase_property_declarations(output)
    (output / "manifest.json").rename(output / "manifest.json.partial")
    with pytest.raises(FileNotFoundError):
        load_freebase_property_declarations(output)


@pytest.mark.parametrize("key,value", [
    ("public_id", "example.name } UNION {"), ("domain_types", "example.item"),
    ("range_types", ["type.text", "type.float"]), ("range_types", ["type.float", "type.float"]),
    ("range_types", [None]), ("reverse_properties", ["ns:example.r"]),
])
def test_declaration_lists_are_validated_not_collapsed_or_silently_normalized(key, value):
    record = _record("example.a")
    record[key] = value
    with pytest.raises(ValueError, match="freebase_property_declaration_"):
        FreebasePropertyDeclaration.from_dict(record)


def test_empty_complete_export_stays_empty(tmp_path):
    output = tmp_path / "empty"
    export_declarations(_graph(_page()), output_dir=output, ontology_dir=tmp_path, source_id="empty")
    assert load_freebase_property_declarations(output).properties == ()


def test_publish_uses_the_same_validation_and_never_overwrites(tmp_path):
    from tot.scripts.export_freebase_schema_declarations import publish_declarations
    source = _export(tmp_path)
    target = tmp_path / "active" / "fb_property_declarations"
    result = publish_declarations(source, target)
    assert result["properties"] == 2
    assert load_freebase_property_declarations(target) == load_freebase_property_declarations(source)
    with pytest.raises(FileExistsError):
        publish_declarations(source, target)
    (source / "manifest.json").unlink()
    missing = tmp_path / "missing"
    with pytest.raises(FileNotFoundError):
        publish_declarations(source, missing)
    assert not missing.exists()
