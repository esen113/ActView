"""Offline inventory receipt -> immutable source, without a database scan."""
import json
from types import SimpleNamespace

import pytest

from tot.ontology.freebase_schema import load_freebase_physical_predicates, load_freebase_schema
from tot.scripts import export_freebase_schema_declarations as exporter


def receipt(**changes):
    return {
        "schema_version": "tot.freebase_physical_predicate_inventory.v1",
        "coverage": "default_dataset_freebase_predicate_ids",
        "complete": True,
        "snapshot_consistency": "not_transaction_verified",
        "predicates": ["example.declared", "example.undeclared"],
        "excluded_namespace_count": 1,
        "row_limit": 3,
        "scan_row_limit": 10,
        "scan_row_count": 3,
        "query_digest": "a" * 64,
        **changes,
    }


def graph(value):
    calls = []
    def read():
        calls.append(True)
        if isinstance(value, Exception):
            raise value
        return value
    return SimpleNamespace(schema_physical_predicate_inventory=read, calls=calls)


def test_export_publish_load_retains_only_ids_and_complete_provenance(tmp_path):
    source = tmp_path / "export"
    backend = graph(receipt())
    manifest = exporter.export_physical_predicates(backend, output_dir=source, source_id="fixture")
    assert backend.calls == [True]
    assert manifest == json.loads((source / "manifest.json").read_text())
    assert manifest["query_digest"] == "a" * 64
    assert manifest["scan_row_count"] == 3 and manifest["scan_row_limit"] == 10
    assert manifest["counts"] == {"predicates": 2, "excluded_namespaces": 1}
    assert not list(source.glob("*.partial"))
    assert [json.loads(line) for line in (source / "predicates.jsonl").read_text().splitlines()] == [
        {"public_id": "example.declared"}, {"public_id": "example.undeclared"},
    ]
    loaded = load_freebase_physical_predicates(source)
    target = tmp_path / "ontology" / "fb_physical_predicates"
    published = exporter.publish_declarations(source, target, physical_predicates=True)
    assert published["predicates"] == 2
    assert published["source_digest"] == loaded.source_digest
    assert loaded == load_freebase_physical_predicates(target)
    assert target.stat().st_mode & 0o777 == 0o755
    schema = load_freebase_schema(target.parent)
    assert schema.roles == set(loaded.predicates)
    assert not schema.property_range_map and not schema.property_domain_map
    assert schema.physical_predicate_source == loaded
    with pytest.raises(FileExistsError):
        exporter.publish_declarations(source, target, physical_predicates=True)
    with pytest.raises(FileExistsError):
        exporter.export_physical_predicates(backend, output_dir=source, source_id="fixture")
    assert backend.calls == [True]


@pytest.mark.parametrize("value", [
    TimeoutError("inventory deadline"), receipt(complete=False),
    receipt(coverage="sampled"), receipt(predicates=["example.z", "example.a"]),
    receipt(predicates=["example.a", "example.a"]), receipt(predicates=["invalid id"]),
    receipt(row_limit=1), receipt(excluded_namespace_count=True), receipt(query_digest="bad"),
    receipt(scan_row_limit=2), receipt(scan_row_count=2), receipt(scan_row_count=True),
    receipt(scan_row_limit=None), receipt(scan_row_count=None),
])
def test_incomplete_or_malformed_receipt_cannot_publish(tmp_path, value):
    source = tmp_path / "failed"
    with pytest.raises((ValueError, TimeoutError)):
        exporter.export_physical_predicates(graph(value), output_dir=source, source_id="fixture")
    assert not (source / "manifest.json").exists()
    target = tmp_path / "never_active"
    with pytest.raises((FileNotFoundError, ValueError)):
        exporter.publish_declarations(source, target, physical_predicates=True)
    assert not target.exists()


def test_empty_complete_is_distinct_from_failed_inventory(tmp_path):
    source = tmp_path / "empty"
    exporter.export_physical_predicates(graph(receipt(predicates=[], excluded_namespace_count=0, scan_row_count=0)),
                                        output_dir=source, source_id="fixture")
    assert load_freebase_physical_predicates(source).predicates == ()
    assert (source / "predicates.jsonl").read_bytes() == b""


def test_external_namespaces_have_a_separate_budget(tmp_path):
    result = exporter.export_physical_predicates(
        graph(receipt(row_limit=2, excluded_namespace_count=8, scan_row_count=10)),
        output_dir=tmp_path / "export", source_id="fixture")
    assert result["counts"]["predicates"] == 2
    assert result["scan_row_count"] == 10


def test_interrupted_copy_does_not_publish_a_partial_source(tmp_path, monkeypatch):
    source = tmp_path / "export"
    exporter.export_physical_predicates(graph(receipt()), output_dir=source, source_id="fixture")
    original = exporter.shutil.copyfile
    def interrupted(src, dst):
        if src.name == "manifest.json":
            raise OSError("copy interrupted")
        return original(src, dst)
    monkeypatch.setattr(exporter.shutil, "copyfile", interrupted)
    target = tmp_path / "ontology" / "fb_physical_predicates"
    with pytest.raises(OSError, match="copy interrupted"):
        exporter.publish_declarations(source, target, physical_predicates=True)
    assert not target.exists()
    staged, = target.parent.glob(".fb_physical_predicates.staging-*")
    assert (staged / "predicates.jsonl").exists()
    with pytest.raises(FileNotFoundError):
        load_freebase_physical_predicates(staged)


def test_corruption_is_rejected_before_publication(tmp_path):
    source = tmp_path / "export"
    exporter.export_physical_predicates(graph(receipt()), output_dir=source, source_id="fixture")
    with (source / "predicates.jsonl").open("a") as output:
        output.write('{"public_id":"example.zz"}\n')
    target = tmp_path / "never_active"
    with pytest.raises(ValueError, match="digest_mismatch"):
        exporter.publish_declarations(source, target, physical_predicates=True)
    assert not target.exists()
