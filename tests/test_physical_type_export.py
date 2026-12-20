"""A type index must cover its entire frozen dictionary, not selected QIDs."""
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from tot.ontology.freebase_schema import load_freebase_physical_predicates, load_freebase_physical_types
from tot.scripts.export_freebase_schema_declarations import export_physical_predicates, export_physical_types, publish_declarations


def dictionary(path):
    export_physical_predicates(SimpleNamespace(schema_physical_predicate_inventory=lambda: {
        "schema_version": "tot.freebase_physical_predicate_inventory.v1",
        "coverage": "default_dataset_freebase_predicate_ids", "complete": True,
        "snapshot_consistency": "not_transaction_verified", "predicates": ["test.a", "test.b", "test.c"],
        "excluded_namespace_count": 0, "row_limit": 3, "query_digest": "a" * 64,
        "scan_row_limit": 3, "scan_row_count": 3,
    }), output_dir=path, source_id="fixture")
    return load_freebase_physical_predicates(path)


def backend(failure=None):
    calls = []
    def read(ids):
        calls.append(tuple(ids))
        if failure is not None and len(calls) == 2:
            if isinstance(failure, Exception):
                raise failure
            return failure
        return {
            "schema_version": "tot.freebase_physical_predicate_types.v1",
            "coverage": "explicit_entity_types_and_rdf_datatypes_for_predicate_batch",
            "complete": True, "snapshot_consistency": "not_transaction_verified",
            "query_digest": "b" * 64, "row_limit": 20, "excluded_entity_type_rows": 0,
            "predicates": [{"public_id": identifier, "subject_types": ["test.item"],
                            "object_types": [], "resource_objects": False,
                            "literal_datatypes": ["http://www.w3.org/2001/XMLSchema#string"]}
                           for identifier in ids],
        }
    return SimpleNamespace(schema_physical_predicate_types=read, calls=calls)


def test_complete_type_export_loads_against_exact_dictionary(tmp_path):
    source_dir = tmp_path / "ids"
    source = dictionary(source_dir)
    graph = backend()
    output = tmp_path / "types"
    manifest = export_physical_types(graph, dictionary_dir=source_dir, output_dir=output,
                                     source_id="types-fixture", batch_size=2)
    loaded = load_freebase_physical_types(output, source)
    assert graph.calls == [("test.a", "test.b"), ("test.c",)]
    assert tuple(row.public_id for row in loaded.predicate_types) == source.predicates
    assert loaded.physical_dictionary_digest == source.source_digest
    assert loaded.snapshot_consistency == "not_transaction_verified"
    assert manifest["counts"]["predicate_types"] == 3 and manifest["counts"]["batches"] == 2
    assert not list(output.glob("*.partial"))
    target = tmp_path / "published_types"
    published = publish_declarations(output, target, physical_types_dictionary=source_dir)
    assert published["predicate_types"] == 3
    assert load_freebase_physical_types(target, source) == loaded
    with pytest.raises(FileExistsError):
        publish_declarations(output, target, physical_types_dictionary=source_dir)
    with pytest.raises(ValueError, match="mode_conflict"):
        publish_declarations(output, tmp_path / "conflict", physical_predicates=True,
                             physical_types_dictionary=source_dir)
    with pytest.raises(FileExistsError):
        export_physical_types(graph, dictionary_dir=source_dir, output_dir=output,
                              source_id="fixture", batch_size=2)
    assert len(graph.calls) == 2
    with pytest.raises(ValueError, match="dictionary_mismatch"):
        load_freebase_physical_types(output, replace(source, source_digest="c" * 64))
    with pytest.raises(ValueError, match="dictionary_coverage_mismatch"):
        load_freebase_physical_types(output, replace(source, predicates=("test.a", "test.b")))


@pytest.mark.parametrize("failure", [TimeoutError("second batch"), {"complete": False}])
def test_mid_export_failure_is_not_an_active_partial_type_index(tmp_path, failure):
    source_dir = tmp_path / "ids"
    source = dictionary(source_dir)
    output = tmp_path / "types"
    with pytest.raises((ValueError, TimeoutError)):
        export_physical_types(backend(failure), dictionary_dir=source_dir, output_dir=output,
                              source_id="fixture", batch_size=2)
    assert (output / "predicate_types.jsonl.partial").exists()
    assert not (output / "manifest.json").exists()
    with pytest.raises(FileNotFoundError):
        load_freebase_physical_types(output, source)


def test_missing_record_is_not_interpreted_as_no_types(tmp_path):
    source_dir = tmp_path / "ids"
    dictionary(source_dir)
    graph = backend()
    original = graph.schema_physical_predicate_types
    def omit(ids):
        receipt = original(ids)
        receipt["predicates"] = receipt["predicates"][:-1]
        return receipt
    graph.schema_physical_predicate_types = omit
    output = tmp_path / "types"
    with pytest.raises(ValueError, match="scope_mismatch"):
        export_physical_types(graph, dictionary_dir=source_dir, output_dir=output,
                              source_id="fixture", batch_size=2)
    assert not (output / "manifest.json").exists()


def test_resume_reuses_only_committed_receipts_and_rebuilds_partial_output(tmp_path):
    source_dir, output = tmp_path / "ids", tmp_path / "types"
    source = dictionary(source_dir)
    with pytest.raises(TimeoutError):
        export_physical_types(backend(TimeoutError("second batch")), dictionary_dir=source_dir,
                              output_dir=output, source_id="fixture", batch_size=2)
    # Simulate an interrupted/uncommitted write. The receipt remains authoritative.
    with (output / "predicate_types.jsonl.partial").open("ab") as stream:
        stream.write(b'not a complete JSON record')
    graph = backend()
    result = export_physical_types(graph, dictionary_dir=source_dir, output_dir=output,
                                   source_id="fixture", batch_size=2, resume=True)
    assert graph.calls == [("test.c",)]
    assert load_freebase_physical_types(output, source).predicate_types
    assert result["counts"] == {"predicate_types": 3, "batches": 2, "excluded_entity_type_rows": 0}
    # A completed resume validates the published bytes without issuing queries.
    assert export_physical_types(graph, dictionary_dir=source_dir, output_dir=output,
                                 source_id="fixture", batch_size=2, resume=True) == result
    assert len(graph.calls) == 1


@pytest.mark.parametrize("change", ["source", "batch_size", "row_limit", "dictionary", "tamper", "legacy"])
def test_resume_mismatch_is_rejected_before_any_query(tmp_path, change):
    source_dir, output = tmp_path / "ids", tmp_path / "types"
    dictionary(source_dir)
    with pytest.raises(TimeoutError):
        export_physical_types(backend(TimeoutError("second batch")), dictionary_dir=source_dir,
                              output_dir=output, source_id="fixture", batch_size=2)
    graph = backend()
    args = dict(dictionary_dir=source_dir, output_dir=output, source_id="fixture", batch_size=2, resume=True)
    if change == "source":
        args["source_id"] = "another-snapshot"
    elif change == "batch_size":
        args["batch_size"] = 1
    elif change == "row_limit":
        graph._schema_inventory_row_limit = 100
    elif change == "dictionary":
        path = output / "checkpoint.json"
        config = json.loads(path.read_text())
        config["physical_dictionary_digest"] = "0" * 64
        path.write_text(json.dumps(config))
    elif change == "tamper":
        path = output / "batches" / "00000000.json"
        record = json.loads(path.read_text())
        record["receipt"]["predicates"][0]["literal_datatypes"] = []
        path.write_text(json.dumps(record))
    else:
        (output / "checkpoint.json").unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        export_physical_types(graph, **args)
    assert not graph.calls
    assert not (output / "manifest.json").exists()


def test_splitting_is_bounded_and_successful_children_are_resumable(tmp_path):
    source_dir, output = tmp_path / "ids", tmp_path / "types"
    source = dictionary(source_dir)
    graph = backend()
    original = graph.schema_physical_predicate_types
    def fail(ids):
        receipt = original(ids)
        if len(ids) > 1:
            raise ValueError("schema_physical_types_inventory_overflow")
        if ids == ("test.b",):
            raise TimeoutError("single predicate")
        return receipt
    graph.schema_physical_predicate_types = fail
    with pytest.raises(TimeoutError):
        export_physical_types(graph, dictionary_dir=source_dir, output_dir=output,
                              source_id="fixture", batch_size=2, split_failed_batches=True)
    assert graph.calls == [("test.a", "test.b"), ("test.a",), ("test.b",)]
    assert json.loads((output / "last_failure.json").read_text())["will_split"] is False
    assert not (output / "manifest.json").exists()
    recovered = backend()
    export_physical_types(recovered, dictionary_dir=source_dir, output_dir=output,
                          source_id="fixture", batch_size=2, split_failed_batches=True, resume=True)
    assert recovered.calls == [("test.b",), ("test.c",)]
    assert len(load_freebase_physical_types(output, source).predicate_types) == 3


@pytest.mark.parametrize("error", [ConnectionError("offline"), ValueError("schema_physical_types_scope_mismatch")])
def test_connection_and_integrity_failures_are_not_split_or_retried(tmp_path, error):
    source_dir, output = tmp_path / "ids", tmp_path / "types"
    dictionary(source_dir)
    graph = backend()
    def fail(ids):
        graph.calls.append(tuple(ids))
        raise error
    graph.schema_physical_predicate_types = fail
    with pytest.raises(type(error)):
        export_physical_types(graph, dictionary_dir=source_dir, output_dir=output,
                              source_id="fixture", batch_size=2, split_failed_batches=True)
    assert graph.calls == [("test.a", "test.b")]
    assert not (output / "manifest.json").exists()


def test_resume_after_interrupt_does_not_retry_a_parent_already_marked_for_split(tmp_path):
    source_dir, output = tmp_path / "ids", tmp_path / "types"
    dictionary(source_dir)
    graph = backend()
    def interrupted(ids):
        if len(ids) > 1:
            raise TimeoutError("large batch")
        raise KeyboardInterrupt()
    graph.schema_physical_predicate_types = interrupted
    with pytest.raises(KeyboardInterrupt):
        export_physical_types(graph, dictionary_dir=source_dir, output_dir=output,
                              source_id="fixture", batch_size=2, split_failed_batches=True)
    resumed = backend()
    export_physical_types(resumed, dictionary_dir=source_dir, output_dir=output,
                          source_id="fixture", batch_size=2, split_failed_batches=True, resume=True)
    assert resumed.calls == [("test.a",), ("test.b",), ("test.c",)]


def test_failed_batch_does_not_repeat_the_heavy_query_in_smaller_parents(tmp_path):
    source_dir, output = tmp_path / "ids", tmp_path / "types"
    dictionary(source_dir)
    graph = backend()
    original = graph.schema_physical_predicate_types
    def fail_bulk(ids):
        result = original(ids)
        if len(ids) > 1:
            raise TimeoutError("wide predicate in batch")
        return result
    graph.schema_physical_predicate_types = fail_bulk
    export_physical_types(graph, dictionary_dir=source_dir, output_dir=output,
                          source_id="fixture", batch_size=3, split_failed_batches=True)
    assert graph.calls == [("test.a", "test.b", "test.c"),
                           ("test.a",), ("test.b",), ("test.c",)]
