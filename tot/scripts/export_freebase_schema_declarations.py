"""Offline, non-activating export of declared and physical Freebase schema.

Queries belong exclusively to FBGraphFuncs; the baseline is read by the shared
ontology loader. Successful traversal is not a transaction-consistent database
snapshot certificate and must not be used as an automatic runtime overlay.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from tot.ontology.freebase_schema import load_freebase_schema


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _complete_export(output_dir, manifest):
    # Publish the completion marker only after all data files are closed.
    pending = output_dir / "manifest.json.partial"
    with pending.open("xb") as output:
        output.write(_json_bytes(manifest))
    pending.rename(output_dir / "manifest.json")
    return manifest


def export_declarations(graph, *, output_dir: Path, ontology_dir: Path, source_id: str) -> dict:
    """Stream pages and their baseline differences; never overwrite a run.

    Only a terminal page produces manifest.json. Interrupted/failed exports
    retain *.partial files for diagnosis and cannot masquerade as complete.
    """
    from tot.ontology.freebase_schema import FreebasePropertyDeclaration

    if not str(source_id).strip():
        raise ValueError("schema_export_source_id_required")
    baseline = load_freebase_schema(ontology_dir)
    baseline_payload = {
        "roles": sorted(baseline.roles), "domains": baseline.property_domain_map,
        "ranges": baseline.property_range_map, "reverse": baseline.reverse_map,
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    data_path = output_dir / "properties.jsonl.partial"
    audit_path = output_dir / "differences.jsonl.partial"
    hashes = {"properties": hashlib.sha256(), "differences": hashlib.sha256()}
    counts = Counter()
    cursor = ""
    seen = set()
    with data_path.open("xb") as data, audit_path.open("xb") as audit:
        while True:
            page = graph.schema_property_declarations_page(after_id=cursor)
            if page.get("schema_version") != "tot.freebase_property_declarations.v1" or page.get("complete") is not True:
                raise ValueError("schema_export_incomplete_page")
            records = page["properties"]
            next_cursor = page.get("next_cursor")
            if page["has_more"]:
                if not records or next_cursor != records[-1]["public_id"] or next_cursor <= cursor:
                    raise ValueError("schema_export_cursor_invalid")
            elif next_cursor is not None:
                raise ValueError("schema_export_terminal_cursor_invalid")
            for record in records:
                FreebasePropertyDeclaration.from_dict(record)
                identifier = record["public_id"]
                if identifier <= cursor or identifier in seen:
                    raise ValueError("schema_export_property_repeated")
                seen.add(identifier)
                issues = []
                if identifier not in baseline.roles:
                    issues.append("absent_from_baseline_roles")
                original = {
                    "domain_types": baseline.property_domain_map.get(identifier),
                    "range_types": baseline.property_range_map.get(identifier),
                    "reverse_properties": baseline.reverse_map.get(identifier),
                }
                for key, value in original.items():
                    declarations = record[key]
                    if key != "reverse_properties" and not declarations:
                        issues.append("missing_" + key)
                    if len(declarations) > 1:
                        issues.append("multiple_" + key)
                    # An absent direct reverse declaration is not a conflict:
                    # the baseline may know it from the opposite direction.
                    if value and declarations and value not in declarations:
                        issues.append("baseline_conflict_" + key)
                raw = _json_bytes(record)
                data.write(raw)
                hashes["properties"].update(raw)
                counts["properties"] += 1
                if issues:
                    raw = _json_bytes({"public_id": identifier, "issues": issues,
                                       "baseline": original, "declared": record})
                    audit.write(raw)
                    hashes["differences"].update(raw)
                    counts["properties_with_differences"] += 1
                    counts.update(issues)
            counts["pages"] += 1
            if not page["has_more"]:
                break
            cursor = next_cursor
    manifest = {
        "schema_version": "tot.freebase_declaration_export.v1",
        "traversal_complete": True,
        "coverage": "explicit_type.property_subjects",
        "snapshot_consistency": "not_transaction_verified",
        "source_id": str(source_id),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "baseline_maps_sha256": hashlib.sha256(_json_bytes(baseline_payload)).hexdigest(),
        "counts": dict(counts),
        "baseline_roles_not_declared_count": len(baseline.roles - seen),
        "files": {key: {"path": key + ".jsonl", "sha256": digest.hexdigest()}
                  for key, digest in hashes.items()},
    }
    data_path.rename(output_dir / "properties.jsonl")
    audit_path.rename(output_dir / "differences.jsonl")
    return _complete_export(output_dir, manifest)


def export_physical_predicates(graph, *, output_dir: Path, source_id: str) -> dict:
    """Export one complete occurrence dictionary, never activating it.

    FBGraphFuncs owns the potentially expensive read. This file owner validates
    its receipt and writes IDs/provenance only; physical occurrence is not a
    type.property declaration or a datatype inference.
    """
    from tot.ontology.freebase_schema import _physical_predicate_record

    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError("schema_export_source_id_required")
    output_dir.mkdir(parents=True, exist_ok=False)
    receipt = graph.schema_physical_predicate_inventory()
    if (not isinstance(receipt, dict)
            or receipt.get("schema_version") != "tot.freebase_physical_predicate_inventory.v1"
            or receipt.get("coverage") != "default_dataset_freebase_predicate_ids"
            or receipt.get("complete") is not True
            or receipt.get("snapshot_consistency") != "not_transaction_verified"):
        raise ValueError("schema_physical_export_incomplete")
    ids = receipt.get("predicates")
    if not isinstance(ids, list):
        raise ValueError("schema_physical_export_records_invalid")
    ids = tuple(_physical_predicate_record({"public_id": identifier}) for identifier in ids)
    if ids != tuple(sorted(set(ids))):
        raise ValueError("schema_physical_export_order_invalid")
    excluded = receipt.get("excluded_namespace_count")
    budget = receipt.get("row_limit")
    scan_budget = receipt.get("scan_row_limit")
    scan_count = receipt.get("scan_row_count")
    digest = receipt.get("query_digest")
    if (type(excluded) is not int or excluded < 0 or type(budget) is not int or budget <= 0
            or len(ids) > budget
            or type(scan_budget) is not int or scan_budget <= 0
            or type(scan_count) is not int or not len(ids) + excluded <= scan_count <= scan_budget
            or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
        raise ValueError("schema_physical_export_receipt_invalid")
    data_path = output_dir / "predicates.jsonl.partial"
    data_hash = hashlib.sha256()
    with data_path.open("xb") as data:
        for identifier in ids:
            raw = _json_bytes({"public_id": identifier})
            data.write(raw)
            data_hash.update(raw)
    manifest = {
        "schema_version": "tot.freebase_physical_predicate_export.v1",
        "traversal_complete": True, "coverage": receipt["coverage"],
        "snapshot_consistency": receipt["snapshot_consistency"],
        "source_id": source_id, "created_at": datetime.now(timezone.utc).isoformat(),
        "query_digest": digest, "row_limit": budget,
        "scan_row_limit": scan_budget, "scan_row_count": scan_count,
        "counts": {"predicates": len(ids), "excluded_namespaces": excluded},
        "files": {"predicates": {"path": "predicates.jsonl", "sha256": data_hash.hexdigest()}},
    }
    data_path.rename(output_dir / "predicates.jsonl")
    return _complete_export(output_dir, manifest)


def export_identities(graph, *, output_dir: Path, source_id: str,
                      range_limit: int, ontology_limit: int) -> dict:
    """Export all ontology type identities and complete small declared ranges.

    Limits are export policy, not action results. Oversized ordinary ranges
    contribute no candidates; overflowing the mandatory ontology range fails
    the export. The coverage/omissions remain explicit in the manifest.
    """
    from tot.ontology.freebase_schema import FreebaseIdentityDeclaration
    from tot.protocol.literals import is_literal_datatype

    if not source_id.strip() or min(range_limit, ontology_limit) <= 0:
        raise ValueError("identity_export_config_invalid")
    output_dir.mkdir(parents=True, exist_ok=False)
    ranges = {value for row in graph.property_declarations.values() for value in row.range_types
              if not is_literal_datatype(value)}
    ranges.update(value for value in graph.property_range_map.values() if not is_literal_datatype(value))
    # type.type is the KB's declared ontology metaclass, not a benchmark rule.
    ranges.add("type.type")
    identities, coverage = set(), {}
    for range_id in sorted(ranges):
        budget = ontology_limit if range_id == "type.type" else range_limit
        receipt = graph.schema_identity_members(range_id, limit=budget)
        if receipt.get("complete") is not True:
            if range_id == "type.type" or receipt.get("reason") != "identity_range_overflow" or receipt.get("members"):
                raise ValueError("identity_export_range_incomplete")
            coverage[range_id] = {"complete": False, "reason": "range_overflow", "limit": budget}
        else:
            members = receipt["members"]
            if members != sorted(set(members)) or len(members) > budget:
                raise ValueError("identity_export_range_invalid")
            identities.update(members)
            coverage[range_id] = {"complete": True, "count": len(members), "limit": budget}
    ids = sorted(identities)
    digest = hashlib.sha256()
    data_path = output_dir / "identities.jsonl.partial"
    with data_path.open("xb") as data:
        for start in range(0, len(ids), graph._schema_inventory_batch_size):
            batch = ids[start:start + graph._schema_inventory_batch_size]
            rows = graph.public_identity_metadata(batch)
            if [row.get("public_id") for row in rows] != batch:
                raise ValueError("identity_export_metadata_coverage_invalid")
            for row in rows:
                parsed = FreebaseIdentityDeclaration.from_dict(row)
                raw = _json_bytes(asdict(parsed))
                data.write(raw)
                digest.update(raw)
    data_path.rename(output_dir / "identities.jsonl")
    manifest = {
        "schema_version": "tot.freebase_identity_export.v1", "traversal_complete": True,
        "coverage": "ontology_types_and_complete_bounded_ranges",
        "snapshot_consistency": "not_transaction_verified", "source_id": source_id,
        "created_at": datetime.now(timezone.utc).isoformat(), "counts": {"identities": len(ids)},
        "ranges": coverage,
        "files": {"identities": {"path": "identities.jsonl", "sha256": digest.hexdigest()}},
    }
    return _complete_export(output_dir, manifest)


def _write_export_checkpoint(path: Path, payload: dict) -> None:
    """Commit an owned offline receipt only after its complete bytes exist."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".",
                                     suffix=".partial", delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(_json_bytes(payload))
            output.flush()
            os.fsync(output.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def _validate_physical_type_receipt(receipt, batch):
    from tot.ontology.freebase_schema import FreebasePredicateTypeOccurrence

    if (not isinstance(receipt, dict)
            or receipt.get("schema_version") != "tot.freebase_physical_predicate_types.v1"
            or receipt.get("coverage") != "explicit_entity_types_and_rdf_datatypes_for_predicate_batch"
            or receipt.get("complete") is not True
            or receipt.get("snapshot_consistency") != "not_transaction_verified"):
        raise ValueError("schema_physical_types_export_incomplete")
    records = receipt.get("predicates")
    if not isinstance(records, list):
        raise ValueError("schema_physical_types_export_records_invalid")
    records = tuple(FreebasePredicateTypeOccurrence.from_dict(row) for row in records)
    if tuple(row.public_id for row in records) != batch:
        raise ValueError("schema_physical_types_export_scope_mismatch")
    query_digest = receipt.get("query_digest")
    excluded, budget = receipt.get("excluded_entity_type_rows"), receipt.get("row_limit")
    observed = sum(len(row.subject_types) + len(row.object_types) + len(row.literal_datatypes)
                   + int(row.resource_objects) for row in records)
    if (not isinstance(query_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", query_digest)
            or type(excluded) is not int or excluded < 0
            or type(budget) is not int or budget <= 0 or observed + excluded > budget):
        raise ValueError("schema_physical_types_export_receipt_invalid")
    return records


def export_physical_types(graph, *, dictionary_dir: Path, output_dir: Path,
                          source_id: str, batch_size: int, resume: bool = False,
                          split_failed_batches: bool = False) -> dict:
    """Stream all dictionary predicates through the FB-owned type query.

    No question-selected subset is allowed. Type occurrences never overwrite
    explicit schema declarations. A failed batch prevents a terminal manifest.
    """
    from tot.ontology.freebase_schema import load_freebase_physical_predicates, load_freebase_physical_types
    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError("schema_export_source_id_required")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("schema_export_batch_size_invalid")
    dictionary = load_freebase_physical_predicates(dictionary_dir)
    config = {
        "schema_version": "tot.freebase_physical_type_checkpoint.v1",
        "physical_dictionary_digest": dictionary.source_digest,
        "source_id": source_id, "batch_size": batch_size,
        "row_limit": getattr(graph, "_schema_inventory_row_limit", None),
        "split_failed_batches": split_failed_batches,
        "snapshot_consistency": "not_transaction_verified",
    }
    if resume:
        # Legacy .partial streams do not attest their export configuration.
        if json.loads((output_dir / "checkpoint.json").read_text()) != config:
            raise ValueError("schema_physical_types_resume_config_mismatch")
    else:
        output_dir.mkdir(parents=True, exist_ok=False)
        _write_export_checkpoint(output_dir / "checkpoint.json", config)
    (output_dir / "batches").mkdir(exist_ok=True)
    if (output_dir / "manifest.json").exists():
        load_freebase_physical_types(output_dir, dictionary)
        return json.loads((output_dir / "manifest.json").read_text())

    ids = dictionary.predicates
    cached = []
    offset = 0
    for path in sorted((output_dir / "batches").glob("*.json")):
        chunk = json.loads(path.read_text())
        if (not isinstance(chunk, dict) or type(chunk.get("start")) is not int
                or chunk["start"] != offset or type(chunk.get("count")) is not int
                or not 0 < chunk["count"] <= batch_size
                or offset + chunk["count"] > len(ids)
                or path.name != f"{offset:08d}.json"
                or chunk.get("sha256") != hashlib.sha256(_json_bytes(chunk.get("receipt"))).hexdigest()):
            raise ValueError("schema_physical_types_checkpoint_invalid")
        batch = ids[offset:offset + chunk["count"]]
        _validate_physical_type_receipt(chunk["receipt"], batch)
        cached.append(chunk["receipt"])
        offset += len(batch)

    def read_batch(start, stop):
        batch = ids[start:stop]
        try:
            receipt = graph.schema_physical_predicate_types(batch)
            _validate_physical_type_receipt(receipt, batch)
        except Exception as exc:
            splittable = isinstance(exc, TimeoutError) or (
                isinstance(exc, ValueError) and str(exc) == "schema_physical_types_inventory_overflow"
            )
            will_split = bool(split_failed_batches and splittable and len(batch) > 1)
            _write_export_checkpoint(output_dir / "last_failure.json", {
                "start": start, "stop": stop, "error_type": type(exc).__name__,
                "reason": str(exc), "will_split": will_split,
            })
            if not will_split:
                raise
            yield from read_split_batch(start, stop)
            return
        _write_export_checkpoint(output_dir / "batches" / f"{start:08d}.json", {
            "start": start, "count": len(batch), "receipt": receipt,
            "sha256": hashlib.sha256(_json_bytes(receipt)).hexdigest(),
        })
        yield receipt

    def read_split_batch(start, stop):
        # A failed bounded batch is often dominated by one high-frequency
        # predicate. Re-running successively smaller multi-predicate parents
        # repeats that same full scan/deadline. Go directly to bounded leaves;
        # each complete receipt is reusable, and a failing leaf still stops.
        for index in range(start, stop):
            yield from read_batch(index, index + 1)

    def receipts():
        yield from cached
        start = offset
        # Preserve a known failing subrange on resume. Successful siblings
        # are already committed; do not spend the timeout re-bisecting their
        # original larger parent before reaching this same target again.
        failure_path = output_dir / "last_failure.json"
        if resume and failure_path.exists():
            failure = json.loads(failure_path.read_text())
            stop = failure.get("stop")
            failed_start = failure.get("start")
            if (type(failed_start) is int and 0 <= failed_start <= start and type(stop) is int
                    and start < stop <= min((start // batch_size + 1) * batch_size, len(ids))):
                if split_failed_batches and failure.get("will_split") is True and stop - start > 1:
                    yield from read_split_batch(start, stop)
                else:
                    yield from read_batch(start, stop)
                start = stop
        while start < len(ids):
            stop = min((start // batch_size + 1) * batch_size, len(ids))
            yield from read_batch(start, stop)
            start = stop

    pending = output_dir / "predicate_types.jsonl.partial"
    digest = hashlib.sha256()
    query_digests = []
    excluded = 0
    # Reconstruct only this owned derived file; committed receipts are kept.
    with pending.open("wb") as output:
        written = 0
        for receipt in receipts():
            batch = ids[written:written + len(receipt["predicates"])]
            records = _validate_physical_type_receipt(receipt, batch)
            query_digests.append(receipt["query_digest"])
            excluded += receipt["excluded_entity_type_rows"]
            for row in records:
                raw = _json_bytes(asdict(row))
                output.write(raw)
                digest.update(raw)
            written += len(records)
    if written != len(ids):
        raise ValueError("schema_physical_types_export_scope_mismatch")
    manifest = {
        "schema_version": "tot.freebase_physical_type_export.v1",
        "coverage": "complete_physical_dictionary_entity_types_and_rdf_datatypes",
        "traversal_complete": True, "snapshot_consistency": "not_transaction_verified",
        "source_id": source_id, "created_at": datetime.now(timezone.utc).isoformat(),
        "physical_dictionary_digest": dictionary.source_digest,
        "query_digests": query_digests,
        "counts": {"predicate_types": len(ids), "batches": len(query_digests),
                   "excluded_entity_type_rows": excluded},
        "files": {"predicate_types": {"path": "predicate_types.jsonl", "sha256": digest.hexdigest()}},
    }
    pending.rename(output_dir / "predicate_types.jsonl")
    _write_export_checkpoint(output_dir / "manifest.json", manifest)
    return manifest


def publish_declarations(export_dir: Path, output_dir: Path, *, physical_predicates: bool = False,
                         physical_types_dictionary: Path | None = None, identities: bool = False):
    """Publish an already complete export as immutable loader input, no DB IO.

    Validation belongs to the schema loader. A failed copy stays in a sibling
    staging directory; the active destination is never partially populated or
    overwritten. Publication requires callers to stop readers first.
    """
    from tot.ontology.freebase_schema import (
        load_freebase_property_declarations, load_freebase_physical_predicates, load_freebase_physical_types,
        load_freebase_identities,
    )

    if sum((bool(physical_predicates), physical_types_dictionary is not None, bool(identities))) > 1:
        raise ValueError("schema_publication_mode_conflict")
    if physical_types_dictionary is not None:
        dictionary = load_freebase_physical_predicates(physical_types_dictionary)
        loader = lambda directory: load_freebase_physical_types(directory, dictionary)
        key = "predicate_types"
        files = ("predicate_types.jsonl", "manifest.json")
    elif identities:
        loader, key = load_freebase_identities, "identities"
        files = ("identities.jsonl", "manifest.json")
    else:
        loader = load_freebase_physical_predicates if physical_predicates else load_freebase_property_declarations
        key = "predicates" if physical_predicates else "properties"
        files = ("predicates.jsonl", "manifest.json") if physical_predicates else (
            "properties.jsonl", "differences.jsonl", "manifest.json",
        )
    source = loader(export_dir)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.staging-", dir=output_dir.parent))
    for name in files:
        shutil.copyfile(export_dir / name, staged / name)
    if loader(staged) != source:
        raise ValueError("schema_publication_source_changed")
    if output_dir.exists():
        raise FileExistsError(output_dir)
    # mkdtemp is private (0700); published ontology must be readable by the
    # host and runtime users alike, including when publication runs in Docker.
    staged.chmod(0o755)
    staged.rename(output_dir)
    return {"output_dir": str(output_dir), "source_digest": source.source_digest,
            key: len(getattr(source, key)), "snapshot_consistency": source.snapshot_consistency}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-id", help="Source identifier, not a snapshot-consistency assertion.")
    parser.add_argument("--publish-existing", type=Path, help="Publish a validated existing export without connecting to the backend.")
    parser.add_argument("--ontology-dir", type=Path, default=Path("tot/ontology"))
    parser.add_argument("--sparql-url")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--physical-predicates", action="store_true",
                        help="Export/publish physical predicate IDs instead of explicit declarations; offline only.")
    modes.add_argument("--physical-types-dictionary", type=Path,
                       help="Export/publish an occurrence type index for every ID in this complete dictionary; offline only.")
    modes.add_argument("--identities", action="store_true", help="Export fixed type identities and complete bounded declared ranges.")
    parser.add_argument("--identity-range-limit", type=int, default=20)
    parser.add_argument("--identity-ontology-limit", type=int, default=200000)
    parser.add_argument("--schema-inventory-row-limit", type=int,
                        help="Metadata result budget, not a bound on backend scan work; overflow fails closed.")
    parser.add_argument("--schema-inventory-batch-size", type=int,
                        help="Predicate batch size for the FB-owned metadata query.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume a type export with matching committed receipts; legacy partial streams are not adopted.")
    parser.add_argument("--split-failed-batches", action="store_true",
                        help="Split failed bounded type batches into single predicates; stop at a failing leaf. No connection-error retries.")
    parser.add_argument("--schema-physical-predicate-scan-row-limit", type=int,
                        help="Offline dictionary budget across all namespaces, before client namespace filtering; overflow fails closed.")
    args = parser.parse_args()
    if (args.resume or args.split_failed_batches) and (args.physical_types_dictionary is None or args.publish_existing):
        parser.error("--resume/--split-failed-batches require a physical type export, not publication")
    if args.publish_existing:
        print(json.dumps(publish_declarations(args.publish_existing, args.output_dir,
                                             physical_predicates=args.physical_predicates,
                                             physical_types_dictionary=args.physical_types_dictionary,
                                             identities=args.identities), sort_keys=True))
        return
    if not args.source_id:
        parser.error("--source-id is required when exporting")
    # Backend connection configuration remains owned by FBGraphFuncs.
    from tot.agent.fb_graph_funcs import FBGraphFuncs, DEFAULT_SCHEMA_INVENTORY_BATCH_SIZE
    options = {} if args.schema_inventory_row_limit is None else {
        "schema_inventory_row_limit": args.schema_inventory_row_limit,
    }
    if args.schema_inventory_batch_size is not None:
        options["schema_inventory_batch_size"] = args.schema_inventory_batch_size
    if args.schema_physical_predicate_scan_row_limit is not None:
        options["schema_physical_predicate_scan_row_limit"] = args.schema_physical_predicate_scan_row_limit
    graph = FBGraphFuncs(ontology_dir=str(args.ontology_dir), sparql_url=args.sparql_url, **options)
    if args.identities:
        result = export_identities(graph, output_dir=args.output_dir, source_id=args.source_id,
                                   range_limit=args.identity_range_limit, ontology_limit=args.identity_ontology_limit)
    elif args.physical_types_dictionary is not None:
        result = export_physical_types(graph, dictionary_dir=args.physical_types_dictionary,
                                       output_dir=args.output_dir, source_id=args.source_id,
                                       batch_size=options.get("schema_inventory_batch_size", DEFAULT_SCHEMA_INVENTORY_BATCH_SIZE),
                                       resume=args.resume, split_failed_batches=args.split_failed_batches)
    elif args.physical_predicates:
        result = export_physical_predicates(graph, output_dir=args.output_dir, source_id=args.source_id)
    else:
        result = export_declarations(graph, output_dir=args.output_dir,
                                     ontology_dir=args.ontology_dir, source_id=args.source_id)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
