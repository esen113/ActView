from __future__ import annotations

import json
import os
from pathlib import Path
from collections import Counter
from typing import Any, Dict, Iterable, Mapping, MutableMapping, Optional

from tot.utils.json_io import resolve_json_path, trace_output_path, write_json


TRACE_RETENTION_MANIFEST_SCHEMA_VERSION = "tot.trace_retention_manifest.v1"
TRACE_RETENTION_SUMMARY_SCHEMA_VERSION = "tot.trace_retention_run_summary.v1"
DEFAULT_TRACE_RETENTION_POLICY = "failures"
TRACE_RETENTION_POLICIES = ("failures", "all", "none")

_POLICY_ALIASES = {"": DEFAULT_TRACE_RETENTION_POLICY, "default": DEFAULT_TRACE_RETENTION_POLICY,
                   "failure": "failures", "off": "all", "false": "all", "0": "all"}


def normalize_trace_retention_policy(value: Any) -> str:
    policy = str(value or "").strip().lower()
    policy = _POLICY_ALIASES.get(policy, policy)
    if policy not in TRACE_RETENTION_POLICIES:
        return DEFAULT_TRACE_RETENTION_POLICY
    return policy


def normalize_success_sample_rate(value: Any, *, default: float = 0.0) -> float:
    try:
        return min(1.0, max(0.0, float(value)))
    except (TypeError, ValueError):
        return min(1.0, max(0.0, float(default)))


def configure_trace_retention(
    *,
    policy: Optional[str] = None,
    success_sample_rate: Optional[float] = None,
    compression: Optional[str] = None,
    drop_proxy_successes: Optional[bool] = None,
    environ: Optional[MutableMapping[str, str]] = None,
) -> Dict[str, Any]:
    """Resolve CLI-over-environment retention settings and make them replayable.

    ``run.py`` calls this before spawning workers.  Writing the effective values
    back to the environment keeps StageAnalytics, subprocess workers, and the
    persisted run summary on the same configuration without benchmark-specific
    branches.
    """

    env = environ if environ is not None else os.environ
    effective_policy = normalize_trace_retention_policy(
        policy if policy is not None else env.get("TOT_TRACE_RETENTION_POLICY")
    )
    effective_rate = normalize_success_sample_rate(
        success_sample_rate
        if success_sample_rate is not None
        else env.get("TOT_TRACE_SUCCESS_SAMPLE_RATE", "0"),
        default=0.0,
    )

    if compression is None:
        raw_compression = str(
            env.get("TOT_TRACE_COMPRESSION", "gzip") or ""
        ).strip().lower()
        effective_compression = (
            "gzip"
            if raw_compression in {"1", "true", "yes", "on", "gzip", "gz"}
            else "none"
        )
    else:
        effective_compression = (
            "gzip" if str(compression).strip().lower() in {"gzip", "gz"} else "none"
        )

    if drop_proxy_successes is None:
        effective_drop_proxy_successes = str(
            env.get("TOT_DROP_PROXY_SUCCESSES", "0") or "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
    else:
        effective_drop_proxy_successes = bool(drop_proxy_successes)

    env["TOT_TRACE_RETENTION_POLICY"] = effective_policy
    env["TOT_TRACE_SUCCESS_SAMPLE_RATE"] = format(effective_rate, ".12g")
    env["TOT_TRACE_COMPRESSION"] = effective_compression
    env["TOT_DROP_PROXY_SUCCESSES"] = (
        "1" if effective_drop_proxy_successes else "0"
    )
    return {
        "policy": effective_policy,
        "success_sample_rate": effective_rate,
        "compression": effective_compression,
        "drop_proxy_successes": effective_drop_proxy_successes,
    }


def append_trace_retention_manifest(path: str | Path, record: Mapping[str, Any]) -> None:
    """Append one compact, newline-delimited retention decision.

    Worker processes use separate log directories, so append-only output avoids
    the quadratic rewrite cost of per-question upserts while remaining resumable.
    """

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        dict(record),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ) + "\n"
    fd = os.open(target, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
    try:
        os.write(fd, payload.encode("utf-8"))
    finally:
        os.close(fd)


def persist_trace_artifact(
    *,
    analytics: Any,
    trace_path: str | Path,
    manifest_path: str | Path,
    force_full_trace: bool = False,
    force_reason: str = "explicit_override",
) -> Dict[str, Any]:
    """Persist either a full trace or only a compact manifest record.

    This function deliberately never removes an older trace.  A rerun that no
    longer selects a successful trace records the pre-existing artifact in the
    manifest, leaving cleanup as a separate, auditable operation.
    """

    retention = dict(analytics.compute_trace_retention_summary())
    if force_full_trace and not bool(retention.get("keep_full_trace")):
        retention["policy_keep_full_trace"] = False
        retention["keep_full_trace"] = True
        retention["retention_reason"] = str(force_reason or "explicit_override")
        retention["retention_override"] = str(force_reason or "explicit_override")

    requested = Path(trace_path)
    selected_path = trace_output_path(requested)
    preexisting = resolve_json_path(requested)
    full_trace_written = False
    if bool(retention.get("keep_full_trace")):
        trace = analytics.export_trace(
            include_decision_snapshots=True,
            retention_summary=retention,
        )
        temp_path = selected_path.with_name(
            f".{selected_path.name}.tmp.{os.getpid()}{selected_path.suffix}"
        )
        try:
            write_json(temp_path, trace, ensure_ascii=False)
            os.replace(temp_path, selected_path)
            full_trace_written = True
        finally:
            try:
                temp_path.unlink()
            except FileNotFoundError:
                pass

    manifest = analytics.export_trace_manifest(retention_summary=retention)
    manifest["schema_version"] = TRACE_RETENTION_MANIFEST_SCHEMA_VERSION
    manifest["artifact"] = {
        "full_trace_written": full_trace_written,
        "full_trace_path": str(selected_path) if full_trace_written else None,
        "full_trace_bytes": (
            selected_path.stat().st_size
            if full_trace_written and selected_path.is_file()
            else None
        ),
        "preexisting_trace_path": (
            str(preexisting)
            if preexisting is not None and not full_trace_written
            else None
        ),
    }
    append_trace_retention_manifest(manifest_path, manifest)
    return manifest


def write_trace_retention_run_summary(
    path: str | Path,
    *,
    config: Mapping[str, Any],
    counts: Mapping[str, Any],
    manifest_path: str | Path,
) -> None:
    payload = {
        "schema_version": TRACE_RETENTION_SUMMARY_SCHEMA_VERSION,
        "config": dict(config),
        "counts": dict(counts),
        "manifest_path": str(manifest_path),
    }
    target = Path(path)
    tmp = Path(str(target) + f".tmp.{os.getpid()}")
    try:
        write_json(tmp, payload, ensure_ascii=False, indent=2)
        os.replace(tmp, target)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


def merge_trace_retention_manifests(
    output_path: str | Path,
    input_paths: Iterable[str | Path],
) -> int:
    """Merge worker manifests by qid, keeping the latest decision per qid."""

    records: Dict[str, Dict[str, Any]] = {}
    anonymous: list[Dict[str, Any]] = []
    for source in input_paths:
        path = Path(source)
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                qid = (record.get("summary") or {}).get("qid")
                if qid is None:
                    anonymous.append(record)
                else:
                    records[str(qid)] = record

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(target) + f".tmp.{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            for record in [*records.values(), *anonymous]:
                handle.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
        os.replace(tmp, target)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
    return len(records) + len(anonymous)


def summarize_trace_retention_manifest(path: str | Path) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    source = Path(path)
    if not source.is_file():
        return {}
    with source.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            retention = record.get("trace_retention") or {}
            artifact = record.get("artifact") or {}
            counts["manifest_records"] += 1
            counts[f"policy:{retention.get('policy') or 'unknown'}"] += 1
            counts[
                f"reason:{retention.get('retention_reason') or 'unknown'}"
            ] += 1
            counts[
                f"terminal:{retention.get('terminal_category') or 'unknown'}"
            ] += 1
            if bool(artifact.get("full_trace_written")):
                counts["full_trace_written"] += 1
                counts["full_trace_bytes"] += int(
                    artifact.get("full_trace_bytes") or 0
                )
            else:
                counts["compact_only"] += 1
    return dict(counts)


def persist_analysis_artifacts(
    *,
    log_dir: str | Path,
    qid: Any,
    analysis: Mapping[str, Any],
    analytics: Any = None,
    question: str = "",
    skip_redundant_text_logs: bool = False,
) -> Dict[str, Any]:
    """Always persist structured analysis; optionally render redundant text.

    Keeping the guard around ``render_text`` matters: rendering a large trace is
    itself expensive even if the resulting text file is never written.
    """

    output_dir = Path(log_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{qid}_analysis.json"
    write_json(json_path, dict(analysis), ensure_ascii=False, indent=2)
    result: Dict[str, Any] = {
        "analysis_json_path": str(json_path),
        "analysis_text_path": None,
        "analysis_text_skipped": bool(skip_redundant_text_logs),
    }
    if skip_redundant_text_logs or analytics is None:
        return result

    text_path = output_dir / f"{qid}_analysis.txt"
    readable_report = analytics.render_text(question=question)
    text_path.write_text(str(readable_report), encoding="utf-8")
    result["analysis_text_path"] = str(text_path)
    return result
