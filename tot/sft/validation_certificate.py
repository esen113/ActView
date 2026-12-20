"""Machine-auditable validation certificates for public SFT trajectories."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

from tot.protocol.authorization import authorize
from tot.protocol.dataset_identity import schema_disclosure_provenance
from tot.protocol.evidence import EvidenceFrontier, load_evidence_attestation
from tot.protocol.prompt_contract import ObservationPresentationPolicy


PROTOCOL_VERSION = "freebase_public_sft_validation_v1"
_ENV_PREFIXES = (
    "TOT_",
    "FREEBASE_",
    "FB_",
    "PLAN_",
    "CONTEXT_",
    "KQAPRO_",
)
_SECRET_MARKERS = ("PASSWORD", "TOKEN", "SECRET", "API_KEY", "PAT", "AUTH")
_FORBIDDEN_PUBLIC_EXECUTION_MARKERS = (
    "helper_relation_filter_legacy_attested",
    "public_execution_legacy_helper_forbidden",
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(child) for key, child in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(child) for child in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _canonical_json(value: Any) -> str:
    return json.dumps(
        _jsonable(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def bind_schema_disclosure_manifest(
    manifest: Mapping[str, Any], provenance: Mapping[str, Any],
) -> Dict[str, Any]:
    """Bind worker runtime identity without changing the shared run arguments."""
    identity = _jsonable(provenance)
    previous = manifest.get("schema_disclosure")
    if previous is not None and previous != identity:
        raise ValueError("schema_disclosure_manifest_mismatch")
    result = {key: _jsonable(value) for key, value in manifest.items() if key != "manifest_id"}
    result["schema_disclosure_protocol"] = identity["schema_disclosure_protocol"]
    result["schema_disclosure"] = identity
    result["manifest_id"] = sha256_json(result)
    return result


def bind_observation_presentation_manifest(manifest: Mapping[str, Any], policy) -> Dict[str, Any]:
    previous = manifest.get("observation_presentation")
    if previous is not None:
        saved = ObservationPresentationPolicy.from_dict(previous)
        if saved.to_dict()["digest"] != policy.to_dict()["digest"]:
            raise ValueError("observation_presentation_manifest_mismatch")
    result = {key: _jsonable(value) for key, value in manifest.items() if key != "manifest_id"}
    result["observation_presentation"] = policy.to_dict()
    result["manifest_id"] = sha256_json(result)
    return result


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sampled_snapshot_hash(path: Path, *, chunk_size: int = 1024 * 1024) -> Dict[str, Any]:
    """Fingerprint a large immutable DB with deterministic boundary samples.

    Hashing a 149 GB Virtuoso file for every run is not operationally useful.
    This identity includes file size and SHA-256 over fixed first/middle/last
    chunks.  The method is explicit so it is never confused with a full-file
    checksum.
    """

    path = path.resolve()
    size = int(path.stat().st_size)
    offsets = sorted(
        {
            0,
            max(0, (size - chunk_size) // 2),
            max(0, size - chunk_size),
        }
    )
    digest = hashlib.sha256()
    digest.update(str(size).encode("ascii"))
    sampled = []
    with path.open("rb") as handle:
        for offset in offsets:
            handle.seek(offset)
            chunk = handle.read(min(chunk_size, max(0, size - offset)))
            chunk_hash = hashlib.sha256(chunk).hexdigest()
            sampled.append(
                {"offset": int(offset), "size": len(chunk), "sha256": chunk_hash}
            )
            digest.update(str(offset).encode("ascii"))
            digest.update(chunk)
    return {
        "path": str(path),
        "size": size,
        "method": "sha256-size-first-middle-last-1m-v1",
        "samples": sampled,
        "hash": digest.hexdigest(),
    }


def _git_value(repo_root: Path, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", "-c", f"safe.directory={repo_root.resolve()}", *args],
            cwd=str(repo_root),
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return ""
    return result.stdout.decode("utf-8", errors="replace").strip()


def _source_worktree_hash(repo_root: Path) -> str:
    """Hash tracked changes and all runtime Python sources, including new files."""

    digest = hashlib.sha256()
    try:
        result = subprocess.run(
            [
                "git",
                "-c",
                f"safe.directory={repo_root.resolve()}",
                "diff",
                "--binary",
                "HEAD",
                "--",
                "tot",
            ],
            cwd=str(repo_root),
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        digest.update(result.stdout)
    except Exception:
        pass
    # Include untracked source modules without traversing ignored datasets,
    # model downloads and archived source copies. Tracked files stay included
    # even when a later ignore rule matches them. Exported source has no Git
    # index, so only that case needs a filesystem walk.
    try:
        result = subprocess.run(
            [
                "git", "-c", f"safe.directory={repo_root.resolve()}",
                "ls-files", "-z", "--cached", "--others", "--exclude-standard",
                "--", ":(glob)tot/**/*.py",
            ],
            cwd=str(repo_root),
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        source_paths = {
            repo_root / os.fsdecode(relative)
            for relative in result.stdout.split(b"\x00") if relative
        }
    except Exception:
        source_paths = (repo_root / "tot").rglob("*.py")
    digest.update(b"\x00runtime-python-v3\x00")
    found = False
    for path in sorted(source_paths):
        if not path.is_file():
            continue
        found = True
        relative = path.relative_to(repo_root).as_posix()
        file_digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                file_digest.update(chunk)
        digest.update(relative.encode("utf-8") + b"\x00" + file_digest.digest())
    return digest.hexdigest() if found else ""


def _ontology_fingerprint(
    repo_root: Path,
    *,
    kg_backend: str,
    environ: Mapping[str, str],
) -> Dict[str, Any]:
    backend = str(kg_backend or "").strip().lower()
    relative_files = [
        Path("tot/agent/catalog_provider.py"),
        Path("tot/protocol/catalog.py"),
        Path("tot/ontology/schema_taxonomy.py"),
    ]
    missing_inputs = []
    if backend == "freebase_sparql":
        from tot.ontology.freebase_schema import freebase_schema_input_paths
        from tot.ontology.freebase_schema_taxonomy import FREEBASE_SCHEMA_TAXONOMY_ARTIFACT

        for path in freebase_schema_input_paths(repo_root / "tot/ontology"):
            relative = path.relative_to(repo_root)
            relative_files.append(relative)
            if not path.is_file():
                missing_inputs.append(relative.as_posix())
        relative_files.extend(Path("tot/ontology") / name for name in (
            "freebase_schema.py", "freebase_schema_taxonomy.py", FREEBASE_SCHEMA_TAXONOMY_ARTIFACT.name,
        ))
    elif backend == "kqapro":
        relative_files.append(Path("tot/agent/schema_catalog_provider_v2.py"))
    elif backend == "wikidata_sparql":
        relative_files.append(Path("tot/agent/wikidata_rule_relation_grouping.py"))

    taxonomy_env = str(environ.get("KQAPRO_RELATION_TAXONOMY") or "").strip()
    if taxonomy_env:
        taxonomy_path = Path(taxonomy_env)
        if taxonomy_path.is_file():
            try:
                relative_files.append(taxonomy_path.resolve().relative_to(repo_root.resolve()))
            except ValueError:
                relative_files.append(taxonomy_path.resolve())

    files: Dict[str, str] = {}
    for relative in relative_files:
        path = relative if relative.is_absolute() else repo_root / relative
        if path.is_file():
            files[str(relative)] = _sha256_file(path)
    config = {
        key: str(environ[key])
        for key in sorted(environ)
        if key.startswith("TOT_REL_GROUP")
        or key.startswith("TOT_DISABLE_RELATION_GROUP")
        or key == "KQAPRO_RELATION_TAXONOMY_STRICT"
    }
    payload = {"backend": backend, "files": files, "config": config}
    if backend == "freebase_sparql":
        payload.update(hash_method="sha256-effective-schema-inputs-v2", missing_files=sorted(missing_inputs))
    return {**payload, "hash": sha256_json(payload)}


def _relevant_environment(environ: Mapping[str, str]) -> Dict[str, str]:
    result: Dict[str, str] = {}
    for key in sorted(environ):
        if not key.startswith(_ENV_PREFIXES):
            continue
        value = str(environ[key])
        result[key] = (
            "<redacted>"
            if any(marker in key.upper() for marker in _SECRET_MARKERS)
            else value
        )
    return result


def _redacted_mapping(values: Mapping[str, Any]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in values.items():
        key_text = str(key)
        result[key_text] = (
            "<redacted>"
            if any(marker in key_text.upper() for marker in _SECRET_MARKERS)
            else _jsonable(value)
        )
    return result


def _redacted_command(argv: Sequence[str]) -> list:
    result = []
    redact_next = False
    for token in argv:
        text = str(token)
        if redact_next:
            result.append("<redacted>")
            redact_next = False
            continue
        flag_name = text.split("=", 1)[0].lstrip("-").replace("-", "_")
        is_secret = any(marker in flag_name.upper() for marker in _SECRET_MARKERS)
        if is_secret and "=" in text:
            result.append(f"{text.split('=', 1)[0]}=<redacted>")
        else:
            result.append(text)
            redact_next = is_secret
    return result


def _resolve_snapshot_path(
    repo_root: Path,
    explicit_path: Optional[str],
    environ: Mapping[str, str],
) -> Optional[Path]:
    candidates = [
        explicit_path,
        environ.get("FREEBASE_SNAPSHOT_PATH"),
        str(repo_root / "freebase_fresh_stage" / "virtuoso.db"),
        str(repo_root / "downloads" / "virtuoso_db" / "virtuoso.db"),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(str(candidate)).expanduser()
        if path.is_file():
            return path
    return None


def build_run_manifest(
    *,
    repo_root: Path,
    kg_backend: str,
    args: Optional[Mapping[str, Any]] = None,
    argv: Optional[Sequence[str]] = None,
    environ: Optional[Mapping[str, str]] = None,
    freebase_snapshot_path: Optional[str] = None,
) -> Dict[str, Any]:
    env = dict(os.environ if environ is None else environ)
    command = _redacted_command(list(sys.argv if argv is None else argv))
    relevant_env = _relevant_environment(env)
    ontology = _ontology_fingerprint(repo_root, kg_backend=kg_backend, environ=env)
    snapshot: Dict[str, Any]
    if str(kg_backend or "").strip().lower() == "freebase_sparql":
        resolved_snapshot = _resolve_snapshot_path(
            repo_root,
            freebase_snapshot_path,
            env,
        )
        snapshot = (
            sampled_snapshot_hash(resolved_snapshot)
            if resolved_snapshot is not None
            else {"hash": "", "method": "unavailable", "path": "", "size": 0}
        )
    else:
        snapshot = {
            "hash": "not-applicable",
            "method": "not-applicable",
            "path": "",
            "size": 0,
        }
    manifest: Dict[str, Any] = {
        "schema_version": "sft_validation_run_manifest_v1",
        "protocol_version": PROTOCOL_VERSION,
        "git_commit": _git_value(repo_root, "rev-parse", "HEAD"),
        "git_dirty": bool(_git_value(repo_root, "status", "--porcelain", "--", "tot")),
        "source_worktree_hash": _source_worktree_hash(repo_root),
        "source_worktree_hash_method": "git-diff-and-runtime-python-v3",
        "ontology": ontology,
        "freebase_snapshot": snapshot,
        "environment": relevant_env,
        "generation_command": command,
        "generation_args": _redacted_mapping(dict(args or {})),
    }
    from tot.runtime_contract import history_policy_for_arguments
    from tot.protocol.literals import LITERAL_CONTRACT_VERSION
    manifest["literal_contract_version"] = LITERAL_CONTRACT_VERSION
    manifest["history_policy"] = history_policy_for_arguments(dict(args or {}), environ=env).to_dict()
    manifest["environment_hash"] = sha256_json(relevant_env)
    manifest["generation_command_hash"] = sha256_json(command)
    manifest["generation_args_hash"] = sha256_json(manifest["generation_args"])
    manifest["manifest_id"] = sha256_json(manifest)
    return manifest


def guard_run_inputs(output_dir: Path, manifest: Mapping[str, Any], input_paths) -> Dict[str, Any]:
    """Bind resumable outputs to exact input bytes and the existing run owner.

    Existing unmarked outputs are deliberately not adopted. Call before any
    generation; reuse never means that file existence or row count is enough.
    """
    files = {}
    for path in sorted({Path(p).resolve() for p in input_paths}):
        if not path.is_file():
            raise FileNotFoundError(path)
        files[str(path)] = _sha256_file(path)
    payload = {**dict(manifest), "input_sha256": files}
    payload.pop("manifest_id", None)
    payload["manifest_id"] = sha256_json(payload)
    destination = output_dir / "input_manifest.json"
    if destination.exists():
        if json.loads(destination.read_text(encoding="utf-8")) != payload:
            raise ValueError("run_inputs_changed: use a new output directory")
        return payload
    if output_dir.exists() and any(
        p.name != "input_manifest.json.tmp" and p.suffix != ".log" for p in output_dir.iterdir()
    ):
        raise ValueError("unmarked_output_directory: use a new output directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return payload


def compact_run_fingerprint(manifest: Mapping[str, Any]) -> Dict[str, Any]:
    ontology = manifest.get("ontology") or {}
    snapshot = manifest.get("freebase_snapshot") or {}
    return {
        "manifest_id": str(manifest.get("manifest_id") or ""),
        "git_commit": str(manifest.get("git_commit") or ""),
        "git_dirty": bool(manifest.get("git_dirty")),
        "source_worktree_hash": str(manifest.get("source_worktree_hash") or ""),
        "protocol_version": str(manifest.get("protocol_version") or ""),
        "ontology_hash": str(ontology.get("hash") or ""),
        "freebase_snapshot_hash": str(snapshot.get("hash") or ""),
        "freebase_snapshot_hash_method": str(snapshot.get("method") or ""),
        "environment_hash": str(manifest.get("environment_hash") or ""),
        "generation_command_hash": str(manifest.get("generation_command_hash") or ""),
        "generation_args_hash": str(manifest.get("generation_args_hash") or ""),
        **({"observation_presentation": _jsonable(manifest["observation_presentation"])}
           if "observation_presentation" in manifest else {}),
        **_jsonable(manifest.get("schema_disclosure") or {}),
    }


def _contract_value(source: Any, key: str, default: Any = None) -> Any:
    if isinstance(source, Mapping):
        return source.get(key, default)
    return getattr(source, key, default)


def _plan_fields(
    plan_bundle: Any,
    pipeline_output: Any,
) -> Tuple[str, float, float, list, list]:
    """Read planner validity from the canonical cross-benchmark contract.

    ``pipeline_output`` remains a compatibility fallback for artifacts created
    before PlanBundle became the shared planner owner.
    """

    source = plan_bundle if plan_bundle is not None else pipeline_output
    if plan_bundle is not None:
        status = str(
            _contract_value(source, "runtime_plan_status", None)
            or _contract_value(source, "compiler_status", "")
            or ""
        )
        issues = list(_contract_value(source, "plan_validation_issues", []) or [])
    else:
        status = str(_contract_value(source, "status", "") or "")
        issues = list(_contract_value(source, "validation_issues", []) or [])
    constraints = list(_contract_value(source, "constraint_records", []) or [])
    default_coverage = 1.0 if not constraints else 0.0
    try:
        coverage = float(
            _contract_value(source, "constraint_coverage", default_coverage)
        )
    except (TypeError, ValueError):
        coverage = 0.0
    try:
        source_coverage = float(_contract_value(source, "source_coverage", 1.0))
    except (TypeError, ValueError):
        source_coverage = 0.0
    return status, coverage, source_coverage, issues, constraints


def _record_action_name(record: Mapping[str, Any]) -> str:
    action = record.get("action_json")
    return str((action or {}).get("name") or "") if isinstance(action, Mapping) else ""


def _action_audit(
    records: Iterable[Mapping[str, Any]],
    *,
    profile: Any = None,
) -> Dict[str, Any]:
    audited = 0
    authorization_failures = []
    grounding_failures = []
    grounding_contract_failures = []
    frontier_failure_steps = []
    independent_authorization_failure_steps = []
    authorization_mismatch_steps = []
    independent_failure_reasons: Dict[str, str] = {}
    evidence_attestation_failure_reasons: Dict[str, str] = {}
    contract_failures = []
    helper_failures = []
    for record in records:
        if str(record.get("phase") or "") != "action":
            continue
        name = _record_action_name(record)
        step = int(record.get("step_index", -1))
        audited += 1
        action = record.get("action_json")
        meta = record.get("meta") or {}
        authorization = meta.get("authorization") if isinstance(meta, Mapping) else None
        grounding = meta.get("grounding_provenance") if isinstance(meta, Mapping) else None
        if not isinstance(authorization, Mapping) or authorization.get("valid") is not True:
            authorization_failures.append(step)
        if not isinstance(grounding, Mapping) or grounding.get("valid") is not True:
            grounding_failures.append(step)

        contract_valid = (
            isinstance(action, Mapping)
            and isinstance(grounding, Mapping)
            and _canonical_json(grounding.get("grounding_action"))
            == _canonical_json(action)
            and grounding.get("requirements_complete") is True
            and grounding.get("uses_backend_probe") is False
            and grounding.get("uses_gold_plan") is False
        )
        frontier = None
        attestation = (
            meta.get("evidence_attestation") if isinstance(meta, Mapping) else None
        )
        try:
            frontier = load_evidence_attestation(attestation)
        except Exception as exc:
            frontier_failure_steps.append(step)
            evidence_attestation_failure_reasons[str(step)] = str(exc)
        if frontier is not None:
            record_question = str(record.get("question") or "")
            if frontier.question != record_question:
                frontier_failure_steps.append(step)
                evidence_attestation_failure_reasons[str(step)] = (
                    "evidence_attestation_question_mismatch"
                )

        runtime_frontier = None
        if isinstance(grounding, Mapping):
            frontier_payload = grounding.get("frontier")
            if isinstance(frontier_payload, Mapping):
                try:
                    runtime_frontier = EvidenceFrontier.from_dict(frontier_payload)
                except Exception:
                    runtime_frontier = None
                expected_digest = str(
                    grounding.get("frontier_digest")
                    or frontier_payload.get("digest")
                    or ""
                )
                if (
                    runtime_frontier is None
                    or not expected_digest
                    or runtime_frontier.digest != expected_digest
                ):
                    grounding_contract_failures.append(step)
                if (
                    frontier is not None
                    and runtime_frontier is not None
                    and runtime_frontier.digest != frontier.digest
                ):
                    authorization_mismatch_steps.append(step)
            else:
                grounding_contract_failures.append(step)

        independent = None
        if isinstance(action, Mapping) and frontier is not None:
            independent = authorize(action, frontier, profile=profile)
            if not independent.allowed:
                independent_authorization_failure_steps.append(step)
                independent_failure_reasons[str(step)] = str(
                    independent.reason or "not_authorized"
                )
            if isinstance(grounding, Mapping):
                if (
                    bool(grounding.get("valid")) != bool(independent.allowed)
                    or str(grounding.get("reason") or "")
                    != str(independent.reason or "")
                    or str(grounding.get("contract_version") or "")
                    != str(independent.contract_version or "")
                ):
                    authorization_mismatch_steps.append(step)
                contract_valid = contract_valid and (
                    str(grounding.get("contract_version") or "")
                    == str(independent.contract_version or "")
                )
        else:
            independent_authorization_failure_steps.append(step)
            independent_failure_reasons[str(step)] = "frontier_unavailable"

        if not contract_valid:
            grounding_contract_failures.append(step)
        if str(record.get("execution_contract") or "") != "online":
            contract_failures.append(step)
        serialized_meta = _canonical_json(meta)
        if any(marker in serialized_meta for marker in _FORBIDDEN_PUBLIC_EXECUTION_MARKERS):
            helper_failures.append(step)
    return {
        "audited_action_count": audited,
        "authorization_failure_steps": authorization_failures,
        "grounding_failure_steps": grounding_failures,
        "grounding_contract_failure_steps": grounding_contract_failures,
        "frontier_failure_steps": frontier_failure_steps,
        "independent_authorization_failure_steps": (
            independent_authorization_failure_steps
        ),
        "authorization_mismatch_steps": authorization_mismatch_steps,
        "independent_failure_reasons": independent_failure_reasons,
        "evidence_attestation_failure_reasons": (
            evidence_attestation_failure_reasons
        ),
        "execution_contract_failure_steps": contract_failures,
        "legacy_helper_failure_steps": helper_failures,
    }


def _prompt_gold_leak_hits(
    records: Iterable[Mapping[str, Any]],
    *,
    raw_sample: Optional[Mapping[str, Any]],
) -> list:
    raw = dict(raw_sample or {})
    needles = []
    for key in (
        "sparql",
        "Sparql",
        "SPARQL",
        "s_expression",
        "SExpr",
        "graph_query",
        "GraphQuery",
        "program",
        "Program",
    ):
        raw_value = raw.get(key)
        value = (
            _canonical_json(raw_value)
            if isinstance(raw_value, (Mapping, list, tuple))
            else str(raw_value or "").strip()
        )
        if len(value) >= 24:
            needles.append((key, value))
    parses = raw.get("Parses") or raw.get("parses") or []
    if isinstance(parses, list):
        for parse_index, parse in enumerate(parses):
            if not isinstance(parse, Mapping):
                continue
            for key in ("sparql", "Sparql", "SPARQL"):
                value = str(parse.get(key) or "").strip()
                if len(value) >= 24:
                    needles.append((f"Parses[{parse_index}].{key}", value))
    hits = []
    for record in records:
        step = int(record.get("step_index", -1))
        for field in ("state", "state_linear", "observation"):
            text = str(record.get(field) or "")
            for key, needle in needles:
                if needle in text:
                    hits.append({"step_index": step, "field": field, "source": key})
    return hits


def build_validation_certificate(
    *,
    qid: str,
    records: Sequence[Mapping[str, Any]],
    pipeline_output: Any,
    plan_bundle: Any = None,
    final_parity: Mapping[str, Any],
    agent: Any,
    run_manifest: Mapping[str, Any],
    raw_sample: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    (
        status,
        coverage,
        source_coverage,
        validation_issues,
        constraints,
    ) = _plan_fields(plan_bundle, pipeline_output)
    constraint_status_valid = all(
        isinstance(record, Mapping)
        and str(record.get("status") or "") in {"lowered", "intentionally_ignored"}
        for record in constraints
    )
    lowered_steps_present = all(
        str(record.get("status") or "") != "lowered"
        or bool(str(record.get("lowered_plan_step") or "").strip())
        for record in constraints
        if isinstance(record, Mapping)
    )
    action_audit = _action_audit(
        records,
        profile=getattr(agent, "protocol_profile", None),
    )
    leak_hits = _prompt_gold_leak_hits(records, raw_sample=raw_sample)
    fingerprint = compact_run_fingerprint(run_manifest)

    variable_binding_valid = (
        status == "executable"
        and source_coverage == 1.0
        and not validation_issues
        and constraint_status_valid
        and lowered_steps_present
    )
    pre_action_grounding_valid = (
        action_audit["audited_action_count"] > 0
        and not action_audit["authorization_failure_steps"]
        and not action_audit["grounding_failure_steps"]
        and not action_audit["grounding_contract_failure_steps"]
        and not action_audit["frontier_failure_steps"]
        and not action_audit["independent_authorization_failure_steps"]
        and not action_audit["authorization_mismatch_steps"]
    )
    public_execution_only = (
        bool(getattr(agent, "public_sft_execution_only", False))
        and not bool(getattr(agent, "oracle_plan_runtime", False))
        and not action_audit["execution_contract_failure_steps"]
        and not action_audit["legacy_helper_failure_steps"]
    )
    gold_leak_check = (
        not bool(getattr(agent, "oracle_plan_runtime", False))
        and not bool(getattr(agent, "show_plan_hints", True))
        and not leak_hits
    )
    fingerprints_complete = all(
        bool(str(fingerprint.get(key) or "").strip())
        for key in (
            "manifest_id",
            "git_commit",
            "source_worktree_hash",
            "protocol_version",
            "ontology_hash",
            "freebase_snapshot_hash",
            "environment_hash",
            "generation_command_hash",
            "generation_args_hash",
        )
    )
    parity_passed = bool(final_parity.get("passed"))
    answer_criterion = str(final_parity.get("answer_criterion") or "exact")
    if answer_criterion not in {"exact", "any_hit"}:
        raise ValueError(f"unsupported_answer_criterion:{answer_criterion}")
    any_hit_passed = (parity_passed and final_parity.get("criterion_passed") is True
                      and final_parity.get("plan_official_any_hit") is True
                      and final_parity.get("answer_basis") == "official_answers")
    gold_denotation_parity = (
        bool(final_parity.get("plan_gold_match"))
        if "plan_gold_match" in final_parity
        else parity_passed
    )
    official_answer_parity = (
        bool(
            final_parity.get("gold_official_match")
            and final_parity.get("plan_official_match")
        )
        if (
            "gold_official_match" in final_parity
            or "plan_official_match" in final_parity
        )
        else parity_passed
    )
    if answer_criterion == "any_hit":
        if final_parity.get("plan_gold_match") is None:
            gold_denotation_parity = None
        if (final_parity.get("gold_official_match") is None
                or final_parity.get("plan_official_match") is None):
            official_answer_parity = None
    certificate: Dict[str, Any] = {
        "schema_version": ("trajectory_validation_certificate_v2" if answer_criterion == "any_hit"
                           else "trajectory_validation_certificate_v1"),
        "qid": str(qid),
        "constraint_coverage": coverage,
        "source_coverage": source_coverage,
        "variable_binding_valid": bool(variable_binding_valid),
        "pre_action_grounding_valid": bool(pre_action_grounding_valid),
        "public_execution_only": bool(public_execution_only),
        "gold_denotation_parity": gold_denotation_parity,
        "official_answer_parity": official_answer_parity,
        "gold_leak_check": bool(gold_leak_check),
        "fingerprints_complete": bool(fingerprints_complete),
        "fingerprints": fingerprint,
        "audit": {
            "compiler_status": status,
            "plan_contract_source": (
                "plan_bundle" if plan_bundle is not None else "legacy_pipeline_output"
            ),
            "validation_issues": _jsonable(validation_issues),
            "constraint_count": len(constraints),
            "constraint_status_valid": bool(constraint_status_valid),
            "lowered_steps_present": bool(lowered_steps_present),
            "final_parity_status": str(final_parity.get("status") or ""),
            "gold_leak_hits": leak_hits,
            **action_audit,
        },
    }
    required = (
        coverage == 1.0,
        source_coverage == 1.0,
        certificate["variable_binding_valid"] is True,
        certificate["pre_action_grounding_valid"] is True,
        certificate["public_execution_only"] is True,
        (any_hit_passed
         if answer_criterion == "any_hit" else
         certificate["gold_denotation_parity"] is True and certificate["official_answer_parity"] is True),
        certificate["gold_leak_check"] is True,
        certificate["fingerprints_complete"] is True,
    )
    if answer_criterion == "any_hit":
        certificate.update(answer_criterion="any_hit", answer_basis="official_answers",
                           answer_criterion_passed=bool(any_hit_passed))
        certificate["audit"].update(
            exact_evaluation_status=final_parity.get("exact_evaluation_status"),
            gold_sparql_status=final_parity.get("gold_sparql_status"),
            gold_sparql_error=final_parity.get("gold_sparql_error"),
            any_hit_evidence=final_parity.get("any_hit_evidence"),
            any_hit_witness=_jsonable(final_parity.get("any_hit_witness")),
        )
    certificate["passed"] = all(required)
    certificate["certificate_id"] = sha256_json(certificate)
    return certificate


def certificate_failure_fields(certificate: Mapping[str, Any], *, answer_criterion: Optional[str] = None) -> list:
    failures = []
    if certificate.get("constraint_coverage") != 1.0:
        failures.append("constraint_coverage")
    if certificate.get("source_coverage") != 1.0:
        failures.append("source_coverage")
    criterion = str(certificate.get("answer_criterion") or "exact")
    if answer_criterion is not None and criterion != answer_criterion:
        failures.append("answer_criterion_mismatch")
    parity_fields = ("answer_criterion_passed",) if criterion == "any_hit" else ("gold_denotation_parity", "official_answer_parity")
    if criterion not in {"exact", "any_hit"}:
        failures.append("answer_criterion_unsupported")
    if criterion == "any_hit" and (certificate.get("schema_version") != "trajectory_validation_certificate_v2"
                                   or certificate.get("answer_basis") != "official_answers"):
        failures.append("answer_criterion_contract")
    for key in (
        "variable_binding_valid",
        "pre_action_grounding_valid",
        "public_execution_only",
        *parity_fields,
        "gold_leak_check",
        "fingerprints_complete",
    ):
        if certificate.get(key) is not True:
            failures.append(key)
    return failures


__all__ = [
    "PROTOCOL_VERSION",
    "build_run_manifest",
    "build_validation_certificate",
    "certificate_failure_fields",
    "compact_run_fingerprint",
    "sampled_snapshot_hash",
    "sha256_json",
]
