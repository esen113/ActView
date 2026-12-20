#!/usr/bin/env python3
"""
Replay planner-produced linear plans inside GraphAgentEnv, automatically
materialising real graph actions (with concrete node IDs) and dumping
(state, action, next_state) triples to JSONL for SFT.

The script expects a Freebase-capable deployment (GraphAgent configured with
kg_backend=freebase_sparql, gfunc connected to the graph, and planner helpers
available). It mirrors the RL rollout loop:

    1. env.reset()  -> obtain initial prompt and planner bundle
    2. convert each plan step into an executable action JSON
    3. env.step(action) to get the next prompt / observation
    4. log (state_before_action, action_json, state_after_action) to disk

Only questions whose planner produces a non-empty plan are kept.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
from decimal import Decimal, InvalidOperation
import hashlib
import json
import copy
import logging
import posixpath
import random
import re
import signal
import socket
import struct
from pathlib import Path
import os
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple
from urllib.parse import urlsplit

try:  # pragma: no cover - platform-specific
    import fcntl
except Exception:  # pragma: no cover
    fcntl = None  # type: ignore

from tot.agent.GraphAgent import GraphAgent
from tot.agent.backend_query_observer import BackendQueryObserver, QUERY_AUDIT_FIELDS, query_audit_fields
from tot.protocol.actions import action_registry
from tot.protocol.namespace import SetNamespace
from tot.protocol.results import result_contract
from tot.protocol.evidence import attest_evidence_frontier
from tot.protocol.diagnostics import build_protocol_shadow
from tot.protocol.answers import answer_contract
from tot.protocol.episodes import EpisodeOutcome, annotate_episode_record
from tot.protocol.tokens import TOKEN_CONTRACT_VERSION, token_contract
from tot.protocol.prompt_contract import ObservationPresentationPolicy
from tot.protocol.profiles import profile_registry
from tot.protocol.schema_transitions import build_schema_transition, complete_schema_transition, semantic_step_key
from tot.protocol.parity import (
    FreebaseParityAdapter,
    GrailQAParityAdapter,
    ParityContext,
    build_parity_context,
    normalize_parity_value,
    normalize_parity_values,
    parity_adapter_registry,
    parity_comparison_key,
    parity_summary,
    parity_value,
)
from tot.planner.plan_actions import (
    RetrievalPlanAdaptationError,
    adapt_plan_for_retrieval,
    plan_step_satisfaction,
    plan_step_set_references,
    remap_plan_step_references,
    retrieval_root_steps,
)
from tot.env.graph_agent_env import GraphAgentEnv, _load_dataset
from tot.prompts.graph_prompts import graph_agent_prompt
from tot.utils.profile_trace import create_profile_writer, profiled
from tot.utils.relation_alias import RelationAliasMapper, build_alias_mappers
from tot.utils.cwq_sparql import (
    normalize_cwq_sparql_for_denotation_parity,
    normalize_cwq_sparql_for_virtuoso,
    normalize_webqsp_sparql_for_denotation_parity,
)
from tot.sft.validation_certificate import (
    bind_schema_disclosure_manifest,
    bind_observation_presentation_manifest,
    build_run_manifest,
    build_validation_certificate,
    certificate_failure_fields,
    schema_disclosure_provenance,
)

TYPED_ACTION_NAMES = frozenset(
    action_registry.names_for_capability("typed_actions")
)


def _rollout_token_admission(
    records: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any,
    max_seq_len: int,
    system_text: str,
    enable_thinking: Optional[bool],
    tokenizer_identity: Mapping[str, Any],
    tokenizer_digest: str,
) -> Dict[str, Any]:
    """Apply the shared whole-QID training admission before raw output."""

    admission = token_contract.admit_training_records(
        tokenizer,
        records,
        max_seq_len=max_seq_len,
        system_text=system_text,
        enable_thinking=enable_thinking,
        skip_thoughts=False,
    )
    lengths = [int(value) for value in admission.row_lengths]
    lengths_digest = hashlib.sha256(
        json.dumps(lengths, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "schema_version": "actview_raw_episode_token_admission_v1",
        "token_contract_version": TOKEN_CONTRACT_VERSION,
        "accepted": bool(admission.accepted),
        "reason": str(admission.reason or ""),
        "record_count": len(records),
        "eligible_record_count": len(lengths),
        "row_lengths": lengths,
        "row_lengths_sha256": lengths_digest,
        "max_row_tokens": int(admission.max_row_tokens),
        "max_seq_len": int(admission.max_seq_len),
        "enable_thinking": enable_thinking,
        "system_text_sha256": hashlib.sha256(
            str(system_text or "").encode("utf-8")
        ).hexdigest(),
        "tokenizer": copy.deepcopy(dict(tokenizer_identity)),
        "tokenizer_digest": str(tokenizer_digest),
    }


def _compact_token_admission(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Attach a bounded attestation to each accepted row."""

    keys = (
        "schema_version",
        "token_contract_version",
        "accepted",
        "reason",
        "eligible_record_count",
        "row_lengths_sha256",
        "max_row_tokens",
        "max_seq_len",
        "enable_thinking",
        "system_text_sha256",
        "tokenizer_digest",
    )
    return {key: copy.deepcopy(payload.get(key)) for key in keys}


class ConstantLLM:
    """Deterministic LLM stub to satisfy GraphAgent."""

    context_unlimited = True

    def __init__(self, thought_text: str = "Thought: Following planner instructions.", *,
                 tokenizer=None, max_len: int = 128_000, max_new_tokens: int = 0, enable_thinking=None):
        self.thought_text = thought_text

        class _Enc:
            @staticmethod
            def encode(text: str) -> List[str]:
                return text.split()

            @staticmethod
            def decode(tokens: Sequence[str]) -> str:
                return " ".join(str(token) for token in tokens)

        self.enc = tokenizer if tokenizer is not None else _Enc()
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.max_new_tokens = max_new_tokens
        self.enable_thinking = enable_thinking
        if tokenizer is not None:
            self.measure_prompt_tokens = self._measure_prompt_tokens

    def _measure_prompt_tokens(self, prompt: str, *, add_generation_prompt: bool = True) -> int:
        return len(token_contract.chat_prompt_ids(
            self.tokenizer, [{"role": "user", "content": str(prompt or "")}],
            add_generation_prompt=add_generation_prompt, enable_thinking=self.enable_thinking,
        ))

    def invoke(self, prompt: str, *, expect_json: bool = False, **_: Any) -> Any:
        if expect_json:
            # For our scripted rollouts we never rely on LLM actions.
            return {"name": "Finish", "args": {"final answer": ""}}
        return self.thought_text


def build_agent(
    dataset: str,
    data_dir: Path,
    llm: Any,
    hide_plan_hints: bool = False,
    noise_profile: Optional[Dict[str, Any]] = None,
    *,
    kg_backend: str = "freebase_sparql",
    freebase_sparql_url: Optional[str] = None,
    freebase_odbc_host: Optional[str] = None,
    freebase_odbc_port: Optional[int] = None,
    wikidata_sparql_url: Optional[str] = None,
    wikidata_cache_dir: Optional[str] = None,
    kqapro_kb_path: Optional[str] = None,
    allow_duplicate_thought: bool = True,
    execution_contract: str = "online",
    relation_filter_mode: str = "off",
    stage_budget: int = 6,
    observation_presentation: Optional[ObservationPresentationPolicy] = None,
    runtime_options: Optional[Dict[str, Any]] = None,
) -> GraphAgent:
    args = SimpleNamespace()
    args.dataset = dataset
    args.path = str(data_dir)
    args.kg_backend = str(kg_backend or "freebase_sparql")
    args.observation_presentation = observation_presentation
    if freebase_sparql_url:
        args.freebase_sparql_url = str(freebase_sparql_url)
    if freebase_odbc_host:
        args.freebase_odbc_host = str(freebase_odbc_host)
    if freebase_odbc_port:
        args.freebase_odbc_port = int(freebase_odbc_port)
    if wikidata_sparql_url:
        args.wikidata_sparql_url = str(wikidata_sparql_url)
    if wikidata_cache_dir:
        args.wikidata_cache_dir = str(wikidata_cache_dir)
    if kqapro_kb_path:
        args.kqapro_kb_path = str(kqapro_kb_path)
    args.max_combo = 4048
    args.max_hops = 8
    args.temperature = 0.0
    args.eval_mode = "exact"
    args.stage_budget = max(1, int(stage_budget))
    args.reason_max = 70
    args.json_max = 80
    args.hide_plan_hints = hide_plan_hints
    args.noise_profile = noise_profile
    args.allow_duplicate_thought = bool(allow_duplicate_thought)
    contract = str(execution_contract or "online").strip().lower()
    if contract not in {"oracle_bound", "online"}:
        raise ValueError(f"Unsupported execution contract: {execution_contract}")
    # The planner remains the offline label source in both modes.  The online
    # contract prevents it from changing runtime visibility, parameters, or
    # set ownership, matching inference while retaining teacher actions.
    args.oracle_plan_runtime = contract == "oracle_bound"

    filter_mode = str(relation_filter_mode or "off").strip().lower()
    if filter_mode not in {"inherit", "on", "off"}:
        raise ValueError(f"Unsupported relation filter mode: {relation_filter_mode}")
    args.relation_filter_mode = filter_mode
    if filter_mode == "on":
        args.enable_relation_filter = True
    elif filter_mode == "off":
        args.disable_relation_filter = True

    if runtime_options is not None:
        from tot.runtime_contract import RUNTIME_ARGUMENTS
        if set(runtime_options) - set(RUNTIME_ARGUMENTS):
            raise ValueError("runtime_configuration_unknown_argument")
        for key, value in runtime_options.items():
            setattr(args, key, value)
    agent = GraphAgent(llm, args, graph_agent_prompt)
    if not hasattr(agent, "args"):
        setattr(agent, "args", args)
    agent.allow_duplicate_thought = bool(args.allow_duplicate_thought)
    return agent


def _build_llm_from_args(args: argparse.Namespace) -> Any:
    backend = str(getattr(args, "llm_backend", "openai") or "openai").strip().lower()
    if backend == "constant":
        thought = getattr(args, "constant_thought", None) or "Thought: Following planner instructions."
        return ConstantLLM(thought_text=thought)

    # Keep deterministic oracle replay independent of optional model stacks.
    # Some test and data-generation environments intentionally do not install
    # transformers; only real model backends need the factory import.
    from tot.llm_factory import get_llm

    if backend in {"hf_local", "hf_chat"} and bool(getattr(args, "merge_lora", False)) and bool(
        getattr(args, "load_in_4bit", False)
    ):
        raise ValueError("--merge_lora cannot be used with --load_in_4bit.")
    if backend == "openai":
        api_key = getattr(args, "openai_api_key", None) or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "llm_backend=openai requires --openai_api_key (or OPENAI_API_KEY env)."
            )
        os.environ["OPENAI_API_KEY"] = str(api_key)
        model = getattr(args, "llm_version", None) or "gpt-3.5-turbo"
        return get_llm("openai", api_key=api_key, model=model)
    if backend == "hf_local":
        return get_llm(
            "hf_local",
            model_path=getattr(args, "model_path", None),
            load_in_4bit=bool(getattr(args, "load_in_4bit", False)),
            lora_dir=getattr(args, "lora_dir", None),
            peft_subfolder=getattr(args, "peft_subfolder", None),
            peft_revision=getattr(args, "peft_revision", None),
            merge_lora=bool(getattr(args, "merge_lora", False)),
            save_merged_to=getattr(args, "save_merged_to", None),
        )
    if backend == "hf_chat":
        return get_llm(
            "hf_chat",
            model_path=getattr(args, "model_path", None),
            load_in_4bit=bool(getattr(args, "load_in_4bit", False)),
            lora_dir=getattr(args, "lora_dir", None),
            peft_subfolder=getattr(args, "peft_subfolder", None),
            peft_revision=getattr(args, "peft_revision", None),
            merge_lora=bool(getattr(args, "merge_lora", False)),
            save_merged_to=getattr(args, "save_merged_to", None),
        )
    raise ValueError(f"Unsupported llm backend: {backend}")


def _split_samples(samples: Sequence[Any], total: int) -> List[List[Any]]:
    items = list(samples)
    if total <= 1:
        return [items]
    n = len(items)
    base = n // total
    remainder = n % total
    shards: List[List[Any]] = []
    start = 0
    for shard_id in range(total):
        extra = 1 if shard_id < remainder else 0
        end = start + base + extra
        shards.append(items[start:end])
        start = end
    return shards


def _load_qid_allowlist(path: Optional[Path]) -> Set[str]:
    if path is None:
        return set()
    if not path.is_file():
        raise FileNotFoundError(f"Only-list not found: {path}")
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def _qid_selected(qid: Any, only_qids: Set[str]) -> bool:
    # An empty allowlist historically means no restriction, not zero samples.
    return not only_qids or str(qid) in only_qids


def _coordinator_shard_ids(*, data_dir: Path, dataset_name: str, backend: str,
                           total: int, only_qids: Set[str],
                           existing_shard_ids: Iterable[int] = ()) -> List[int]:
    """Prune empty requested scopes without changing contiguous assignment.

    Use the environment's dataset loader and the worker's partition owner.
    Do not filter before partitioning, renumber shards, or infer completion
    from resume files: existing artifact promotion/merge still owns resume.
    With no allowlist the existing launch behavior (and startup cost) remains.
    """
    if not only_qids:
        return list(range(total))
    dataset = _load_dataset(str(data_dir), dataset_name, backend=backend)
    existing = set(existing_shard_ids)
    return [index for index, samples in enumerate(_split_samples(dataset.items, total))
            if index in existing or any(_qid_selected(sample.qid, only_qids) for sample in samples)]


def _derive_shard_file(base_path: Path, shard_id: int) -> Path:
    base_path = Path(base_path)
    root, ext = os.path.splitext(base_path.name)
    if not ext:
        ext = ".jsonl"
    return base_path.with_name(f"{root}.shard{shard_id}{ext}")


def _derive_shard_artifacts(
    base_output: Path,
    base_warn: Path,
    base_text: Optional[Path],
    shard_id: int,
) -> Tuple[Path, Path, Optional[Path]]:
    shard_output = _derive_shard_file(base_output, shard_id)
    shard_warn = _derive_shard_file(base_warn, shard_id)
    shard_text = None
    if base_text is not None:
        shard_text = base_text / f"shard_{shard_id}"
    return shard_output, shard_warn, shard_text


def _derive_shard_sidecar_file(base_path: Path, shard_id: int, suffix: str) -> Path:
    base_path = Path(base_path)
    root, _ext = os.path.splitext(base_path.name)
    suffix = suffix if suffix.startswith(".") else f".{suffix}"
    return base_path.with_name(f"{root}.shard{shard_id}{suffix}")


def _strip_parallel_tokens(argv_tokens: Sequence[str]) -> List[str]:
    result: List[str] = []
    skip_next = False
    tokens = list(argv_tokens)
    for tok in tokens:
        if skip_next:
            skip_next = False
            continue
        if tok in {
            "--parallel-workers",
            "--parallel-concurrency",
            "--parallel-index",
            "--parallel-total",
        }:
            skip_next = True
            continue
        if tok.startswith(
            (
                "--parallel-workers=",
                "--parallel-concurrency=",
                "--parallel-index=",
                "--parallel-total=",
            )
        ):
            continue
        result.append(tok)
    return result


def _argv_has_flag(argv_tokens: Sequence[str], flag: str) -> bool:
    prefix = f"{flag}="
    return any(tok == flag or str(tok).startswith(prefix) for tok in argv_tokens)


def _argv_with_flag(argv_tokens: Sequence[str], flag: str) -> List[str]:
    result = list(argv_tokens)
    if not _argv_has_flag(result, flag):
        result.append(flag)
    return result


def _merge_jsonl_files(shard_paths: Sequence[Path], merged_path: Path) -> None:
    merged_path = Path(merged_path)
    tmp_path = merged_path.with_suffix(merged_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fout:
        for shard in shard_paths:
            shard = Path(shard)
            if not shard.is_file():
                continue
            with shard.open("r", encoding="utf-8") as fin:
                for line in fin:
                    fout.write(line)
    tmp_path.replace(merged_path)


def _write_jsonl_entry(handle: Optional[Any], entry: Optional[Dict[str, Any]]) -> None:
    if handle is None or not isinstance(entry, dict):
        return
    handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    handle.flush()


def _append_jsonl_path(path: Optional[Path], entry: Optional[Dict[str, Any]]) -> None:
    if path is None or not isinstance(entry, dict):
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fout:
        fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
        fout.flush()


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def _read_json_file(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def _persist_backend_query_heartbeat(path: Path, event: Mapping[str, Any]) -> None:
    """Replace one compact in-flight receipt before permitting transport.

    Reuse the QID heartbeat's atomic writer; this is not a second log stream.
    A stale/missing worker identity cannot silently audit the wrong question.
    """
    heartbeat = _read_json_file(path)
    if (not isinstance(heartbeat, dict) or heartbeat.get("status") != "running"
            or heartbeat.get("pid") != os.getpid() or not heartbeat.get("qid")):
        raise RuntimeError("backend_query_audit_missing_active_qid")
    for key in QUERY_AUDIT_FIELDS:
        heartbeat.pop(key, None)
    heartbeat.update(query_audit_fields(event))
    heartbeat["updated_wall_time"] = time.time()
    _atomic_write_json(path, heartbeat)


class _QidArtifactCommitProtocol:
    """Single owner for worker-published, per-QID artifact commit points.

    The worker is the only process that knows when every output belonging to a
    QID has been written.  It therefore flushes the complete transactional
    artifact registry and atomically replaces a candidate sidecar.  The
    coordinator may promote that candidate only after a subsequent backend
    health probe succeeds.

    Enabled profile/grouping traces are worker-local and included as closed-
    writer artifacts.  Any future unknown artifact fails closed instead of
    silently checkpointing a path that the worker is not actually writing.
    """

    SCHEMA_VERSION = "qid_artifact_commit_v1"
    CANDIDATE_PATH_ENV = "TOT_SFT_QID_COMMIT_PATH"
    PROMOTED_PATH_ENV = "TOT_SFT_QID_PROMOTED_PATH"
    LAUNCH_TOKEN_ENV = "TOT_SFT_QID_COMMIT_TOKEN"
    _SUPPORTED_ARTIFACTS = frozenset(
        {
            "trajectories",
            "warnings",
            "filter_stats",
            "rejected_trajectories",
            "expand_diagnostics",
            "profile",
            "grouping_llm_calls",
        }
    )
    _REQUIRED_ARTIFACTS = frozenset({"trajectories", "warnings"})

    @classmethod
    def artifact_paths(
        cls,
        *,
        trajectories: Path,
        warnings: Path,
        filter_stats: Optional[Path] = None,
        rejected_trajectories: Optional[Path] = None,
        expand_diagnostics: Optional[Path] = None,
        profile: Optional[Path] = None,
        grouping_llm_calls: Optional[Path] = None,
    ) -> Dict[str, Path]:
        paths: Dict[str, Path] = {
            "trajectories": Path(trajectories),
            "warnings": Path(warnings),
        }
        optional = {
            "filter_stats": filter_stats,
            "rejected_trajectories": rejected_trajectories,
            "expand_diagnostics": expand_diagnostics,
            "profile": profile,
            "grouping_llm_calls": grouping_llm_calls,
        }
        for name, path in optional.items():
            if path is not None:
                paths[name] = Path(path)
        return cls._normalize_artifact_paths(paths)

    @classmethod
    def _normalize_artifact_paths(
        cls,
        paths: Mapping[str, Path],
    ) -> Dict[str, Path]:
        names = {str(name) for name in paths}
        unsupported = names - cls._SUPPORTED_ARTIFACTS
        missing = cls._REQUIRED_ARTIFACTS - names
        if unsupported or missing:
            raise RuntimeError(
                "unsupported QID artifact registry: "
                f"unsupported={sorted(unsupported)} missing={sorted(missing)}"
            )
        normalized = {
            str(name): Path(path).resolve()
            for name, path in paths.items()
        }
        if len({str(path) for path in normalized.values()}) != len(normalized):
            raise RuntimeError("QID artifact registry contains duplicate paths")
        return dict(sorted(normalized.items()))

    def __init__(
        self,
        *,
        candidate_path: Path,
        launch_token: str,
        shard_id: int,
        artifact_paths: Mapping[str, Path],
        artifact_handles: Mapping[str, Any],
    ) -> None:
        self.candidate_path = Path(candidate_path)
        self.launch_token = str(launch_token or "").strip()
        self.shard_id = int(shard_id)
        self.worker_pid = int(os.getpid())
        self.artifact_paths = self._normalize_artifact_paths(artifact_paths)
        if not self.launch_token:
            raise RuntimeError("QID artifact commit launch token is required")
        if set(artifact_handles) != set(self.artifact_paths):
            raise RuntimeError(
                "QID artifact handle registry mismatch: "
                f"paths={sorted(self.artifact_paths)} "
                f"handles={sorted(str(name) for name in artifact_handles)}"
            )
        self.artifact_handles = dict(artifact_handles)
        for name, handle in self.artifact_handles.items():
            if handle is None:
                if name not in {"profile", "grouping_llm_calls"}:
                    raise RuntimeError(
                        f"QID artifact {name} requires an owned output handle"
                    )
                continue
            handle_path = Path(str(getattr(handle, "name", ""))).resolve()
            if handle_path != self.artifact_paths[name]:
                raise RuntimeError(
                    f"QID artifact handle path mismatch for {name}: "
                    f"handle={handle_path} expected={self.artifact_paths[name]}"
                )
        self._sequence = 0
        self._baseline_published = False

    def _flush_artifact_offsets(self) -> Dict[str, Dict[str, Any]]:
        artifacts: Dict[str, Dict[str, Any]] = {}
        for name, path in self.artifact_paths.items():
            handle = self.artifact_handles[name]
            try:
                if handle is None:
                    # Trace writers synchronously open/write/close each event,
                    # so no userspace buffer remains when qid.end is reached.
                    stat_result = path.stat()
                else:
                    handle.flush()
                    stat_result = os.fstat(handle.fileno())
                offset = int(stat_result.st_size)
            except Exception as exc:
                raise RuntimeError(
                    f"failed to stat flushed QID artifact {name}: {path}"
                ) from exc
            if offset < 0:
                raise RuntimeError(f"negative QID artifact offset for {name}: {offset}")
            artifacts[name] = {
                "path": str(path),
                "offset": offset,
                "st_dev": int(stat_result.st_dev),
                "st_ino": int(stat_result.st_ino),
            }
        return artifacts

    def _publish(
        self,
        *,
        kind: str,
        qid: Optional[str],
        status: Optional[str],
    ) -> Dict[str, Any]:
        artifacts = self._flush_artifact_offsets()
        payload: Dict[str, Any] = {
            "schema_version": self.SCHEMA_VERSION,
            "launch_token": self.launch_token,
            "worker_pid": self.worker_pid,
            "shard_id": self.shard_id,
            "sequence": int(self._sequence),
            "kind": str(kind),
            "qid": str(qid) if qid is not None else None,
            "status": str(status) if status is not None else None,
            "artifacts": artifacts,
            "published_wall_time": time.time(),
        }
        _atomic_write_json(self.candidate_path, payload)
        return payload

    def publish_baseline(self) -> Dict[str, Any]:
        if self._baseline_published:
            raise RuntimeError("QID artifact baseline was already published")
        payload = self._publish(kind="baseline", qid=None, status="baseline")
        self._baseline_published = True
        return payload

    def publish_qid(self, qid: str, *, status: str) -> Dict[str, Any]:
        if not self._baseline_published:
            raise RuntimeError("QID artifact baseline must be published first")
        normalized_qid = str(qid or "").strip()
        normalized_status = str(status or "").strip()
        if not normalized_qid or not normalized_status:
            raise RuntimeError("QID artifact commit requires qid and status")
        self._sequence += 1
        return self._publish(
            kind="qid",
            qid=normalized_qid,
            status=normalized_status,
        )

    def wait_for_baseline_promotion(
        self,
        promoted_path: Path,
        *,
        timeout_seconds: float,
    ) -> Dict[str, Any]:
        deadline = time.monotonic() + max(0.1, float(timeout_seconds))
        while time.monotonic() < deadline:
            promoted = self.read_candidate(
                promoted_path,
                expected_launch_token=self.launch_token,
                expected_worker_pid=self.worker_pid,
                expected_shard_id=self.shard_id,
                expected_artifact_paths=self.artifact_paths,
            )
            if promoted is not None:
                if (
                    str(promoted.get("kind") or "") != "baseline"
                    or int(promoted.get("sequence", -1)) != 0
                ):
                    raise RuntimeError(
                        "worker received a non-baseline initial promoted QID commit"
                    )
                return promoted
            time.sleep(0.05)
        raise RuntimeError(
            "timed out waiting for coordinator to health-promote the initial "
            f"QID artifact baseline for shard {self.shard_id}"
        )

    @classmethod
    def read_candidate(
        cls,
        candidate_path: Path,
        *,
        expected_launch_token: str,
        expected_worker_pid: int,
        expected_shard_id: int,
        expected_artifact_paths: Mapping[str, Path],
    ) -> Optional[Dict[str, Any]]:
        path = Path(candidate_path)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except Exception as exc:
            raise RuntimeError(f"invalid QID artifact candidate sidecar: {path}") from exc
        if not isinstance(payload, dict):
            raise RuntimeError(f"QID artifact candidate is not an object: {path}")

        # A prior worker's sidecar is expected during the short startup window.
        # The unguessable per-launch token also protects against PID reuse.
        if str(payload.get("launch_token") or "") != str(expected_launch_token):
            return None
        try:
            candidate_pid = int(payload.get("worker_pid"))
            candidate_shard = int(payload.get("shard_id"))
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"invalid QID artifact owner header in {path}") from exc
        if (
            candidate_pid != int(expected_worker_pid)
            or candidate_shard != int(expected_shard_id)
        ):
            return None
        if str(payload.get("schema_version") or "") != cls.SCHEMA_VERSION:
            raise RuntimeError(
                f"unsupported QID artifact commit schema in {path}: "
                f"{payload.get('schema_version')!r}"
            )
        try:
            sequence = int(payload.get("sequence"))
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"invalid QID artifact sequence in {path}") from exc
        kind = str(payload.get("kind") or "")
        if sequence < 0 or kind not in {"baseline", "qid"}:
            raise RuntimeError(
                f"invalid QID artifact commit header in {path}: "
                f"sequence={sequence} kind={kind!r}"
            )
        if kind == "baseline" and sequence != 0:
            raise RuntimeError(f"invalid baseline sequence in {path}: {sequence}")
        if kind == "qid" and (
            sequence <= 0
            or not str(payload.get("qid") or "").strip()
            or not str(payload.get("status") or "").strip()
        ):
            raise RuntimeError(f"incomplete QID commit header in {path}")

        expected = cls._normalize_artifact_paths(expected_artifact_paths)
        raw_artifacts = payload.get("artifacts")
        if not isinstance(raw_artifacts, dict) or set(raw_artifacts) != set(expected):
            raise RuntimeError(
                f"QID artifact candidate registry mismatch in {path}: "
                f"candidate={sorted(raw_artifacts) if isinstance(raw_artifacts, dict) else None} "
                f"expected={sorted(expected)}"
            )
        normalized_artifacts: Dict[str, Dict[str, Any]] = {}
        for name, expected_path in expected.items():
            raw_entry = raw_artifacts.get(name)
            if not isinstance(raw_entry, dict):
                raise RuntimeError(f"invalid QID artifact entry {name} in {path}")
            candidate_artifact_path = Path(str(raw_entry.get("path") or "")).resolve()
            try:
                offset = int(raw_entry.get("offset"))
                st_dev = int(raw_entry.get("st_dev"))
                st_ino = int(raw_entry.get("st_ino"))
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"invalid QID artifact offset for {name} in {path}"
                ) from exc
            if (
                candidate_artifact_path != expected_path
                or offset < 0
                or st_dev < 0
                or st_ino <= 0
            ):
                raise RuntimeError(
                    f"QID artifact candidate mismatch for {name} in {path}: "
                    f"path={candidate_artifact_path} expected={expected_path} "
                    f"offset={offset}"
                )
            normalized_artifacts[name] = {
                "path": str(expected_path),
                "offset": offset,
                "st_dev": st_dev,
                "st_ino": st_ino,
            }
        result = copy.deepcopy(payload)
        result["sequence"] = sequence
        result["artifacts"] = normalized_artifacts
        return result

    @staticmethod
    def backend_health_allows_promotion(health: Mapping[str, Any]) -> bool:
        return bool(
            health.get("confirmed_process_died") is False
            and health.get("pid_alive") is True
            and health.get("sql_alive") is True
            and health.get("http_alive") is True
        )

    @classmethod
    def promote_candidate(
        cls,
        candidate: Dict[str, Any],
        *,
        health: Mapping[str, Any],
        previous: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if not cls.backend_health_allows_promotion(health):
            raise RuntimeError("refusing to promote a QID commit without healthy backend")
        if previous is not None:
            previous_sequence = int(previous.get("sequence", -1))
            candidate_sequence = int(candidate.get("sequence", -1))
            if candidate_sequence < previous_sequence:
                raise RuntimeError(
                    "QID artifact commit sequence regressed: "
                    f"candidate={candidate_sequence} previous={previous_sequence}"
                )
            if candidate_sequence == previous_sequence:
                if candidate != previous:
                    raise RuntimeError(
                        "QID artifact commit changed without advancing sequence"
                    )
                return previous
            for name, entry in dict(candidate.get("artifacts") or {}).items():
                previous_entry = dict(previous.get("artifacts") or {}).get(name)
                if not isinstance(previous_entry, dict):
                    raise RuntimeError(f"promoted QID artifact disappeared: {name}")
                if int(entry["offset"]) < int(previous_entry.get("offset", -1)):
                    raise RuntimeError(
                        f"QID artifact offset regressed for {name}: "
                        f"candidate={entry['offset']} previous={previous_entry.get('offset')}"
                    )
        for name, entry in dict(candidate.get("artifacts") or {}).items():
            artifact_path = Path(str(entry["path"]))
            if not artifact_path.is_file():
                raise RuntimeError(
                    f"candidate QID artifact disappeared before promotion: {name}={artifact_path}"
                )
            stat_result = artifact_path.stat()
            current_size = int(stat_result.st_size)
            if (
                int(stat_result.st_dev) != int(entry["st_dev"])
                or int(stat_result.st_ino) != int(entry["st_ino"])
            ):
                raise RuntimeError(
                    f"candidate QID artifact identity changed before promotion: "
                    f"{name}={artifact_path}"
                )
            if current_size < int(entry["offset"]):
                raise RuntimeError(
                    f"candidate QID artifact shrank before promotion: {name} "
                    f"current={current_size} candidate={entry['offset']}"
                )
        return copy.deepcopy(candidate)

    @classmethod
    def preflight_rollback(
        cls,
        commit: Mapping[str, Any],
        *,
        expected_artifact_paths: Mapping[str, Path],
    ) -> List[Tuple[str, Path, int]]:
        expected = cls._normalize_artifact_paths(expected_artifact_paths)
        raw_artifacts = commit.get("artifacts")
        if not isinstance(raw_artifacts, dict) or set(raw_artifacts) != set(expected):
            raise RuntimeError("promoted QID artifact registry does not match rollback target")
        rollback_targets: List[Tuple[str, Path, int]] = []
        for name, expected_path in expected.items():
            entry = raw_artifacts.get(name)
            if not isinstance(entry, dict):
                raise RuntimeError(f"invalid promoted QID artifact entry: {name}")
            path = Path(str(entry.get("path") or "")).resolve()
            offset = int(entry.get("offset", -1))
            st_dev = int(entry.get("st_dev", -1))
            st_ino = int(entry.get("st_ino", -1))
            if path != expected_path or offset < 0 or not path.is_file():
                raise RuntimeError(
                    f"invalid rollback target for {name}: "
                    f"path={path} expected={expected_path} offset={offset}"
                )
            stat_result = path.stat()
            current_size = int(stat_result.st_size)
            if (
                int(stat_result.st_dev) != st_dev
                or int(stat_result.st_ino) != st_ino
            ):
                raise RuntimeError(
                    f"artifact identity changed before rollback: {name}={path}"
                )
            if current_size < offset:
                raise RuntimeError(
                    f"artifact shrank before rollback: {path} "
                    f"current={current_size} checkpoint={offset}"
                )
            rollback_targets.append((name, path, offset))

        return rollback_targets

    @staticmethod
    def apply_rollback_targets(
        rollback_targets: Sequence[Tuple[str, Path, int]],
    ) -> None:
        for _name, path, offset in rollback_targets:
            with path.open("r+b") as fout:
                fout.truncate(offset)
                fout.flush()
                os.fsync(fout.fileno())

    @classmethod
    def rollback(
        cls,
        commit: Mapping[str, Any],
        *,
        expected_artifact_paths: Mapping[str, Path],
    ) -> None:
        # Validate the complete registry before mutating any file.  This makes
        # predictable path/identity/size failures fail closed without leaving
        # a half-rolled-back shard.
        targets = cls.preflight_rollback(
            commit,
            expected_artifact_paths=expected_artifact_paths,
        )
        cls.apply_rollback_targets(targets)


def _read_virtuoso_lock_pid(lock_path: Optional[Path]) -> Optional[int]:
    if lock_path is None:
        return None
    try:
        text = Path(lock_path).read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None
    match = re.search(r"(?:^|\s)VIRT_PID\s*=\s*(\d+)(?:\s|$)", text)
    if not match:
        return None
    try:
        return int(match.group(1))
    except (TypeError, ValueError):
        return None


def _pid_is_alive(pid: Optional[int]) -> Optional[bool]:
    if pid is None or int(pid) <= 0:
        return None
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    # kill(pid, 0) also succeeds for a zombie.  A defunct Virtuoso has no
    # usable listeners and must be treated as exited by the watchdog.
    proc_stat = Path(f"/proc/{int(pid)}/stat")
    try:
        stat_text = proc_stat.read_text(encoding="utf-8", errors="ignore")
        closing_paren = stat_text.rfind(")")
        if closing_paren >= 0:
            fields_after_comm = stat_text[closing_paren + 1 :].strip().split()
            if fields_after_comm and fields_after_comm[0] == "Z":
                return False
    except OSError:
        pass
    return True


def _tcp_endpoint_is_alive(host: str, port: Optional[int], *, timeout: float = 0.5) -> Optional[bool]:
    if not str(host or "").strip() or port is None or int(port) <= 0:
        return None
    try:
        with socket.create_connection(
            (str(host).strip(), int(port)),
            timeout=max(0.05, float(timeout)),
        ):
            return True
    except OSError:
        return False


def _freebase_backend_health(
    *,
    odbc_host: str,
    odbc_port: Optional[int],
    sparql_url: str,
    lock_path: Optional[Path],
    timeout: float = 0.5,
) -> Dict[str, Any]:
    """Return process/port health without issuing a workload SPARQL query."""

    backend_pid = _read_virtuoso_lock_pid(lock_path)
    pid_alive = _pid_is_alive(backend_pid)
    sql_alive = _tcp_endpoint_is_alive(odbc_host, odbc_port, timeout=timeout)
    parsed = urlsplit(str(sparql_url or ""))
    http_port = parsed.port
    if http_port is None and parsed.scheme:
        http_port = 443 if parsed.scheme.lower() == "https" else 80
    http_alive = _tcp_endpoint_is_alive(
        parsed.hostname or "",
        http_port,
        timeout=timeout,
    )
    port_states = [state for state in (sql_alive, http_alive) if state is not None]
    all_configured_ports_dead = bool(port_states) and all(state is False for state in port_states)
    # A PID read from Virtuoso's own lock is the process identity.  Once that
    # exact PID has exited (including a zombie), transiently lingering listener
    # sockets must not veto the process-death classification.  Port state is a
    # fallback only when the lock has no usable PID; it is still required for
    # commit promotion, so a live PID with dead ports remains fail-closed as
    # partial health rather than being mislabeled as process death.
    known_pid_confirmed_dead = backend_pid is not None and pid_alive is False
    missing_pid_with_dead_ports = backend_pid is None and all_configured_ports_dead
    process_confirmed_dead = (
        known_pid_confirmed_dead or missing_pid_with_dead_ports
    )
    return {
        "backend_pid": backend_pid,
        "pid_alive": pid_alive,
        "sql_host": str(odbc_host or ""),
        "sql_port": int(odbc_port) if odbc_port is not None else None,
        "sql_alive": sql_alive,
        "http_host": parsed.hostname,
        "http_port": http_port,
        "http_alive": http_alive,
        "lock_path": str(lock_path) if lock_path is not None else None,
        "confirmed_process_died": bool(process_confirmed_dead),
    }


class QuestionTimeoutError(TimeoutError):
    def __init__(self, *, qid: str, timeout_seconds: float) -> None:
        super().__init__(f"question_timeout qid={qid} timeout_seconds={timeout_seconds:.3f}")
        self.qid = str(qid)
        self.timeout_seconds = float(timeout_seconds)


def _remaining_question_timeout(
    timeout_seconds: float,
    started_at: float,
    *,
    qid: str,
) -> float:
    timeout = float(timeout_seconds or 0.0)
    if timeout <= 0:
        return 0.0
    remaining = timeout - (time.monotonic() - float(started_at))
    if remaining <= 0:
        raise QuestionTimeoutError(qid=qid, timeout_seconds=timeout)
    return remaining


@contextlib.contextmanager
def _question_timeout_guard(
    timeout_seconds: float,
    *,
    qid: str,
) -> Iterable[None]:
    timeout = float(timeout_seconds or 0.0)
    if timeout <= 0 or not hasattr(signal, "SIGALRM") or not hasattr(signal, "setitimer"):
        yield
        return

    def _handle_timeout(_signum: int, _frame: Any) -> None:
        raise QuestionTimeoutError(qid=qid, timeout_seconds=timeout)

    try:
        previous_handler = signal.getsignal(signal.SIGALRM)
        signal.signal(signal.SIGALRM, _handle_timeout)
        signal.setitimer(signal.ITIMER_REAL, timeout)
    except ValueError:
        # signal handlers only work in the main thread; fall back to no timeout there.
        yield
        return
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous_handler)


def _load_warning_resume_state(warn_path: Optional[Path]) -> Tuple[Set[str], Set[Tuple[str, str]]]:
    if warn_path is None:
        return set(), set()
    warn_path = Path(warn_path)
    if not warn_path.is_file():
        return set(), set()
    qids: Set[str] = set()
    keys: Set[Tuple[str, str]] = set()
    with warn_path.open("r", encoding="utf-8", errors="ignore") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            qid = str(rec.get("qid") or "").strip()
            if not qid:
                continue
            qids.add(qid)
            codes = rec.get("err_codes") or []
            if not isinstance(codes, (list, tuple, set)):
                codes = [codes]
            for code in codes:
                code_s = str(code or "").strip()
                if code_s:
                    keys.add((qid, code_s))
    return qids, keys


def _remove_retryable_resume_exclusions(
    path: Optional[Path],
    *,
    retry_err_codes: Set[str],
    eligible_qids: Optional[Set[str]] = None,
    dry_run: bool = False,
) -> Set[str]:
    """Remove retryable-only exclusion records before opening a resumed shard.

    This keeps warnings/filter-stats accounting closed: a recovered concurrent
    victim must not remain both accepted and rejected in the final merge.
    """

    if path is None or not retry_err_codes:
        return set()
    path = Path(path)
    if not path.is_file():
        return set()
    kept_lines: List[str] = []
    retry_qids: Set[str] = set()
    changed = False
    with path.open("r", encoding="utf-8", errors="ignore") as fin:
        for raw_line in fin:
            line = raw_line.rstrip("\n")
            if not line.strip():
                kept_lines.append(line)
                continue
            try:
                record = json.loads(line)
            except Exception:
                kept_lines.append(line)
                continue
            if not isinstance(record, dict):
                kept_lines.append(line)
                continue
            qid = str(record.get("qid") or "").strip()
            if eligible_qids is not None and qid not in eligible_qids:
                kept_lines.append(line)
                continue
            code_key = "err_codes" if "err_codes" in record else "exclude_err_codes"
            raw_codes = record.get(code_key) or []
            if not isinstance(raw_codes, (list, tuple, set)):
                raw_codes = [raw_codes]
            codes = [str(code or "").strip() for code in raw_codes if str(code or "").strip()]
            retryable = [code for code in codes if code in retry_err_codes]
            if not retryable:
                kept_lines.append(line)
                continue
            if qid:
                retry_qids.add(qid)
            remaining = [code for code in codes if code not in retry_err_codes]
            changed = True
            if not remaining:
                continue
            record[code_key] = remaining
            if code_key == "err_codes" and isinstance(record.get("warning_steps"), list):
                record["warning_steps"] = [
                    event
                    for event in record["warning_steps"]
                    if not isinstance(event, dict)
                    or str(event.get("err_code") or "").strip() not in retry_err_codes
                ]
            if code_key == "exclude_err_codes" and str(record.get("exclude_reason") or "") in retry_err_codes:
                record["exclude_reason"] = remaining[0]
            kept_lines.append(json.dumps(record, ensure_ascii=False))
    if changed and not dry_run:
        tmp_path = path.with_name(f"{path.name}.retry.{os.getpid()}")
        with tmp_path.open("w", encoding="utf-8") as fout:
            for line in kept_lines:
                fout.write(line + "\n")
            fout.flush()
            os.fsync(fout.fileno())
        tmp_path.replace(path)
    return retry_qids


def _build_warning_entry(
    *,
    qid: str,
    question: str,
    warning_events: Sequence[Dict[str, Any]],
    seen_keys: Optional[Set[Tuple[str, str]]] = None,
) -> Optional[Dict[str, Any]]:
    if not warning_events:
        return None
    per_code: Dict[str, Dict[str, Any]] = {}
    for evt in warning_events:
        if not isinstance(evt, dict):
            continue
        code = str(evt.get("err_code") or "").strip()
        if not code:
            continue
        key = (qid, code)
        if seen_keys is not None and key in seen_keys:
            continue
        per_code.setdefault(code, {k: v for k, v in evt.items() if v is not None})
    if not per_code:
        return None
    if seen_keys is not None:
        for code in per_code:
            seen_keys.add((qid, code))
    return {
        "qid": qid,
        "question": question,
        "err_codes": sorted(per_code.keys()),
        "warning_steps": [per_code[code] for code in sorted(per_code.keys())],
    }


def _append_watchdog_exclusion_artifacts(
    *,
    warn_path: Path,
    filter_stats_path: Optional[Path],
    heartbeat: Dict[str, Any],
    err_code: str,
    shard_id: int,
    pid: Optional[int] = None,
    warning_details: Optional[Mapping[str, Any]] = None,
    stats_details: Optional[Mapping[str, Any]] = None,
) -> None:
    qid = str(heartbeat.get("qid") or "").strip()
    if not qid:
        return
    question = str(heartbeat.get("question") or "")
    event = {
        "err_code": str(err_code),
        "stage": str(heartbeat.get("stage") or "hard_watchdog"),
        "shard_id": int(shard_id),
        "worker_pid": int(pid or heartbeat.get("pid") or 0),
    }
    event.update(
        {
            str(key): value
            for key, value in (warning_details or {}).items()
            if value is not None
        }
    )
    warning_entry = _build_warning_entry(
        qid=qid,
        question=question,
        warning_events=[event],
        seen_keys=None,
    )
    _append_jsonl_path(warn_path, warning_entry)
    if filter_stats_path is not None:
        q_template = str(heartbeat.get("question_template_key") or _question_template_key(question))
        _append_jsonl_path(
            filter_stats_path,
            {
                "qid": qid,
                "question": question,
                "question_template_key": q_template,
                "question_wh_word": (q_template.split(" ", 1)[0] if q_template else ""),
                "compositionality_type": heartbeat.get("compositionality_type"),
                "status": "excluded",
                "exclude_reason": str(err_code),
                "exclude_err_codes": [str(err_code)],
                "shard_id": int(shard_id),
                "worker_pid": int(pid or heartbeat.get("pid") or 0),
                **{
                    str(key): value
                    for key, value in (stats_details or {}).items()
                    if value is not None
                },
            },
        )


def _append_hard_timeout_artifacts(
    *,
    warn_path: Path,
    filter_stats_path: Optional[Path],
    heartbeat: Dict[str, Any],
    timeout_seconds: float,
    shard_id: int,
    pid: Optional[int] = None,
) -> None:
    started_wall = heartbeat.get("started_wall_time")
    try:
        elapsed_seconds = max(0.0, time.time() - float(started_wall))
    except Exception:
        elapsed_seconds = float(timeout_seconds or 0.0)
    details = {
        "timeout_seconds": float(timeout_seconds or 0.0),
        "elapsed_seconds": round(elapsed_seconds, 3),
        **query_audit_fields(heartbeat),
    }
    _append_watchdog_exclusion_artifacts(
        warn_path=warn_path,
        filter_stats_path=filter_stats_path,
        heartbeat=heartbeat,
        err_code="question_timeout_hard",
        shard_id=shard_id,
        pid=pid,
        warning_details=details,
        stats_details={
            **details,
            "timeout_stage": str(heartbeat.get("stage") or "hard_watchdog"),
        },
    )


def _append_backend_process_died_artifacts(
    *,
    warn_path: Path,
    filter_stats_path: Optional[Path],
    heartbeat: Dict[str, Any],
    shard_id: int,
    incident_id: str,
    health: Mapping[str, Any],
    pid: Optional[int] = None,
) -> None:
    details = {
        "incident_id": str(incident_id),
        "backend_pid": health.get("backend_pid"),
        "sql_alive": health.get("sql_alive"),
        "http_alive": health.get("http_alive"),
        "attribution": "single_active_worker",
        **query_audit_fields(heartbeat),
    }
    _append_watchdog_exclusion_artifacts(
        warn_path=warn_path,
        filter_stats_path=filter_stats_path,
        heartbeat=heartbeat,
        err_code="backend_process_died",
        shard_id=shard_id,
        pid=pid,
        warning_details=details,
        stats_details={
            **details,
            "backend_failure_stage": str(
                heartbeat.get("stage") or "backend_health_watchdog"
            ),
        },
    )


def _grouping_llm_calls_level() -> str:
    raw = str(os.getenv("TOT_GROUPING_LLM_CALLS_LEVEL", "") or "").strip()
    if raw:
        return raw
    full_debug = str(os.getenv("TOT_GROUPING_DEBUG_FULL_TEXT", "1") or "").strip().lower()
    if full_debug in {"0", "false", "no", "off"}:
        return "off"
    return "trace"


def _trace_level_is_enabled(level: Optional[str]) -> bool:
    return str(level or "").strip().lower() in {"basic", "verbose", "trace"}


def _prepare_resume_output(
    output_path: Path,
    *,
    text_root: Optional[Path] = None,
) -> Tuple[Set[str], int, Optional[str]]:
    output_path = Path(output_path)
    if not output_path.is_file():
        return set(), 0, None

    completed_qids: Set[str] = set()
    kept_record_count = 0
    last_safe_offset = 0
    incomplete_qid: Optional[str] = None
    current_qid: Optional[str] = None
    current_done = False
    parse_failed = False

    with output_path.open("rb") as fin:
        while True:
            line_start = fin.tell()
            raw = fin.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                parse_failed = True
                incomplete_qid = current_qid
                break
            qid = str(rec.get("qid") or "").strip()
            rec_done = bool(rec.get("done"))
            action_json = rec.get("action_json") if isinstance(rec.get("action_json"), dict) else {}
            if str(action_json.get("name") or "").strip().lower() == "finish":
                rec_done = True
            if current_qid is None:
                current_qid = qid
                current_done = rec_done
            elif qid != current_qid:
                if current_done and current_qid:
                    completed_qids.add(current_qid)
                    last_safe_offset = line_start
                else:
                    incomplete_qid = current_qid
                current_qid = qid
                current_done = rec_done
            else:
                current_done = current_done or rec_done
            kept_record_count += 1
        eof_offset = fin.tell()

    if not parse_failed and current_qid:
        if current_done:
            completed_qids.add(current_qid)
            last_safe_offset = eof_offset
        else:
            incomplete_qid = current_qid

    file_size = output_path.stat().st_size
    if last_safe_offset < file_size:
        with output_path.open("rb+") as fout:
            fout.truncate(last_safe_offset)
        if incomplete_qid and text_root is not None:
            with contextlib.suppress(Exception):
                shutil.rmtree(Path(text_root) / _safe_qid_dirname(incomplete_qid))

    if last_safe_offset < file_size:
        kept_record_count = 0
        with output_path.open("r", encoding="utf-8") as fin:
            for line in fin:
                if line.strip():
                    kept_record_count += 1

    return completed_qids, kept_record_count, incomplete_qid


def _merge_warning_logs(shard_paths: Sequence[Path], merged_path: Path) -> None:
    merged_path = Path(merged_path)
    tmp_path = merged_path.with_suffix(merged_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fout:
        for shard in shard_paths:
            shard = Path(shard)
            if not shard.is_file():
                continue
            with shard.open("r", encoding="utf-8") as fin:
                for line in fin:
                    fout.write(line)
    tmp_path.replace(merged_path)


_RE_NUM_TOKEN = re.compile(r"\b\d+(?:[./:-]\d+)*\b")
_RE_MID_TOKEN = re.compile(r"\bm\.[a-zA-Z0-9_]+\b")
_RE_WS = re.compile(r"\s+")


def _safe_qid_dirname(qid: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(qid or "")).strip("_") or "question"


def _question_template_key(question: str, *, max_tokens: int = 24) -> str:
    q = str(question or "").strip().lower()
    if not q:
        return ""
    q = re.sub(r'"[^"]*"', "<str>", q)
    q = re.sub(r"'[^']*'", "<str>", q)
    q = _RE_MID_TOKEN.sub("<mid>", q)
    q = _RE_NUM_TOKEN.sub("<num>", q)
    q = re.sub(r"[^a-z0-9_<>\s]", " ", q)
    toks = [t for t in _RE_WS.split(q) if t]
    if not toks:
        return ""
    return " ".join(toks[:max_tokens])


def _top_counter(counter: collections.Counter, k: int = 8) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for key, val in counter.most_common(k):
        rows.append({"key": str(key), "count": int(val)})
    return rows


def _extract_plan_profile(plan_steps: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    step_kinds = collections.Counter()
    rel_counts = collections.Counter()
    rel_domain_counts = collections.Counter()
    rel_prefix2_counts = collections.Counter()
    anchor_ids: List[str] = []
    forward_hop = 0
    reverse_hop = 0

    for step in plan_steps or []:
        if not isinstance(step, dict):
            continue
        kind = str(step.get("kind") or "")
        if kind:
            step_kinds[kind] += 1
        if kind == "retrieve":
            anchor = (step.get("retrieve") or {}).get("anchor_id")
            if isinstance(anchor, str) and anchor:
                anchor_ids.append(anchor)
            continue
        if kind != "hop":
            continue
        hop = step.get("hop") or {}
        rel = str(hop.get("rel") or "")
        if rel:
            rel_counts[rel] += 1
            parts = rel.split(".")
            if parts:
                rel_domain_counts[parts[0]] += 1
            if len(parts) >= 2:
                rel_prefix2_counts[".".join(parts[:2])] += 1
        if bool(hop.get("reverse", False)):
            reverse_hop += 1
        else:
            forward_hop += 1

    hop_total = forward_hop + reverse_hop
    return {
        "plan_len": int(len(plan_steps or [])),
        "step_kind_counts": {str(k): int(v) for k, v in sorted(step_kinds.items())},
        "retrieve_count": int(step_kinds.get("retrieve", 0)),
        "retrieve_anchor_count": int(len(anchor_ids)),
        "retrieve_anchors": anchor_ids,
        "hop_total": int(hop_total),
        "forward_hop": int(forward_hop),
        "reverse_hop": int(reverse_hop),
        "hop_reverse_ratio": (float(reverse_hop / hop_total) if hop_total > 0 else 0.0),
        "unique_hop_relations": int(len(rel_counts)),
        "hop_relation_top": _top_counter(rel_counts, k=10),
        "hop_relation_domain_top": _top_counter(rel_domain_counts, k=10),
        "hop_relation_prefix2_top": _top_counter(rel_prefix2_counts, k=10),
    }


def _collect_anchor_degree_profile(
    agent: Any,
    anchor_ids: Sequence[str],
    *,
    max_anchors: int,
    high_degree_threshold: int,
) -> Dict[str, Any]:
    gfunc = getattr(agent, "gfunc", None)
    list_rel_cnt = getattr(gfunc, "list_relations_with_counts", None) if gfunc is not None else None
    if not callable(list_rel_cnt):
        return {"available": False}

    rows: List[Dict[str, Any]] = []
    for mid in list(anchor_ids or [])[: max(1, int(max_anchors))]:
        try:
            rel2cnt = list_rel_cnt(mid) or {}
        except Exception:
            rel2cnt = {}
        rel_deg = int(len(rel2cnt))
        edge_deg = 0
        top_rel = collections.Counter()
        if isinstance(rel2cnt, dict):
            for rel, cnt in rel2cnt.items():
                try:
                    c = int(cnt)
                except Exception:
                    c = 0
                edge_deg += max(0, c)
                top_rel[str(rel)] = max(0, c)
        rows.append(
            {
                "mid": str(mid),
                "relation_degree": rel_deg,
                "edge_degree": int(edge_deg),
                "high_degree_relation": bool(rel_deg >= int(high_degree_threshold)),
                "top_relations": _top_counter(top_rel, k=5),
            }
        )

    rel_vals = [int(r.get("relation_degree", 0)) for r in rows]
    edge_vals = [int(r.get("edge_degree", 0)) for r in rows]
    max_rel = max(rel_vals) if rel_vals else 0
    max_edge = max(edge_vals) if edge_vals else 0
    return {
        "available": True,
        "anchors_profiled": int(len(rows)),
        "max_relation_degree": int(max_rel),
        "max_edge_degree": int(max_edge),
        "mean_relation_degree": (float(sum(rel_vals) / len(rel_vals)) if rel_vals else 0.0),
        "mean_edge_degree": (float(sum(edge_vals) / len(edge_vals)) if edge_vals else 0.0),
        "has_high_degree_anchor": bool(max_rel >= int(high_degree_threshold)),
        "anchor_rows": rows,
    }


_FILE_LOCK_WARNED = False


@contextlib.contextmanager
def _locked_file(path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = path.open("a+", encoding="utf-8")
    global _FILE_LOCK_WARNED
    try:
        if fcntl is not None:  # pragma: no cover - depends on platform
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        elif not _FILE_LOCK_WARNED:
            logging.warning("File locking unavailable on this platform; HF upload coordination may race.")
            _FILE_LOCK_WARNED = True
        fh.seek(0)
        yield fh
    finally:
        try:
            if fcntl is not None:  # pragma: no cover
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()


def _derive_upload_state_path(base_output: Path) -> Path:
    base_output = Path(base_output)
    suffix = ".hf_state.json"
    if base_output.suffix:
        return base_output.with_suffix(base_output.suffix + suffix)
    return Path(str(base_output) + suffix)


def _derive_debug_output_path(base_output: Path, suffix: str) -> Path:
    base_output = Path(base_output)
    extra = str(suffix or "").strip()
    if not extra:
        raise ValueError("suffix must be non-empty")
    if base_output.suffix:
        return base_output.with_suffix(base_output.suffix + extra)
    return Path(str(base_output) + extra)


def _derive_rejected_output_path(base_output: Path) -> Path:
    base_output = Path(base_output)
    suffix = base_output.suffix or ".jsonl"
    stem = base_output.name[: -len(suffix)] if suffix else base_output.name
    return base_output.with_name(f"{stem}.rejected{suffix}")


def _read_progress_state(progress_path: Optional[Path]) -> Dict[str, int]:
    if not progress_path:
        return {"completed": 0, "generation": 0, "batch_size": 0, "offsets": {}}
    path = Path(progress_path)
    if not path.exists():
        return {"completed": 0, "generation": 0, "batch_size": 0, "offsets": {}}
    try:
        text = path.read_text(encoding="utf-8")
        raw = json.loads(text) if text.strip() else {}
        offsets_raw = raw.get("offsets") or {}
        offsets: Dict[str, int] = {}
        for key, value in offsets_raw.items():
            try:
                offsets[str(key)] = int(value)
            except Exception:
                continue
        return {
            "completed": int(raw.get("completed") or 0),
            "generation": int(raw.get("generation") or 0),
            "batch_size": int(raw.get("batch_size") or 0),
            "offsets": offsets,
        }
    except Exception:
        return {"completed": 0, "generation": 0, "batch_size": 0, "offsets": {}}


def _update_progress_file(
    progress_path: Path,
    batch_size: int,
    question_delta: int,
) -> Tuple[int, int]:
    if question_delta <= 0:
        state = _read_progress_state(progress_path)
        return state.get("completed", 0), state.get("generation", 0)
    with _locked_file(progress_path) as fh:
        try:
            raw = fh.read()
            state = json.loads(raw) if raw.strip() else {}
        except Exception:
            state = {}
        completed = int(state.get("completed") or 0) + question_delta
        prev_gen = int(state.get("generation") or 0)
        batch = int(state.get("batch_size") or 0) or int(batch_size)
        if batch <= 0:
            batch = 1
        new_gen = max(prev_gen, completed // batch)
        offsets = state.get("offsets") if isinstance(state.get("offsets"), dict) else {}
        new_state = {
            "completed": completed,
            "generation": new_gen,
            "batch_size": batch,
            "offsets": offsets,
        }
        fh.seek(0)
        fh.truncate()
        fh.write(json.dumps(new_state, ensure_ascii=False))
        fh.flush()
        try:
            os.fsync(fh.fileno())
        except Exception:
            pass
        return completed, new_gen


def _progress_generation(progress_path: Optional[Path]) -> int:
    state = _read_progress_state(progress_path)
    return int(state.get("generation") or 0)


def _progress_offsets(progress_path: Optional[Path]) -> Dict[str, int]:
    state = _read_progress_state(progress_path)
    offsets = state.get("offsets")
    if isinstance(offsets, dict):
        return {str(k): int(v) for k, v in offsets.items()}
    return {}


def _update_progress_offsets(progress_path: Path, offsets: Dict[str, int]) -> None:
    with _locked_file(progress_path) as fh:
        try:
            raw = fh.read()
            state = json.loads(raw) if raw.strip() else {}
        except Exception:
            state = {}
        state["offsets"] = offsets
        fh.seek(0)
        fh.truncate()
        fh.write(json.dumps(state, ensure_ascii=False))
        fh.flush()
        try:
            os.fsync(fh.fileno())
        except Exception:
            pass


def _derive_generation_chunk_path(base_output: Path, generation: int) -> Path:
    base_output = Path(base_output)
    suffix = base_output.suffix or ".jsonl"
    root = base_output.with_suffix("").name
    parent = base_output.parent
    return parent / f"{root}.gen{generation:04d}{suffix}"


def _collect_incremental_chunk(
    shard_paths: Sequence[Path],
    prior_offsets: Dict[str, int],
    chunk_path: Path,
) -> Tuple[bool, Dict[str, int]]:
    chunk_path = Path(chunk_path)
    chunk_path.parent.mkdir(parents=True, exist_ok=True)
    any_written = False
    new_offsets: Dict[str, int] = {}
    with chunk_path.open("wb") as fout:
        for shard in shard_paths:
            shard = Path(shard)
            key = str(shard)
            start = int(prior_offsets.get(key, 0))
            if not shard.exists():
                new_offsets[key] = start
                continue
            size = shard.stat().st_size
            new_offsets[key] = size
            if size <= start:
                continue
            with shard.open("rb") as fin:
                fin.seek(start)
                shutil.copyfileobj(fin, fout)
                any_written = True
    if not any_written:
        chunk_path.unlink(missing_ok=True)
    return any_written, new_offsets


class HFUploadManager:
    def __init__(
        self,
        *,
        repo_id: Optional[str],
        subdir: Optional[str],
        batch_questions: int,
        token: Optional[str],
        progress_path: Optional[Path],
        shard_label: str,
        local_output_path: Path,
        output_handle: Optional[Any],
        warn_output_path: Optional[Path] = None,
    ) -> None:
        self.enabled = bool(repo_id)
        if not self.enabled:
            self.repo_id = None
            return
        if batch_questions <= 0:
            raise ValueError("--hf-upload-batch-questions must be > 0 when --hf-upload-repo is set.")
        if progress_path is None:
            raise ValueError("progress_path is required for HF uploads.")
        self.repo_id = repo_id
        self.remote_prefix = (subdir or "").strip().strip("/")
        self.batch_questions = int(batch_questions)
        self.token = token or os.getenv("HF_TOKEN")
        self.progress_path = Path(progress_path)
        self.shard_label = shard_label or "worker"
        self.local_output_path = Path(local_output_path)
        self.output_handle = output_handle
        self.warn_output_path = Path(warn_output_path) if warn_output_path else None
        self.local_generation = 0
        self._api = None

    def _ensure_api(self):
        if self._api is None:
            try:
                from huggingface_hub import HfApi  # type: ignore
            except Exception as exc:  # pragma: no cover - requires hub
                raise RuntimeError(
                    "huggingface_hub is required for --hf-upload-repo. Install via `pip install huggingface_hub`."
                ) from exc
            self._api = HfApi()
        return self._api

    def _remote_path(self, local: Path) -> str:
        name = Path(local).name
        if self.remote_prefix:
            return posixpath.join(self.remote_prefix, name)
        return name

    def _flush_output(self) -> None:
        handle = self.output_handle
        if handle is None:
            return
        if getattr(handle, "closed", False):
            return
        try:
            handle.flush()
            os.fsync(handle.fileno())
        except Exception:
            logging.debug("Failed to fsync HF upload file handle.", exc_info=True)

    def _upload_file(self, path: Path, *, label: str, generation: int) -> None:
        path = Path(path)
        if not path.exists():
            return
        remote_path = self._remote_path(path)
        try:
            self._ensure_api().upload_file(
                repo_id=self.repo_id,
                repo_type="dataset",
                path_or_fileobj=str(path),
                path_in_repo=remote_path,
                token=self.token,
                commit_message=f"[{self.shard_label}] sync generation {generation} ({label})",
            )
            logging.info(
                "Uploaded %s to HF repo %s:%s (generation=%d)",
                path,
                self.repo_id,
                remote_path,
                generation,
            )
        except Exception as exc:  # pragma: no cover - network
            logging.error("HF upload failed for %s -> %s: %s", path, remote_path, exc)

    def _update_progress(self, question_delta: int) -> int:
        if not self.progress_path:
            return self.local_generation
        _, generation = _update_progress_file(self.progress_path, self.batch_questions, question_delta)
        return generation

    def _sync_generation(self, generation: int) -> None:
        if generation <= self.local_generation:
            return
        self.local_generation = generation
        self._flush_output()
        self._upload_file(self.local_output_path, label="records", generation=generation)

    def notify_question_finished(self, question_count: int = 1) -> None:
        if not self.enabled:
            return
        generation = self._update_progress(question_count)
        self._sync_generation(generation)

    def upload_chunk(self, path: Path, *, generation: int, label: str = "records-incremental") -> None:
        if not self.enabled:
            return
        self._upload_file(path, label=label, generation=generation)

    def finalize(self, upload_warnings: bool = False) -> None:
        if not self.enabled:
            return
        # Ensure final state is uploaded even if generation didn't advance.
        self._flush_output()
        generation = max(0, self.local_generation)
        self._upload_file(self.local_output_path, label="records-final", generation=generation)
        if upload_warnings and self.warn_output_path is not None:
            self._upload_file(self.warn_output_path, label="warnings", generation=generation)


def ensure_action_phase(env: GraphAgentEnv, thought_text: Optional[str]) -> Tuple[str, Dict[str, Any], bool]:
    obs = getattr(env, "obs", "")
    done = bool(getattr(env, "done", False))
    info = getattr(env, "info", {"phase": "action"})
    phase = info.get("phase")
    if not done and phase == "thought":
        obs, _, done, info = env.step(thought_text)
    return obs, info, done


def _canonical_action_text(action: Any) -> str:
    if not isinstance(action, dict):
        return ""
    try:
        return json.dumps(action, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except Exception:
        return str(action)


def fetch_name(gfunc: Any, node_id: str) -> str:
    node_id = str(node_id or "").strip()
    if node_id.startswith("ns:"):
        node_id = node_id[3:]
    try:
        prefix = "PREFIX fb: <http://rdf.freebase.com/ns/>\n"
        rows = gfunc._sparql_rows(
            prefix
            + f"SELECT ?n WHERE {{ fb:{node_id} fb:type.object.name ?n . "
            + "FILTER(langMatches(lang(?n), 'en')) } LIMIT 1"
        )
        if rows:
            name = rows[0][0]
            if isinstance(name, str) and name.strip():
                return name.strip()
    except Exception:
        pass
    try:
        name = gfunc.get_feature(node_id, "name")
        if isinstance(name, list):
            return name[0]
        if isinstance(name, str) and name.strip():
            return name
    except Exception:
        pass
    return node_id


class PlanRollout:
    def __init__(
        self,
        env: GraphAgentEnv,
        question: str,
        qid: str,
        answer: Any,
        sample_obj: Optional[Any] = None,
        text_output_dir: Optional[Path] = None,
        alias_view: Optional[RelationAliasMapper] = None,
        *,
        plan_bundle: Optional[Dict[str, Any]] = None,
        retrieval_queries: Optional[Mapping[str, str]] = None,
        answer_criterion: str = "exact",
    ):
        self.env = env
        self.agent = env.agent
        # Oracle chooses the offline target, but every recorded action must run
        # through the same public executor used by online inference.
        self.agent.public_sft_execution_only = True
        self.question = question
        self.qid = qid
        self.answer = answer
        self.sample_obj = sample_obj
        self.retrieval_queries = None if retrieval_queries is None else dict(retrieval_queries)
        self.answer_criterion = answer_criterion
        self.sets: Dict[str, List[str]] = {}
        self.backend_exprs: Dict[str, Dict[str, Any]] = {}
        self.uid_to_set: Dict[str, str] = {}
        self.declared_plan_sets: Set[str] = set()
        self.plan_set_to_runtime: Dict[str, str] = {}
        self.member_level_set_remap: Dict[str, str] = {}
        self.plan_goals: Dict[str, str] = {}
        self.records: List[Dict[str, Any]] = []
        self.warning_events: List[Dict[str, Any]] = []
        self.text_output_dir = text_output_dir
        self._question_dir: Optional[Path] = None
        self._question_hint = (question or "").strip().rstrip("?")
        self._value_label_cache: Dict[str, str] = {}
        self.alias_view = alias_view
        self.alias_mode = alias_view.mode if alias_view is not None else "canonical"
        # MID-valued supervision can be selected through either the CLI flag
        # propagated to agent.args or the legacy environment variable.
        env_flag = os.getenv("PLAN_RETRIEVE_USE_MID")
        self._retrieve_use_mid = bool(
            getattr(getattr(self.agent, "args", None), "plan_retrieve_use_mid", False)
            or (env_flag is not None and env_flag.lower() in {"1", "true", "yes", "on"})
        )
        # Thought 文案模式：
        #   - full (explicit legacy mode): recap + desc + expect + fallback
        #   - recap_neutral: recap + neutral (无动作/答案提示)
        #   - runtime_neutral (default): the exact fixed Thought owned by GraphAgent
        thought_mode_env = (os.getenv("PLAN_THOUGHT_MODE") or "").strip().lower()
        if thought_mode_env in {"recap+neutral", "recap-neutral", "recap_neutral", "neutral"}:
            thought_mode_env = "recap_neutral"
        self._thought_mode = thought_mode_env or "runtime_neutral"
        if self._thought_mode not in {"full", "recap_neutral", "runtime_neutral"}:
            raise ValueError(f"unsupported_plan_thought_mode:{self._thought_mode}")
        if self._thought_mode == "runtime_neutral":
            if (getattr(self.agent, "thought_mode", None) != "neutral"
                    or getattr(self.agent, "thought_include_nonce", False)
                    or getattr(self.agent, "oracle_plan_runtime", False)
                    or alias_view is not None):
                raise ValueError("runtime_neutral_requires_online_fixed_neutral_without_aliases")
        allow_duplicate_thought = bool(
            getattr(self.agent, "allow_duplicate_thought", False)
            or getattr(getattr(self.agent, "args", None), "allow_duplicate_thought", False)
        )
        # When duplicate-thought validation is enabled, we attach a nonce token so
        # recap_neutral thoughts remain unique and avoid duplicate-thought errors.
        self._include_thought_nonce = not allow_duplicate_thought
        self._plan_step_total: int = 0
        self._export_golden_transition_attestation = str(
            os.getenv("TOT_GOLDEN_TRANSITION_ATTESTATION", "0")
        ).strip().lower() in {"1", "true", "yes", "on"}
        self.sets_meta_state: Optional[Dict[str, Any]] = None
        self._history_summaries: List[str] = []
        self.expand_diag_events: List[Dict[str, Any]] = []
        self.profiler = getattr(self.agent, "_profile_writer", None)
        self._allow_empty_count_path = False
        self._teacher_answer_agg = str(
            (plan_bundle or {}).get("answer_agg") or ""
        ).strip().lower()
        self._teacher_constraint_records = copy.deepcopy((plan_bundle or {}).get("constraint_records") or [])

        # 每条逻辑样本也输出单独的 text，覆盖 Expand 等合成步骤
        self._write_record_logs()

    def _check_public_grounding(
        self,
        action: Dict[str, Any],
        *,
        phase: str = "action",
    ) -> Tuple[bool, str]:
        checker = getattr(self.agent, "check_action_grounding", None)
        if not callable(checker):
            checker = getattr(self.agent, "check_action_evidence", None)
        if not callable(checker):
            return True, ""
        return checker(action, phase=phase)

    def _last_grounding_provenance(self) -> Dict[str, Any]:
        provenance = getattr(self.agent, "_last_action_grounding", None)
        return copy.deepcopy(provenance) if isinstance(provenance, dict) else {}

    def _schema_disclosure_provenance(self) -> Dict[str, Any]:
        provenance = getattr(self.agent, "_sft_schema_disclosure_provenance", None)
        if provenance is None:
            navigator = getattr(self.agent, "_schema_navigator", None)
            if not callable(navigator):
                return {}
            provenance = schema_disclosure_provenance(
                navigator().taxonomy, getattr(self.agent, "observation_presentation", None),
                history_policy=getattr(self.agent, "history_policy", None),
                resource_reference_mode=getattr(self.agent, "resource_reference_mode", "id"),
                category_reference_mode=getattr(self.agent, "category_reference_mode", "id"),
                starting_point_policy=getattr(self.agent, "starting_point_policy", None),
            )
            self.agent._sft_schema_disclosure_provenance = provenance
        return copy.deepcopy(provenance)

    def _current_evidence_attestation(self) -> Dict[str, Any]:
        getter = getattr(self.agent, "evidence_frontier", None)
        if not callable(getter):
            raise RuntimeError("evidence_frontier_api_unavailable")
        frontier = getter(phase="action")
        self._golden_frontier = (
            frontier if getattr(self, "_export_golden_transition_attestation", False) else None
        )
        return attest_evidence_frontier(frontier)

    def _attach_golden_transition(self, meta, action, info) -> None:
        frontier = getattr(self, "_golden_frontier", None)
        if frontier is None:
            return
        agent = self.agent
        events = getattr(getattr(agent, "analytics", None), "action_events_full", ())
        runtime_evidence = copy.deepcopy(events[-1].get("runtime_evidence", {})) if events else {}
        backend = agent.kg_backend
        profile = agent.protocol_profile
        error = info.get("err_code")
        meta["golden_transition_attestation"] = {
            "schema_version": "tot.golden_transition_attestation.v1",
            "runtime_profile": {
                "dataset": agent.dataset_key,
                "planner_source": agent.planner_source,
                "kg_backend": backend,
                "action_contract": {
                    "kqapro": "kqapro_mixed_graph_typed_v1",
                    "wikidata_sparql": "wikidata_mixed_graph_typed_v1",
                }.get(backend, "freebase_graph_v1"),
                "execution_contract": "oracle_bound" if agent.oracle_plan_runtime else "online",
            },
            "executable_frontier": frontier.to_dict(),
            "execution_action": copy.deepcopy(action),
            "execution_raw_action": info.get("last_action_json"),
            "success": not bool(error),
            "error_code": error,
            "runtime_evidence": runtime_evidence,
            "protocol_shadow": build_protocol_shadow(
                action=action, frontier=frontier, profile=profile, runtime_evidence=runtime_evidence
            ),
        }

    def _profile_payload(self, **extra: Any) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"qid": self.qid}
        payload.update({k: v for k, v in extra.items() if v is not None})
        return payload

    def _profile_emit(self, event: str, *, level: str = "basic", **payload: Any) -> None:
        writer = getattr(self, "profiler", None)
        if writer is None:
            return
        try:
            writer.emit(event, level=level, **self._profile_payload(**payload))
        except Exception:
            pass

    def _set_profile_context(self, **payload: Any) -> None:
        agent = getattr(self, "agent", None)
        if agent is None:
            return
        ctx = {"qid": self.qid}
        ctx.update({k: v for k, v in payload.items() if v is not None})
        try:
            setattr(agent, "_profile_context", ctx)
        except Exception:
            pass
        try:
            setattr(agent.gfunc, "_profile_context", dict(ctx))
        except Exception:
            pass
        try:
            engine = getattr(agent, "_relation_grouping_engine", None)
            if engine is not None:
                setattr(engine, "_profile_context", dict(ctx))
                setattr(engine, "_grouping_llm_call_writer", getattr(agent, "_grouping_llm_call_writer", None))
        except Exception:
            pass

    @staticmethod
    def _looks_like_prompt_too_long(exc: Any) -> bool:
        msg = str(exc or "")
        lowered = msg.lower()
        return (
            "prompt too long" in lowered
            or "context length" in lowered
            or "maximum sequence length" in lowered
            or "token indices sequence length is longer" in lowered
            or "indexing errors" in lowered
        )

    def _prompt_budget_info(self, text: Any) -> Tuple[Optional[int], Optional[int]]:
        if not isinstance(text, str) or not text.strip():
            return None, None
        agent = getattr(self, "agent", None)
        if agent is None:
            return None, None
        enc = getattr(getattr(agent, "llm", None), "enc", None)
        llm = getattr(agent, "llm", None)
        if getattr(llm, "context_unlimited", False):
            return None, None
        measure = getattr(llm, "measure_prompt_tokens", None)
        if not callable(measure) and (enc is None or not hasattr(enc, "encode")):
            return None, None
        try:
            if hasattr(agent, "_prompt_budget_thresholds"):
                _ctx_limit, max_len, _hard_fail_chars = agent._prompt_budget_thresholds()
            else:
                max_len = int(agent._max_ctx_len()) if hasattr(agent, "_max_ctx_len") else None
        except Exception:
            max_len = None
        if not max_len or max_len <= 0:
            return None, None
        try:
            tok_cnt = (
                int(measure(text, add_generation_prompt=True))
                if callable(measure)
                else len(enc.encode(text))
            )
        except Exception:
            return None, None
        return tok_cnt, max_len

    def _collect_grouping_prompt_stats(self) -> Dict[str, Any]:
        agent = getattr(self, "agent", None)
        if agent is None:
            return {}
        try:
            st = agent._current_state_for_evidence() if hasattr(agent, "_current_state_for_evidence") else None
        except Exception:
            st = None
        try:
            phase = str(getattr(agent, "_phase", "action") or "action")
        except Exception:
            phase = "action"
        try:
            frontier = agent.evidence_frontier(phase=phase, st=st)
            mids = [
                str(mid).strip()
                for mid in frontier.entities
                if str(mid).strip()
            ]
        except Exception:
            mids = []
        if not mids or not hasattr(agent, "_visible_relation_surface_for_node"):
            return {}

        samples: List[Dict[str, Any]] = []
        max_tokens: Optional[int] = None
        max_chars: Optional[int] = None
        for mid in mids[:64]:
            try:
                surface = agent._visible_relation_surface_for_node(mid, phase=phase, st=st)
            except Exception:
                continue
            dbg = surface.get("relation_debug") if isinstance(surface, dict) else {}
            if not isinstance(dbg, dict):
                continue
            top_run_log = dbg.get("grouping_top_run_log") if isinstance(dbg.get("grouping_top_run_log"), dict) else {}
            if not isinstance(top_run_log, dict) or not top_run_log:
                continue
            prompt_tokens = top_run_log.get("prompt_tokens")
            prompt_chars = top_run_log.get("prompt_chars")
            if prompt_tokens is None and prompt_chars is None:
                continue
            rec: Dict[str, Any] = {"node_id": mid}
            if prompt_tokens is not None:
                try:
                    prompt_tokens = int(prompt_tokens)
                    rec["prompt_tokens"] = prompt_tokens
                    max_tokens = prompt_tokens if max_tokens is None else max(max_tokens, prompt_tokens)
                except Exception:
                    pass
            if prompt_chars is not None:
                try:
                    prompt_chars = int(prompt_chars)
                    rec["prompt_chars"] = prompt_chars
                    max_chars = prompt_chars if max_chars is None else max(max_chars, prompt_chars)
                except Exception:
                    pass
            if len(rec) > 1:
                samples.append(rec)

        if not samples and max_tokens is None and max_chars is None:
            return {}
        samples.sort(key=lambda rec: (int(rec.get("prompt_tokens") or -1), int(rec.get("prompt_chars") or -1)), reverse=True)
        out: Dict[str, Any] = {}
        if max_tokens is not None:
            out["grouping_prompt_tokens"] = int(max_tokens)
        if max_chars is not None:
            out["grouping_prompt_chars"] = int(max_chars)
        if samples:
            out["grouping_prompt_nodes_sample"] = [str(rec.get("node_id") or "") for rec in samples[:3] if str(rec.get("node_id") or "").strip()]
            out["grouping_prompt_samples"] = copy.deepcopy(samples[:3])
        return out

    def _collect_state_prompt_stats(self, prompt_text: Any) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if isinstance(prompt_text, str):
            lines = prompt_text.splitlines()
            out["state_prompt_chars"] = int(len(prompt_text))
            out["state_prompt_lines"] = int(len(lines))
            out["state_observation_block_count"] = int(
                sum(
                    1
                    for ln in lines
                    if ln.startswith("Observation:") or ln.startswith("Observation (compressed):")
                )
            )
            out["state_candidates_block_count"] = int(
                sum(1 for ln in lines if ln.strip().startswith("Candidates"))
            )
            out["state_candidate_node_line_count"] = int(
                sum(1 for ln in lines if re.match(r"\s*\[[^\]]+\]", ln) is not None)
            )
            out["state_contains_set_registry_all"] = bool("Set Registry (ALL)" in prompt_text)

        agent = getattr(self, "agent", None)
        if agent is None:
            return out

        entries = getattr(agent, "_obs_entries", []) or []
        if isinstance(entries, list) and entries:
            out["obs_entry_count"] = int(len(entries))
            out["obs_entry_compressed_count"] = int(
                sum(1 for e in entries if isinstance(e, dict) and bool(e.get("compressed")))
            )
            out["obs_entry_visible_count"] = int(
                sum(1 for e in entries if isinstance(e, dict) and not bool(e.get("compressed")))
            )
            shown_counts: List[int] = []
            visible_set_counts: List[int] = []
            visible_entry_chars: List[Tuple[int, int]] = []
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                shown = entry.get("shown_nodes") or {}
                visible_sets = entry.get("visible_set_ids") or []
                shown_counts.append(len(shown) if isinstance(shown, dict) else 0)
                visible_set_counts.append(len(visible_sets) if isinstance(visible_sets, (list, tuple, set)) else 0)
                if not bool(entry.get("compressed")):
                    obs_text = str(entry.get("text") or "")
                    try:
                        step_idx = int(entry.get("step_idx", -1))
                    except Exception:
                        step_idx = -1
                    visible_entry_chars.append((step_idx, len(obs_text)))
            if shown_counts:
                out["obs_shown_nodes_total"] = int(sum(shown_counts))
                out["obs_shown_nodes_max"] = int(max(shown_counts))
            if visible_set_counts:
                out["obs_visible_set_ids_total"] = int(sum(visible_set_counts))
                out["obs_visible_set_ids_max"] = int(max(visible_set_counts))
            if visible_entry_chars:
                step_idx, char_cnt = max(visible_entry_chars, key=lambda x: x[1])
                out["largest_visible_observation_step"] = int(step_idx)
                out["largest_visible_observation_chars"] = int(char_cnt)

        try:
            st = agent._current_state_for_evidence() if hasattr(agent, "_current_state_for_evidence") else None
        except Exception:
            st = None
        if isinstance(st, dict):
            sets_meta = st.get("sets_meta") or {}
            if isinstance(sets_meta, dict):
                out["state_sets_meta_count"] = int(len(sets_meta))
            if hasattr(agent, "_render_set_registry"):
                try:
                    reg_lines = agent._render_set_registry(
                        st,
                        highlight=None,
                        header="Set Registry (ALL) (ID := creator | size):",
                        compact=True,
                    )
                    if reg_lines:
                        out["set_registry_entry_count"] = int(max(0, len(reg_lines) - 1))
                        out["set_registry_chars"] = int(sum(len(str(ln)) + 1 for ln in reg_lines))
                except Exception:
                    pass
        return out

    def _dump_prompt_too_long_artifacts(
        self,
        *,
        prompt_text: Any,
        stage: str,
        step_kind: Optional[str],
        step_index: int,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        if not isinstance(prompt_text, str) or not prompt_text:
            return {}
        qdir = self._ensure_question_dir()
        if qdir is None:
            return {}
        base = qdir / f"prompt_too_long_step_{int(step_index):03d}_{stage}"
        txt_path = base.with_suffix(".txt")
        meta_path = base.with_suffix(".meta.json")
        try:
            txt_path.write_text(prompt_text, encoding="utf-8")
            meta_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
                encoding="utf-8",
            )
        except Exception:
            return {}
        return {
            "prompt_dump_path": str(txt_path),
            "prompt_dump_meta_path": str(meta_path),
        }

    def _record_prompt_too_long_warning(
        self,
        *,
        prompt_text: Any,
        stage: str,
        step_kind: Optional[str],
        step_index: int,
        tok_cnt: Optional[int] = None,
        max_len: Optional[int] = None,
        err_code: str = "prompt_too_long",
    ) -> None:
        evt: Dict[str, Any] = {
            "step_index": int(step_index),
            "phase": "action",
            "step_kind": step_kind,
            "err_code": err_code,
            "prompt_stage": stage,
        }
        if tok_cnt is not None:
            evt["state_prompt_tokens"] = int(tok_cnt)
            evt["prompt_token_count"] = int(tok_cnt)
        if max_len is not None:
            evt["state_prompt_limit_tokens"] = int(max_len)
            evt["prompt_token_limit"] = int(max_len)
        try:
            evt.update(self._collect_state_prompt_stats(prompt_text))
        except Exception:
            pass
        try:
            evt.update(self._collect_grouping_prompt_stats())
        except Exception:
            pass
        evt.update(self._truncate_for_warning(prompt_text))
        try:
            evt.update(
                self._dump_prompt_too_long_artifacts(
                    prompt_text=prompt_text,
                    stage=stage,
                    step_kind=step_kind,
                    step_index=step_index,
                    payload=evt,
                )
            )
        except Exception:
            pass
        self.warning_events.append(evt)

    def _should_skip_for_prompt_size(
        self,
        *,
        prompt_text: Any,
        stage: str,
        step_kind: Optional[str],
        step_index: int,
    ) -> bool:
        tok_cnt, max_len = self._prompt_budget_info(prompt_text)
        if tok_cnt is None or max_len is None:
            return False
        if tok_cnt <= max_len:
            return False
        self._record_prompt_too_long_warning(
            prompt_text=prompt_text,
            stage=stage,
            step_kind=step_kind,
            step_index=step_index,
            tok_cnt=tok_cnt,
            max_len=max_len,
            err_code="prompt_too_long:precheck",
        )
        return True

    def _truncate_for_warning(self, text: Any) -> Dict[str, Any]:
        if not isinstance(text, str):
            return {"state_tail": text, "state_len": None}
        max_chars = int(os.getenv("TOT_SFT_WARNING_STATE_MAX_CHARS", "6000"))
        if max_chars <= 0 or len(text) <= max_chars:
            return {"state_tail": text, "state_len": len(text)}
        return {"state_tail": text[-max_chars:], "state_len": len(text)}

    def _collect_evidence_debug(
        self,
        action: Dict[str, Any],
        *,
        phase: str,
        state_prompt: Optional[str],
    ) -> Dict[str, Any]:
        """Collect extra context for evidence-check failures (for manual debugging)."""
        agent = getattr(self, "agent", None)
        if agent is None:
            return {}

        rel_sample_n = int(os.getenv("TOT_SFT_WARNING_REL_SAMPLE_N", "50"))
        feat_sample_n = int(os.getenv("TOT_SFT_WARNING_FEAT_SAMPLE_N", "50"))
        set_ids_sample_n = int(os.getenv("TOT_SFT_WARNING_SETID_SAMPLE_N", "200"))

        # Snapshot compression/pinning status
        obs_entries = getattr(agent, "_obs_entries", []) or []
        compressed_steps: List[int] = []
        compressed_ids: Dict[int, Any] = {}
        for e in obs_entries:
            if not isinstance(e, dict):
                continue
            if not e.get("compressed"):
                continue
            step_idx = e.get("step_idx")
            if isinstance(step_idx, int):
                compressed_steps.append(step_idx)
                cid = e.get("compressed_id")
                if cid is not None:
                    compressed_ids[step_idx] = cid
        compressed_steps = sorted(set(compressed_steps))

        pinned_steps = sorted(int(k) for k in (getattr(agent, "_pinned_steps", {}) or {}).keys() if isinstance(k, int))

        # Compute evidence visible in the current prompt, plus a superset that also includes compressed steps
        # (to check if the evidence exists but is merely hidden by compression).
        try:
            visible = agent.evidence_frontier(
                phase=phase
            ).to_legacy_visible_evidence()
        except Exception:
            visible = {}

        def _union_entries(include_compressed: bool) -> Dict[str, Any]:
            visible_mids: Set[str] = set()
            rels_by_mid: Dict[str, Set[str]] = collections.defaultdict(set)
            feat_keys_by_mid: Dict[str, Set[str]] = collections.defaultdict(set)
            visible_set_ids: Set[str] = set()
            for entry in obs_entries:
                if not isinstance(entry, dict):
                    continue
                if (not include_compressed) and bool(entry.get("compressed")):
                    continue
                for sid in entry.get("visible_set_ids") or []:
                    if sid:
                        visible_set_ids.add(str(sid))
                shown = entry.get("shown_nodes") or {}
                if not isinstance(shown, dict):
                    continue
                for mid, rec in shown.items():
                    mid_str = str(mid)
                    if not mid_str:
                        continue
                    visible_mids.add(mid_str)
                    if isinstance(rec, dict):
                        for rel in rec.get("rels") or []:
                            if rel:
                                rels_by_mid[mid_str].add(str(rel))
                        for k in rec.get("feat_keys") or []:
                            if k:
                                feat_keys_by_mid[mid_str].add(str(k))
            # Tail registry set IDs are outside Observation blocks (never compressed); include it in both modes.
            try:
                st_eff = agent._current_state_for_evidence()
                if getattr(agent, "set_registry_all_in_prompt", False) and phase == "action":
                    visible_set_ids.update(agent._collect_registry_set_ids(st_eff, highlight=None))
            except Exception:
                pass
            return {
                "mids": visible_mids,
                "rels_by_mid": rels_by_mid,
                "feat_keys_by_mid": feat_keys_by_mid,
                "set_ids": visible_set_ids,
            }

        all_ev = _union_entries(include_compressed=True)

        visible_set_ids = sorted(list((visible.get("visible_set_ids") or set())))[:set_ids_sample_n]
        action_name = str(action.get("name") or "").strip()
        args = action.get("args") or {}
        if not isinstance(args, dict):
            args = {}

        latest_node_debug: Dict[str, Dict[str, Any]] = {}
        for entry in obs_entries:
            if not isinstance(entry, dict) or bool(entry.get("compressed")):
                continue
            shown = entry.get("shown_nodes") or {}
            if not isinstance(shown, dict):
                continue
            for mid, rec in shown.items():
                if not isinstance(rec, dict):
                    continue
                dbg = rec.get("relation_debug")
                if isinstance(dbg, dict):
                    latest_node_debug[str(mid)] = copy.deepcopy(dbg)

        raw_nodes = []
        grouped_nodes = []
        for mid, dbg in latest_node_debug.items():
            item = {
                "node_id": mid,
                "surface_decision": dbg.get("surface_decision"),
                "surface_reason": dbg.get("surface_reason"),
                "raw_relation_count": dbg.get("raw_relation_count"),
                "filtered_relation_count": dbg.get("filtered_relation_count"),
                "union_relation_count": dbg.get("union_relation_count"),
                "grouping_reason": dbg.get("grouping_reason"),
                "grouping_run_log_count": dbg.get("grouping_run_log_count"),
                "grouping_run_log_paths_sample": copy.deepcopy(dbg.get("grouping_run_log_paths_sample") or []),
                "grouping_failed_run_paths": copy.deepcopy(dbg.get("grouping_failed_run_paths") or []),
                "grouping_failed_run_logs": copy.deepcopy(dbg.get("grouping_failed_run_logs") or {}),
                "grouping_top_run_log": copy.deepcopy(dbg.get("grouping_top_run_log") or {}),
                "grouping_recursive_parent_count": dbg.get("grouped_recursive_parent_count"),
                "grouping_large_unsplit_top_category_ids": dbg.get("grouped_large_unsplit_top_category_ids"),
                "grouping_fallback_reason": dbg.get("grouped_fallback_reason") or dbg.get("grouping_reason"),
            }
            if str(dbg.get("surface_decision") or "") == "relation_groups":
                grouped_nodes.append(item)
            else:
                raw_nodes.append(item)
        raw_nodes.sort(key=lambda x: (int(x.get("filtered_relation_count") or 0), int(x.get("raw_relation_count") or 0)), reverse=True)
        grouped_nodes.sort(key=lambda x: (int(x.get("filtered_relation_count") or 0), int(x.get("raw_relation_count") or 0)), reverse=True)

        summary: Dict[str, Any] = {
            "action_name": action_name,
            "visible_set_ids_sample": visible_set_ids,
            "visible_set_ids_count": len(visible.get("visible_set_ids") or []),
            "visible_mids_count": len(visible.get("visible_mids") or []),
            "compressed_steps": compressed_steps,
            "pinned_steps": pinned_steps,
            "relation_surface_counts": {
                "raw_relations_nodes": len(raw_nodes),
                "grouped_nodes": len(grouped_nodes),
            },
            "raw_relation_surface_sample": raw_nodes[:10],
            "grouped_relation_surface_sample": grouped_nodes[:10],
        }

        # Hop debug: show src mids + relation visibility.
        if action_name in {"Hop", "ForwardHop", "ReverseHop"}:
            rel = str(args.get("rel") or "").strip()
            src = args.get("src") or []
            if not isinstance(src, (list, tuple)):
                src = [src]
            src_ids = [agent._normalize_mid(str(s)) for s in src if s]
            per_src = {}
            for mid in src_ids[:20]:
                vis_rels = sorted(list((visible.get("visible_rels_by_mid") or {}).get(mid) or []))
                all_rels = sorted(list((all_ev.get("rels_by_mid") or {}).get(mid) or []))
                per_src[mid] = {
                    "mid_visible": mid in (visible.get("visible_mids") or set()),
                    "mid_in_all": mid in (all_ev.get("mids") or set()),
                    "rel_in_visible": bool(rel and rel in (visible.get("visible_rels_by_mid") or {}).get(mid, set())),
                    "rel_in_all": bool(rel and rel in (all_ev.get("rels_by_mid") or {}).get(mid, set())),
                    "visible_rel_count": len(vis_rels),
                    "visible_rels_sample": vis_rels[:rel_sample_n],
                    "all_rel_count": len(all_rels),
                }
            summary["hop"] = {"rel": rel, "src": src_ids, "per_src": per_src}

        # Set-op debug: show from_set / attr visibility vs member feature keys.
        if action_name in {"Filter", "OrderBy", "TopK", "Union", "Intersect", "Diff"}:
            setop_args = {k: args.get(k) for k in ("from_set", "attr", "op", "value", "dir", "k", "sets") if k in args}
            setop_dbg: Dict[str, Any] = {"args": setop_args}

            st_eff = {}
            try:
                st_eff = agent._current_state_for_evidence() or {}
            except Exception:
                st_eff = {}

            def _compact_backend_debug(debug: Any) -> Dict[str, Any]:
                helper = getattr(agent, "_compact_backend_debug", None)
                if callable(helper):
                    try:
                        return helper(debug)
                    except Exception:
                        pass
                if not isinstance(debug, dict):
                    return {}
                out: Dict[str, Any] = {}
                for k, v in debug.items():
                    if k == "query" and isinstance(v, str):
                        out["query_len"] = len(v)
                        out["query_head"] = v[:600]
                        out["query_tail"] = v[-600:] if len(v) > 600 else v
                    elif isinstance(v, (str, int, float, bool)) or v is None:
                        out[k] = v
                    else:
                        out[k] = str(v)[:500]
                return out

            def _compact_backend_expr(expr: Any) -> Dict[str, Any]:
                helper = getattr(agent, "_compact_backend_expr", None)
                if callable(helper):
                    try:
                        return helper(expr)
                    except Exception:
                        pass
                if not isinstance(expr, dict):
                    return {}
                out = {"op": str(expr.get("op") or "")}
                for k in ("rel", "reverse", "k", "attr", "filter_op", "dir"):
                    if k in expr:
                        out[k] = copy.deepcopy(expr.get(k))
                return out

            def _compact_set_meta(set_id: Any) -> Dict[str, Any]:
                meta = (st_eff.get("sets_meta") or {}).get(str(set_id)) or {}
                if not isinstance(meta, dict):
                    return {"set": str(set_id), "present": False}
                members_any = meta.get("members")
                if members_any is None:
                    members_any = (meta.get("actual") or {}).get("members")
                members_count = len(members_any) if isinstance(members_any, (list, tuple, set)) else 0
                expr = meta.get("backend_expr")
                item: Dict[str, Any] = {
                    "set": str(set_id),
                    "present": True,
                    "op": meta.get("op"),
                    "size": meta.get("size"),
                    "members_count": members_count,
                    "members_limited": bool(meta.get("members_limited")),
                    "has_backend_expr": isinstance(expr, dict),
                }
                if isinstance(expr, dict):
                    item["backend_expr"] = _compact_backend_expr(expr)
                if isinstance(meta.get("backend_expr_exec"), dict):
                    item["backend_expr_exec"] = copy.deepcopy(meta.get("backend_expr_exec"))
                if isinstance(meta.get("backend_expr_debug"), dict):
                    item["backend_expr_debug"] = _compact_backend_debug(meta.get("backend_expr_debug"))
                return item

            disp_from = str(args.get("from_set") or "").strip()
            disp_from_eff = disp_from
            if disp_from and getattr(agent, "set_id_remap", False) and disp_from_eff not in (visible.get("visible_set_ids") or set()):
                try:
                    cand = agent._to_display_set_id(st_eff, disp_from_eff)
                    if isinstance(cand, str) and cand and cand not in {"<unassigned>", "?"}:
                        disp_from_eff = cand
                except Exception:
                    pass

            setop_dbg["from_set_display"] = disp_from_eff
            setop_dbg["from_set_visible"] = bool(disp_from_eff and disp_from_eff in (visible.get("visible_set_ids") or set()))
            setop_dbg["from_set_in_all_registry"] = bool(disp_from_eff and disp_from_eff in (all_ev.get("set_ids") or set()))
            internal_from_for_meta = disp_from_eff
            if disp_from_eff and getattr(agent, "set_id_remap", False):
                try:
                    internal_from_for_meta = agent._to_internal_set_id(st_eff, disp_from_eff)
                except Exception:
                    internal_from_for_meta = disp_from_eff
            if internal_from_for_meta:
                setop_dbg["from_set_internal"] = str(internal_from_for_meta)
                setop_dbg["from_set_meta"] = _compact_set_meta(internal_from_for_meta)
            try:
                probe_dbg = getattr(agent, "_last_deferred_setop_probe_debug", None) or st_eff.get("__last_deferred_setop_probe__")
            except Exception:
                probe_dbg = None
            if isinstance(probe_dbg, dict):
                setop_dbg["deferred_probe"] = copy.deepcopy(probe_dbg)
            raw_sets = args.get("sets")
            if isinstance(raw_sets, (list, tuple)):
                input_meta = []
                for set_id in raw_sets[:10]:
                    internal_set = str(set_id)
                    if getattr(agent, "set_id_remap", False):
                        try:
                            internal_set = agent._to_internal_set_id(st_eff, str(set_id))
                        except Exception:
                            internal_set = str(set_id)
                    input_meta.append(_compact_set_meta(internal_set))
                setop_dbg["input_set_meta"] = input_meta

            # For Filter/OrderBy, also check whether the attr key is visible on any member in the set.
            if action_name in {"Filter", "OrderBy"} and disp_from_eff:
                attr_raw = str(args.get("attr") or "").strip()
                attr_clean = getattr(agent, "_clean_key", lambda s: str(s).strip().lower())(attr_raw)
                setop_dbg["attr_raw"] = attr_raw
                setop_dbg["attr_clean"] = attr_clean

                if attr_clean in {"id", "mid", "node_id"}:
                    setop_dbg["attr_whitelisted"] = True
                else:
                    internal_from = disp_from_eff
                    if getattr(agent, "set_id_remap", False):
                        try:
                            internal_from = agent._to_internal_set_id(st_eff, disp_from_eff)
                        except Exception:
                            internal_from = disp_from_eff
                    members: List[str] = []
                    try:
                        members_any = agent._members_of_set(st_eff.get("sets_meta") or {}, str(internal_from))
                        members = agent._normalize_members(members_any)
                    except Exception:
                        members = []
                    visible_member_ids = [m for m in members if m in (visible.get("visible_mids") or set())]
                    all_member_ids = [m for m in members if m in (all_ev.get("mids") or set())]
                    setop_dbg["members_count"] = len(members)
                    setop_dbg["visible_members_count"] = len(visible_member_ids)
                    setop_dbg["all_members_count"] = len(all_member_ids)
                    setop_dbg["visible_members_sample"] = visible_member_ids[:20]

                    if attr_clean == "overlap":
                        value = args.get("value")
                        if isinstance(value, (list, tuple)) and len(value) == 4:
                            start_pred = str(value[0] or "").strip()
                            end_pred = str(value[1] or "").strip()
                            start_clean = getattr(agent, "_clean_key", lambda s: str(s).strip().lower())(start_pred)
                            end_clean = getattr(agent, "_clean_key", lambda s: str(s).strip().lower())(end_pred)
                            setop_dbg["overlap_start_pred"] = start_pred
                            setop_dbg["overlap_end_pred"] = end_pred
                            setop_dbg["overlap_start_pred_visible_any"] = any(
                                (start_pred in ((visible.get("visible_feat_keys_by_mid") or {}).get(m) or set()))
                                or (start_clean in ((visible.get("visible_feat_keys_by_mid") or {}).get(m) or set()))
                                for m in visible_member_ids
                            )
                            setop_dbg["overlap_end_pred_visible_any"] = any(
                                (end_pred in ((visible.get("visible_feat_keys_by_mid") or {}).get(m) or set()))
                                or (end_clean in ((visible.get("visible_feat_keys_by_mid") or {}).get(m) or set()))
                                for m in visible_member_ids
                            )
                            setop_dbg["overlap_start_pred_in_all_any"] = any(
                                (start_pred in ((all_ev.get("feat_keys_by_mid") or {}).get(m) or set()))
                                or (start_clean in ((all_ev.get("feat_keys_by_mid") or {}).get(m) or set()))
                                for m in all_member_ids
                            )
                            setop_dbg["overlap_end_pred_in_all_any"] = any(
                                (end_pred in ((all_ev.get("feat_keys_by_mid") or {}).get(m) or set()))
                                or (end_clean in ((all_ev.get("feat_keys_by_mid") or {}).get(m) or set()))
                                for m in all_member_ids
                            )
                    else:
                        setop_dbg["attr_visible_any_member"] = any(
                            (attr_raw in ((visible.get("visible_feat_keys_by_mid") or {}).get(m) or set()))
                            or (attr_clean in ((visible.get("visible_feat_keys_by_mid") or {}).get(m) or set()))
                            for m in visible_member_ids
                        )
                        setop_dbg["attr_in_all_any_member"] = any(
                            (attr_raw in ((all_ev.get("feat_keys_by_mid") or {}).get(m) or set()))
                            or (attr_clean in ((all_ev.get("feat_keys_by_mid") or {}).get(m) or set()))
                            for m in all_member_ids
                        )
                        # Show a couple of member feature-key samples for inspection.
                        member_feat_samples: Dict[str, Any] = {}
                        for m in visible_member_ids[:5]:
                            keys = sorted(list(((visible.get("visible_feat_keys_by_mid") or {}).get(m) or set())))
                            member_feat_samples[m] = {"feat_keys_sample": keys[:feat_sample_n], "feat_keys_count": len(keys)}
                        setop_dbg["visible_member_feat_keys_sample"] = member_feat_samples

            summary["setop"] = setop_dbg

        out: Dict[str, Any] = {
            "gt_action_json": action,
            "compressed_steps": compressed_steps,
            "compressed_ids": compressed_ids,
            "pinned_steps": pinned_steps,
            "visible_summary": summary,
        }
        out.update(self._truncate_for_warning(state_prompt))
        return out

    @staticmethod
    def _action_relation_key(action: Dict[str, Any]) -> str:
        if not isinstance(action, dict):
            return ""
        name = str(action.get("name") or "")
        args = action.get("args") or {}
        if not isinstance(args, dict):
            return ""
        rel = str(args.get("rel") or "").strip()
        if rel:
            return rel
        keys = action_registry.schema_keys(name, args)
        return str(keys[0]) if keys else ""

    def _visible_relation_surface_for_node(self, node_id: str) -> Dict[str, Any]:
        node = str(node_id or "").strip()
        getter = getattr(self.agent, "_visible_relation_surface_for_node", None)
        if not node or not callable(getter):
            return {}
        try:
            surface = getter(node, phase="action")
        except Exception:
            return {}
        return copy.deepcopy(surface) if isinstance(surface, dict) else {}

    def _expand_frontier_snapshot(
        self,
        node_ids: Sequence[str],
        set_ids: Optional[Sequence[str]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        snap: Dict[str, Dict[str, Any]] = {}
        seen: Set[str] = set()
        for node_id in node_ids or []:
            node = str(node_id or "").strip()
            if not node or node in seen:
                continue
            seen.add(node)
            surface = self._visible_relation_surface_for_node(node)
            snap[node] = {
                "surface": str(surface.get("surface") or "").strip(),
                "visible_category_ids": [str(cid) for cid in (surface.get("visible_category_ids") or []) if str(cid).strip()],
                "expanded_leaf_category_ids": [str(cid) for cid in (surface.get("expanded_leaf_category_ids") or []) if str(cid).strip()],
                "visible_rels": sorted({str(rel).strip() for rel in (surface.get("visible_rels") or []) if str(rel).strip()}),
            }
        state = getattr(getattr(self.agent, "_current", None), "state", None) or {}
        set_surface_getter = getattr(
            self.agent,
            "_visible_relation_surface_for_set",
            None,
        )
        for set_id in set_ids or []:
            set_ref = str(set_id or "").strip()
            if not set_ref or f"set:{set_ref}" in snap:
                continue
            internal = set_ref
            if getattr(self.agent, "set_id_remap", False) and isinstance(state, dict):
                try:
                    internal = self.agent._to_internal_set_id(state, set_ref) or set_ref
                except Exception:
                    internal = set_ref
            surface: Dict[str, Any] = {}
            if callable(set_surface_getter):
                try:
                    value = set_surface_getter(
                        str(internal),
                        phase="action",
                        st=state,
                    )
                    if isinstance(value, dict):
                        surface = value
                except Exception:
                    surface = {}
            snap[f"set:{set_ref}"] = {
                "surface": str(surface.get("surface") or "").strip(),
                "visible_category_ids": [str(cid) for cid in (surface.get("visible_category_ids") or []) if str(cid).strip()],
                "expanded_leaf_category_ids": [
                    str(cid)
                    for cid in (
                        surface.get("expanded_leaf_category_ids")
                        or surface.get("expanded_category_ids")
                        or []
                    )
                    if str(cid).strip()
                ],
                "visible_rels": sorted({str(rel).strip() for rel in (surface.get("visible_rels") or []) if str(rel).strip()}),
                "visible_catalog_entry_ids": sorted(
                    {
                        str(public_id).strip()
                        for public_id in (
                            (
                                surface.get("catalog_navigation")
                                if isinstance(
                                    surface.get("catalog_navigation"), Mapping
                                )
                                else {}
                            ).get("visible_entry_ids")
                            or []
                        )
                        if str(public_id).strip()
                    }
                ),
            }
        return snap

    @staticmethod
    def _expand_frontier_signature(snapshot: Dict[str, Dict[str, Any]]) -> Tuple[Any, ...]:
        items: List[Tuple[Any, ...]] = []
        for node_id in sorted(str(nid) for nid in (snapshot or {}).keys() if str(nid).strip()):
            rec = snapshot.get(node_id) or {}
            items.append(
                (
                    node_id,
                    str(rec.get("surface") or "").strip(),
                    tuple(str(cid) for cid in (rec.get("visible_category_ids") or []) if str(cid).strip()),
                    tuple(str(cid) for cid in (rec.get("expanded_leaf_category_ids") or []) if str(cid).strip()),
                    tuple(str(rel) for rel in (rec.get("visible_rels") or []) if str(rel).strip()),
                    tuple(
                        str(public_id)
                        for public_id in (
                            rec.get("visible_catalog_entry_ids") or []
                        )
                        if str(public_id).strip()
                    ),
                )
            )
        return tuple(items)

    def _is_kqapro_zero_count_plan(self, plan_steps: Sequence[Dict[str, Any]]) -> bool:
        if str(getattr(self.agent, "kg_backend", "") or "").strip().lower() != "kqapro":
            return False
        raw_answers = self.answer if isinstance(self.answer, (list, tuple, set)) else [self.answer]
        answer_is_zero = any(
            re.fullmatch(r"[-+]?0+(?:\.0+)?", str(value or "").strip())
            for value in raw_answers
        )
        if not answer_is_zero:
            return False
        for step in plan_steps or []:
            if not isinstance(step, dict):
                continue
            kind = str(step.get("kind") or "").strip().lower()
            config = step.get(kind) if isinstance(step.get(kind), dict) else {}
            operation = str((config or {}).get("op") or "").strip().lower()
            if kind == "count" or (kind == "aggregate" and operation == "count"):
                return True
        return False

    @profiled("sft.rollout", writer_attr="profiler")
    def run(self, plan_steps: List[Dict[str, Any]], *,
            initial_root_bindings: Optional[Mapping[str, str]] = None) -> None:
        """单轨 rollout：直接驱动带噪声的 GraphAgent，记录展示层轨迹。"""

        plan_steps = adapt_plan_for_retrieval(
            plan_steps, getattr(self, "_teacher_constraint_records", ()),
            starting_point_policy=getattr(getattr(self.agent, "starting_point_policy", None),
                                          "name", "provided_roots_v1"))

        # 记录总的 planner step 数，写进每条 SFT record
        self._plan_step_total = len(plan_steps or [])
        self._allow_empty_count_path = self._is_kqapro_zero_count_plan(plan_steps)

        # 和原实现一致：写一份 plan.json，便于 debug
        qdir = self._ensure_question_dir()
        if qdir is not None:
            plan_path = qdir / 'plan.json'
            try:
                plan_path.write_text(
                    json.dumps(plan_steps, ensure_ascii=False, indent=2),
                    encoding='utf-8',
                )
            except Exception:
                logging.debug('failed to write plan metadata for %s', self.qid)
        self._profile_emit(
            "rollout.start",
            level="basic",
            plan_step_total=len(plan_steps or []),
        )
        self._set_profile_context(phase="rollout", logical_step_index=-1)

        # 同步一次 sets meta / uid_to_set / plan_goals，保持行为和老版本一致
        self._sync_sets_from_agent()
        self.uid_to_set.clear()
        self.declared_plan_sets = {
            str(step.get("produces") or "").strip()
            for step in (plan_steps or [])
            if isinstance(step, dict) and str(step.get("produces") or "").strip()
        }
        # A rollout can be reconstructed by validation/replay code without
        # calling __init__.  Recreate run-scoped namespace maps here so every
        # entry path starts from the same empty binding state.
        self.plan_set_to_runtime = {}
        self.member_level_set_remap = {}
        self.plan_goals.clear()
        for step in plan_steps or []:
            uid = step.get('uid')
            produces = step.get('produces')
            if uid is None or not str(uid).strip() or produces is None:
                continue
            uid_str = str(uid)
            prod_str = str(produces)
            if not uid_str:
                continue
            self.uid_to_set[uid_str] = prod_str
            goal = self._infer_plan_goal(step)
            if goal:
                self.plan_goals[prod_str] = goal
            if uid_str.startswith(('s', 'S')) and uid_str[1:].isdigit():
                canonical = 'S' + uid_str[1:]
                self.uid_to_set.setdefault(canonical, prod_str)
                self.uid_to_set.setdefault(uid_str.lower(), prod_str)
                self.uid_to_set.setdefault(uid_str.upper(), prod_str)
            self.uid_to_set.setdefault(f'ret:{uid_str}', prod_str)

        # External inputs replace root denotations, not the downstream plan.
        # Only real, immutable entity-set handles may enter this namespace.
        root_bindings = dict(initial_root_bindings or {})
        root_outputs = {str(step.get("produces") or "") for _, step in retrieval_root_steps(plan_steps or [])}
        if not set(root_bindings) <= root_outputs:
            raise ValueError("initial_root_binding_not_a_root")
        state = getattr(getattr(self.agent, "_current", None), "state", None) or {}
        for output, handle in root_bindings.items():
            internal = self.agent._resolve_set_ref_internal(state, str(handle)) or str(handle)
            meta = (state.get("sets_meta") or {}).get(internal) or {}
            if (result_contract.kind_for_set_meta(meta) != "entity_set"
                    or not isinstance(meta.get("backend_expr"), Mapping)):
                raise ValueError("initial_root_binding_requires_exact_entity_set")
            self._bind_plan_output_to_runtime(output, {"set": internal})
            if output not in self.plan_set_to_runtime:
                raise ValueError("initial_root_binding_unavailable")

        # 清空历史摘要，用新的轨迹重新积累
        self._history_summaries.clear()
        member_level_set_remap = getattr(self, "member_level_set_remap", None)
        if not isinstance(member_level_set_remap, dict):
            self.member_level_set_remap = {}
        else:
            member_level_set_remap.clear()

        # 预先规划噪声链，供 thought 噪声文案使用
        noise_mgr = getattr(self.agent, "noise_mgr", None)
        noise_for_step: Dict[int, Tuple[Any, int]] = {}
        if noise_mgr is not None and getattr(noise_mgr, "enabled", False):
            try:
                fake_records = [
                    SimpleNamespace(step_no=i, plan_step=step)
                    for i, step in enumerate(plan_steps)
                ]
                specs = noise_mgr.plan_noise_chains(fake_records) or []
                for spec in specs:
                    start = int(getattr(spec, "start_step", 0))
                    length = int(getattr(spec, "length", 0))
                    for offset in range(length):
                        noise_for_step[start + offset] = (spec, offset)
            except Exception:
                noise_for_step = {}

        # 单轨：直接驱动带噪声的 GraphAgent，实时记录 THOUGHT/ACTION/OBS（显示层）。
        obs = getattr(self.env, "obs", f"Question: {self.question}")
        info = getattr(self.env, "info", {"phase": "action"})
        done = bool(getattr(self.env, "done", False))
        logical_idx = 0
        last_display_obs: Optional[str] = obs
        last_prompt: Optional[str] = obs  # 保留完整上下文（含历史）用于 state

        def _render_state(fallback: Any) -> Any:
            """
            优先返回调用方提供的完整 prompt（last_prompt/acc_state），
            若为空再回退到 Agent 的展示层 prompt。
            """
            if isinstance(fallback, str) and fallback.strip():
                text = fallback
                if ("Context information:" in text) or ("Question:" in text):
                    return text
            agent = getattr(self, "agent", None)
            if agent and hasattr(agent, "current_prompt"):
                try:
                    return agent.current_prompt()
                except Exception:
                    return fallback
            return fallback

        def _assemble_thought(
            decision_sentence: str,
            action: Dict[str, Any],
            next_step: Optional[Dict[str, Any]] = None,
            *,
            nonce: Optional[str] = None,
            use_history_prefix: bool = True,
            include_expect: bool = True,
            include_fallback: bool = True,
        ) -> str:
            """
            用统一的框架拼接 thought：recap + 特殊决策 + 预期 + fallback。
            """
            name = action.get("name")
            context_hint = self._describe_step_context()
            recap_sentence = context_hint
            if use_history_prefix and not recap_sentence:
                recap_sentence = self._build_history_prefix()
            if self._thought_mode == "recap_neutral":
                return self._compose_recap_neutral_thought(
                    recap_sentence,
                    nonce=nonce or f"rec-{logical_idx}",
                )
            expect_sentence = self._build_expectation(name, action, next_step) if include_expect else ""
            fallback_sentence = self._build_fallback(name, action) if include_fallback else ""
            sentences: List[str] = []
            if recap_sentence:
                sentences.append(self._ensure_sentence(recap_sentence))
            if decision_sentence:
                sentences.append(self._ensure_sentence(decision_sentence))
            if expect_sentence:
                sentences.append(self._ensure_sentence(expect_sentence))
            if fallback_sentence:
                sentences.append(self._ensure_sentence(fallback_sentence))
            return " ".join(sentences).strip()

        def _build_step_thought(
            planner_step_idx: int,
            planner_step: Dict[str, Any],
            action_obj: Dict[str, Any],
            *,
            nonce: str,
        ) -> str:
            thought_local = self._generate_thought(planner_step, action_obj, nonce=nonce)
            action_for_expect_local = action_obj
            info_noise_local = noise_for_step.get(planner_step_idx)
            if info_noise_local and planner_step.get("kind") == "hop" and noise_mgr is not None:
                spec, offset = info_noise_local
                try:
                    head_obs_only = getattr(spec, "head_obs_only", False)
                    # 如果有噪声关系，用于预期/后备的 action 也切换到展示层 noisy 版本
                    if not head_obs_only:
                        rel_noise = getattr(spec, "rel_noise_for_steps", {}).get(
                            planner_step_idx + (1 if offset == 0 else 0)
                        )
                        if rel_noise:
                            action_for_expect_local = copy.deepcopy(action_obj)
                            action_for_expect_local.setdefault("args", {})["rel"] = rel_noise
                    if offset == 0:
                        # 链头思考：head_obs_only 保持 GT；否则给出“先试 noisy，再换另一条”
                        if not head_obs_only and hasattr(noise_mgr, "build_chain_start_thought"):
                            special = noise_mgr.build_chain_start_thought(
                                rec=SimpleNamespace(
                                    step_no=planner_step_idx,
                                    plan_step=planner_step,
                                    action_gt_json=action_obj,
                                    obs_after=None,
                                ),
                                spec=spec,
                                base_thought=thought_local,
                            )
                            thought_local = _assemble_thought(
                                special,
                                action_for_expect_local,
                                None,
                                nonce=nonce,
                                use_history_prefix=False,
                                include_expect=True,
                                include_fallback=True,
                            )
                    elif offset == 1 and head_obs_only:
                        # 链头只改 obs 的情况下，第一条噪声 action 也使用 start_thought
                        if hasattr(noise_mgr, "build_chain_start_thought"):
                            special = noise_mgr.build_chain_start_thought(
                                rec=SimpleNamespace(
                                    step_no=planner_step_idx,
                                    plan_step=planner_step,
                                    action_gt_json=action_obj,
                                    obs_after=None,
                                ),
                                spec=spec,
                                base_thought=thought_local,
                            )
                            thought_local = _assemble_thought(
                                special,
                                action_for_expect_local,
                                None,
                                nonce=nonce,
                                use_history_prefix=False,
                                include_expect=True,
                                include_fallback=True,
                            )
                    else:
                        # 链内（含尾步）统一套 body_thought，保持与噪声 action 对齐
                        if hasattr(noise_mgr, "build_chain_body_thought"):
                            special = noise_mgr.build_chain_body_thought(
                                rec=SimpleNamespace(
                                    step_no=planner_step_idx,
                                    plan_step=planner_step,
                                    action_gt_json=action_obj,
                                    obs_after=None,
                                ),
                                spec=spec,
                                offset=offset,
                                base_thought=thought_local,
                            )
                            thought_local = _assemble_thought(
                                special,
                                action_for_expect_local,
                                None,
                                nonce=nonce,
                                use_history_prefix=False,
                                include_expect=True,
                                include_fallback=True,
                            )
                except Exception:
                    pass
            return thought_local

        def _build_expand_thought(
            expand_action: Dict[str, Any],
            *,
            rel_gt: str,
            node_ids: Sequence[str],
            category_ids: Sequence[str],
            nonce: str,
        ) -> str:
            if self._thought_mode == "recap_neutral":
                recap_sentence = self._describe_step_context() or self._build_history_prefix()
                return self._compose_recap_neutral_thought(
                    recap_sentence,
                    nonce=nonce,
                )
            node_list = [str(nid or "").strip() for nid in (node_ids or []) if str(nid or "").strip()]
            cat_list = [str(cid or "").strip() for cid in (category_ids or []) if str(cid or "").strip()]
            if len(node_list) <= 1:
                node_text = self._node_label(node_list[0]) if node_list else "the source node"
            else:
                node_labels = [self._node_label(nid) for nid in node_list[:3]]
                node_text = ", ".join(node_labels)
                if len(node_list) > 3:
                    node_text += f", and {len(node_list) - 3} more source nodes"
            rel_text = rel_gt or "the target relation"
            cat_text = ", ".join(cat_list) if cat_list else "the matched category"
            return _assemble_thought(
                f"{node_text} is showing relation_groups, so expand {cat_text} to reveal {rel_text} before hopping.",
                expand_action,
                None,
                nonce=nonce,
                use_history_prefix=True,
                include_expect=True,
                include_fallback=True,
            )

        def _append_thought_and_enter_action(
            thought_text: str,
            *,
            step_kind_out: Optional[str],
            plan_step_index: Optional[int] = None,
        ) -> Tuple[str, Dict[str, Any], bool]:
            nonlocal logical_idx
            thought_text = self._runtime_thought(thought_text)
            self._set_profile_context(
                phase="thought",
                logical_step_index=logical_idx,
                step_kind=step_kind_out,
                plan_step_index=plan_step_index,
            )
            step_t0 = time.perf_counter()
            self._profile_emit(
                "step.start",
                level="verbose",
                logical_step_index=logical_idx,
                step_kind=step_kind_out,
                step_phase="thought",
                plan_step_index=plan_step_index,
            )
            state_before_thought = _render_state(last_prompt or obs)
            if self._should_skip_for_prompt_size(
                prompt_text=state_before_thought,
                stage="before_thought",
                step_kind=step_kind_out,
                step_index=logical_idx,
            ):
                self._profile_emit(
                    "step.end",
                    level="verbose",
                    logical_step_index=logical_idx,
                    step_kind=step_kind_out,
                    step_phase="thought",
                    plan_step_index=plan_step_index,
                    status="prompt_too_long_precheck",
                    duration_ms=(time.perf_counter() - step_t0) * 1000.0,
                )
                return state_before_thought or "", {"err_code": "prompt_too_long:precheck"}, True
            self._append_sft_record(
                step_index=logical_idx,
                phase="thought",
                state=state_before_thought,
                action_text=thought_text,
                step_kind=step_kind_out,
            )
            logical_idx += 1
            try:
                obs_next, info_next, done_next = self._enter_action_phase(thought_text)
            except RuntimeError as exc:
                if self._looks_like_prompt_too_long(exc):
                    self._record_prompt_too_long_warning(
                        prompt_text=state_before_thought,
                        stage="thought_to_action_phase",
                        step_kind=step_kind_out,
                        step_index=max(0, logical_idx - 1),
                        err_code="prompt_too_long:transition",
                    )
                    self._profile_emit(
                        "step.end",
                        level="verbose",
                        logical_step_index=max(0, logical_idx - 1),
                        step_kind=step_kind_out,
                        step_phase="thought",
                        plan_step_index=plan_step_index,
                        status="prompt_too_long_transition",
                        duration_ms=(time.perf_counter() - step_t0) * 1000.0,
                    )
                    return state_before_thought or "", {"err_code": "prompt_too_long:transition"}, True
                raise
            if self._should_skip_for_prompt_size(
                prompt_text=obs_next,
                stage="after_thought",
                step_kind=step_kind_out,
                step_index=logical_idx,
            ):
                self._profile_emit(
                    "step.end",
                    level="verbose",
                    logical_step_index=logical_idx,
                    step_kind=step_kind_out,
                    step_phase="thought",
                    plan_step_index=plan_step_index,
                    status="prompt_too_long_post_transition",
                    duration_ms=(time.perf_counter() - step_t0) * 1000.0,
                )
                return obs_next, {"err_code": "prompt_too_long:precheck"}, True
            self._profile_emit(
                "step.end",
                level="verbose",
                logical_step_index=max(0, logical_idx - 1),
                step_kind=step_kind_out,
                step_phase="thought",
                plan_step_index=plan_step_index,
                status="ok",
                duration_ms=(time.perf_counter() - step_t0) * 1000.0,
            )
            return obs_next, info_next, done_next

        def _emit_evidence_failure(
            *,
            action_obj: Dict[str, Any],
            planner_step: Dict[str, Any],
            state_prompt: Optional[str],
            reason: str,
            err_prefix: str = "evidence_check_failed",
            extra: Optional[Dict[str, Any]] = None,
        ) -> None:
            err_code = f"{err_prefix}:{reason}" if reason else err_prefix
            evt: Dict[str, Any] = {
                "step_index": logical_idx,
                "phase": "action",
                "err_code": err_code,
                "step_kind": planner_step.get("kind"),
            }
            if isinstance(extra, dict):
                evt.update({k: v for k, v in extra.items() if v is not None})
            try:
                evt.update(
                    self._collect_evidence_debug(
                        action_obj,
                        phase="action",
                        state_prompt=_render_state(state_prompt or last_prompt),
                    )
                )
            except Exception:
                pass
            grounding = self._last_grounding_provenance()
            grounding_diagnostic = {
                key: copy.deepcopy(grounding.get(key))
                for key in (
                    "action_name",
                    "contract_version",
                    "frontier_digest",
                    "requirements",
                    "unresolved_requirements",
                )
                if grounding.get(key) not in (None, "", [], {})
            }
            if grounding_diagnostic:
                evt["grounding_diagnostic"] = grounding_diagnostic
            self.warning_events.append(evt)

        def _execute_action_and_record(
            *,
            action_obj: Dict[str, Any],
            step_kind_out: Optional[str],
            state_before_action: Optional[str],
            meta_extra: Optional[Dict[str, Any]] = None,
            plan_step_index: Optional[int] = None,
            produced_set_hint: Optional[str] = None,
        ) -> Tuple[str, Dict[str, Any], bool, str, Optional[str]]:
            nonlocal logical_idx
            display_keyword = str(
                (action_obj or {}).get("_display_keyword") or ""
            ).strip()
            try:
                wire_action = action_registry.wire_copy(action_obj)
            except Exception as exc:
                reason = f"wire_action_namespace_failed:{type(exc).__name__}"
                self.warning_events.append(
                    {
                        "step_index": logical_idx,
                        "phase": "action",
                        "step_kind": step_kind_out,
                        "err_code": reason,
                    }
                )
                return (
                    state_before_action or "",
                    {"err_code": reason},
                    True,
                    state_before_action or "",
                    state_before_action,
                )
            if not isinstance(wire_action, dict):
                reason = "wire_action_namespace_failed:not_mapping"
                self.warning_events.append(
                    {
                        "step_index": logical_idx,
                        "phase": "action",
                        "step_kind": step_kind_out,
                        "err_code": reason,
                    }
                )
                return (
                    state_before_action or "",
                    {"err_code": reason},
                    True,
                    state_before_action or "",
                    state_before_action,
                )
            self._set_profile_context(
                phase="action",
                logical_step_index=logical_idx,
                step_kind=step_kind_out,
                plan_step_index=plan_step_index,
            )
            step_t0 = time.perf_counter()
            self._profile_emit(
                "step.start",
                level="verbose",
                logical_step_index=logical_idx,
                step_kind=step_kind_out,
                step_phase="action",
                action_name=str(wire_action.get("name") or ""),
                plan_step_index=plan_step_index,
            )
            try:
                evidence_attestation = self._current_evidence_attestation()
            except Exception as exc:
                reason = f"evidence_attestation_failed:{type(exc).__name__}:{exc}"
                self.warning_events.append(
                    {
                        "step_index": logical_idx,
                        "phase": "action",
                        "step_kind": step_kind_out,
                        "err_code": reason,
                    }
                )
                return (
                    state_before_action or "",
                    {"err_code": reason},
                    True,
                    state_before_action or "",
                    state_before_action,
                )
            authorizer = getattr(self.agent, "authorize_action", None)
            try:
                authorized, authorization_reason = (
                    authorizer(wire_action)
                    if callable(authorizer)
                    else (True, "")
                )
            except Exception as exc:
                authorized, authorization_reason = (
                    False,
                    f"authorization_exception:{type(exc).__name__}",
                )
            # Freeze the attestation produced for this exact pre-action state.
            # Reading it before authorize_action() can silently attach the
            # preceding action's frontier to the current SFT target.
            grounding_provenance = self._last_grounding_provenance()
            if not authorized:
                reason = str(authorization_reason or "not_authorized")
                grounding_diagnostic = {
                    key: copy.deepcopy(grounding_provenance.get(key))
                    for key in (
                        "action_name",
                        "contract_version",
                        "frontier_digest",
                        "requirements",
                        "unresolved_requirements",
                    )
                    if grounding_provenance.get(key) not in (None, "", [], {})
                }
                self.warning_events.append(
                    {
                        "step_index": logical_idx,
                        "phase": "action",
                        "step_kind": step_kind_out,
                        "err_code": f"action_authorization_failed:{reason}",
                        "grounding_diagnostic": grounding_diagnostic,
                    }
                )
                return (
                    state_before_action or "",
                    {"err_code": f"action_authorization_failed:{reason}"},
                    True,
                    state_before_action or "",
                    state_before_action,
                )
            if self._should_skip_for_prompt_size(
                prompt_text=state_before_action,
                stage="before_action",
                step_kind=step_kind_out,
                step_index=logical_idx,
            ):
                self._profile_emit(
                    "step.end",
                    level="verbose",
                    logical_step_index=logical_idx,
                    step_kind=step_kind_out,
                    step_phase="action",
                    action_name=str(wire_action.get("name") or ""),
                    plan_step_index=plan_step_index,
                    status="prompt_too_long_precheck",
                    duration_ms=(time.perf_counter() - step_t0) * 1000.0,
                )
                return (
                    state_before_action or "",
                    {"err_code": "prompt_too_long:precheck"},
                    True,
                    state_before_action or "",
                    state_before_action,
                )
            runtime_input_contract = self._runtime_input_receipt(state_before_action, phase="action")
            try:
                next_obs, reward, done_act, info_after = self.env.step(wire_action)
            except RuntimeError as exc:
                if self._looks_like_prompt_too_long(exc):
                    self._record_prompt_too_long_warning(
                        prompt_text=state_before_action,
                        stage="env_step_action",
                        step_kind=step_kind_out,
                        step_index=logical_idx,
                        err_code="prompt_too_long:env_step",
                    )
                    self._profile_emit(
                        "step.end",
                        level="verbose",
                        logical_step_index=logical_idx,
                        step_kind=step_kind_out,
                        step_phase="action",
                        action_name=str(wire_action.get("name") or ""),
                        plan_step_index=plan_step_index,
                        status="prompt_too_long_env_step",
                        duration_ms=(time.perf_counter() - step_t0) * 1000.0,
                    )
                    return (
                        state_before_action or "",
                        {"err_code": "prompt_too_long:env_step"},
                        True,
                        state_before_action or "",
                        state_before_action,
                    )
                raise
            if self._should_skip_for_prompt_size(
                prompt_text=next_obs,
                stage="after_action",
                step_kind=step_kind_out,
                step_index=logical_idx,
            ):
                self._profile_emit(
                    "step.end",
                    level="verbose",
                    logical_step_index=logical_idx,
                    step_kind=step_kind_out,
                    step_phase="action",
                    action_name=str(wire_action.get("name") or ""),
                    plan_step_index=plan_step_index,
                    status="prompt_too_long_post_action",
                    duration_ms=(time.perf_counter() - step_t0) * 1000.0,
                )
                return (
                    next_obs,
                    {"err_code": "prompt_too_long:precheck"},
                    True,
                    next_obs,
                    next_obs,
                )

            # 展示层 action/obs
            # 展示层：对 RetrieveNode 用可读 keyword，去掉 _display_keyword
            if (wire_action.get("name") == "RetrieveNode"
                    and "query" not in (wire_action.get("args") or {})):
                disp_kw = display_keyword
                if disp_kw:
                    act_disp = copy.deepcopy(wire_action)
                    try:
                        act_disp.setdefault("args", {})["keyword"] = disp_kw
                        action_display = json.dumps(act_disp, ensure_ascii=False)
                    except Exception:
                        action_display = info_after.get("last_action_json") or json.dumps(
                            wire_action, ensure_ascii=False
                        )
                else:
                    action_display = info_after.get("last_action_json") or json.dumps(wire_action, ensure_ascii=False)
            else:
                action_display = info_after.get("last_action_json") or json.dumps(wire_action, ensure_ascii=False)
            obs_display = info_after.get("last_observation") or next_obs

            meta = dict(info_after.get("meta") or {})
            meta.setdefault(
                "authorization",
                {"valid": True, "reason": ""},
            )
            if grounding_provenance:
                meta.setdefault("grounding_provenance", grounding_provenance)
            meta["evidence_attestation"] = evidence_attestation
            self._attach_golden_transition(meta, wire_action, info_after)
            meta_status = copy.deepcopy(info_after.get("meta_status") or {})
            if isinstance(meta_status, dict) and meta_status:
                meta.setdefault("meta_status", meta_status)
            try:
                action_gt_text = json.dumps(wire_action, ensure_ascii=False)
            except Exception:
                action_gt_text = str(wire_action)
            meta.setdefault("action_gt_text", action_gt_text)
            if isinstance(meta_extra, dict):
                meta.update(meta_extra)

            if isinstance(meta_status, dict) and meta_status.get("ok") is False:
                reason = str(meta_status.get("reason") or "mismatch").strip() or "mismatch"
                backend_exec = meta_status.get("backend_expr_exec")
                allow_backend_empty_alignment = (
                    bool(
                        getattr(
                            getattr(self.agent, "gfunc", None),
                            "empty_results_are_valid_alignment",
                            False,
                        )
                    )
                    and reason in {"empty_members", "no_effect"}
                    and isinstance(backend_exec, dict)
                    and bool(backend_exec.get("attempted"))
                    and str(backend_exec.get("status") or "").strip().lower() == "empty"
                )
                allow_empty_terminal_alignment = (
                    reason == "empty_members"
                    and (
                        getattr(self, "_teacher_answer_agg", "") == "bool"
                        or self._allow_empty_count_path
                    )
                )
                alignment_debug = {
                    k: copy.deepcopy(v)
                    for k, v in meta_status.items()
                    if k
                    in {
                        "set",
                        "kind",
                        "members_count",
                        "members_limited",
                        "has_backend_expr",
                        "backend_expr_op",
                        "backend_expr_exec",
                        "backend_expr_debug",
                        "requires",
                    }
                }
                if not (allow_backend_empty_alignment or allow_empty_terminal_alignment):
                    info_after["sft_alignment_failed"] = True
                    self.warning_events.append(
                        {
                            "step_index": logical_idx,
                            "phase": "action",
                            "step_kind": step_kind_out,
                            "err_code": f"plan_alignment_failed:{reason}",
                            "alignment_set": meta_status.get("set"),
                            "alignment_debug": alignment_debug,
                        }
                    )

            if isinstance(meta.get("schema_transition"), Mapping):
                observer = getattr(self.agent.gfunc, "_query_observer", None)
                error_code = str(info_after.get("err_code") or (
                    "plan_alignment_failed" if info_after.get("sft_alignment_failed") else ""
                ))
                meta["schema_transition"] = complete_schema_transition(
                    meta["schema_transition"],
                    frontier_after=self.agent.evidence_frontier(phase="action"),
                    success=not bool(error_code), error_code=error_code,
                    authorization=grounding_provenance,
                    schema_inventory_events=getattr(observer, "inventory_events", ()),
                    taxonomy=self.agent._schema_navigator().taxonomy, scope_taxonomies=self.agent.schema_scope_taxonomies(),
                )
            try:
                public_action_text = json.dumps(wire_action, ensure_ascii=False)
            except Exception:
                public_action_text = action_display
            self._append_sft_record(
                step_index=logical_idx,
                phase="action",
                runtime_input_contract=runtime_input_contract,
                # Prefer the action-phase prompt; fall back to the previous prompt if missing.
                state=_render_state(state_before_action or last_prompt),
                action_text=public_action_text,
                step_kind=step_kind_out,
                action_json=wire_action,
                reward=reward,
                done=done_act,
                err_code=info_after.get("err_code"),
                meta=meta,
                observation=obs_display,
            )
            logical_idx += 1

            last_prompt_override = None

            self._sync_sets_from_agent()
            if not info_after.get("err_code") and not info_after.get("sft_alignment_failed"):
                self._bind_plan_output_to_runtime(produced_set_hint, meta_status)
            self._profile_emit(
                "step.end",
                level="verbose",
                logical_step_index=max(0, logical_idx - 1),
                step_kind=step_kind_out,
                step_phase="action",
                action_name=str(wire_action.get("name") or ""),
                plan_step_index=plan_step_index,
                status="ok",
                duration_ms=(time.perf_counter() - step_t0) * 1000.0,
            )
            return next_obs, info_after, done_act, obs_display, last_prompt_override or next_obs


        for idx, step in enumerate(plan_steps):
            if done:
                break

            if str(step.get("produces") or "") in root_bindings:
                self._profile_emit("rollout.root_input.bound", level="basic",
                    plan_step_index=idx, plan_output=step.get("produces"),
                    runtime_set=self.plan_set_to_runtime[str(step["produces"])])
                continue

            reuse = plan_step_satisfaction(
                step, getattr(getattr(self.agent, "_current", None), "state", None) or {},
            )
            if reuse is not None:
                detector = getattr(self.agent, "detector", None)
                if detector is not None:
                    try:
                        detector.mark_finished(reuse["step_uid"])
                    except Exception:
                        pass
                self._profile_emit(
                    "rollout.plan_step.reused",
                    level="basic",
                    plan_step_index=idx,
                    step_kind=step.get("kind"),
                    step_uid=step.get("uid"),
                    produces=step.get("produces"),
                    reuse_reason=reuse["reason"],
                )
                continue

            # Every consumer executes exactly the next transition selected by
            # GraphAgent's shared grounding owner. A disclosure never completes
            # the semantic PlanIR step, including a deferred Filter.
            seen_transitions = set()
            while not done:
                transition = self._next_plan_transition(step)
                action_gt = transition.next_action
                transition_kind = transition.transition_kind
                if not isinstance(action_gt, Mapping):
                    transition_failure = build_schema_transition(
                        transition,
                        semantic_step_id=semantic_step_key(step, idx),
                        frontier_before=self.agent.evidence_frontier(phase="action"),
                        taxonomy=self.agent._schema_navigator().taxonomy, scope_taxonomies=self.agent.schema_scope_taxonomies(),
                    )
                    self.warning_events.append({
                        "step_index": logical_idx, "phase": "action",
                        "step_kind": step.get("kind"), "plan_step_index": idx,
                        "err_code": f"grounding_transition_unresolved:{transition.reason}",
                        "schema_transition": complete_schema_transition(
                            transition_failure, success=False, error_code=transition.reason,
                            taxonomy=self.agent._schema_navigator().taxonomy, scope_taxonomies=self.agent.schema_scope_taxonomies(),
                        ),
                    })
                    done = True
                    break
                action_gt = copy.deepcopy(dict(action_gt))
                semantic_ready = transition_kind == "semantic_action"
                frontier = self.agent.evidence_frontier(phase="action")
                transition_signature = (_canonical_action_text(action_gt), frontier.digest)
                if not semantic_ready and transition_signature in seen_transitions:
                    self.warning_events.append({
                        "step_index": logical_idx, "phase": "action",
                        "step_kind": step.get("kind"), "plan_step_index": idx,
                        "err_code": "grounding_transition_stalled",
                    })
                    done = True
                    break
                seen_transitions.add(transition_signature)
                # Do not expose the consuming gold field/value in the thought
                # for a schema or feature disclosure.
                public_step = step if semantic_ready else {
                    "kind": str(action_gt.get("name") or "").lower(),
                    str(action_gt.get("name") or "").lower(): copy.deepcopy(action_gt.get("args") or {}),
                }
                step_kind_out = step.get("kind") if semantic_ready else transition_kind
                thought = _build_step_thought(
                    idx, public_step, action_gt, nonce=f"rec-{logical_idx}",
                )
                obs_action_prompt, _, done_th = _append_thought_and_enter_action(
                    thought, step_kind_out=step_kind_out, plan_step_index=idx,
                )
                if done_th:
                    done = True
                    break

                # Rendered context, not an earlier/full snapshot, is the final
                # authority for the SFT target and its declared literal source.
                current_transition = self._next_plan_transition(step)
                if (
                    current_transition.transition_kind != transition_kind
                    or _canonical_action_text(current_transition.next_action or {}) != _canonical_action_text(action_gt)
                ):
                    _emit_evidence_failure(
                        action_obj=action_gt, planner_step=step,
                        state_prompt=obs_action_prompt,
                        reason=current_transition.reason or "transition_changed_after_render",
                        err_prefix="grounding_transition_not_current",
                    )
                    done = True
                    break
                transition = current_transition
                ok, reason = self._check_public_grounding(action_gt, phase="action")
                if not ok:
                    _emit_evidence_failure(
                        action_obj=action_gt, planner_step=step,
                        state_prompt=obs_action_prompt, reason=str(reason or "not_visible"),
                    )
                    done = True
                    break

                collapsed_before = set(getattr(self.agent, "_collapsed_expand_steps", set()) or set())
                transition_envelope = build_schema_transition(
                    transition,
                    semantic_step_id=semantic_step_key(step, idx),
                    frontier_before=self.agent.evidence_frontier(phase="action"),
                    action=action_gt, authorization=self._last_grounding_provenance(),
                    taxonomy=self.agent._schema_navigator().taxonomy, scope_taxonomies=self.agent.schema_scope_taxonomies(),
                )
                obs, info, done, last_display_obs, last_prompt = _execute_action_and_record(
                    action_obj=action_gt, step_kind_out=step_kind_out,
                    state_before_action=obs_action_prompt,
                    meta_extra={
                        "transition_kind": transition_kind,
                        "grounding_plan": transition.to_dict(),
                        "plan_uid": step.get("uid"),
                        "schema_transition": transition_envelope,
                    },
                    plan_step_index=idx,
                    produced_set_hint=(str(step.get("produces") or "").strip() or None) if semantic_ready else None,
                )
                if isinstance(info, dict) and (info.get("err_code") or info.get("sft_alignment_failed")):
                    done = True
                if not semantic_ready:
                    if transition_kind == "schema_disclosure":
                        self.expand_diag_events.append({
                            "qid": self.qid, "plan_step_index": idx,
                            "expand_stage": "execute", "transition_kind": transition_kind,
                            "action": copy.deepcopy(action_gt), "ok": not done,
                        })
                    continue
                if self.records:
                    collapsed_after = set(getattr(self.agent, "_collapsed_expand_steps", set()) or set())
                    self.records[-1].setdefault("meta", {})["expand_txn_fold_observed"] = bool(collapsed_after - collapsed_before)
                break
            if done:
                break

        # 如果还没 Finish，追加 Finish 样本（沿用原逻辑）
        if not done:
            produces = (plan_steps[-1] or {}).get("produces") if plan_steps else None
            final_nodes = list(self.sets.get(produces, [])) if produces else []
            final_attr: Optional[str] = None
            final_values: List[str] = []

            last_step = plan_steps[-1] if plan_steps else None
            answer_agg = getattr(self, "_teacher_answer_agg", "")
            if answer_agg in {"count", "bool"}:
                count_value = None
                try:
                    cur = getattr(self.agent, "_current", None)
                    state = getattr(cur, "state", None) if cur is not None else None
                    if isinstance(state, dict):
                        count_value = state.get("last_count_value")
                except Exception:
                    count_value = None
                if count_value is not None:
                    if answer_agg == "bool":
                        try:
                            final_values = ["true" if int(count_value) > 0 else "false"]
                        except Exception:
                            final_values = ["true" if str(count_value).strip().lower() in {"1", "true", "yes"} else "false"]
                    else:
                        final_values = [str(count_value)]
            if last_step and not final_values:
                kind = last_step.get("kind")
                if str(kind or "").lower() in {name.lower() for name in TYPED_ACTION_NAMES}:
                    final_values = self._typed_final_values(last_step.get("produces"))
                elif kind == "count" and not final_values:
                    count_value = None
                    try:
                        cur = getattr(self.agent, "_current", None)
                        state = getattr(cur, "state", None) if cur is not None else None
                        if isinstance(state, dict):
                            count_value = state.get("last_count_value")
                    except Exception:
                        count_value = None
                    if count_value is None:
                        produces = last_step.get("produces")
                        if produces:
                            count_value = self.sets.get(produces)
                    if count_value is not None:
                        final_values = [str(count_value)]
                elif kind in {"node_feature", "node_feature_scan"}:
                    nf_cfg = (last_step.get("node_feature_scan") or last_step.get("node_feature") or {})
                    final_attr = nf_cfg.get("attr")
                    ref = nf_cfg.get("from_set") or nf_cfg.get("id")
                    if not ref:
                        requires = last_step.get("requires") or []
                        ref = requires[-1] if requires else None
                    # Finish consumes the exact public projection receipt. It
                    # must not re-query values or labels after NodeFeature.
                    try:
                        frontier = self.agent.evidence_frontier(phase="action")
                        state = getattr(getattr(self.agent, "_current", None), "state", None) or {}
                        projection = state.get("__last_projection_source__") or {}
                        if projection.get("action_name") != "NodeFeature":
                            raise ValueError("projection_source_missing")
                        final_attr = str(projection.get("attr") or "")
                        if projection.get("from_set"):
                            public_ref = self.agent._display_set_id_for_llm(state, projection["from_set"])
                            scopes = ["set:" + str(public_ref)]
                        else:
                            scopes = ["entity:" + str(identifier) for identifier in projection.get("ids") or ()]
                        if not scopes or not final_attr:
                            raise ValueError("projection_source_incomplete")
                        public_answer = answer_contract.from_public_reads(
                            frontier, [(scope, final_attr) for scope in scopes])
                        final_values = public_answer if isinstance(public_answer, list) else [public_answer]
                    except (TypeError, ValueError) as exc:
                        self.warning_events.append({
                            "step_index": logical_idx, "phase": "action", "step_kind": "finish",
                            "err_code": f"final_projection_not_public:{exc}",
                        })
                        return
                else:
                    if not final_nodes:
                        requires = last_step.get("requires") or []
                        ref = requires[-1] if requires else None
                        final_nodes = list(self._members_for_ref(ref))
                    final_values = self._format_general_values(final_nodes)

            cleaned_values = [
                val.strip() for val in final_values if isinstance(val, str) and val.strip()
            ]
            final_answer = answer_contract.encode(cleaned_values)

            finish_step_idx = logical_idx
            finish_step = {"kind": "finish", "uid": "finish"}
            if self._thought_mode == "recap_neutral":
                recap_sentence = self._describe_step_context() or self._build_history_prefix()
                finish_thought = self._wrap_thought(
                    self._compose_recap_neutral_thought(
                        recap_sentence,
                        nonce=f"rec-{finish_step_idx}",
                    )
                )
            else:
                answer_hint = (
                    json.dumps(final_answer, ensure_ascii=False)
                    if isinstance(final_answer, list)
                    else (final_answer or "the derived answer")
                )
                finish_thought = self._wrap_thought(f"Confirm {answer_hint} and finish the task.")

            finish_thought = self._runtime_thought(finish_thought)
            self._append_sft_record(
                step_index=finish_step_idx,
                phase="thought",
                state=obs,
                action_text=finish_thought,
                step_kind="finish",
            )
            obs, info, done = self._enter_action_phase(finish_thought)

            if not done:
                finish_action = {
                    "name": "Finish",
                    "args": {"final answer": final_answer},
                }
                action_text = json.dumps(finish_action, ensure_ascii=False)
                state_before_action = obs
                try:
                    finish_evidence_attestation = self._current_evidence_attestation()
                except Exception as exc:
                    self.warning_events.append(
                        {
                            "step_index": finish_step_idx + 1,
                            "phase": "action",
                            "step_kind": "finish",
                            "err_code": (
                                "evidence_attestation_failed:"
                                f"{type(exc).__name__}:{exc}"
                            ),
                        }
                    )
                    return
                finish_authorizer = getattr(self.agent, "authorize_action", None)
                try:
                    finish_authorized, finish_authorization_reason = (
                        finish_authorizer(finish_action)
                        if callable(finish_authorizer)
                        else (True, "")
                    )
                except Exception as exc:
                    finish_authorized, finish_authorization_reason = (
                        False,
                        f"authorization_exception:{type(exc).__name__}",
                    )
                finish_grounding = self._last_grounding_provenance()
                if not finish_authorized:
                    grounding_diagnostic = {
                        key: copy.deepcopy(finish_grounding.get(key))
                        for key in (
                            "action_name",
                            "contract_version",
                            "frontier_digest",
                            "requirements",
                            "unresolved_requirements",
                        )
                        if finish_grounding.get(key) not in (None, "", [], {})
                    }
                    self.warning_events.append(
                        {
                            "step_index": finish_step_idx + 1,
                            "phase": "action",
                            "step_kind": "finish",
                            "err_code": (
                                "action_authorization_failed:"
                                + str(
                                    finish_authorization_reason
                                    or "not_authorized"
                                )
                            ),
                            "grounding_diagnostic": grounding_diagnostic,
                        }
                    )
                    self._profile_emit(
                        "step.end",
                        level="verbose",
                        logical_step_index=finish_step_idx + 1,
                        step_kind="finish",
                        step_phase="action",
                        action_name="Finish",
                        status="authorization_failed",
                    )
                    return
                runtime_input_contract = self._runtime_input_receipt(state_before_action, phase="action")
                next_obs, reward, done, step_info = self.env.step(finish_action)
                finish_meta = dict(step_info.get("meta") or {})
                finish_meta["authorization"] = {
                    "valid": True,
                    "reason": str(finish_authorization_reason or ""),
                }
                if finish_grounding:
                    finish_meta["grounding_provenance"] = finish_grounding
                finish_meta["evidence_attestation"] = finish_evidence_attestation
                self._attach_golden_transition(finish_meta, finish_action, step_info)
                finish_meta.setdefault("action_gt_text", action_text)
                self._append_sft_record(
                    step_index=finish_step_idx + 1,
                    phase="action",
                    runtime_input_contract=runtime_input_contract,
                    state=state_before_action,
                    action_text=action_text,
                    step_kind="finish",
                    action_json=finish_action,
                    reward=reward,
                    done=done,
                    err_code=step_info.get("err_code"),
                    meta=finish_meta,
                    observation=step_info.get("last_observation") or next_obs,
                )
                obs, info = next_obs, step_info
                self._sync_sets_from_agent()

        self._profile_emit(
            "rollout.end",
            level="basic",
            logical_steps=len(self.records),
            warning_count=len(self.warning_events),
            kept_record_count=len(self.records),
        )
        self._set_profile_context(phase="rollout_end", logical_step_index=len(self.records))

    def _merge_history(self, last_display_obs: Optional[str], current_obs: str) -> str:
        """给 thought 用的 state 构造器。

        目前简单返回当前 obs；如果你想把前史串进去，可以在这里接入
        self._build_history_prefix 之类的逻辑。
        """
        return current_obs

    # --- helpers ---------------------------------------------------------
    def _node_label(self, node_id: str) -> str:
        name = ""
        try:
            name = self.agent._label_for(node_id)
        except Exception:
            name = ""
        if not name:
            gfunc = getattr(self.agent, "gfunc", None)
            if gfunc is not None:
                name = fetch_name(gfunc, node_id)
        if name and name != node_id:
            return f"{name} ({node_id})"
        return node_id

    def _typed_final_values(self, set_ref: Any) -> List[str]:
        state = getattr(getattr(self.agent, "_current", None), "state", None)
        if not isinstance(state, dict):
            return []
        internal = str(self._public_ref(set_ref) or "")
        try:
            resolved = self.agent._resolve_set_ref_internal(state, internal)
        except Exception:
            resolved = None
        if resolved:
            internal = str(resolved)
        meta = (state.get("sets_meta") or {}).get(internal) or {}
        if not isinstance(meta, dict):
            return []

        gfunc = getattr(self.agent, "gfunc", None)
        resolver = getattr(gfunc, "label_for", None) if gfunc is not None else None
        boolean_style = (
            "true_false"
            if str(getattr(self.agent, "kg_backend", "") or "").strip().lower()
            == "wikidata_sparql"
            else "yes_no"
        )
        return answer_contract.values_from_handle(
            meta,
            label_resolver=resolver,
            boolean_style=boolean_style,
        )

    def _parity_context(self) -> ParityContext:
        raw = getattr(self.sample_obj, "raw", None)
        raw = raw if isinstance(raw, dict) else {}
        return build_parity_context(
            agent=self.agent,
            raw=raw,
            fallback_answer=copy.deepcopy(getattr(self, "answer", [])),
            answer_agg=getattr(self, "_teacher_answer_agg", None),
            backend_exprs=copy.deepcopy(getattr(self, "backend_exprs", {}) or {}),
            members_for_ref=self._members_for_ref,
            normalize_mid=self._normalize_mid,
            node_feature_values=self._node_feature_values,
        )

    @staticmethod
    def _parity_value(value: Any) -> str:
        return parity_value(value)

    @staticmethod
    def _parity_summary(values: Sequence[str]) -> Dict[str, Any]:
        return parity_summary(values)

    @classmethod
    def _normalize_parity_value(cls, value: Any, *, kind: str) -> str:
        return normalize_parity_value(value, kind=kind)

    @classmethod
    def _normalize_parity_values(
        cls,
        values: Iterable[Any],
        *,
        kind: str,
    ) -> List[str]:
        return normalize_parity_values(values, kind=kind)

    @classmethod
    def _parity_comparison_key(
        cls,
        value: Any,
        *,
        kind: str,
        datatype: str = "",
    ) -> str:
        return parity_comparison_key(value, kind=kind, datatype=datatype)

    def _grailqa_gold_denotation(self) -> Tuple[str, List[str]]:
        return GrailQAParityAdapter._gold_denotation(self._parity_context())

    def _freebase_official_denotation(self) -> Tuple[str, List[str], str]:
        return FreebaseParityAdapter._official_denotation(self._parity_context())

    def _freebase_gold_sparql_denotation(
        self,
        *,
        kind: str,
    ) -> Tuple[str, List[str], Optional[str], List[str]]:
        return FreebaseParityAdapter._gold_sparql_denotation(
            self._parity_context(),
            kind=kind,
        )

    def _runtime_plan_denotation(
        self,
        plan_steps: Sequence[Dict[str, Any]],
        *,
        kind: str,
        expected_size: int,
    ) -> Tuple[str, List[str], str]:
        return FreebaseParityAdapter._runtime_denotation(
            self._parity_context(),
            plan_steps,
            kind=kind,
            expected_size=expected_size,
        )

    def freebase_final_parity(
        self,
        plan_steps: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
        return parity_adapter_registry.evaluate(
            "freebase_denotation",
            self._parity_context(),
            plan_steps,
            answer_criterion=getattr(self, "answer_criterion", "exact"),
        )

    def grailqa_final_parity(
        self,
        plan_steps: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
        return parity_adapter_registry.evaluate(
            "grailqa_denotation",
            self._parity_context(),
            plan_steps,
        )

    def kqapro_final_parity(
        self,
        plan_steps: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
        return parity_adapter_registry.evaluate(
            "kqapro_exact",
            self._parity_context(),
            plan_steps,
            prediction=copy.deepcopy(getattr(self.agent, "answer", "")),
            gold=copy.deepcopy(self.answer),
        )

    def final_parity(
        self,
        plan_steps: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Run the terminal gate selected by the immutable benchmark profile."""

        profile = getattr(self.agent, "protocol_profile", None)
        if profile is None:
            raise ValueError("protocol_profile_missing_for_final_parity")
        if getattr(self, "answer_criterion", "exact") == "any_hit" and profile.answer_adapter != "freebase_denotation":
            raise ValueError("any_hit_requires_freebase_denotation_adapter")
        return parity_adapter_registry.evaluate_profile(
            profile,
            self._parity_context(),
            plan_steps,
            prediction=copy.deepcopy(getattr(self.agent, "answer", "")),
            gold=copy.deepcopy(self.answer),
            **({"answer_criterion": getattr(self, "answer_criterion", "exact")}
               if profile.answer_adapter == "freebase_denotation" else {}),
        )

    def _set_preview(self, set_name: str, limit: int = 3) -> str:
        nodes = self.sets.get(set_name, [])
        if not nodes:
            return set_name
        labels = [self._node_label(n) for n in nodes[:limit]]
        suffix = "" if len(nodes) <= limit else f" …(+{len(nodes)-limit})"
        return f"{set_name}=[{', '.join(labels)}{suffix}]"

    def _normalize_mid(self, value: str) -> str:
        val = str(value or "").strip()
        if val.startswith("ns:"):
            val = val[3:]
        return val

    def _as_mid(self, value: Any) -> Optional[str]:
        if not isinstance(value, str):
            return None
        norm = self._normalize_mid(value)
        if norm.startswith(("m.", "g.")):
            return norm
        if re.match(r"^wd:Q\d+$", norm) or norm.startswith("wds:"):
            return norm
        return None

    def _stringify_feature_value(self, value: Any) -> Optional[str]:
        if value is None:
            return None
        if isinstance(value, (list, tuple, set)):
            for item in value:
                text = self._stringify_feature_value(item)
                if text:
                    return text
            return None
        text = str(value).strip()
        return text or None

    def _members_for_ref(self, ref: Any) -> List[Any]:
        if ref is None:
            return []
        resolved = self._resolve_ref(ref)
        refs: Sequence[Any]
        if isinstance(resolved, (list, tuple)):
            refs = list(resolved)
        else:
            refs = [resolved]
        members: List[Any] = []
        for item in refs:
            key = item if isinstance(item, str) else None
            if key:
                seq = self.sets.get(key, [])
                if seq:
                    members.extend(seq)
                    continue
                expr = (getattr(self, "backend_exprs", {}) or {}).get(key)
                state = getattr(getattr(self.agent, "_current", None), "state", None)
                if not isinstance(expr, dict) and isinstance(state, dict):
                    internal = key
                    resolver = getattr(self.agent, "_resolve_set_ref_internal", None)
                    if callable(resolver):
                        try:
                            internal = str(resolver(state, key) or key)
                        except Exception:
                            internal = key
                    meta = (state.get("sets_meta") or {}).get(internal) or {}
                    if isinstance(meta, dict):
                        expr = meta.get("backend_expr")
                materialize = getattr(
                    getattr(self.agent, "gfunc", None),
                    "materialize_backend_expr",
                    None,
                )
                if isinstance(expr, dict) and callable(materialize):
                    limit = max(
                        1,
                        int(os.getenv("TOT_SFT_FINAL_MATERIALIZE_LIMIT", "2000")),
                    )
                    try:
                        result = materialize(copy.deepcopy(expr), sample_limit=limit + 1)
                    except Exception:
                        result = {"status": "failed"}
                    status = str((result or {}).get("status") or "").strip().lower()
                    materialized = list((result or {}).get("members") or [])
                    if (
                        status in {"ok", "empty"}
                        and not bool((result or {}).get("members_limited"))
                        and len(materialized) <= limit
                    ):
                        members.extend(materialized)
                        continue
            if isinstance(ref, str):
                seq = self.sets.get(ref, [])
                if seq:
                    members.extend(seq)
        return members

    def _node_feature_values(self, candidates: Sequence[Any], attr: Optional[str]) -> List[str]:
        results: List[str] = []
        for item in candidates:
            if item is None:
                continue
            mid = self._as_mid(item)
            if mid:
                value_text: Optional[str] = None
                if attr and attr != "name":
                    try:
                        raw_value = self.agent.gfunc.get_feature(mid, attr)
                    except Exception:
                        raw_value = None
                    value_text = self._stringify_feature_value(raw_value)
                elif attr == "name":
                    try:
                        value_text = self.agent._label_for(mid)
                    except Exception:
                        value_text = None
                    if not value_text:
                        value_text = fetch_name(self.agent.gfunc, mid)
                if not value_text:
                    value_text = self._node_label(mid)
                if value_text:
                    results.append(value_text)
                continue
            value_text = self._stringify_feature_value(item)
            if value_text:
                results.append(value_text)
        return results

    def _format_general_values(self, candidates: Sequence[Any]) -> List[str]:
        out: List[str] = []
        for item in candidates:
            if item is None:
                continue
            mid = self._as_mid(item)
            if mid:
                value = self._node_label(mid)
            else:
                value = self._stringify_feature_value(item)
            if value:
                out.append(value)
        return out

    def _value_label(self, value: str) -> Optional[str]:
        mid = self._normalize_mid(value)
        if not mid.startswith(("m.", "g.")):
            return None
        if mid in self._value_label_cache:
            return self._value_label_cache[mid]
        label = fetch_name(self.agent.gfunc, mid)
        if label:
            self._value_label_cache[mid] = label
            return label
        return None

    def _format_value(self, attr: Optional[str], value: Any) -> str:
        if isinstance(value, str):
            label = self._value_label(value)
            mid = self._normalize_mid(value)
            if label and label != mid:
                return f'"{label}" ({mid})'
            if mid.startswith(("m.", "g.")):
                return mid
            return f'"{value}"'
        if isinstance(value, (int, float)):
            return str(value)
        return json.dumps(value, ensure_ascii=False)

    def _relation_hint(self, rel: str, reverse: bool) -> str:
        if not rel:
            return "the relation"
        direction = "reverse " if reverse else ""
        return f"{direction}{rel}"

    def _sets_meta_summary(self, set_name: Optional[str]) -> Optional[str]:
        if not set_name or not self.sets_meta_state:
            return None
        sets_meta = self.sets_meta_state.get("sets_meta") or {}
        meta = sets_meta.get(set_name)
        if not isinstance(meta, dict):
            return None
        summary = meta.get("summary") or (meta.get("actual") or {}).get("summary")
        if summary:
            return summary
        size = meta.get("size")
        if isinstance(size, int):
            return f"{size} candidate{'s' if size != 1 else ''}"
        return None

    def _relation_keyword(self, rel: Optional[str]) -> str:
        if not rel:
            return ""
        parts = rel.split(".")
        keyword = parts[-1] if parts else rel
        keyword = keyword.replace("_", " ").strip()
        return keyword

    def _relation_goal_from_name(self, rel: Optional[str]) -> Optional[str]:
        keyword = self._relation_keyword(rel)
        if not keyword:
            return None
        return f"{keyword} candidates"

    def _target_label_for_produces(self, produces: Optional[str], rel: Optional[str]) -> str:
        summary = self._sets_meta_summary(produces)
        if summary:
            return summary
        if produces:
            goal = self.plan_goals.get(str(produces))
            if goal:
                return goal
        rel_goal = self._relation_goal_from_name(rel)
        if rel_goal:
            return rel_goal
        return "the next nodes needed"

    def _infer_plan_goal(self, step: Dict[str, Any]) -> str:
        produces = step.get("produces")
        summary = self._sets_meta_summary(produces)
        if summary:
            return summary
        kind = step.get("kind")
        if kind == "hop":
            rel = (step.get("hop") or {}).get("rel")
            rel_goal = self._relation_goal_from_name(rel)
            if rel_goal:
                return rel_goal
        if kind in {"node_feature", "node_feature_scan"}:
            nf_cfg = (step.get("node_feature_scan") or step.get("node_feature") or {})
            attr = nf_cfg.get("attr")
            if attr:
                attr_text = attr.replace("_", " ")
                return f"{attr_text} values"
        if kind == "retrieve":
            anchor_id = (step.get("retrieve") or {}).get("anchor_id")
            label = self._value_label(anchor_id) if anchor_id else None
            if label:
                return f"{label} as the anchor entity"
        return "the next nodes needed"

    def _question_mentions(self, text: Optional[str]) -> bool:
        if not text:
            return False
        clean = re.sub(r"[^a-z0-9]+", " ", text.lower())
        if not clean:
            return False
        question = re.sub(r"[^a-z0-9]+", " ", (self._question_hint or "").lower())
        compressed_question = question.replace(" ", "")
        compressed_clean = clean.replace(" ", "")
        return clean in question or compressed_clean in compressed_question

    def _ensure_sentence(self, text: str) -> str:
        clean = (text or "").strip()
        if not clean:
            return ""
        if clean[-1] not in ".!?":
            clean += "."
        return clean

    def _describe_step_context(self) -> str:
        if self.sets_meta_state is None:
            return ""
        last_id = (self.sets_meta_state.get("last_set_id") or "").strip()
        sets_meta = self.sets_meta_state.get("sets_meta") or {}
        if not last_id or last_id not in sets_meta:
            return ""
        nodes = self.sets.get(last_id, [])
        if nodes:
            labels = [self._node_label(n) for n in nodes[:3]]
            label_text = ", ".join(labels)
            if len(nodes) > 3:
                label_text += f" …(+{len(nodes) - 3})"
            return f"I'm currently holding {label_text} from the previous step."
        summary = self._sets_meta_summary(last_id)
        if summary:
            return f"So far I've gathered {summary}."
        return ""

    def _describe_retrieve(self, action: Dict[str, Any], planner_step: Optional[Dict[str, Any]]) -> str:
        args = action.get("args", {})
        if "query" in args:
            return f'Search for candidates matching "{args.get("query") or ""}" and inspect their relation and feature tree.'
        display = args.get("display")
        keyword = args.get("keyword") or ""
        target = display or keyword
        if not target and planner_step:
            anchor_id = (planner_step.get("retrieve") or {}).get("anchor_id")
            if anchor_id:
                label = self._value_label(anchor_id)
                target = label or anchor_id
        if target:
            return f'Pin down key entity "{target}" to anchor the reasoning.'
        return "Locate the most relevant entity mentioned in the question."

    def _describe_hop(self, action: Dict[str, Any], planner_step: Optional[Dict[str, Any]]) -> str:
        args = action.get("args", {})
        rel = args.get("rel", "")
        reverse = bool(args.get("reverse", False)) or action.get("name") == "ReverseHop"
        from_set = str(args.get("from_set") or "").strip()
        src_ids = args.get("src") or []
        if from_set:
            src_preview = f"set {from_set}"
        elif src_ids:
            src_preview = ", ".join(self._node_label(n) for n in src_ids[:2])
            if len(src_ids) > 2:
                src_preview += " …"
        else:
            src_preview = "the current candidates"
        hint = self._relation_hint(rel, reverse)
        produces = planner_step.get("produces") if planner_step else None
        target_text = self._target_label_for_produces(produces, rel)
        reason = ""
        rel_keyword = self._relation_keyword(rel)
        if rel_keyword and self._question_mentions(rel_keyword):
            reason = f" because the question mentions {rel_keyword}"
        return f"Follow {hint} from {src_preview} to reach {target_text}{reason}."

    def _attribute_domain_hint(self, attr: Optional[str]) -> str:
        if not attr:
            return "relevant"
        a = str(attr).lower()
        if a.startswith("location") or "country" in a or "state" in a or "city" in a:
            return "location-related"
        if a.startswith("film") or "movie" in a:
            return "film-related"
        if a.startswith("sports") or "team" in a or "league" in a:
            return "sports-related"
        if a.startswith("people") or "person" in a:
            return "person-related"
        if a.startswith("organization") or "org" in a:
            return "organization-related"
        if a.startswith("education") or "school" in a or "university" in a:
            return "education-related"
        if a.startswith("music") or "song" in a:
            return "music-related"
        if a.startswith("date") or "year" in a or "time" in a:
            return "time-related"
        if a in {"name"}:
            return "factual"
        if a in {"id", "mid", "node_id"}:
            return "identifier-related"
        return "relevant"

    def _describe_filter(self, action: Dict[str, Any], planner_step: Optional[Dict[str, Any]]) -> str:
        args = action.get("args", {})
        from_set = args.get("from_set")
        attr = args.get("attr")
        op = args.get("op", "==")
        value = args.get("value")
        from_text = self._set_preview(from_set) if from_set else "current candidates"
        if attr in {"id", "mid", "node_id"}:
            mid = self._normalize_mid(str(value))
            label = self._value_label(value) if isinstance(value, str) else None
            if label:
                return (
                    f'Keep nodes in {from_text} whose identifiers match "{label}" ({mid}).'
                )
            return f"Keep nodes in {from_text} whose identifier {op} {mid}."
        formatted_value = self._format_value(attr, value)
        domain = self._attribute_domain_hint(attr)
        goal = ""
        if planner_step:
            produces = planner_step.get("produces")
            if produces:
                target = self._target_label_for_produces(produces, None)
                goal = f" to refine {target}"
        expect = f" Expect the candidates to become more focused based on {domain} attributes."
        return f"Filter {from_text} keeping nodes where {attr} {op} {formatted_value}{goal}.{expect}"

    def _describe_order(self, action: Dict[str, Any]) -> str:
        args = action.get("args", {})
        attr = args.get("attr")
        direction = str(args.get("dir", "ASC")).upper()
        from_set = args.get("from_set")
        from_text = self._set_preview(from_set) if from_set else "current candidates"
        reason = ""
        if attr and attr.lower() in (self._question_hint or "").lower():
            reason = " so the attribute mentioned in the question surfaces early"
        domain = self._attribute_domain_hint(attr)
        expect = f" Expect the candidates to become more focused based on {domain} attributes."
        return f"Sort {from_text} by {attr} in {direction} order{reason}.{expect}"

    def _describe_topk(self, action: Dict[str, Any]) -> str:
        args = action.get("args", {})
        k = int(args.get("k", 1))
        from_set = args.get("from_set")
        from_text = self._set_preview(from_set) if from_set else "the sorted candidates"
        qualifier = "most relevant nodes"
        if k == 1:
            qualifier = "single best candidate"
        return f"Keep the top {k} entries from {from_text} to focus on the {qualifier}."

    def _describe_set_op(self, name: str, action: Dict[str, Any]) -> str:
        args = action.get("args", {})
        sets = args.get("sets") or []
        previews = [self._set_preview(s) for s in sets]
        joined = ", ".join(previews)
        if name == "Union":
            return f"Combine sets {joined} to gather all supporting candidates."
        if name == "Intersect":
            return f"Keep the overlap of sets {joined} so only jointly supported nodes remain."
        return f"Remove later sets from {joined} to eliminate already-handled nodes."

    def _describe_node_feature(self, action: Dict[str, Any]) -> str:
        args = action.get("args", {})
        from_set = args.get("from_set")
        ids = args.get("ids") or []
        attr = args.get("attr")
        if from_set:
            labels = self._set_preview(from_set)
        elif ids:
            labels = ", ".join(self._node_label(n) for n in ids[:2])
            if len(ids) > 2:
                labels += " …"
        else:
            labels = "the target node"
        attr_text = attr or "the requested attribute"
        attr_hint = attr.replace("_", " ") if attr else ""
        reason = ""
        if attr_hint and self._question_mentions(attr_hint):
            reason = f" because the question asks about {attr_hint}"
        domain = self._attribute_domain_hint(attr)
        expect = f" Expect to surface some {domain} attributes from the target nodes."
        return f"Read {attr_text} from {labels} to surface concrete facts{reason}.{expect}"

    def _lowercase_leading_word(self, text: str) -> str:
        for idx, ch in enumerate(text):
            if ch.isalpha():
                return text[:idx] + ch.lower() + text[idx + 1 :]
        return text

    def _runtime_thought(self, teacher_text: str) -> str:
        if getattr(self, "_thought_mode", "full") == "runtime_neutral":
            return f"Thought: {self.agent._neutral_thought_text()}"
        return teacher_text

    def _enter_action_phase(self, thought_text: str) -> Tuple[str, Dict[str, Any], bool]:
        # Run the normal neutral branch, including its formatting, rather than
        # passing teacher text through the model-output sanitizer.
        response = None if getattr(self, "_thought_mode", "full") == "runtime_neutral" else thought_text
        return ensure_action_phase(self.env, response)

    def _runtime_input_receipt(self, prompt: str, *, phase: str) -> Optional[Dict[str, Any]]:
        if getattr(self, "_thought_mode", "full") != "runtime_neutral":
            return None
        neutral = self.agent._neutral_thought_text()
        if prompt != self.agent.current_prompt():
            raise ValueError("runtime_input_contract:prompt_mismatch")
        if phase == "action" and getattr(self.agent, "_last_thought", None) != neutral:
            raise ValueError("runtime_input_contract:action_thought_mismatch")
        if getattr(self.agent, "plan_linear", []) or getattr(self.agent, "oracle_plan_linear", []):
            raise ValueError("runtime_input_contract:runtime_plan_present")
        starting_points = copy.deepcopy(getattr(self.agent, "runtime_starting_points", {}))
        question_only = bool(getattr(self.agent, "question_only_inputs", False))
        if question_only and (any(starting_points.get(k) for k in ("anchors", "classes", "entities"))
                              or getattr(self.agent, "entity_hint", {})):
            raise ValueError("runtime_input_contract:non_public_starting_points")
        from tot.runtime_contract import capture_runtime_configuration
        return {
            "version": "runtime_neutral_v1",
            "runtime_configuration": capture_runtime_configuration(self.agent),
            "thought_sha256": hashlib.sha256(neutral.encode("utf-8")).hexdigest(),
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "question_only_inputs": question_only,
            "starting_points": starting_points,
            **({"observation_presentation": self.agent.observation_presentation.to_dict()}
               if getattr(self.agent, "observation_presentation", None) is not None else {}),
        }

    def _wrap_thought(self, text: str, hint: Optional[str] = None) -> str:
        # Guard: ensure textual thought even if caller passes non-string.
        if isinstance(text, (dict, list)):
            try:
                text = json.dumps(text, ensure_ascii=False)
            except Exception:
                text = str(text)
        clean = (text or "").strip()
        # Strip any existing 'Thought:' prefix to avoid double-wrapping.
        low = clean.lower()
        if low.startswith("thought:"):
            clean = clean[len("thought:") :].lstrip(" :")
        # If the content still looks like raw JSON/dict, fallback to a safe sentence.
        if clean.startswith("{") or clean.startswith("["):
            clean = "Execute the planned action to continue solving the question."
        if not clean:
            clean = "Execute the planned action to continue solving the question."
        if hint:
            clean = f"{clean} {hint}".strip()
        if clean[-1] not in ".!?":
            clean += "."
        return f"Thought: {clean}"
    
    def _stringify_state(self, state: Any) -> str:
        if isinstance(state, str):
            return state
        return json.dumps(state, ensure_ascii=False)

    def _append_sft_record(
        self,
        *,
        step_index: int,
        phase: str,
        state: Any,
        action_text: str,
        step_kind: Optional[str] = None,
        action_json: Optional[Dict[str, Any]] = None,
        reward: Optional[float] = None,
        done: Optional[bool] = None,
        err_code: Optional[Any] = None,
        meta: Optional[Dict[str, Any]] = None,
        observation: Optional[Any] = None,
        runtime_input_contract: Optional[Dict[str, Any]] = None,
    ) -> None:
        state_text = self._stringify_state(state)
        action_text_out = action_text
        action_json_out = copy.deepcopy(action_json) if action_json is not None else None
        observation_text = self._stringify_state(observation) if observation is not None else None
        if getattr(self, "_thought_mode", "full") == "runtime_neutral":
            neutral = self.agent._neutral_thought_text()
            if phase == "thought" and action_text != f"Thought: {neutral}":
                raise ValueError("runtime_input_contract:thought_mismatch")
            if phase == "thought":
                runtime_input_contract = self._runtime_input_receipt(state_text, phase=phase)
            if (not runtime_input_contract or runtime_input_contract.get("prompt_sha256")
                    != hashlib.sha256(state_text.encode("utf-8")).hexdigest()):
                raise ValueError("runtime_input_contract:unattested_prompt")

        # Preserve the canonical RetrieveNode action in supervision. The
        # readable _display_keyword is presentation-only and cannot replace it.
        if (
            isinstance(action_json_out, dict)
            and (action_json_out.get("name") or "").strip() == "RetrieveNode"
        ):
            action_json_out.pop("_display_keyword", None)
            try:
                action_text_out = json.dumps(action_json_out, ensure_ascii=False)
            except Exception:
                pass

        alias_view = getattr(self, "alias_view", None)
        if alias_view is not None:
            try:
                state_text = alias_view.text_to_alias(state_text)
            except Exception:
                pass
            if action_json_out is not None:
                try:
                    aliased = alias_view.action_to_alias(action_json_out)
                except Exception:
                    aliased = action_json_out
                action_json_out = aliased
                try:
                    action_text_out = json.dumps(aliased, ensure_ascii=False)
                except Exception:
                    action_text_out = action_text
            try:
                action_text_out = alias_view.text_to_alias(action_text_out)
            except Exception:
                pass
            if observation_text is not None:
                try:
                    observation_text = alias_view.text_to_alias(observation_text)
                except Exception:
                    pass

        record: Dict[str, Any] = {
            **self._schema_disclosure_provenance(),
            "qid": self.qid,
            "question": self.question,
            "step_index": step_index,
            "phase": phase,
            "state": state_text,
            "state_linear": state_text,
            "action": action_text_out,
            "execution_contract": (
                "oracle_bound"
                if bool(getattr(self.agent, "oracle_plan_runtime", False))
                else "online"
            ),
            "relation_filter_enabled": bool(
                getattr(self.agent, "relation_filter", None) is not None
            ),
            "relation_surface_policy": str(
                getattr(self.agent, "set_relation_surface_policy", "") or ""
            ),
        }
        plan_step_total = int(getattr(self, "_plan_step_total", 0) or 0)
        if runtime_input_contract is not None:
            record["runtime_input_contract"] = runtime_input_contract
        if plan_step_total > 0:
            record["plan_step_total"] = plan_step_total
        if step_kind is not None:
            record["step_kind"] = step_kind
        if alias_view is not None:
            record["alias_mode"] = getattr(self, "alias_mode", "canonical")
        if action_json_out is not None:
            record["action_json"] = action_json_out
            if alias_view is not None and action_json is not None and action_json_out != action_json:
                record["action_canonical"] = action_json
        if reward is not None:
            record["reward"] = reward
        if done is not None:
            record["done"] = bool(done)
        if err_code is not None:
            record["err_code"] = err_code
        if meta is not None:
            record["meta"] = meta
        if observation_text is not None:
            record["observation"] = observation_text
        self.records.append(record)
        warn_flag = bool(err_code)
        warn_label = err_code
        if warn_flag:
            self.warning_events.append(
                {
                    "step_index": step_index,
                    "phase": phase,
                    "err_code": warn_label,
                }
            )

    def _resolve_ref(self, ref: Any) -> Any:
        if isinstance(ref, list):
            return [self._resolve_ref(r) for r in ref]
        if isinstance(ref, tuple):
            return tuple(self._resolve_ref(list(ref)))
        if not isinstance(ref, str):
            return ref
        key = ref
        runtime_ref = (getattr(self, "plan_set_to_runtime", {}) or {}).get(key)
        if runtime_ref:
            return runtime_ref
        if key in self.sets:
            return key
        # Plan set handles and step UIDs share the same numeric spelling
        # (for example S10 versus s10).  A declared output handle keeps its
        # identity even before it has been materialised; otherwise S10 can be
        # mistaken for an upper-cased alias of step s10 and resolve to that
        # step's different output.
        declared_sets = getattr(self, "declared_plan_sets", None)
        if key in (declared_sets or set(self.uid_to_set.values())):
            return key
        if key in self.uid_to_set:
            mapped = self.uid_to_set[key]
            if mapped in self.sets:
                return mapped
            return mapped
        if key.startswith("ret:"):
            inner = key[4:]
            mapped = self.uid_to_set.get(inner)
            if mapped:
                return mapped
        if key and key[0] in {"s", "S"} and key[1:].isdigit():
            alt = "S" + key[1:]
            if alt in self.sets:
                return alt
            mapped = self.uid_to_set.get(alt) or self.uid_to_set.get(key)
            if mapped:
                return mapped
        return key

    def _public_ref(self, ref: Any, *, member_level: bool = False) -> Any:
        """Resolve a PlanIR reference directly into the public wire namespace."""

        resolver = self._resolve_member_level_ref if member_level else self._resolve_ref
        resolved = resolver(ref)
        if isinstance(resolved, list):
            return [self._public_ref(item, member_level=member_level) for item in resolved]
        if isinstance(resolved, tuple):
            return tuple(
                self._public_ref(item, member_level=member_level)
                for item in resolved
            )
        if not isinstance(resolved, str):
            return resolved
        current = getattr(self.agent, "_current", None)
        state = getattr(current, "state", None) if current is not None else None
        if not (
            isinstance(state, dict)
            and bool(getattr(self.agent, "set_id_remap", False))
        ):
            return resolved
        namespace = SetNamespace.from_state(state)
        return namespace.to_public_or_identity(resolved)

    def _public_member_ref(self, ref: Any) -> Any:
        return self._public_ref(ref, member_level=True)

    def _bind_plan_output_to_runtime(
        self,
        plan_set: Optional[str],
        meta_status: Optional[Dict[str, Any]],
    ) -> None:
        """Bind an oracle plan output to the public handle created by execution."""
        plan_ref = str(plan_set or "").strip()
        if not plan_ref or not isinstance(meta_status, dict):
            return
        internal_ref = str(meta_status.get("set") or "").strip()
        if not internal_ref:
            return

        runtime_ref = internal_ref
        state = getattr(getattr(self.agent, "_current", None), "state", None)
        if isinstance(state, dict) and getattr(self.agent, "set_id_remap", False):
            try:
                display_ref = self.agent._to_display_set_id(state, internal_ref)
            except Exception:
                display_ref = None
            if isinstance(display_ref, str) and display_ref not in {"", "<unassigned>", "?"}:
                runtime_ref = display_ref

        known_sets = getattr(self, "sets", {}) or {}
        if runtime_ref not in known_sets and internal_ref in known_sets:
            runtime_ref = internal_ref
        if runtime_ref not in known_sets:
            return
        self.plan_set_to_runtime[plan_ref] = runtime_ref

    def _resolve_member_level_ref(self, ref: Any) -> Any:
        resolved = self._resolve_ref(ref)
        if isinstance(resolved, list):
            return [self._resolve_member_level_ref(item) for item in resolved]
        if isinstance(resolved, tuple):
            return tuple(self._resolve_member_level_ref(list(resolved)))
        if isinstance(resolved, str):
            mapped = self.member_level_set_remap.get(resolved)
            if mapped:
                return mapped
        return resolved

    def _step_direct_set_usage(self, step: Dict[str, Any]) -> Tuple[str, List[str]]:
        return plan_step_set_references(
            step,
            resolve_ref=self._resolve_ref,
            typed_action_names=TYPED_ACTION_NAMES,
        )


    def _extract_members(self, members: Any) -> List[str]:
        if members is None:
            return []
        if isinstance(members, (set, tuple)):
            members = list(members)
        if not isinstance(members, list):
            return [str(members)]
        out: List[str] = []
        for item in members:
            if isinstance(item, dict):
                sig = None
                for key in ("mid", "id", "to", "src", "value"):
                    val = item.get(key)
                    if val:
                        sig = val
                        break
                if sig is None and hasattr(self.agent, "_record_signature"):
                    try:
                        sig = self.agent._record_signature(item)
                    except Exception:
                        sig = None
                if sig is not None:
                    out.append(str(sig))
                    continue
            out.append(str(item))
        return out

    def _sync_sets_from_agent(self) -> None:
        cur = getattr(self.agent, "_current", None)
        state = getattr(cur, "state", None) if cur is not None else None
        if not isinstance(state, dict):
            return
        sets_meta = state.get("sets_meta") or {}
        if not isinstance(sets_meta, dict):
            return
        self.sets_meta_state = {
            "sets_meta": sets_meta,
            "last_set_id": state.get("last_set_id"),
        }
        for name, meta in sets_meta.items():
            if not name or not isinstance(meta, dict):
                continue
            members = meta.get("members")
            if members is None:
                actual = meta.get("actual")
                if isinstance(actual, dict):
                    members = actual.get("members")
            expr = meta.get("backend_expr")
            if members is None and not isinstance(expr, dict):
                continue
            extracted = self._extract_members(members or [])
            internal_name = str(name)
            self.sets[internal_name] = extracted
            if isinstance(expr, dict):
                self.backend_exprs[internal_name] = copy.deepcopy(expr)
            if getattr(self.agent, "set_id_remap", False):
                try:
                    disp = self.agent._to_display_set_id(state, internal_name)
                except Exception:
                    disp = None
                if isinstance(disp, str) and disp and disp not in {"<unassigned>", "?"}:
                    self.sets[disp] = extracted
                    if isinstance(expr, dict):
                        self.backend_exprs[disp] = copy.deepcopy(expr)

    def _commit_predicted_set(self, prediction: Optional[Dict[str, Any]]) -> None:
        if not isinstance(prediction, dict):
            return
        produces = str(prediction.get("produces") or "").strip()
        if not produces:
            return
        if produces in self.sets:
            return
        members = prediction.get("members")
        expr = prediction.get("backend_expr")
        if members is None:
            if isinstance(expr, dict):
                self.sets[produces] = []
                self.backend_exprs[produces] = copy.deepcopy(expr)
            return
        if isinstance(members, (set, tuple)):
            members = list(members)
        if not isinstance(members, list):
            members = [members]
        self.sets[produces] = [str(m) for m in members if str(m).strip()]
        if isinstance(expr, dict):
            self.backend_exprs[produces] = copy.deepcopy(expr)

    def _next_plan_transition(self, step: Dict[str, Any]):
        bound = remap_plan_step_references(
            step, resolve_ref=self._public_ref, resolve_member_ref=self._public_member_ref,
        )
        state = getattr(getattr(self.agent, "_current", None), "state", None)
        queries = getattr(self, "retrieval_queries", None)
        return self.agent.plan_next_transition(bound, state if isinstance(state, dict) else {},
            **({"retrieval_queries": queries} if queries is not None else {}))

    def _build_history_prefix(self) -> str:
        if not self._history_summaries:
            return ""
        tail = self._history_summaries[-3:]
        templates = [
            "So far, {}",
            "Previously, {}",
            "Up to this point, {}",
            "With that done, {}",
        ]
        start_idx = len(self._history_summaries) - len(tail)
        sentences: List[str] = []
        for offset, summary in enumerate(tail):
            clean = summary.strip().rstrip(". ")
            idx = (start_idx + offset) % len(templates)
            base = templates[idx].format(self._lowercase_leading_word(clean))
            sentences.append(self._ensure_sentence(base))
        return " ".join(sentences)

    def _neutral_thought_sentence(self, *, nonce: str) -> str:
        if not self._include_thought_nonce:
            return "I should decide the next action based on the current context."
        token = hashlib.sha1(f"{self.qid}|{nonce}".encode("utf-8")).hexdigest()[:8]
        # Keep the nonce in the same sentence so GraphAgent thought sanitization
        # doesn't drop it during sentence selection.
        return f"I should decide the next action based on the current context [t={token}]."

    def _compose_recap_neutral_thought(self, recap_sentence: str, *, nonce: str) -> str:
        sentences: List[str] = []
        if recap_sentence:
            sentences.append(self._ensure_sentence(recap_sentence))
        sentences.append(self._ensure_sentence(self._neutral_thought_sentence(nonce=nonce)))
        return " ".join([s for s in sentences if s]).strip()

    def _generate_thought(
        self,
        step: Dict[str, Any],
        action: Dict[str, Any],
        next_step: Optional[Dict[str, Any]] = None,
        *,
        nonce: Optional[str] = None,
    ) -> str:
        name = action.get("name")
        text: Optional[str] = None
        context_hint = self._describe_step_context()
        if self._thought_mode == "recap_neutral":
            recap_sentence = context_hint or self._build_history_prefix()
            combined = self._compose_recap_neutral_thought(
                recap_sentence,
                nonce=nonce or f"hist-{len(self._history_summaries)}",
            )
            self._history_summaries.append(
                self._ensure_sentence("I should decide the next action based on the current context")
            )
            return combined
        if name == "RetrieveNode":
            text = self._describe_retrieve(action, step)
        elif name == "Hop":
            text = self._describe_hop(action, step)
        elif name == "Filter":
            text = self._describe_filter(action, step)
        elif name == "OrderBy":
            text = self._describe_order(action)
        elif name == "TopK":
            text = self._describe_topk(action)
        elif name in {"Union", "Intersect", "Diff"}:
            text = self._describe_set_op(name, action)
        elif name == "NodeFeature":
            text = self._describe_node_feature(action)
        elif name == "ClassSet":
            type_id = (action.get("args") or {}).get("type")
            text = f"Start from all entities of type {type_id}."
        elif name == "Count":
            from_set = (action.get("args") or {}).get("from_set")
            text = f"Count the candidates in {from_set}."
        fallback = f"Continue executing {name or 'this step'}."
        desc_sentence = text or fallback
        recap_sentence = context_hint or self._build_history_prefix()
        expect_sentence = self._build_expectation(name, action, next_step)
        fallback_sentence = self._build_fallback(name, action)
        sentences: List[str] = []
        if recap_sentence:
            sentences.append(self._ensure_sentence(recap_sentence))
        sentences.append(self._ensure_sentence(desc_sentence))
        if expect_sentence:
            sentences.append(self._ensure_sentence(expect_sentence))
        if fallback_sentence:
            sentences.append(self._ensure_sentence(fallback_sentence))
        combined = " ".join(sentences).strip()
        summary = self._ensure_sentence(text or fallback)
        self._history_summaries.append(summary)
        return combined

    def _build_ambiguous_thought(self, step: Dict[str, Any], action: Dict[str, Any], noise_meta: Dict[str, Any]) -> Optional[str]:
        """Build an ambiguous thought mentioning two plausible choices (current vs alternative)."""
        name = action.get("name")
        args = action.get("args") or {}
        alt_rel = noise_meta.get("relation")
        alt_feat = noise_meta.get("feature")
        # Only proceed if we have an alternative signal
        if name in {"Hop", "ForwardHop", "ReverseHop"}:
            rel_gt = args.get("rel")
            if not alt_rel or not rel_gt or alt_rel == rel_gt:
                return None
            return (
                f"Thought: I currently hold {self._describe_step_context() or 'the latest set'}. "
                f"Two relations look plausible: {alt_rel} (trying now) vs {rel_gt} (backup). "
                f"I will try this path first; if it is empty or odd, I will Expand back to the previous step and switch to the alternative."
            )
        if name == "NodeFeature":
            attr_gt = args.get("attr")
            if not alt_feat or not attr_gt or alt_feat == attr_gt:
                return None
            return (
                f"Thought: I have the current candidates ready. Two attributes could work: {alt_feat} (trying now) vs {attr_gt} (backup). "
                f"I will read this first; if missing or odd, I will Expand back to the previous step and try the alternative."
            )
        return None

    def _build_expectation(self, name: Optional[str], action: Dict[str, Any], next_step: Optional[Dict[str, Any]]) -> Optional[str]:
        if not name:
            return None
        args = action.get("args", {}) or {}
        if name in {"Hop", "ForwardHop", "ReverseHop"}:
            rel = args.get("rel") or ""
            direction = self._relation_direction_hint(rel) or "relevant"
            next_attr = self._next_attr_hint(next_step)
            core = f"Expect to expand into {direction} neighbors"
            if next_attr:
                core += f" and surface context for later checks on {next_attr}"
            else:
                core += " and surface candidates for later steps"
            return core + "."
        if name == "Filter":
            next_attr = self._next_attr_hint(next_step)
            if next_attr:
                return f"Expect to narrow the current set before examining {next_attr} later."
            return "Expect to narrow the current set so following steps can use it more precisely."
        if name == "OrderBy":
            next_attr = self._next_attr_hint(next_step)
            if next_attr:
                return f"Expect to reorder candidates to make later checks on {next_attr} simpler."
            return "Expect to reorder candidates so the next selection is simpler."
        if name == "TopK":
            k = args.get("k")
            return f"Keep top-{k} items to focus subsequent reasoning."
        if name in {"Union", "Intersect", "Diff"}:
            return f"Combine sets to reshape candidates before moving on."
        if name == "NodeFeature":
            attr = args.get("attr") or ""
            return f"Read {attr} to surface facts for the following decision."
        if name == "RetrieveNode":
            if "query" in args:
                return "Expect a complete candidate set and its relation and feature tree for further graph actions."
            return "Ground the query with anchor entities to start the path."
        if name == "ClassSet":
            return "Create a backend-backed class set without enumerating the full class in the prompt."
        if name == "Count":
            return "Use the backend set expression to count candidates directly."
        return None

    def _build_fallback(self, name: Optional[str], action: Dict[str, Any]) -> Optional[str]:
        if not name:
            return None
        if name in {"Hop", "ForwardHop", "ReverseHop", "Filter", "OrderBy", "TopK", "ClassSet", "Count"}:
            return "If this step is empty or looks off, I will Expand back to the previous step and try another path."
        return None

    def _relation_direction_hint(self, rel: Optional[str]) -> Optional[str]:
        if not rel:
            return None
        s = str(rel).lower()
        if any(tok in s for tok in ["education", "school", "university", "college"]):
            return "school-related"
        if any(tok in s for tok in ["person", "people", "actor", "artist", "author"]):
            return "person-related"
        if any(tok in s for tok in ["location", "place", "city", "country", "state"]):
            return "location-related"
        if any(tok in s for tok in ["film", "movie", "tv", "media", "episode", "character"]):
            return "media-related"
        if any(tok in s for tok in ["sports", "team", "athlete", "league", "coach"]):
            return "sports-related"
        if any(tok in s for tok in ["government", "politic", "office", "position", "election"]):
            return "government-related"
        return None

    def _next_attr_hint(self, next_step: Optional[Dict[str, Any]]) -> Optional[str]:
        if not isinstance(next_step, dict):
            return None
        kind = str(next_step.get("kind") or "").lower()
        if kind == "filter":
            nf = next_step.get("filter") or {}
            return nf.get("attr")
        if kind == "orderby":
            nf = next_step.get("order_by") or next_step.get("order") or {}
            return nf.get("attr")
        if kind in {"node_feature", "node_feature_scan"}:
            nf = next_step.get("node_feature_scan") or next_step.get("node_feature") or {}
            return nf.get("attr")
        # For hop/topk/others we skip exposing action/type, keep it abstract
        return None


    def _ensure_question_dir(self) -> Optional[Path]:
        if not self.text_output_dir:
            return None
        if self._question_dir is None:
            safe = _safe_qid_dirname(self.qid)
            qdir = self.text_output_dir / safe
            qdir.mkdir(parents=True, exist_ok=True)
            meta_path = qdir / "question.txt"
            meta_path.write_text(f"Question: {self.question}\n", encoding="utf-8")
            self._question_dir = qdir
        return self._question_dir

    def _write_full_log(self, records: list[dict]) -> None:
        """按 JSONL 顺序输出文本日志，每条记录一个文件，避免跳步。"""
        qdir = self._ensure_question_dir()
        if qdir is None:
            return
        # 清理旧的逐步日志
        for old in qdir.glob("step_*.txt"):
            try:
                old.unlink()
            except Exception:
                pass

        ordered = sorted(records, key=lambda r: (int(r.get("step_index", 0)), str(r.get("phase", ""))))
        for rec in ordered:
            step_idx = int(rec.get("step_index", 0))
            phase = str(rec.get("phase") or "")
            fname = qdir / f"step_{step_idx:03d}_{phase}.txt"
            lines: list[str] = [
                f"Question: {self.question}",
                f"QID: {self.qid}",
                f"Step index: {step_idx}",
                f"Phase: {phase}",
                f"Step kind: {rec.get('step_kind')}",
                "",
                "State:",
            ]
            state = rec.get("state_linear") or rec.get("state")
            lines.append(state if isinstance(state, str) else json.dumps(state, ensure_ascii=False, indent=2))
            lines.append("")
            lines.append("Action:")
            action = rec.get("action")
            lines.append(action if isinstance(action, str) else json.dumps(action, ensure_ascii=False))
            obs = rec.get("observation")
            if obs is not None:
                lines.append("")
                lines.append("Observation:")
                lines.append(obs if isinstance(obs, str) else json.dumps(obs, ensure_ascii=False))
            reward = rec.get("reward")
            if reward is not None:
                lines.append(f"Reward: {reward}")
            done = rec.get("done")
            if done is not None:
                lines.append(f"Done: {bool(done)}")
            err = rec.get("err_code")
            if err is not None:
                lines.append(f"Err code: {err}")
            fname.write_text("\n".join(str(line) for line in lines) + "\n", encoding="utf-8")

    def _write_record_logs(self) -> None:
        """为每条 record 生成单独的文本，方便逐步对照 JSONL。"""
        qdir = self._ensure_question_dir()
        if qdir is None or not self.records:
            return

        def _safe_json(obj: Any) -> str:
            try:
                return json.dumps(obj, ensure_ascii=False)
            except Exception:
                return str(obj)

        for rec in self.records:
            idx = int(rec.get("step_index", -1))
            phase = str(rec.get("phase") or "unknown")
            fname = qdir / f"step_{idx:03d}_{phase}.txt"
            lines = [
                f"Question: {self.question}",
                f"Step index: {idx}",
                f"Phase: {phase}",
                f"Step kind: {rec.get('step_kind')}",
            ]
            if "plan_step_total" in rec:
                lines.append(f"Plan step total: {rec.get('plan_step_total')}")
            lines.append("")
            lines.append("State:")
            lines.append(str(rec.get("state_linear") or rec.get("state") or ""))
            lines.append("")
            label = "Thought" if phase == "thought" else "Action"
            action_line = rec.get("action")
            if phase == "action" and isinstance(rec.get("action_json"), dict):
                action_line = _safe_json(rec.get("action_json"))
            lines.append(f"{label}: {action_line}")
            if phase == "action":
                if "reward" in rec:
                    lines.append(f"Reward: {rec.get('reward')}")
                if "done" in rec:
                    lines.append(f"Done: {rec.get('done')}")
                if "err_code" in rec:
                    lines.append(f"Err code: {rec.get('err_code')}")
            lines.append("")
            if "meta" in rec:
                lines.append(f"Meta: {_safe_json(rec.get('meta'))}")
            fname.write_text("\n".join(str(l) for l in lines).rstrip() + "\n", encoding="utf-8")


def _assert_retrieval_alignment_manifest_identity(manifest, digest):
    expected = (manifest.get("generation_args") or {}).get("retrieval_query_alignment_sha256")
    if expected != digest:
        raise ValueError("retrieval_query_alignment:manifest_identity_changed")


def _assert_answer_criterion_manifest_identity(manifest, criterion):
    expected = (manifest.get("generation_args") or {}).get("answer_criterion", "exact")
    if expected != criterion:
        raise ValueError("answer_criterion:manifest_identity_changed: use a new output path")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate graph-plan SFT data by replaying planner actions.")
    parser.add_argument(
        "--dataset-name",
        required=True,
        help="Dataset name under tot/data (e.g. CWQ, QALD9Plus, or KQAPro).",
    )
    parser.add_argument("--data-dir", type=Path, help="Override dataset directory (default: tot/data/<dataset>).")
    parser.add_argument(
        "--kg-backend",
        default="freebase_sparql",
        choices=["freebase_sparql", "wikidata_sparql", "kqapro"],
        help="Graph backend used by GraphAgent and SQL2Linear replay. Defaults to Freebase for backward compatibility.",
    )
    parser.add_argument("--freebase-sparql-url", default=os.getenv("FREEBASE_SPARQL_URL"))
    parser.add_argument("--freebase-odbc-host", default=os.getenv("FREEBASE_SQL_HOST"))
    parser.add_argument(
        "--freebase-odbc-port",
        type=int,
        default=int(os.getenv("FREEBASE_SQL_PORT", "0") or 0),
    )
    parser.add_argument("--wikidata-sparql-url", default=os.getenv("WIKIDATA_SPARQL_URL"))
    parser.add_argument("--wikidata-cache-dir", default=os.getenv("WIKIDATA_CACHE_DIR"))
    parser.add_argument("--kqapro-kb-path", default=os.getenv("KQAPRO_KB_PATH"))
    parser.add_argument("--index-dir", type=Path,
                        help="Frozen public entity index required by the retrieve_tree starting policy.")
    parser.add_argument("--retrieval-query-alignment", type=Path,
                        help="Frozen per-root question-span alignment manifest required for retrieve_tree SFT.")
    parser.add_argument("--answer-criterion", choices=["exact", "any_hit"], default="exact",
                        help="Final Freebase answer acceptance: complete exact parity, or any official answer in the executed final set.")
    parser.add_argument(
        "--execution-contract",
        choices=["oracle_bound", "online"],
        default="online",
        help=(
            "Runtime contract used while replaying gold labels. 'online' keeps the "
            "planner as a label source but disables gold-derived runtime gates, "
            "relation promotion, parameter completion, and plan-owned set IDs."
        ),
    )
    parser.add_argument(
        "--relation-filter",
        choices=["inherit", "on", "off"],
        default="off",
        help=(
            "Question-relevance relation filtering for this run. Defaults to "
            "off and ignores an ambient TOT_ENABLE_REL_FILTER. Use inherit "
            "only to reproduce legacy environment-controlled runs."
        ),
    )
    parser.add_argument(
        "--stage-budget",
        type=int,
        default=6,
        help=(
            "Per-stage action budget used by the replay environment. Use the "
            "same value as inference when online relation expansion is enabled."
        ),
    )
    parser.add_argument("--output", type=Path, default=Path("tot/sft/freebase_plan_sft.jsonl"))
    parser.add_argument(
        "--tokenizer",
        default="",
        help=(
            "Tokenizer/model path for whole-QID raw-output admission. It must "
            "be supplied together with --max-seq-len for train-ready output."
        ),
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=0,
        help="Reject a complete QID when any generated training row exceeds this limit.",
    )
    parser.add_argument(
        "--token-thinking-mode",
        choices=("inherit", "on", "off"),
        default="inherit",
        help="Qwen chat-template thinking mode used by raw-output token admission.",
    )
    parser.add_argument(
        "--token-system-text",
        default="",
        help="System text included by the shared action-SFT token contract.",
    )
    parser.add_argument(
        "--include-rejected-trajectories",
        action="store_true",
        help=(
            "Write executed records for episodes rejected by warning, parity, "
            "or validation gates. Intended only for protocol golden exports; "
            "the default training-data behavior remains accepted episodes only."
        ),
    )
    parser.add_argument(
        "--rejected-output",
        type=Path,
        default=None,
        help=(
            "Separate JSONL for rejected partial trajectories. It is only "
            "valid with --include-rejected-trajectories and defaults to "
            "<output stem>.rejected.jsonl. Rejected rows are never written "
            "to --output."
        ),
    )
    parser.add_argument(
        "--validation-manifest-output",
        type=Path,
        default=None,
        help=(
            "Run-level command/environment/source/snapshot manifest. Defaults "
            "to <output>.validation_manifest.json."
        ),
    )
    parser.add_argument(
        "--freebase-snapshot-path",
        default=os.getenv("FREEBASE_SNAPSHOT_PATH"),
        help=(
            "Virtuoso DB file used to derive the Freebase snapshot fingerprint. "
            "Defaults to FREEBASE_SNAPSHOT_PATH, then known local DB paths."
        ),
    )
    parser.add_argument("--text-output", type=Path, help="Optional human-readable log file for quick inspection.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from an existing output JSONL by appending new records and skipping already completed qids.",
    )
    parser.add_argument(
        "--resume-retry-err-code",
        action="append",
        default=[],
        help=(
            "On --resume, atomically remove exclusions carrying this retryable "
            "error code from shard warnings/filter stats so those QIDs run again. "
            "May be repeated."
        ),
    )
    parser.add_argument(
        "--resume-retry-token",
        default="",
        help=(
            "Stable incident token making --resume-retry-err-code a one-time "
            "per-shard migration across coordinator restarts."
        ),
    )
    parser.add_argument(
        "--resume-retry-stale-heartbeat-only",
        action="store_true",
        help=(
            "Restrict --resume-retry-err-code cleanup to the QID in this "
            "shard's stale running heartbeat. This avoids retrying unrelated "
            "historical timeouts after a shared backend incident."
        ),
    )
    parser.add_argument(
        "--warn-qids-output",
        type=Path,
        help="File to write questions filtered due to warnings (JSONL; defaults to <output>.warnings.jsonl).",
    )
    parser.add_argument(
        "--filter-stats-output",
        type=Path,
        default=None,
        help=(
            "Optional JSONL diagnostics for ALL processed questions (kept/excluded), "
            "including plan hop/relation/template breakdown."
        ),
    )
    parser.add_argument(
        "--diag-anchor-degree",
        action="store_true",
        help=(
            "Also query anchor node relation degrees via gfunc.list_relations_with_counts "
            "(slower, but enables high-degree-node breakdown)."
        ),
    )
    parser.add_argument(
        "--diag-anchor-degree-max-anchors",
        type=int,
        default=3,
        help="Max number of retrieve anchors to profile per question when --diag-anchor-degree is set.",
    )
    parser.add_argument(
        "--diag-high-degree-threshold",
        type=int,
        default=80,
        help="Threshold on relation_degree to mark an anchor as high-degree in diagnostics.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Number of questions to process (0 = all).")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument(
        "--question-timeout-seconds",
        type=float,
        default=float(os.getenv("TOT_SFT_QUESTION_TIMEOUT_SECONDS", "0") or 0),
        help=(
            "Soft per-question wall-clock timeout in seconds (0 disables). "
            "Timed-out questions are written to the warning JSONL with err_code=question_timeout and skipped."
        ),
    )
    parser.add_argument(
        "--hard-question-timeout-seconds",
        type=float,
        default=float(os.getenv("TOT_SFT_HARD_QUESTION_TIMEOUT_SECONDS", "0") or 0),
        help=(
            "Coordinator hard per-question timeout for --parallel-workers. "
            "If 0, parallel mode uses --question-timeout-seconds as the hard watchdog timeout. "
            "The coordinator kills and resumes a stuck shard, writing err_code=question_timeout_hard."
        ),
    )
    parser.add_argument("--llm_backend", choices=["openai", "hf_local", "hf_chat", "constant"], default="openai")
    parser.add_argument("--llm_version", default="gpt-3.5-turbo")
    parser.add_argument("--openai_api_key", default=None, help="OpenAI API Key (or use OPENAI_API_KEY env).")
    parser.add_argument("--model_path", default=None, help="Local HF model path for hf_local/hf_chat.")
    parser.add_argument(
        "--constant-thought",
        default="Thought: Following planner instructions.",
        help="Thought text used when --llm_backend constant.",
    )
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--lora_dir", default=None, help="Optional LoRA dir/repo for hf backends.")
    parser.add_argument("--peft_subfolder", default=None)
    parser.add_argument("--peft_revision", default=None)
    parser.add_argument("--merge_lora", action="store_true")
    parser.add_argument("--save_merged_to", default=None)
    parser.add_argument(
        "--expand-diagnostics-output",
        type=Path,
        default=None,
        help="JSONL diagnostics for expand injection attempts (defaults to <output>.expand_diag.jsonl).",
    )
    parser.add_argument(
        "--plan-retrieve-use-mid",
        action="store_true",
        help="Use planner anchor MIDs as RetrieveNode keywords to skip keyword search.",
    )
    parser.add_argument(
        "--hide-plan-in-prompt",
        action="store_true",
        help="Suppress planner stage progress/hints in rendered prompts while keeping the planner active.",
    )
    parser.add_argument(
        "--enforce-duplicate-thought",
        action="store_true",
        help="Keep GraphAgent duplicate-thought validation. Default disables it for rollouts.",
    )
    parser.add_argument(
        "--schema-alias-modes",
        nargs="+",
        default=["canonical"],
        help="Schema alias modes to sample from (prop_only, short, nl, dbpedia, id). Include canonical to keep originals.",
    )
    parser.add_argument(
        "--schema-alias-ratio",
        type=float,
        default=0.0,
        help="Probability to replace canonical relations with aliases when dumping SFT (0 disables).",
    )
    parser.add_argument(
        "--schema-alias-map-out",
        type=Path,
        help="Optional path to save the alias tables used for this run (JSON). Defaults to <output>.alias_map.json when ratio>0.",
    )
    parser.add_argument(
        "--schema-alias-id-map",
        type=Path,
        help="Optional canonical->id JSON mapping for alias mode 'id'.",
    )
    parser.add_argument(
        "--schema-alias-id-prefix",
        default="r",
        help="Prefix when synthesizing id-style aliases.",
    )
    parser.add_argument(
        "--skip-qids-file",
        type=Path,
        help="Optional file containing question IDs to skip (one per line).",
    )
    parser.add_argument(
        "--only-qids-file",
        type=Path,
        help="Optional file containing question IDs to process exclusively; when set, other questions are skipped.",
    )
    parser.add_argument(
        "--parallel-workers",
        type=int,
        default=1,
        help="Spawn N worker processes automatically (each handles one shard).",
    )
    parser.add_argument(
        "--parallel-concurrency",
        type=int,
        default=0,
        help=(
            "Maximum simultaneously active shards (0 = --parallel-workers). "
            "Keeping the shard count fixed allows a crash-recovery run to use "
            "one active worker without changing resume ownership."
        ),
    )
    parser.add_argument(
        "--parallel-index",
        type=int,
        default=None,
        help="Shard index for manual splitting (0-based, use with --parallel-total).",
    )
    parser.add_argument(
        "--parallel-total",
        type=int,
        default=None,
        help="Total shard count when using --parallel-index for manual parallelism.",
    )
    parser.add_argument(
        "--backend-health-watchdog",
        action="store_true",
        help=(
            "In the parallel coordinator, treat an exited lock-file PID as "
            "authoritative process death; when PID identity is unavailable, "
            "fall back to dead SQL/HTTP ports."
        ),
    )
    parser.add_argument(
        "--backend-lock-file",
        type=Path,
        default=None,
        help=(
            "Virtuoso lock file containing VIRT_PID. Defaults to virtuoso.lck "
            "beside --freebase-snapshot-path."
        ),
    )
    parser.add_argument(
        "--backend-events-output",
        type=Path,
        default=None,
        help="Run-level JSONL audit for backend process-death incidents.",
    )
    parser.add_argument(
        "--backend-healthcheck-seconds",
        type=float,
        default=2.0,
        help="Seconds between backend health checks when the watchdog is enabled.",
    )
    parser.add_argument(
        "--backend-healthcheck-failures",
        type=int,
        default=3,
        help="Consecutive confirmed process-death checks required before exit 75.",
    )
    parser.add_argument(
        "--noise-enable",
        action="store_true",
        help="Enable noise injection during replay (uses NoiseManager profile).",
    )
    parser.add_argument(
        "--noise-prob",
        type=float,
        default=0.3,
        help="Base probability for noise per step (applied to hop/node_feature/retrieve).",
    )
    parser.add_argument(
        "--noise-chain-len",
        type=int,
        default=2,
        help="Noise chain length (number of consecutive noisy steps).",
    )
    parser.add_argument(
        "--noise-expose-mode",
        choices=["soft", "hard", "real", "strip"],
        default="soft",
        help="Exposure mode at the end of a noise chain.",
    )
    parser.add_argument(
        "--noise-expose-hint",
        action="store_true",
        help="Append a hint line when noise exposure happens.",
    )
    parser.add_argument(
        "--hf-upload-repo",
        default=None,
        help="HuggingFace dataset repo to upload partial outputs for durability (e.g. user/repo).",
    )
    parser.add_argument(
        "--hf-upload-subdir",
        default=None,
        help="Optional subdirectory inside the HF repo (e.g. CWQ_CP).",
    )
    parser.add_argument(
        "--hf-upload-token",
        default=os.getenv("HF_TOKEN"),
        help="Token for HuggingFace Hub uploads (defaults to HF_TOKEN env).",
    )
    parser.add_argument(
        "--hf-upload-batch-questions",
        type=int,
        default=0,
        help="Upload to HF after this many successfully generated questions across all workers.",
    )
    args = parser.parse_args()
    if args.answer_criterion == "any_hit" and profile_registry.resolve(
            args.dataset_name.lower(), backend=args.kg_backend).answer_adapter != "freebase_denotation":
        parser.error("--answer-criterion any_hit requires the Freebase denotation adapter")

    from tot.runtime_starting_points import resolve_starting_point_policy
    query_sft = resolve_starting_point_policy().query_retrieval
    if query_sft and args.retrieval_query_alignment is None:
        parser.error("retrieve_tree SFT requires --retrieval-query-alignment; canonical names are reference validation only")
    if args.retrieval_query_alignment is not None and not query_sft:
        parser.error("--retrieval-query-alignment requires the retrieve_tree starting-point policy")
    retrieval_alignments = None
    args.retrieval_query_alignment_sha256 = None
    if args.retrieval_query_alignment is not None:
        from tot.sft.retrieval_query_alignment import load_alignment_manifest
        alignment_bytes = args.retrieval_query_alignment.read_bytes()
        retrieval_alignments = load_alignment_manifest(args.retrieval_query_alignment)
        if args.retrieval_query_alignment.read_bytes() != alignment_bytes:
            raise ValueError("retrieval_query_alignment:manifest_changed_during_load")
        args.retrieval_query_alignment_sha256 = hashlib.sha256(alignment_bytes).hexdigest()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.schema_alias_ratio < 0 or args.schema_alias_ratio > 1:
        raise ValueError("--schema-alias-ratio must be between 0 and 1.")
    if float(args.question_timeout_seconds or 0.0) < 0:
        raise ValueError("--question-timeout-seconds must be >= 0.")
    if float(args.hard_question_timeout_seconds or 0.0) < 0:
        raise ValueError("--hard-question-timeout-seconds must be >= 0.")
    if int(args.parallel_workers or 0) <= 0:
        raise ValueError("--parallel-workers must be > 0.")
    if int(args.parallel_concurrency or 0) < 0:
        raise ValueError("--parallel-concurrency must be >= 0.")
    if (
        int(args.parallel_concurrency or 0) > 0
        and int(args.parallel_concurrency) > int(args.parallel_workers)
    ):
        raise ValueError("--parallel-concurrency cannot exceed --parallel-workers.")
    if float(args.backend_healthcheck_seconds or 0.0) <= 0:
        raise ValueError("--backend-healthcheck-seconds must be > 0.")
    if int(args.backend_healthcheck_failures or 0) <= 0:
        raise ValueError("--backend-healthcheck-failures must be > 0.")
    if args.backend_health_watchdog and str(args.kg_backend or "") != "freebase_sparql":
        raise ValueError("--backend-health-watchdog requires --kg-backend freebase_sparql.")
    if (
        args.backend_health_watchdog
        and args.parallel_index is None
        and int(args.parallel_workers or 0) <= 1
    ):
        raise ValueError(
            "--backend-health-watchdog requires a parallel coordinator "
            "(--parallel-workers > 1)."
        )
    if args.backend_health_watchdog and args.parallel_index is not None:
        commit_env_values = (
            str(os.getenv(_QidArtifactCommitProtocol.CANDIDATE_PATH_ENV) or "").strip(),
            str(os.getenv(_QidArtifactCommitProtocol.PROMOTED_PATH_ENV) or "").strip(),
            str(os.getenv(_QidArtifactCommitProtocol.LAUNCH_TOKEN_ENV) or "").strip(),
        )
        if not all(commit_env_values):
            raise ValueError(
                "backend-watchdog shard requires candidate/promoted/token "
                "QID artifact commit environment from its coordinator."
            )
    if args.backend_health_watchdog and args.hf_upload_repo:
        raise ValueError(
            "--backend-health-watchdog does not support irreversible incremental "
            "HF uploads; upload only after generation completes."
        )
    if args.backend_health_watchdog and args.text_output is not None:
        raise ValueError(
            "--backend-health-watchdog does not support non-transactional "
            "--text-output directories."
        )
    tokenizer_path = str(args.tokenizer or "").strip()
    token_max_seq_len = int(args.max_seq_len or 0)
    if bool(tokenizer_path) != bool(token_max_seq_len > 0):
        raise ValueError(
            "--tokenizer and a positive --max-seq-len must be supplied together"
        )

    base_out_path = args.output
    hf_progress_path: Optional[Path] = None
    if args.hf_upload_repo:
        if args.hf_upload_batch_questions <= 0:
            raise ValueError("--hf-upload-batch-questions must be > 0 when using --hf-upload-repo.")
        hf_progress_path = _derive_upload_state_path(base_out_path)
        if args.parallel_index is None and not args.resume:
            hf_progress_path.parent.mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(FileNotFoundError):
                hf_progress_path.unlink()

    out_path = args.output
    if args.rejected_output is not None and not args.include_rejected_trajectories:
        raise ValueError(
            "--rejected-output requires --include-rejected-trajectories"
        )
    rejected_output_path = (
        args.rejected_output
        if args.include_rejected_trajectories
        else None
    )
    if args.include_rejected_trajectories and rejected_output_path is None:
        rejected_output_path = _derive_rejected_output_path(out_path)
    warn_output_path = args.warn_qids_output
    filter_stats_output_path = args.filter_stats_output
    expand_diag_output_path = args.expand_diagnostics_output
    if warn_output_path is None:
        warn_output_path = _derive_debug_output_path(out_path, ".warnings.jsonl")
    profile_output_path = _derive_debug_output_path(out_path, ".profile.jsonl")
    grouping_llm_calls_output_path = _derive_debug_output_path(out_path, ".grouping_llm_calls.jsonl")
    if expand_diag_output_path is None:
        expand_diag_output_path = _derive_debug_output_path(out_path, ".expand_diag.jsonl")
    validation_manifest_output_path = (
        args.validation_manifest_output
        or _derive_debug_output_path(base_out_path, ".validation_manifest.json")
    )
    backend_events_output_path = (
        args.backend_events_output
        or _derive_debug_output_path(base_out_path, ".backend_events.jsonl")
    )
    backend_lock_path = args.backend_lock_file
    if backend_lock_path is None and args.freebase_snapshot_path:
        backend_lock_path = Path(args.freebase_snapshot_path).with_name("virtuoso.lck")
    if (
        args.backend_health_watchdog
        and args.parallel_index is None
        and backend_lock_path is None
    ):
        raise ValueError(
            "--backend-health-watchdog requires --backend-lock-file or "
            "--freebase-snapshot-path so Virtuoso PID health can be verified."
        )
    inherited_manifest_path = str(
        os.getenv("TOT_SFT_VALIDATION_MANIFEST_PATH") or ""
    ).strip()
    run_manifest: Dict[str, Any]
    previous_manifest: Dict[str, Any] = {}
    from tot.runtime_contract import history_policy_for_arguments, history_policy_from_record
    requested_history = history_policy_for_arguments(vars(args))
    try:
        member_max_chars = max(0, int(os.getenv("TOT_SET_DETAIL_GATE_MAX_CHARS", "12000")))
    except ValueError:
        member_max_chars = 12000
    presentation_policy = ObservationPresentationPolicy.resolve(
        profile_registry.resolve(args.dataset_name.lower(), backend=args.kg_backend),
        member_max_chars=member_max_chars,
    )
    if inherited_manifest_path and Path(inherited_manifest_path).is_file():
        run_manifest = json.loads(
            Path(inherited_manifest_path).read_text(encoding="utf-8")
        )
        _assert_retrieval_alignment_manifest_identity(run_manifest, args.retrieval_query_alignment_sha256)
        _assert_answer_criterion_manifest_identity(run_manifest, args.answer_criterion)
        if history_policy_from_record(run_manifest) != requested_history:
            raise ValueError("worker_history_policy_mismatch")
        presentation_policy = presentation_policy.restore(run_manifest.get("observation_presentation"))
        validation_manifest_output_path = (
            _derive_shard_file(Path(inherited_manifest_path), int(args.parallel_index))
            if args.parallel_index is not None else Path(inherited_manifest_path)
        )
    else:
        manifest_path = validation_manifest_output_path
        if args.parallel_index is not None:
            manifest_path = _derive_shard_file(manifest_path, int(args.parallel_index))
        if args.resume:
            previous_manifest = (json.loads(manifest_path.read_text(encoding="utf-8"))
                                 if manifest_path.is_file() else {})
            if (previous_manifest or (out_path.is_file() and out_path.stat().st_size)):
                _assert_retrieval_alignment_manifest_identity(previous_manifest, args.retrieval_query_alignment_sha256)
                _assert_answer_criterion_manifest_identity(previous_manifest, args.answer_criterion)
                if history_policy_from_record(previous_manifest) != requested_history:
                    raise ValueError("resume_history_policy_mismatch: use a new output path")
            presentation_policy = presentation_policy.restore(previous_manifest.get("observation_presentation"))
        repo_root = Path(__file__).resolve().parents[2]
        run_manifest = build_run_manifest(
            repo_root=repo_root,
            kg_backend=args.kg_backend,
            args=vars(args),
            argv=sys.argv,
            environ=os.environ,
            freebase_snapshot_path=args.freebase_snapshot_path,
        )
        run_manifest = bind_observation_presentation_manifest(run_manifest, presentation_policy)
        if previous_manifest.get("runtime_configuration"):
            # Validate against the actual agent below; never overwrite the
            # source contract before checking it during resume.
            run_manifest["runtime_configuration"] = previous_manifest["runtime_configuration"]
            from tot.sft.validation_certificate import sha256_json
            run_manifest.pop("manifest_id", None)
            run_manifest["manifest_id"] = sha256_json(run_manifest)
        _atomic_write_json(manifest_path, run_manifest)
        validation_manifest_output_path = manifest_path

    snapshot_hash = str(
        ((run_manifest.get("freebase_snapshot") or {}).get("hash")) or ""
    ).strip()
    if snapshot_hash:
        os.environ["TOT_FREEBASE_SNAPSHOT_HASH"] = snapshot_hash

    only_qids = _load_qid_allowlist(args.only_qids_file)

    if args.parallel_index is None and args.parallel_workers > 1:
        total = args.parallel_workers
        concurrency = int(args.parallel_concurrency or total)
        filtered_args = _strip_parallel_tokens(sys.argv[1:])
        hard_timeout_seconds = float(args.hard_question_timeout_seconds or 0.0)
        if hard_timeout_seconds <= 0:
            hard_timeout_seconds = float(args.question_timeout_seconds or 0.0)
        shard_outputs: List[Path] = []
        shard_rejected_outputs: List[Path] = []
        shard_warnings: List[Path] = []
        shard_filter_stats: List[Path] = []
        shard_expand_diag: List[Path] = []
        shard_profiles: List[Path] = []
        shard_grouping_llm_calls: List[Path] = []
        shard_heartbeats: List[Path] = []
        shard_commit_candidates: List[Path] = []
        shard_commit_promoted: List[Path] = []
        profile_commit_enabled = _trace_level_is_enabled(
            os.getenv("TOT_PROFILE_LEVEL", "off")
        )
        grouping_commit_enabled = _trace_level_is_enabled(
            _grouping_llm_calls_level()
        )
        coordinator: Optional[HFUploadManager] = None
        last_uploaded_generation = -1
        if args.hf_upload_repo and hf_progress_path is not None:
            coordinator = HFUploadManager(
                repo_id=args.hf_upload_repo,
                subdir=args.hf_upload_subdir,
                batch_questions=args.hf_upload_batch_questions,
                token=args.hf_upload_token,
                progress_path=hf_progress_path,
                shard_label="coordinator",
                local_output_path=out_path,
                output_handle=None,
                warn_output_path=warn_output_path,
            )
        logging.info(
            "Preparing %d shards with concurrency=%d (base output=%s)",
            total,
            concurrency,
            out_path,
        )
        if args.backend_health_watchdog:
            logging.info(
                "Freebase backend watchdog enabled: interval=%.1fs failures=%d lock=%s",
                float(args.backend_healthcheck_seconds),
                int(args.backend_healthcheck_failures),
                backend_lock_path,
            )
        if hard_timeout_seconds > 0:
            logging.info(
                "Parallel hard question watchdog enabled: %.1fs. Stuck shards will be killed, marked question_timeout_hard, and resumed.",
                hard_timeout_seconds,
            )
        for shard_id in range(total):
            shard_output, shard_warn, _ = _derive_shard_artifacts(
                out_path, warn_output_path, args.text_output, shard_id
            )
            shard_outputs.append(shard_output)
            if rejected_output_path is not None:
                shard_rejected_outputs.append(
                    _derive_shard_file(rejected_output_path, shard_id)
                )
            shard_warnings.append(shard_warn)
            if filter_stats_output_path is not None:
                shard_filter_stats.append(_derive_shard_file(filter_stats_output_path, shard_id))
            if expand_diag_output_path is not None:
                shard_expand_diag.append(_derive_shard_file(expand_diag_output_path, shard_id))
            shard_profiles.append(_derive_shard_file(profile_output_path, shard_id))
            shard_grouping_llm_calls.append(_derive_shard_file(grouping_llm_calls_output_path, shard_id))
            shard_heartbeats.append(_derive_shard_sidecar_file(out_path, shard_id, ".heartbeat.json"))
            shard_commit_candidates.append(
                _derive_shard_sidecar_file(out_path, shard_id, ".qid_commit.candidate.json")
            )
            shard_commit_promoted.append(
                _derive_shard_sidecar_file(out_path, shard_id, ".qid_commit.promoted.json")
            )

        worker_commit_tokens: Dict[subprocess.Popen, str] = {}
        launch_baseline_candidates: Dict[int, Dict[str, Any]] = {}

        def _build_shard_cmd(shard_id: int, *, force_resume: bool = False) -> List[str]:
            cmd_args = _argv_with_flag(filtered_args, "--resume") if force_resume else list(filtered_args)
            return (
                [sys.executable, "-m", "tot.sft.generate_freebase_plan_sft"]
                + cmd_args
                + [
                    f"--parallel-index={shard_id}",
                    f"--parallel-total={total}",
                ]
            )

        def _build_shard_env(shard_id: int, *, commit_token: str = "") -> Dict[str, str]:
            env = os.environ.copy()
            env["TOT_PARALLEL_SHARD"] = str(shard_id)
            env["TOT_SFT_VALIDATION_MANIFEST_PATH"] = str(
                validation_manifest_output_path.resolve()
            )
            if 0 <= shard_id < len(shard_heartbeats):
                env["TOT_SFT_QID_HEARTBEAT_PATH"] = str(shard_heartbeats[shard_id])
            if args.backend_health_watchdog:
                env[_QidArtifactCommitProtocol.CANDIDATE_PATH_ENV] = str(
                    shard_commit_candidates[shard_id]
                )
                env[_QidArtifactCommitProtocol.PROMOTED_PATH_ENV] = str(
                    shard_commit_promoted[shard_id]
                )
                env[_QidArtifactCommitProtocol.LAUNCH_TOKEN_ENV] = str(commit_token)
            if args.hf_upload_repo:
                env["TOT_COORDINATED_HF_UPLOAD"] = "1"
            return env

        def _start_shard(shard_id: int, *, force_resume: bool = False) -> subprocess.Popen:
            shard_cmd = _build_shard_cmd(shard_id, force_resume=force_resume)
            commit_token = (
                f"{os.getpid()}-{int(shard_id)}-{time.time_ns()}"
                if args.backend_health_watchdog
                else ""
            )
            launch_baseline_candidates.pop(shard_id, None)
            env = _build_shard_env(shard_id, commit_token=commit_token)
            if force_resume:
                logging.info("Restarting shard %d with --resume after hard timeout", shard_id)
            proc = subprocess.Popen(shard_cmd, env=env)
            if args.backend_health_watchdog:
                worker_commit_tokens[proc] = commit_token
            return proc

        def _terminate_shard_process(proc: subprocess.Popen, *, grace_seconds: float = 10.0) -> None:
            if proc.poll() is not None:
                return
            with contextlib.suppress(Exception):
                proc.terminate()
            try:
                proc.wait(timeout=max(0.1, float(grace_seconds)))
            except subprocess.TimeoutExpired:
                with contextlib.suppress(Exception):
                    proc.kill()
                with contextlib.suppress(Exception):
                    proc.wait(timeout=5.0)

        def _hard_timeout_heartbeat(proc: subprocess.Popen, shard_id: int) -> Optional[Dict[str, Any]]:
            if hard_timeout_seconds <= 0 or not (0 <= shard_id < len(shard_heartbeats)):
                return None
            heartbeat = _read_json_file(shard_heartbeats[shard_id])
            if not isinstance(heartbeat, dict):
                return None
            if str(heartbeat.get("status") or "") != "running":
                return None
            try:
                hb_pid = int(heartbeat.get("pid") or -1)
            except Exception:
                hb_pid = -1
            if hb_pid != int(proc.pid):
                return None
            try:
                started_wall = float(heartbeat.get("started_wall_time"))
            except Exception:
                return None
            elapsed = time.time() - started_wall
            if elapsed <= hard_timeout_seconds:
                return None
            heartbeat["elapsed_seconds"] = round(max(0.0, elapsed), 3)
            return heartbeat

        def _active_heartbeat_snapshot(
            active_processes: Mapping[subprocess.Popen, int],
        ) -> List[Dict[str, Any]]:
            snapshots: List[Dict[str, Any]] = []
            for active_proc, active_shard_id in active_processes.items():
                if not (0 <= active_shard_id < len(shard_heartbeats)):
                    continue
                heartbeat = _read_json_file(shard_heartbeats[active_shard_id])
                if not isinstance(heartbeat, dict):
                    continue
                try:
                    heartbeat_pid = int(heartbeat.get("pid") or -1)
                except Exception:
                    heartbeat_pid = -1
                if (
                    heartbeat_pid != int(active_proc.pid)
                    or str(heartbeat.get("status") or "") != "running"
                ):
                    continue
                snapshot = copy.deepcopy(heartbeat)
                snapshot["shard_id"] = int(active_shard_id)
                snapshot["worker_pid"] = int(active_proc.pid)
                snapshots.append(snapshot)
            return snapshots

        # Workers continue to own validation/truncation/resume of old files.
        # Otherwise skipping a fresh non-resume worker could merge stale rows
        # from an earlier invocation at the same output path.
        artifact_groups = (
            shard_outputs, shard_rejected_outputs, shard_warnings, shard_filter_stats,
            shard_expand_diag, shard_profiles, shard_grouping_llm_calls,
            shard_heartbeats, shard_commit_candidates, shard_commit_promoted,
        )
        existing_shard_ids = {
            index for index in range(total)
            if any(index < len(paths) and paths[index].exists() for paths in artifact_groups)
            or _derive_shard_file(validation_manifest_output_path, index).exists()
            or (args.text_output is not None and (args.text_output / f"shard_{index}").exists())
        }
        pending_shards = _coordinator_shard_ids(
            data_dir=args.data_dir or (Path("tot") / "data" / args.dataset_name),
            dataset_name=args.dataset_name, backend=args.kg_backend,
            total=total, only_qids=only_qids, existing_shard_ids=existing_shard_ids,
        )
        logging.info("Scheduled original shard IDs %s of %d; only-list size=%d",
                     pending_shards, total, len(only_qids))
        exit_code = 0
        active: Dict[subprocess.Popen, int] = {}
        promoted_artifact_commits: Dict[int, Dict[str, Any]] = {}

        def _shard_commit_artifact_paths(shard_id: int) -> Dict[str, Path]:
            return _QidArtifactCommitProtocol.artifact_paths(
                trajectories=shard_outputs[shard_id],
                warnings=shard_warnings[shard_id],
                filter_stats=(
                    shard_filter_stats[shard_id]
                    if 0 <= shard_id < len(shard_filter_stats)
                    else None
                ),
                rejected_trajectories=(
                    shard_rejected_outputs[shard_id]
                    if 0 <= shard_id < len(shard_rejected_outputs)
                    else None
                ),
                expand_diagnostics=(
                    shard_expand_diag[shard_id]
                    if 0 <= shard_id < len(shard_expand_diag)
                    else None
                ),
                profile=(shard_profiles[shard_id] if profile_commit_enabled else None),
                grouping_llm_calls=(
                    shard_grouping_llm_calls[shard_id]
                    if grouping_commit_enabled
                    else None
                ),
            )

        def _read_commit_candidates_before_probe() -> Dict[int, Dict[str, Any]]:
            candidates: Dict[int, Dict[str, Any]] = {}
            for proc, shard_id in active.items():
                launch_token = worker_commit_tokens.get(proc)
                if not launch_token:
                    raise RuntimeError(
                        f"missing QID artifact launch token for shard {shard_id} pid={proc.pid}"
                    )
                candidate = _QidArtifactCommitProtocol.read_candidate(
                    shard_commit_candidates[shard_id],
                    expected_launch_token=launch_token,
                    expected_worker_pid=proc.pid,
                    expected_shard_id=shard_id,
                    expected_artifact_paths=_shard_commit_artifact_paths(shard_id),
                )
                if candidate is not None:
                    candidates[shard_id] = candidate
                    if (
                        str(candidate.get("kind") or "") == "baseline"
                        and int(candidate.get("sequence", -1)) == 0
                    ):
                        launch_baseline_candidates[shard_id] = copy.deepcopy(candidate)
            return candidates

        def _promote_commit_candidates(
            candidates: Mapping[int, Dict[str, Any]],
            health: Mapping[str, Any],
        ) -> None:
            for shard_id, candidate in candidates.items():
                previous = promoted_artifact_commits.get(shard_id)
                # A restarted worker owns a fresh sequence beginning at its
                # baseline; never compare it with the prior process launch.
                if (
                    previous is not None
                    and str(previous.get("launch_token") or "")
                    != str(candidate.get("launch_token") or "")
                ):
                    previous = None
                promoted = _QidArtifactCommitProtocol.promote_candidate(
                    candidate,
                    health=health,
                    previous=previous,
                )
                promoted_artifact_commits[shard_id] = promoted
                _atomic_write_json(shard_commit_promoted[shard_id], promoted)

        def _rollback_shard_to_promoted_commit(shard_id: int) -> Dict[str, Any]:
            commit = promoted_artifact_commits.get(shard_id)
            if commit is None:
                # The worker cannot start its first QID until seq=0 is health-
                # promoted.  Therefore its launch baseline remains a safe
                # rollback point even if the backend is already dead on the
                # very first probe and no promotion was possible.
                commit = launch_baseline_candidates.get(shard_id)
            if commit is None:
                raise RuntimeError(
                    f"no backend-health-promoted QID commit for active shard {shard_id}"
                )
            _QidArtifactCommitProtocol.rollback(
                commit,
                expected_artifact_paths=_shard_commit_artifact_paths(shard_id),
            )
            return commit

        def _rollback_all_active_shards() -> List[Dict[str, Any]]:
            plans: List[
                Tuple[
                    subprocess.Popen,
                    int,
                    Dict[str, Any],
                    List[Tuple[str, Path, int]],
                ]
            ] = []
            # Preflight every file in every active shard before the first
            # truncate, so deterministic registry/path failures cannot create
            # a partially rolled-back multi-worker incident.
            for proc, shard_id in list(active.items()):
                commit = promoted_artifact_commits.get(shard_id)
                if commit is None:
                    commit = launch_baseline_candidates.get(shard_id)
                if commit is None:
                    raise RuntimeError(
                        f"no backend-health-promoted QID commit for active shard {shard_id}"
                    )
                targets = _QidArtifactCommitProtocol.preflight_rollback(
                    commit,
                    expected_artifact_paths=_shard_commit_artifact_paths(shard_id),
                )
                plans.append((proc, shard_id, commit, targets))
            for _proc, _shard_id, _commit, targets in plans:
                _QidArtifactCommitProtocol.apply_rollback_targets(targets)
            return [
                {
                    "status": "ok",
                    "shard_id": int(shard_id),
                    "worker_pid": int(proc.pid),
                    "sequence": int(commit.get("sequence", -1)),
                    "qid": commit.get("qid"),
                    "file_count": len(dict(commit.get("artifacts") or {})),
                }
                for proc, shard_id, commit, _targets in plans
            ]

        def _fail_closed_commit_protocol(exc: BaseException) -> None:
            logging.error("QID artifact commit protocol failed closed: %s", exc)
            for proc in list(active):
                _terminate_shard_process(proc)
            _append_jsonl_path(
                backend_events_output_path,
                {
                    "event": "qid_artifact_commit_protocol_failed",
                    "detected_wall_time": time.time(),
                    "error": f"{type(exc).__name__}: {exc}",
                    "active_workers": [
                        {"worker_pid": int(proc.pid), "shard_id": int(shard_id)}
                        for proc, shard_id in active.items()
                    ],
                },
            )
            active.clear()
            worker_commit_tokens.clear()
            launch_baseline_candidates.clear()
            raise SystemExit(74)

        def _record_backend_unhealthy_and_exit(
            health: Mapping[str, Any],
            *,
            detected_during: str,
            consecutive_failures: int = 1,
            first_detected_wall_time: Optional[float] = None,
        ) -> None:
            for proc in list(active):
                _terminate_shard_process(proc)
            incident: Dict[str, Any] = {
                "event": "backend_unhealthy",
                "detected_wall_time": time.time(),
                "first_detected_wall_time": first_detected_wall_time,
                "detected_during": str(detected_during),
                "consecutive_failures": int(consecutive_failures),
                "health": dict(health),
                "active_workers": [
                    {"worker_pid": int(proc.pid), "shard_id": int(shard_id)}
                    for proc, shard_id in active.items()
                ],
                "inflight": _active_heartbeat_snapshot(active),
            }
            try:
                rollback_results = _rollback_all_active_shards()
                incident["artifact_rollback"] = {
                    "status": "ok",
                    "shards": rollback_results,
                }
            except Exception as exc:
                incident["artifact_rollback"] = {
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            _append_jsonl_path(backend_events_output_path, incident)
            active.clear()
            worker_commit_tokens.clear()
            launch_baseline_candidates.clear()
            promoted_artifact_commits.clear()
            raise SystemExit(74)

        def _fill_active_slots() -> None:
            while pending_shards and len(active) < concurrency and exit_code == 0:
                shard_id = pending_shards.pop(0)
                active[_start_shard(shard_id)] = shard_id

        def _current_backend_health() -> Dict[str, Any]:
            return _freebase_backend_health(
                odbc_host=str(args.freebase_odbc_host or "localhost"),
                odbc_port=args.freebase_odbc_port,
                sparql_url=str(args.freebase_sparql_url or ""),
                lock_path=backend_lock_path,
            )

        def _record_backend_death_and_exit(
            health: Mapping[str, Any],
            heartbeats: Sequence[Dict[str, Any]],
            *,
            first_detected_wall_time: Optional[float] = None,
        ) -> None:
            incident_id = f"backend-{int(time.time() * 1000)}-{os.getpid()}"
            matching_heartbeats: List[Dict[str, Any]] = []
            if len(active) == 1:
                sole_proc, sole_shard_id = next(iter(active.items()))
                for heartbeat in heartbeats:
                    try:
                        heartbeat_pid = int(
                            heartbeat.get("worker_pid") or heartbeat.get("pid") or -1
                        )
                        heartbeat_shard_id = int(
                            heartbeat.get("shard_id")
                            if heartbeat.get("shard_id") is not None
                            else heartbeat.get("parallel_index")
                        )
                    except (TypeError, ValueError):
                        continue
                    if (
                        heartbeat_pid == int(sole_proc.pid)
                        and heartbeat_shard_id == int(sole_shard_id)
                        and str(heartbeat.get("status") or "") == "running"
                        and str(heartbeat.get("qid") or "").strip()
                    ):
                        matching_heartbeats.append(dict(heartbeat))
            single_active = len(matching_heartbeats) == 1
            incident = {
                "event": "backend_process_died",
                "incident_id": incident_id,
                "first_detected_wall_time": first_detected_wall_time,
                "detected_wall_time": time.time(),
                "parallel_workers": int(total),
                "parallel_concurrency": int(concurrency),
                "attribution": (
                    "single_active_worker"
                    if single_active
                    else "ambiguous_parallel_inflight"
                ),
                "health": dict(health),
                "inflight": list(heartbeats),
                "active_workers": [
                    {"worker_pid": int(proc.pid), "shard_id": int(shard_id)}
                    for proc, shard_id in active.items()
                ],
                "candidate_qids": sorted(
                    {
                        str(heartbeat.get("qid") or "").strip()
                        for heartbeat in heartbeats
                        if str(heartbeat.get("qid") or "").strip()
                    }
                ),
            }
            if single_active:
                incident["culprit_qid"] = str(
                    matching_heartbeats[0].get("qid") or ""
                ).strip()
                incident["culprit_shard_id"] = int(sole_shard_id)
                incident["culprit_worker_pid"] = int(sole_proc.pid)
            attributed_worker: Optional[Tuple[subprocess.Popen, int, Dict[str, Any]]] = None
            if single_active:
                only_proc, only_shard_id = next(iter(active.items()))
                attributed_worker = (
                    only_proc,
                    only_shard_id,
                    matching_heartbeats[0],
                )

            # Stop every shard before the coordinator appends to shard-owned
            # JSONL files.  This preserves the single-writer invariant and
            # prevents a dying worker from interleaving a partial line with the
            # backend-death exclusion.
            for active_proc in list(active.keys()):
                _terminate_shard_process(active_proc)
            rollback_results: List[Dict[str, Any]] = []
            try:
                # Every active shard can have uncommitted writes, including
                # innocent concurrent workers.  All workers are reaped above;
                # now restore every shard, not just the uniquely attributed one.
                rollback_results = _rollback_all_active_shards()
            except Exception as exc:
                incident["artifact_rollback"] = {
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "shards": rollback_results,
                }
                _append_jsonl_path(backend_events_output_path, incident)
                active.clear()
                worker_commit_tokens.clear()
                launch_baseline_candidates.clear()
                promoted_artifact_commits.clear()
                raise SystemExit(74)
            incident["artifact_rollback"] = {
                "status": "ok",
                "shards": rollback_results,
            }
            _append_jsonl_path(backend_events_output_path, incident)
            if attributed_worker is not None:
                only_proc, only_shard_id, only_heartbeat = attributed_worker
                _append_backend_process_died_artifacts(
                    warn_path=shard_warnings[only_shard_id],
                    filter_stats_path=(
                        shard_filter_stats[only_shard_id]
                        if 0 <= only_shard_id < len(shard_filter_stats)
                        else None
                    ),
                    heartbeat=only_heartbeat,
                    shard_id=only_shard_id,
                    incident_id=incident_id,
                    health=health,
                    pid=only_proc.pid,
                )
            else:
                logging.error(
                    "Backend death has %d active processes and %d valid heartbeats; "
                    "recorded candidates without quarantining a QID",
                    len(active),
                    len(heartbeats),
                )
            active.clear()
            worker_commit_tokens.clear()
            launch_baseline_candidates.clear()
            promoted_artifact_commits.clear()
            raise SystemExit(75)

        _fill_active_slots()
        backend_health_failures = 0
        backend_unhealthy_failures = 0
        last_backend_healthcheck = 0.0
        first_backend_failure_wall_time: Optional[float] = None
        first_backend_failure_heartbeats: List[Dict[str, Any]] = []
        first_backend_unhealthy_wall_time: Optional[float] = None
        coordinator_poll_seconds = (
            min(2.0, max(0.1, float(args.backend_healthcheck_seconds)))
            if args.backend_health_watchdog
            else 2.0
        )
        try:
            while active or pending_shards:
                time.sleep(coordinator_poll_seconds)
                if args.backend_health_watchdog and active:
                    now_monotonic = time.monotonic()
                    if (
                        now_monotonic - last_backend_healthcheck
                        >= float(args.backend_healthcheck_seconds)
                    ):
                        last_backend_healthcheck = now_monotonic
                        # Freeze the candidate before probing.  Reading the
                        # sidecar after a successful probe could promote a QID
                        # that the worker published only after the backend died.
                        try:
                            commit_candidates = _read_commit_candidates_before_probe()
                        except Exception as exc:
                            _fail_closed_commit_protocol(exc)
                        health = _current_backend_health()
                        if health.get("confirmed_process_died"):
                            backend_unhealthy_failures = 0
                            first_backend_unhealthy_wall_time = None
                            if backend_health_failures == 0:
                                first_backend_failure_wall_time = time.time()
                                first_backend_failure_heartbeats = (
                                    _active_heartbeat_snapshot(active)
                                )
                            backend_health_failures += 1
                            logging.error(
                                "Freebase process-death check %d/%d pid=%s sql_alive=%s http_alive=%s",
                                backend_health_failures,
                                int(args.backend_healthcheck_failures),
                                health.get("backend_pid"),
                                health.get("sql_alive"),
                                health.get("http_alive"),
                            )
                        elif not _QidArtifactCommitProtocol.backend_health_allows_promotion(
                            health
                        ):
                            backend_health_failures = 0
                            first_backend_failure_wall_time = None
                            first_backend_failure_heartbeats = []
                            if commit_candidates:
                                if backend_unhealthy_failures == 0:
                                    first_backend_unhealthy_wall_time = time.time()
                                backend_unhealthy_failures += 1
                                logging.error(
                                    "Freebase partial-health check %d/%d pid_alive=%s "
                                    "sql_alive=%s http_alive=%s",
                                    backend_unhealthy_failures,
                                    int(args.backend_healthcheck_failures),
                                    health.get("pid_alive"),
                                    health.get("sql_alive"),
                                    health.get("http_alive"),
                                )
                                if backend_unhealthy_failures >= int(
                                    args.backend_healthcheck_failures
                                ):
                                    _record_backend_unhealthy_and_exit(
                                        health,
                                        detected_during="periodic_health_probe",
                                        consecutive_failures=backend_unhealthy_failures,
                                        first_detected_wall_time=(
                                            first_backend_unhealthy_wall_time
                                        ),
                                    )
                        else:
                            backend_health_failures = 0
                            first_backend_failure_wall_time = None
                            first_backend_failure_heartbeats = []
                            backend_unhealthy_failures = 0
                            first_backend_unhealthy_wall_time = None
                            try:
                                _promote_commit_candidates(commit_candidates, health)
                            except Exception as exc:
                                _fail_closed_commit_protocol(exc)
                        if backend_health_failures >= int(args.backend_healthcheck_failures):
                            _record_backend_death_and_exit(
                                health,
                                first_backend_failure_heartbeats
                                or _active_heartbeat_snapshot(active),
                                first_detected_wall_time=first_backend_failure_wall_time,
                            )
                for proc in list(active.keys()):
                    shard_id = active.get(proc)
                    ret = proc.poll()
                    if ret is not None:
                        if ret == 0:
                            if args.backend_health_watchdog:
                                try:
                                    final_candidates = (
                                        _read_commit_candidates_before_probe()
                                    )
                                except Exception as exc:
                                    _fail_closed_commit_protocol(exc)
                                if shard_id not in final_candidates:
                                    _fail_closed_commit_protocol(
                                        RuntimeError(
                                            "successful shard exited without a final "
                                            f"QID artifact candidate: shard={shard_id} "
                                            f"pid={proc.pid}"
                                        )
                                    )
                                final_health = _current_backend_health()
                                if final_health.get("confirmed_process_died"):
                                    _record_backend_death_and_exit(
                                        final_health,
                                        first_backend_failure_heartbeats
                                        or _active_heartbeat_snapshot(active),
                                        first_detected_wall_time=(
                                            first_backend_failure_wall_time
                                            or time.time()
                                        ),
                                    )
                                if not _QidArtifactCommitProtocol.backend_health_allows_promotion(
                                    final_health
                                ):
                                    if backend_unhealthy_failures == 0:
                                        backend_unhealthy_failures = 1
                                        first_backend_unhealthy_wall_time = time.time()
                                    if backend_unhealthy_failures >= int(
                                        args.backend_healthcheck_failures
                                    ):
                                        _record_backend_unhealthy_and_exit(
                                            final_health,
                                            detected_during="successful_shard_final_fence",
                                            consecutive_failures=(
                                                backend_unhealthy_failures
                                            ),
                                            first_detected_wall_time=(
                                                first_backend_unhealthy_wall_time
                                            ),
                                        )
                                    # Keep the reaped process in the active map
                                    # until periodic probes either recover and
                                    # promote its final candidate or reach the
                                    # configured unhealthy threshold.
                                    continue
                                try:
                                    _promote_commit_candidates(
                                        final_candidates,
                                        final_health,
                                    )
                                except Exception as exc:
                                    _fail_closed_commit_protocol(exc)
                                if shard_id not in promoted_artifact_commits:
                                    _fail_closed_commit_protocol(
                                        RuntimeError(
                                            f"final QID artifact candidate was not promoted: shard={shard_id}"
                                        )
                                    )
                                backend_unhealthy_failures = 0
                                first_backend_unhealthy_wall_time = None
                            active.pop(proc, None)
                            worker_commit_tokens.pop(proc, None)
                            continue
                        if args.backend_health_watchdog:
                            health = _current_backend_health()
                            if health.get("confirmed_process_died"):
                                _record_backend_death_and_exit(
                                    health,
                                    first_backend_failure_heartbeats
                                    or _active_heartbeat_snapshot(active),
                                    first_detected_wall_time=(
                                        first_backend_failure_wall_time or time.time()
                                    ),
                                )
                            if not _QidArtifactCommitProtocol.backend_health_allows_promotion(
                                health
                            ):
                                _record_backend_unhealthy_and_exit(
                                    health,
                                    detected_during="shard_process_exit_precheck",
                                    consecutive_failures=max(
                                        1, backend_unhealthy_failures + 1
                                    ),
                                    first_detected_wall_time=(
                                        first_backend_unhealthy_wall_time
                                        or time.time()
                                    ),
                                )
                            for active_proc in list(active):
                                _terminate_shard_process(active_proc)
                            try:
                                rollback_results = _rollback_all_active_shards()
                            except Exception as exc:
                                _fail_closed_commit_protocol(exc)
                            _append_jsonl_path(
                                backend_events_output_path,
                                {
                                    "event": "shard_process_failed",
                                    "detected_wall_time": time.time(),
                                    "failed_worker_pid": int(proc.pid),
                                    "failed_shard_id": int(shard_id),
                                    "exit_code": int(ret),
                                    "artifact_rollback": {
                                        "status": "ok",
                                        "shards": rollback_results,
                                    },
                                },
                            )
                            logging.error("Shard %d exited with status %d", shard_id, ret)
                            active.clear()
                            worker_commit_tokens.clear()
                            launch_baseline_candidates.clear()
                            promoted_artifact_commits.clear()
                            exit_code = ret
                            break
                        shard_id = active.pop(proc)
                        worker_commit_tokens.pop(proc, None)
                        logging.error("Shard %d exited with status %d", shard_id, ret)
                        exit_code = ret
                        continue
                    if shard_id is None:
                        continue

                    # A backend process-loss signal always takes precedence over
                    # the per-question watchdog.  Otherwise a question that is
                    # already blocked on a dead Virtuoso can be mislabeled as an
                    # ordinary timeout during the short confirmation window and
                    # immediately restarted against the same dead backend.
                    backend_death_pending = bool(
                        args.backend_health_watchdog
                        and (
                            backend_health_failures > 0
                            or backend_unhealthy_failures > 0
                        )
                    )
                    if backend_death_pending:
                        continue
                    heartbeat = _hard_timeout_heartbeat(proc, shard_id)
                    if heartbeat is None:
                        continue
                    if args.backend_health_watchdog:
                        health = _current_backend_health()
                        if health.get("confirmed_process_died"):
                            _record_backend_death_and_exit(
                                health,
                                _active_heartbeat_snapshot(active),
                                first_detected_wall_time=time.time(),
                            )
                        if not _QidArtifactCommitProtocol.backend_health_allows_promotion(
                            health
                        ):
                            if backend_unhealthy_failures == 0:
                                backend_unhealthy_failures = 1
                                first_backend_unhealthy_wall_time = time.time()
                            if backend_unhealthy_failures >= int(
                                args.backend_healthcheck_failures
                            ):
                                _record_backend_unhealthy_and_exit(
                                    health,
                                    detected_during="hard_question_timeout_precheck",
                                    consecutive_failures=backend_unhealthy_failures,
                                    first_detected_wall_time=(
                                        first_backend_unhealthy_wall_time
                                    ),
                                )
                            # Never turn a partial backend-health observation
                            # into a QID timeout.  Periodic probes own the
                            # remaining consecutive-failure confirmation.
                            continue
                    qid = str(heartbeat.get("qid") or "").strip()
                    logging.warning(
                        "Hard question timeout shard=%d pid=%s qid=%s elapsed=%.1fs timeout=%.1fs; killing and resuming shard",
                        shard_id,
                        proc.pid,
                        qid,
                        float(heartbeat.get("elapsed_seconds") or 0.0),
                        hard_timeout_seconds,
                    )
                    _terminate_shard_process(proc)
                    timeout_commit: Optional[Dict[str, Any]] = None
                    if args.backend_health_watchdog:
                        try:
                            timeout_commit = _rollback_shard_to_promoted_commit(shard_id)
                        except Exception as exc:
                            _fail_closed_commit_protocol(exc)
                    active.pop(proc, None)
                    worker_commit_tokens.pop(proc, None)
                    _append_hard_timeout_artifacts(
                        warn_path=shard_warnings[shard_id],
                        filter_stats_path=(
                            shard_filter_stats[shard_id]
                            if 0 <= shard_id < len(shard_filter_stats)
                            else None
                        ),
                        heartbeat=heartbeat,
                        timeout_seconds=hard_timeout_seconds,
                        shard_id=shard_id,
                        pid=proc.pid,
                    )
                    if timeout_commit is not None:
                        logging.info(
                            "Hard-timeout rollback shard=%d sequence=%s committed_qid=%s",
                            shard_id,
                            timeout_commit.get("sequence"),
                            timeout_commit.get("qid"),
                        )
                        # The coordinator just appended the terminal exclusion.
                        # The replacement worker will publish a fresh baseline and
                        # that new launch must pass its own health probe.
                        promoted_artifact_commits.pop(shard_id, None)
                    new_proc = _start_shard(shard_id, force_resume=True)
                    active[new_proc] = shard_id
                if exit_code != 0:
                    for proc in list(active.keys()):
                        _terminate_shard_process(proc)
                    active.clear()
                    break
                _fill_active_slots()
                if coordinator:
                    generation = _progress_generation(hf_progress_path)
                    if generation > last_uploaded_generation:
                        logging.info("HF coordinator preparing incremental chunk for generation %d", generation)
                        offsets = _progress_offsets(hf_progress_path)
                        chunk_path = _derive_generation_chunk_path(out_path, generation)
                        chunk_written, new_offsets = _collect_incremental_chunk(
                            shard_outputs, offsets, chunk_path
                        )
                        if chunk_written:
                            coordinator.upload_chunk(chunk_path, generation=generation)
                            _update_progress_offsets(hf_progress_path, new_offsets)
                            logging.info(
                                "HF coordinator uploaded incremental file %s for generation %d",
                                chunk_path,
                                generation,
                            )
                        else:
                            logging.info(
                                "HF coordinator found no new data for generation %d; skipping upload",
                                generation,
                            )
                        last_uploaded_generation = generation
        except KeyboardInterrupt:
            logging.warning("KeyboardInterrupt received. Terminating workers...")
            if args.backend_health_watchdog:
                for proc in list(active.keys()):
                    _terminate_shard_process(proc)
            else:
                for proc in list(active.keys()):
                    proc.terminate()
                for proc in list(active.keys()):
                    proc.wait()
            if args.backend_health_watchdog and active:
                try:
                    rollback_results = _rollback_all_active_shards()
                except Exception as exc:
                    _fail_closed_commit_protocol(exc)
                _append_jsonl_path(
                    backend_events_output_path,
                    {
                        "event": "coordinator_interrupted",
                        "detected_wall_time": time.time(),
                        "artifact_rollback": {
                            "status": "ok",
                            "shards": rollback_results,
                        },
                    },
                )
                active.clear()
                worker_commit_tokens.clear()
                launch_baseline_candidates.clear()
                promoted_artifact_commits.clear()
            raise
        for shard_id in range(total):
            shard_manifest_path = _derive_shard_file(validation_manifest_output_path, shard_id)
            if not shard_manifest_path.is_file():
                continue
            shard_manifest = json.loads(shard_manifest_path.read_text(encoding="utf-8"))
            identity = shard_manifest.get("schema_disclosure")
            if identity:
                run_manifest = bind_schema_disclosure_manifest(run_manifest, identity)
        _atomic_write_json(validation_manifest_output_path, run_manifest)
        if exit_code != 0:
            sys.exit(exit_code)
        logging.info("All shards finished; merging outputs into %s", out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        _merge_jsonl_files(shard_outputs, out_path)
        if rejected_output_path is not None:
            rejected_output_path.parent.mkdir(parents=True, exist_ok=True)
            _merge_jsonl_files(
                shard_rejected_outputs,
                rejected_output_path,
            )
        warn_output_path.parent.mkdir(parents=True, exist_ok=True)
        _merge_warning_logs(shard_warnings, warn_output_path)
        if filter_stats_output_path is not None:
            filter_stats_output_path.parent.mkdir(parents=True, exist_ok=True)
            _merge_jsonl_files(shard_filter_stats, filter_stats_output_path)
        if expand_diag_output_path is not None:
            expand_diag_output_path.parent.mkdir(parents=True, exist_ok=True)
            _merge_jsonl_files(shard_expand_diag, expand_diag_output_path)
        profile_output_path.parent.mkdir(parents=True, exist_ok=True)
        _merge_jsonl_files(shard_profiles, profile_output_path)
        grouping_llm_calls_output_path.parent.mkdir(parents=True, exist_ok=True)
        _merge_jsonl_files(shard_grouping_llm_calls, grouping_llm_calls_output_path)
        if coordinator:
            final_generation = max(last_uploaded_generation, _progress_generation(hf_progress_path))
            if final_generation > last_uploaded_generation:
                offsets = _progress_offsets(hf_progress_path)
                chunk_path = _derive_generation_chunk_path(out_path, final_generation)
                chunk_written, new_offsets = _collect_incremental_chunk(shard_outputs, offsets, chunk_path)
                if chunk_written:
                    coordinator.upload_chunk(chunk_path, generation=final_generation)
                    _update_progress_offsets(hf_progress_path, new_offsets)
            coordinator.finalize(upload_warnings=True)
        return

    data_dir = args.data_dir or (Path("tot") / "data" / args.dataset_name)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    admission_tokenizer: Any = None
    admission_tokenizer_identity: Dict[str, Any] = {}
    admission_tokenizer_digest = ""
    admission_enable_thinking = token_contract.enable_thinking_for_mode(
        args.token_thinking_mode
    )
    if tokenizer_path:
        from transformers import AutoTokenizer

        admission_tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            use_fast=False,
            trust_remote_code=True,
        )
        admission_tokenizer_identity = token_contract.tokenizer_identity(
            admission_tokenizer
        )
        admission_tokenizer_digest = token_contract.tokenizer_digest(
            admission_tokenizer
        )
        logging.info(
            "Whole-QID token admission enabled tokenizer=%s digest=%s max_seq_len=%d thinking=%s",
            tokenizer_path,
            admission_tokenizer_digest,
            token_max_seq_len,
            admission_enable_thinking,
        )

    llm = _build_llm_from_args(args)

    noise_profile = None
    if args.noise_enable:
        p = max(0.0, float(args.noise_prob))
        noise_profile = {
            "enabled": True,
            "prob": p,
            "per_kind": {"hop": p},  # 只对 hop 生效
            "chain_len": int(args.noise_chain_len),
            "expose_mode": args.noise_expose_mode,
            "expose_hint": bool(args.noise_expose_hint),
            "skip_graph_prob": 0.0,  # 仅注入，不伪造
            "rel_synonyms_file": "tot/ontology/fb_synonyms.jsonl",
        }
    agent = build_agent(
        args.dataset_name,
        data_dir,
        llm,
        hide_plan_hints=args.hide_plan_in_prompt,
        noise_profile=noise_profile,
        kg_backend=args.kg_backend,
        freebase_sparql_url=args.freebase_sparql_url,
        freebase_odbc_host=args.freebase_odbc_host,
        freebase_odbc_port=args.freebase_odbc_port,
        wikidata_sparql_url=args.wikidata_sparql_url,
        wikidata_cache_dir=args.wikidata_cache_dir,
        kqapro_kb_path=args.kqapro_kb_path,
        allow_duplicate_thought=not bool(args.enforce_duplicate_thought),
        execution_contract=args.execution_contract,
        relation_filter_mode=args.relation_filter,
        stage_budget=args.stage_budget,
        observation_presentation=presentation_policy,
        runtime_options={"index_dir": str(args.index_dir)} if args.index_dir is not None else None,
    )
    agent._sft_schema_disclosure_provenance = schema_disclosure_provenance(
        agent._schema_navigator().taxonomy, agent.observation_presentation,
        history_policy=agent.history_policy,
        resource_reference_mode=getattr(agent, "resource_reference_mode", "id"),
        category_reference_mode=getattr(agent, "category_reference_mode", "id"),
        starting_point_policy=getattr(agent, "starting_point_policy", None),
    )
    from tot.runtime_contract import capture_runtime_configuration, assert_runtime_configuration_matches
    if run_manifest.get("runtime_configuration"):
        assert_runtime_configuration_matches(run_manifest["runtime_configuration"], agent)
    run_manifest["runtime_configuration"] = capture_runtime_configuration(agent)
    run_manifest = bind_schema_disclosure_manifest(
        run_manifest, agent._sft_schema_disclosure_provenance
    )
    _atomic_write_json(validation_manifest_output_path, run_manifest)
    if args.plan_retrieve_use_mid:
        setattr(agent.args, "plan_retrieve_use_mid", True)
    env = GraphAgentEnv(
        agent=agent,
        stage_reward=0.0,
        final_success_reward=1.0,
        dataset_name=args.dataset_name,
        data_dir=str(data_dir),
    )

    dataset_items: List[Any] = list(getattr(env.dataset, "items", []))
    if not dataset_items:
        logging.warning("Dataset is empty; nothing to process.")
        return

    processed = 0
    written = 0
    rejected_written = 0
    skipped = 0
    skipped_by_list = 0
    skipped_not_in_only = 0
    warning_filtered = 0
    explicit_skip_qids: set[str] = set()
    resume_completed_qids: Set[str] = set()
    resume_warning_qids: Set[str] = set()
    seen_warning_keys: Set[Tuple[str, str]] = set()

    if args.skip_qids_file:
        if not args.skip_qids_file.is_file():
            raise FileNotFoundError(f"Skip list not found: {args.skip_qids_file}")
        content = args.skip_qids_file.read_text(encoding="utf-8")
        explicit_skip_qids = {line.strip() for line in content.splitlines() if line.strip()}

    text_root: Optional[Path] = args.text_output
    if args.parallel_index is not None:
        if args.parallel_total is None or args.parallel_total <= 0:
            raise ValueError("--parallel-total must be provided when using --parallel-index")
        total = args.parallel_total
        if not (0 <= args.parallel_index < total):
            raise ValueError(f"--parallel-index must be in [0, {total}); got {args.parallel_index}")
        splits = _split_samples(dataset_items, total)
        dataset_items = splits[args.parallel_index]
        out_path, warn_output_path, shard_text_root = _derive_shard_artifacts(
            out_path, warn_output_path, text_root, args.parallel_index
        )
        if rejected_output_path is not None:
            rejected_output_path = _derive_shard_file(
                rejected_output_path,
                args.parallel_index,
            )
        profile_output_path = _derive_shard_file(profile_output_path, args.parallel_index)
        grouping_llm_calls_output_path = _derive_shard_file(grouping_llm_calls_output_path, args.parallel_index)
        if filter_stats_output_path is not None:
            filter_stats_output_path = _derive_shard_file(filter_stats_output_path, args.parallel_index)
        if expand_diag_output_path is not None:
            expand_diag_output_path = _derive_shard_file(expand_diag_output_path, args.parallel_index)
        if shard_text_root is not None:
            text_root = shard_text_root
        logging.info(
            "Shard %d/%d assigned %d samples. Output -> %s",
            args.parallel_index,
            total,
            len(dataset_items),
            out_path,
        )
    if text_root:
        text_root.mkdir(parents=True, exist_ok=True)
    text_handle: Optional[Any] = None  # legacy compat; no longer used

    # Writer ownership follows the final worker-local shard paths.  Constructing
    # these writers before path derivation made all workers append to shared
    # base files while the coordinator later merged nonexistent shard files.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        for trace_path in (profile_output_path, grouping_llm_calls_output_path):
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            with trace_path.open("w", encoding="utf-8"):
                pass
    else:
        for trace_path in (profile_output_path, grouping_llm_calls_output_path):
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            trace_path.touch(exist_ok=True)
    profile_writer = create_profile_writer(
        profile_output_path,
        run_id=f"sft-{int(time.time())}-{os.getpid()}",
    )
    grouping_llm_call_writer = create_profile_writer(
        grouping_llm_calls_output_path,
        level=_grouping_llm_calls_level(),
        run_id=getattr(profile_writer, "run_id", None)
        or f"sft-{int(time.time())}-{os.getpid()}",
    )
    profile_writer.emit(
        "run.start",
        level="basic",
        dataset=args.dataset_name,
        output=str(out_path),
        warn_output=str(warn_output_path),
        resume=bool(args.resume),
        question_timeout_seconds=float(args.question_timeout_seconds or 0.0),
    )
    setattr(agent, "_profile_writer", profile_writer)
    setattr(agent, "_profile_context", {})
    setattr(agent, "_grouping_llm_call_writer", grouping_llm_call_writer)
    try:
        setattr(agent.gfunc, "_profile_writer", profile_writer)
        setattr(agent.gfunc, "_profile_context", {})
    except Exception:
        pass

    resume_retry_err_codes = {
        str(code or "").strip()
        for code in (args.resume_retry_err_code or [])
        if str(code or "").strip()
    }
    if resume_retry_err_codes and not args.resume:
        raise ValueError("--resume-retry-err-code requires --resume.")
    resume_retry_token = str(args.resume_retry_token or "").strip()
    if resume_retry_err_codes and not resume_retry_token:
        raise ValueError("--resume-retry-err-code requires --resume-retry-token.")
    if args.resume_retry_stale_heartbeat_only and not resume_retry_err_codes:
        raise ValueError(
            "--resume-retry-stale-heartbeat-only requires --resume-retry-err-code."
        )

    if args.resume:
        retry_marker_path: Optional[Path] = None
        if resume_retry_err_codes:
            token_digest = hashlib.sha256(
                resume_retry_token.encode("utf-8")
            ).hexdigest()[:16]
            retry_marker_path = warn_output_path.with_name(
                f"{warn_output_path.name}.resume_retry.{token_digest}.json"
            )
        if retry_marker_path is not None and not retry_marker_path.is_file():
            eligible_retry_qids: Optional[Set[str]] = None
            if args.resume_retry_stale_heartbeat_only:
                eligible_retry_qids = set()
                heartbeat_path_raw = str(
                    os.getenv("TOT_SFT_QID_HEARTBEAT_PATH") or ""
                ).strip()
                stale_heartbeat = (
                    _read_json_file(Path(heartbeat_path_raw))
                    if heartbeat_path_raw
                    else None
                )
                if isinstance(stale_heartbeat, dict):
                    stale_qid = str(stale_heartbeat.get("qid") or "").strip()
                    expected_shard = (
                        int(args.parallel_index)
                        if args.parallel_index is not None
                        else None
                    )
                    raw_stale_shard = stale_heartbeat.get("parallel_index")
                    try:
                        stale_shard = (
                            int(raw_stale_shard)
                            if raw_stale_shard is not None
                            else None
                        )
                    except (TypeError, ValueError):
                        stale_shard = None
                    if str(stale_heartbeat.get("status") or "") == "running":
                        try:
                            stale_pid = int(stale_heartbeat.get("pid") or -1)
                        except (TypeError, ValueError):
                            stale_pid = -1
                        assigned_qids = {
                            str(getattr(sample, "qid", "") or "").strip()
                            for sample in dataset_items
                        }
                        if (
                            not stale_qid
                            or stale_shard != expected_shard
                            or stale_qid not in assigned_qids
                        ):
                            raise RuntimeError(
                                "Stale running heartbeat does not belong to this "
                                f"shard: qid={stale_qid!r} heartbeat_shard={stale_shard!r} "
                                f"expected_shard={expected_shard!r}"
                            )
                        if stale_pid <= 0 or _pid_is_alive(stale_pid) is not False:
                            raise RuntimeError(
                                "Refusing resume retry cleanup while the stale "
                                f"heartbeat worker may still be alive: pid={stale_pid} "
                                f"qid={stale_qid}"
                            )
                        eligible_retry_qids.add(stale_qid)

            warning_candidates = _remove_retryable_resume_exclusions(
                warn_output_path,
                retry_err_codes=resume_retry_err_codes,
                eligible_qids=eligible_retry_qids,
                dry_run=True,
            )
            stats_candidates: Set[str] = set()
            if filter_stats_output_path is not None:
                stats_candidates = _remove_retryable_resume_exclusions(
                    filter_stats_output_path,
                    retry_err_codes=resume_retry_err_codes,
                    eligible_qids=eligible_retry_qids,
                    dry_run=True,
                )
                if warning_candidates != stats_candidates:
                    raise RuntimeError(
                        "Resume retry audit mismatch between warnings and "
                        "filter_stats; refusing partial cleanup: "
                        f"warnings={sorted(warning_candidates)} "
                        f"filter_stats={sorted(stats_candidates)}"
                    )
            retried_warning_qids = _remove_retryable_resume_exclusions(
                warn_output_path,
                retry_err_codes=resume_retry_err_codes,
                eligible_qids=eligible_retry_qids,
            )
            retried_stats_qids = _remove_retryable_resume_exclusions(
                filter_stats_output_path,
                retry_err_codes=resume_retry_err_codes,
                eligible_qids=eligible_retry_qids,
            )
            if (
                filter_stats_output_path is not None
                and retried_warning_qids != retried_stats_qids
            ):
                raise RuntimeError(
                    "Resume retry cleanup diverged between warnings and "
                    "filter_stats; marker was not written."
                )
            _atomic_write_json(
                retry_marker_path,
                {
                    "token_sha256": hashlib.sha256(
                        resume_retry_token.encode("utf-8")
                    ).hexdigest(),
                    "retry_err_codes": sorted(resume_retry_err_codes),
                    "warning_qids": sorted(retried_warning_qids),
                    "filter_stats_qids": sorted(retried_stats_qids),
                    "applied_wall_time": time.time(),
                },
            )
            logging.info(
                "Resume retry migration applied once: warning_qids=%d "
                "filter_stats_qids=%d codes=%s marker=%s",
                len(retried_warning_qids),
                len(retried_stats_qids),
                sorted(resume_retry_err_codes),
                retry_marker_path,
            )
        elif retry_marker_path is not None:
            logging.info("Resume retry migration already applied: %s", retry_marker_path)
        resume_completed_qids, written, truncated_qid = _prepare_resume_output(out_path, text_root=text_root)
        resume_warning_qids, seen_warning_keys = _load_warning_resume_state(warn_output_path)
        profile_writer.emit(
            "run.resume",
            level="basic",
            completed_qids=len(resume_completed_qids),
            warning_qids=len(resume_warning_qids),
            output=str(out_path),
            warn_output=str(warn_output_path),
        )
        if resume_completed_qids:
            logging.info(
                "Resume enabled: found %d completed qids in %s",
                len(resume_completed_qids),
                out_path,
            )
        if resume_warning_qids:
            logging.info(
                "Resume enabled: found %d warning qids in %s",
                len(resume_warning_qids),
                warn_output_path,
            )
        if truncated_qid:
            logging.warning(
                "Resume trimmed incomplete tail qid=%s from %s",
                truncated_qid,
                out_path,
            )
        processed = sum(
            1
            for sample in dataset_items
            if str(getattr(sample, "qid", "") or "").strip() in (set(resume_completed_qids) | set(resume_warning_qids))
            and _qid_selected(str(getattr(sample, "qid", "") or "").strip(), only_qids)
            and str(getattr(sample, "qid", "") or "").strip() not in explicit_skip_qids
        )

    skip_qids: set[str] = set(explicit_skip_qids) | set(resume_completed_qids) | set(resume_warning_qids)

    # ---------------- Relation alias config (I/O only) ----------------
    alias_tables: Dict[str, RelationAliasMapper] = {}
    rel2id_map: Optional[Dict[str, str]] = None
    if args.schema_alias_id_map:
        try:
            raw = json.loads(Path(args.schema_alias_id_map).read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                rel2id_map = {str(k): str(v) for k, v in raw.items()}
        except Exception as exc:
            logging.warning("Failed to read --schema-alias-id-map=%s err=%s", args.schema_alias_id_map, exc)
    alias_map_out = args.schema_alias_map_out
    if alias_map_out is None and args.schema_alias_ratio > 0:
        alias_map_out = out_path.with_suffix(out_path.suffix + ".alias_map.json")
    if args.parallel_index is not None and alias_map_out is not None:
        alias_map_out = _derive_shard_file(alias_map_out, args.parallel_index)

    relation_vocab = sorted({str(r) for r in getattr(agent, "allowed_relations", []) if r})
    if not relation_vocab:
        relation_vocab = sorted({str(r) for r in getattr(agent.gfunc, "rel_types", []) if r})

    alias_plan_enabled = (args.schema_alias_ratio > 0 or alias_map_out is not None) and bool(relation_vocab)
    if alias_plan_enabled:
        alias_tables = build_alias_mappers(
            relation_vocab,
            args.schema_alias_modes,
            rel2id=rel2id_map,
            id_prefix=args.schema_alias_id_prefix,
        )
        if alias_map_out:
            payload = {
                "relations": relation_vocab,
                "modes": list(alias_tables.keys()),
                "tables": {
                    mode: {
                        "rel2alias": mapper.rel2alias,
                        "alias2rel": mapper.alias2rel,
                        "collisions": mapper.collisions,
                    }
                    for mode, mapper in alias_tables.items()
                },
            }
            alias_map_out.parent.mkdir(parents=True, exist_ok=True)
            alias_map_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            logging.info("Wrote alias map -> %s", alias_map_out)
        collisions_total = sum(len(v) for m in alias_tables.values() for v in m.collisions.values())
        logging.info(
            "Alias config: modes=%s ratio=%.3f relations=%d collisions=%d",
            ",".join(alias_tables.keys()),
            args.schema_alias_ratio,
            len(relation_vocab),
            collisions_total,
        )

    file_mode = "a" if args.resume else "w"
    warn_output_path.parent.mkdir(parents=True, exist_ok=True)
    if filter_stats_output_path is not None:
        filter_stats_output_path.parent.mkdir(parents=True, exist_ok=True)
    if expand_diag_output_path is not None:
        expand_diag_output_path.parent.mkdir(parents=True, exist_ok=True)
    if rejected_output_path is not None:
        rejected_output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fout = out_path.open(file_mode, encoding="utf-8")
    except Exception as exc:
        raise exc

    warn_handle = warn_output_path.open(file_mode, encoding="utf-8")
    filter_stats_handle = (
        filter_stats_output_path.open(file_mode, encoding="utf-8")
        if filter_stats_output_path is not None
        else None
    )
    expand_diag_handle = (
        expand_diag_output_path.open(file_mode, encoding="utf-8")
        if expand_diag_output_path is not None
        else None
    )
    rejected_handle = (
        rejected_output_path.open(file_mode, encoding="utf-8")
        if rejected_output_path is not None
        else None
    )

    def _pick_alias_view() -> Optional[RelationAliasMapper]:
        if not alias_tables or args.schema_alias_ratio <= 0:
            return None
        if random.random() >= args.schema_alias_ratio:
            return None
        candidates = [m for m in alias_tables.keys() if m != "canonical"]
        if not candidates:
            return None
        mode = random.choice(candidates)
        return alias_tables.get(mode)

    shard_label = os.getenv("TOT_PARALLEL_SHARD")
    if not shard_label:
        shard_label = f"shard-{args.parallel_index}" if args.parallel_index is not None else "worker"
    coordinated_upload_mode = os.getenv("TOT_COORDINATED_HF_UPLOAD") == "1"
    progress_tracker_only = False
    upload_manager: Optional[HFUploadManager] = None
    if args.hf_upload_repo:
        if coordinated_upload_mode and args.parallel_index is not None:
            progress_tracker_only = True
        else:
            upload_manager = HFUploadManager(
                repo_id=args.hf_upload_repo,
                subdir=args.hf_upload_subdir,
                batch_questions=args.hf_upload_batch_questions,
                token=args.hf_upload_token,
                progress_path=hf_progress_path,
                shard_label=shard_label,
                local_output_path=out_path,
                output_handle=fout,
                warn_output_path=warn_output_path,
            )

    with contextlib.ExitStack() as stack:
        fout = stack.enter_context(fout)
        warn_handle = stack.enter_context(warn_handle)
        if filter_stats_handle is not None:
            filter_stats_handle = stack.enter_context(filter_stats_handle)
        if expand_diag_handle is not None:
            expand_diag_handle = stack.enter_context(expand_diag_handle)
        if rejected_handle is not None:
            rejected_handle = stack.enter_context(rejected_handle)

        qid_commit_protocol: Optional[_QidArtifactCommitProtocol] = None
        commit_candidate_raw = str(
            os.getenv(_QidArtifactCommitProtocol.CANDIDATE_PATH_ENV) or ""
        ).strip()
        commit_promoted_raw = str(
            os.getenv(_QidArtifactCommitProtocol.PROMOTED_PATH_ENV) or ""
        ).strip()
        commit_token = str(
            os.getenv(_QidArtifactCommitProtocol.LAUNCH_TOKEN_ENV) or ""
        ).strip()
        if (
            args.backend_health_watchdog
            and args.parallel_index is not None
            and not any((commit_candidate_raw, commit_promoted_raw, commit_token))
        ):
            raise RuntimeError(
                "backend-watchdog shard is missing its QID artifact commit environment"
            )
        if any((commit_candidate_raw, commit_promoted_raw, commit_token)):
            if not all((commit_candidate_raw, commit_promoted_raw, commit_token)):
                raise RuntimeError("incomplete QID artifact commit environment")
            if args.parallel_index is None:
                raise RuntimeError("QID artifact commit protocol requires a shard worker")
            commit_artifact_paths = _QidArtifactCommitProtocol.artifact_paths(
                trajectories=out_path,
                warnings=warn_output_path,
                filter_stats=filter_stats_output_path,
                rejected_trajectories=rejected_output_path,
                expand_diagnostics=expand_diag_output_path,
                profile=getattr(profile_writer, "path", None),
                grouping_llm_calls=getattr(grouping_llm_call_writer, "path", None),
            )
            commit_artifact_handles: Dict[str, Any] = {
                "trajectories": fout,
                "warnings": warn_handle,
            }
            if filter_stats_handle is not None:
                commit_artifact_handles["filter_stats"] = filter_stats_handle
            if rejected_handle is not None:
                commit_artifact_handles["rejected_trajectories"] = rejected_handle
            if expand_diag_handle is not None:
                commit_artifact_handles["expand_diagnostics"] = expand_diag_handle
            if getattr(profile_writer, "path", None) is not None:
                commit_artifact_handles["profile"] = None
            if getattr(grouping_llm_call_writer, "path", None) is not None:
                commit_artifact_handles["grouping_llm_calls"] = None
            qid_commit_protocol = _QidArtifactCommitProtocol(
                candidate_path=Path(commit_candidate_raw),
                launch_token=commit_token,
                shard_id=int(args.parallel_index),
                artifact_paths=commit_artifact_paths,
                artifact_handles=commit_artifact_handles,
            )
            qid_commit_protocol.publish_baseline()
            qid_commit_protocol.wait_for_baseline_promotion(
                Path(commit_promoted_raw),
                timeout_seconds=max(
                    30.0,
                    5.0
                    * float(args.backend_healthcheck_seconds)
                    * int(args.backend_healthcheck_failures),
                ),
            )

        def _emit_qid_end(qid: str, *, status: str, **extra: Any) -> None:
            try:
                profile_writer.emit("qid.end", level="basic", qid=qid, status=status, **extra)
            except Exception:
                if qid_commit_protocol is not None:
                    raise
            if qid_commit_protocol is not None:
                qid_commit_protocol.publish_qid(qid, status=status)
            with contextlib.suppress(Exception):
                _finish_qid_heartbeat(qid, status=status, **extra)

        def _write_rejected_rollout(
            records: Sequence[Mapping[str, Any]],
            *,
            status: str,
            err_codes: Sequence[str],
        ) -> int:
            if rejected_handle is None:
                return 0
            outcome = EpisodeOutcome.rejected(
                status=str(status),
                reason=str(status),
                error_codes=err_codes,
            )
            count = 0
            for record in records:
                payload = annotate_episode_record(record, outcome)
                rejected_handle.write(
                    json.dumps(payload, ensure_ascii=False) + "\n"
                )
                count += 1
            if count:
                rejected_handle.flush()
            return count

        question_timeout_seconds = float(args.question_timeout_seconds or 0.0)
        if question_timeout_seconds > 0:
            logging.info("Per-question soft timeout enabled: %.1fs", question_timeout_seconds)

        heartbeat_path_raw = str(os.getenv("TOT_SFT_QID_HEARTBEAT_PATH") or "").strip()
        heartbeat_path = Path(heartbeat_path_raw) if heartbeat_path_raw else out_path.with_suffix(out_path.suffix + ".heartbeat.json")
        query_observer = BackendQueryObserver(
            lambda event: _persist_backend_query_heartbeat(heartbeat_path, event)
        )
        agent.gfunc._query_observer = query_observer

        def _write_qid_heartbeat(
            *,
            qid: str,
            question: str,
            q_template: str,
            sample_raw: Dict[str, Any],
            stage: str,
            started_wall_time: Optional[float] = None,
        ) -> None:
            if heartbeat_path is None:
                return
            existing = _read_json_file(heartbeat_path) or {}
            if str(existing.get("qid") or "") == str(qid):
                try:
                    if started_wall_time is None:
                        started_wall_time = float(existing.get("started_wall_time"))
                except Exception:
                    started_wall_time = None
            if started_wall_time is None:
                started_wall_time = time.time()
            query_observer.reset()
            payload = {
                "status": "running",
                "pid": os.getpid(),
                "qid": str(qid),
                "question": str(question or ""),
                "question_template_key": q_template,
                "question_wh_word": (q_template.split(" ", 1)[0] if q_template else ""),
                "compositionality_type": sample_raw.get("compositionality_type"),
                "stage": str(stage or "unknown"),
                "started_wall_time": float(started_wall_time),
                "updated_wall_time": time.time(),
                "parallel_index": args.parallel_index,
                "parallel_total": args.parallel_total,
            }
            _atomic_write_json(heartbeat_path, payload)

        def _finish_qid_heartbeat(qid: str, *, status: str, **extra: Any) -> None:
            if heartbeat_path is None:
                return
            existing = _read_json_file(heartbeat_path) or {}
            if str(existing.get("qid") or "") != str(qid):
                return
            existing.update(
                {
                    "status": str(status or "done"),
                    "ended_wall_time": time.time(),
                    "updated_wall_time": time.time(),
                }
            )
            existing.update({k: v for k, v in extra.items() if v is not None})
            with contextlib.suppress(Exception):
                _atomic_write_json(heartbeat_path, existing)

        def _write_terminal_exclusion_warning(
            *,
            qid: str,
            question: str,
            err_codes: Sequence[str],
            phase: str,
            step_kind: str,
            extra: Optional[Dict[str, Any]] = None,
        ) -> None:
            events: List[Dict[str, Any]] = []
            for code in err_codes:
                normalized = str(code or "").strip()
                if not normalized:
                    continue
                event: Dict[str, Any] = {
                    "err_code": normalized,
                    "phase": str(phase),
                    "step_kind": str(step_kind),
                }
                if extra:
                    event.update(copy.deepcopy(extra))
                events.append(event)
            _write_jsonl_entry(
                warn_handle,
                _build_warning_entry(
                    qid=qid,
                    question=question,
                    warning_events=events,
                    seen_keys=seen_warning_keys,
                ),
            )

        def _handle_question_timeout(
            *,
            qid: str,
            question: str,
            q_template: str,
            sample_raw: Dict[str, Any],
            started_at: float,
            stage: str,
            schema_inventory_events: Sequence[Mapping[str, Any]] = (),
        ) -> None:
            nonlocal skipped, warning_filtered
            skipped += 1
            warning_filtered += 1
            elapsed_seconds = max(0.0, time.monotonic() - float(started_at))
            event = {
                "err_code": "question_timeout",
                "timeout_seconds": float(question_timeout_seconds),
                "elapsed_seconds": round(elapsed_seconds, 3),
                "stage": stage,
                "schema_inventory_events": copy.deepcopy(list(schema_inventory_events)),
            }
            _write_jsonl_entry(
                warn_handle,
                _build_warning_entry(
                    qid=qid,
                    question=question,
                    warning_events=[event],
                    seen_keys=seen_warning_keys,
                ),
            )
            _write_jsonl_entry(
                filter_stats_handle,
                {
                    "qid": qid,
                    "question": question,
                    "question_template_key": q_template,
                    "question_wh_word": (q_template.split(" ", 1)[0] if q_template else ""),
                    "compositionality_type": sample_raw.get("compositionality_type"),
                    "status": "excluded",
                    "exclude_reason": "question_timeout",
                    "exclude_err_codes": ["question_timeout"],
                    "timeout_seconds": float(question_timeout_seconds),
                    "elapsed_seconds": round(elapsed_seconds, 3),
                    "timeout_stage": stage,
                    "schema_inventory_events": copy.deepcopy(list(schema_inventory_events)),
                },
            )
            logging.warning(
                "question timeout qid=%s stage=%s elapsed=%.1fs timeout=%.1fs; wrote warning and skipped",
                qid,
                stage,
                elapsed_seconds,
                float(question_timeout_seconds),
            )
            _emit_qid_end(
                qid,
                status="question_timeout",
                timeout_seconds=float(question_timeout_seconds),
                elapsed_seconds=round(elapsed_seconds, 3),
                timeout_stage=stage,
            )

        for sample in dataset_items:
            if args.limit and processed >= args.limit:
                break
            processed += 1

            qid = str(sample.qid)
            try:
                profile_writer.emit("qid.start", level="basic", qid=qid, question=sample.question)
            except Exception:
                pass
            sample_raw = sample.raw if isinstance(getattr(sample, "raw", None), dict) else {}
            q_template = _question_template_key(sample.question)
            if not _qid_selected(qid, only_qids):
                skipped_not_in_only += 1
                _emit_qid_end(qid, status="skipped_not_in_only")
                continue
            if skip_qids and qid in skip_qids:
                skipped_by_list += 1
                _emit_qid_end(qid, status="skipped_resume_or_list")
                continue

            qid_started_wall = time.time()
            qid_started_at = time.monotonic()
            _write_qid_heartbeat(
                qid=qid,
                question=sample.question,
                q_template=q_template,
                sample_raw=sample_raw,
                stage="env_reset",
                started_wall_time=qid_started_wall,
            )
            reset_inventory_events: List[Dict[str, Any]] = []
            try:
                with query_observer.capture_inventory("reset") as reset_inventory_events:
                    with _question_timeout_guard(
                        _remaining_question_timeout(question_timeout_seconds, qid_started_at, qid=qid),
                        qid=qid,
                    ):
                        obs, reward, done, info = env.reset(
                            sample_obj=sample,
                            question=sample.question,
                            answer=sample.answer,
                            qid=sample.qid,
                        )
            except QuestionTimeoutError:
                _handle_question_timeout(
                    qid=qid,
                    question=sample.question,
                    q_template=q_template,
                    sample_raw=sample_raw,
                    started_at=qid_started_at,
                    stage="env_reset",
                    schema_inventory_events=reset_inventory_events,
                )
                continue
            except Exception as exc:
                logging.warning("reset failed qid=%s err=%s", sample.qid, exc)
                skipped += 1
                warning_filtered += 1
                _write_terminal_exclusion_warning(
                    qid=qid,
                    question=sample.question,
                    err_codes=["reset_failed"],
                    phase="environment",
                    step_kind="reset",
                    extra={"exception_type": type(exc).__name__,
                           "schema_inventory_events": copy.deepcopy(reset_inventory_events)},
                )
                _write_jsonl_entry(
                    filter_stats_handle,
                    {
                        "qid": qid,
                        "question": sample.question,
                        "question_template_key": q_template,
                        "question_wh_word": (q_template.split(" ", 1)[0] if q_template else ""),
                        "compositionality_type": sample_raw.get("compositionality_type"),
                        "status": "excluded",
                        "exclude_reason": "reset_failed",
                        "exclude_err_codes": ["reset_failed"],
                        "schema_inventory_events": copy.deepcopy(reset_inventory_events),
                    },
                )
                _emit_qid_end(qid, status="reset_failed")
                continue

            teacher_plan_bundle = getattr(env, "_last_plan_bundle", None) or {}
            plan_steps = list(teacher_plan_bundle.get("linear", []) or [])
            plan_profile = _extract_plan_profile(plan_steps)
            diag_entry: Dict[str, Any] = {
                **agent._sft_schema_disclosure_provenance,
                "schema_inventory_events": copy.deepcopy(reset_inventory_events),
                "qid": qid,
                "question": sample.question,
                "execution_contract": str(args.execution_contract),
                "relation_filter_mode": str(args.relation_filter),
                "relation_filter_enabled": bool(
                    getattr(agent, "relation_filter", None) is not None
                ),
                "relation_surface_policy": str(
                    getattr(agent, "set_relation_surface_policy", "") or ""
                ),
                "stage_budget": int(args.stage_budget),
                "question_template_key": q_template,
                "question_wh_word": (q_template.split(" ", 1)[0] if q_template else ""),
                "compositionality_type": sample_raw.get("compositionality_type"),
                "plan_source": (
                    str(getattr(agent, "planner_source", "") or "").strip()
                    or (
                        "sql2linear"
                        if getattr(env, "_last_sql_pipeline_output", None) is not None
                        else "strong_or_other"
                    )
                ),
                **plan_profile,
            }
            if args.diag_anchor_degree:
                diag_entry["anchor_degree_profile"] = _collect_anchor_degree_profile(
                    agent,
                    plan_profile.get("retrieve_anchors") or [],
                    max_anchors=max(1, int(args.diag_anchor_degree_max_anchors)),
                    high_degree_threshold=max(1, int(args.diag_high_degree_threshold)),
                )
            if not plan_steps:
                skipped += 1
                warning_filtered += 1
                gated_reasons = [
                    str(x)
                    for x in (teacher_plan_bundle.get("gated_reasons") or [])
                    if str(x)
                ]
                exclude_codes = gated_reasons or ["no_plan"]
                _write_terminal_exclusion_warning(
                    qid=qid,
                    question=sample.question,
                    err_codes=exclude_codes,
                    phase="planner",
                    step_kind="plan",
                )
                diag_entry.update(
                    {
                        "status": "excluded",
                        "exclude_reason": (gated_reasons[0] if gated_reasons else "no_plan"),
                        "exclude_err_codes": exclude_codes,
                    }
                )
                _write_jsonl_entry(filter_stats_handle, diag_entry)
                _emit_qid_end(qid, status="no_plan", exclude_err_codes=exclude_codes)
                continue

            retrieval_queries = None
            if retrieval_alignments is not None:
                from tot.sft.retrieval_query_alignment import validate_plan_alignment
                try:
                    alignment_record = retrieval_alignments.get(qid)
                    if alignment_record is not None and str(alignment_record.get("qid")) != qid:
                        raise ValueError("retrieval_query_alignment:qid_mismatch")
                    retrieval_queries = validate_plan_alignment(plan_steps, sample.question, alignment_record)
                except ValueError as exc:
                    reason = str(exc)
                    skipped += 1
                    warning_filtered += 1
                    _write_terminal_exclusion_warning(qid=qid, question=sample.question,
                        err_codes=[reason], phase="alignment", step_kind="retrieve")
                    diag_entry.update(status="excluded", exclude_reason=reason, exclude_err_codes=[reason])
                    _write_jsonl_entry(filter_stats_handle, diag_entry)
                    _emit_qid_end(qid, status="retrieval_query_alignment_failed", exclude_err_codes=[reason])
                    continue
                diag_entry["retrieval_query_alignment_sha256"] = args.retrieval_query_alignment_sha256

            rollout = PlanRollout(
                env,
                sample.question,
                str(sample.qid),
                sample.answer,
                sample_obj=sample,
                text_output_dir=text_root,
                alias_view=_pick_alias_view(),
                plan_bundle=teacher_plan_bundle,
                retrieval_queries=retrieval_queries,
                answer_criterion=args.answer_criterion,
            )
            try:
                _write_qid_heartbeat(
                    qid=qid,
                    question=sample.question,
                    q_template=q_template,
                    sample_raw=sample_raw,
                    stage="rollout_run",
                    started_wall_time=qid_started_wall,
                )
                with _question_timeout_guard(
                    _remaining_question_timeout(question_timeout_seconds, qid_started_at, qid=qid),
                    qid=qid,
                ):
                    rollout.run(plan_steps)
            except QuestionTimeoutError:
                _handle_question_timeout(
                    qid=qid,
                    question=sample.question,
                    q_template=q_template,
                    sample_raw=sample_raw,
                    started_at=qid_started_at,
                    stage="rollout_run",
                    schema_inventory_events=reset_inventory_events,
                )
                continue
            except RetrievalPlanAdaptationError as exc:
                reason = str(exc)
                skipped += 1
                warning_filtered += 1
                _write_terminal_exclusion_warning(qid=qid, question=sample.question,
                    err_codes=[reason], phase="planner", step_kind="plan")
                diag_entry.update(status="excluded", exclude_reason=reason, exclude_err_codes=[reason])
                _write_jsonl_entry(filter_stats_handle, diag_entry)
                _emit_qid_end(qid, status="retrieval_plan_adaptation_failed", exclude_err_codes=[reason])
                continue
            except RuntimeError as exc:
                if rollout._looks_like_prompt_too_long(exc):
                    rollout._record_prompt_too_long_warning(
                        prompt_text=str(exc),
                        stage="rollout_run",
                        step_kind=None,
                        step_index=-1,
                        err_code="prompt_too_long:rollout",
                    )
                else:
                    raise
            expand_attempt_count = sum(
                1
                for evt in rollout.expand_diag_events
                if isinstance(evt, dict) and str(evt.get("expand_stage") or "") == "execute"
            )
            expand_success_count = sum(
                1
                for evt in rollout.expand_diag_events
                if isinstance(evt, dict)
                and str(evt.get("expand_stage") or "") == "execute"
                and bool(evt.get("ok"))
            )
            if rollout.expand_diag_events:
                for evt in rollout.expand_diag_events:
                    _write_jsonl_entry(expand_diag_handle, evt if isinstance(evt, dict) else None)
            if not rollout.records:
                skipped += 1
                warning_filtered += 1
                no_record_events = list(rollout.warning_events or [])
                no_record_events.append(
                    {
                        "err_code": "no_records",
                        "phase": "rollout",
                        "step_kind": "trajectory",
                    }
                )
                _write_jsonl_entry(
                    warn_handle,
                    _build_warning_entry(
                        qid=qid,
                        question=sample.question,
                        warning_events=no_record_events,
                        seen_keys=seen_warning_keys,
                    ),
                )
                diag_entry.update(
                    {
                        "status": "excluded",
                        "exclude_reason": "no_records",
                        "exclude_err_codes": ["no_records"],
                        "expand_attempt_count": int(expand_attempt_count),
                        "expand_success_count": int(expand_success_count),
                    }
                )
                _write_jsonl_entry(filter_stats_handle, diag_entry)
                _emit_qid_end(qid, status="no_records", warning_count=len(rollout.warning_events))
                continue

            if rollout.warning_events:
                if text_root is not None:
                    try:
                        rollout._write_full_log(rollout.records)
                    except Exception:
                        logging.exception("failed to write warning rollout logs for %s", qid)
                warning_entry = _build_warning_entry(
                    qid=qid,
                    question=sample.question,
                    warning_events=rollout.warning_events,
                    seen_keys=seen_warning_keys,
                )
                err_codes = list(warning_entry.get("err_codes") or []) if isinstance(warning_entry, dict) else []
                warning_filtered += 1
                _write_jsonl_entry(warn_handle, warning_entry)
                exclude_reason = "warning_filtered"
                if any(code.startswith("expand_required_but_failed") for code in err_codes):
                    exclude_reason = "expand_required_but_failed"
                warning_debug: List[Dict[str, Any]] = []
                if isinstance(warning_entry, dict):
                    for step_dbg in list(warning_entry.get("warning_steps") or [])[:8]:
                        if not isinstance(step_dbg, dict):
                            continue
                        item: Dict[str, Any] = {
                            "err_code": step_dbg.get("err_code"),
                            "step_kind": step_dbg.get("step_kind"),
                        }
                        if isinstance(step_dbg.get("alignment_debug"), dict):
                            item["alignment_debug"] = copy.deepcopy(step_dbg.get("alignment_debug"))
                        visible_summary = step_dbg.get("visible_summary")
                        if isinstance(visible_summary, dict):
                            setop_dbg = visible_summary.get("setop")
                            if isinstance(setop_dbg, dict):
                                compact_setop: Dict[str, Any] = {
                                    "args": copy.deepcopy(setop_dbg.get("args")),
                                    "from_set_display": setop_dbg.get("from_set_display"),
                                    "from_set_internal": setop_dbg.get("from_set_internal"),
                                }
                                for key in ("from_set_meta", "input_set_meta", "deferred_probe"):
                                    if isinstance(setop_dbg.get(key), (dict, list)):
                                        compact_setop[key] = copy.deepcopy(setop_dbg.get(key))
                                item["setop_debug"] = compact_setop
                        warning_debug.append(item)
                diag_entry.update(
                    {
                        "status": "excluded",
                        "exclude_reason": exclude_reason,
                        "exclude_err_codes": err_codes,
                        "warning_step_count": int(len(rollout.warning_events)),
                        "warning_debug": warning_debug,
                        "expand_attempt_count": int(expand_attempt_count),
                        "expand_success_count": int(expand_success_count),
                    }
                )
                _write_jsonl_entry(filter_stats_handle, diag_entry)
                rejected_written += _write_rejected_rollout(
                    rollout.records,
                    status=exclude_reason,
                    err_codes=err_codes,
                )
                _emit_qid_end(
                    qid,
                    status="warning_filtered",
                    warning_count=len(rollout.warning_events),
                    err_codes=err_codes,
                )
                continue

            protocol_profile = getattr(rollout.agent, "protocol_profile", None)
            if protocol_profile is None:
                raise ValueError("protocol_profile_missing_for_sft_episode")
            final_parity = rollout.final_parity(plan_steps)
            diag_entry["final_parity"] = copy.deepcopy(final_parity)
            if not bool(final_parity.get("passed")):
                warning_filtered += 1
                parity_status = str(final_parity.get("status") or "mismatch")
                failure_outcome = parity_adapter_registry.failure_outcome(
                    protocol_profile.answer_adapter,
                    final_parity,
                )
                err_code = str(failure_outcome["err_code"])
                exclude_reason = str(failure_outcome["exclude_reason"])
                parity_event = {
                    "step_index": max(0, len(rollout.records) - 1),
                    "phase": "action",
                    "step_kind": "finish",
                    "err_code": err_code,
                    "final_parity": copy.deepcopy(final_parity),
                }
                _write_jsonl_entry(
                    warn_handle,
                    _build_warning_entry(
                        qid=qid,
                        question=sample.question,
                        warning_events=[parity_event],
                        seen_keys=seen_warning_keys,
                    ),
                )
                diag_entry.update(
                    {
                        "status": "excluded",
                        "exclude_reason": exclude_reason,
                        "exclude_err_codes": [err_code],
                        "record_count": int(len(rollout.records)),
                        "expand_attempt_count": int(expand_attempt_count),
                        "expand_success_count": int(expand_success_count),
                    }
                )
                _write_jsonl_entry(filter_stats_handle, diag_entry)
                rejected_written += _write_rejected_rollout(
                    rollout.records,
                    status=exclude_reason,
                    err_codes=[err_code],
                )
                _emit_qid_end(
                    qid,
                    status="final_parity_filtered",
                    err_codes=[err_code],
                    final_parity_status=parity_status,
                )
                continue

            if protocol_profile.answer_adapter:
                validation_certificate = build_validation_certificate(
                    qid=qid,
                    records=rollout.records,
                    pipeline_output=getattr(env, "_last_sql_pipeline_output", None),
                    plan_bundle=getattr(env, "_last_plan_bundle", None),
                    final_parity=final_parity,
                    agent=rollout.agent,
                    run_manifest=run_manifest,
                    raw_sample=(
                        sample.raw if isinstance(getattr(sample, "raw", None), dict) else {}
                    ),
                )
                diag_entry["validation_certificate"] = copy.deepcopy(
                    validation_certificate
                )
                if not bool(validation_certificate.get("passed")):
                    warning_filtered += 1
                    failure_fields = certificate_failure_fields(validation_certificate)
                    err_code = "validation_certificate_failed:" + ",".join(
                        failure_fields or ["unknown"]
                    )
                    certificate_event = {
                        "step_index": max(0, len(rollout.records) - 1),
                        "phase": "action",
                        "step_kind": "validation_certificate",
                        "err_code": err_code,
                        "validation_certificate": copy.deepcopy(validation_certificate),
                    }
                    _write_jsonl_entry(
                        warn_handle,
                        _build_warning_entry(
                            qid=qid,
                            question=sample.question,
                            warning_events=[certificate_event],
                            seen_keys=seen_warning_keys,
                        ),
                    )
                    diag_entry.update(
                        {
                            "status": "excluded",
                            "exclude_reason": "validation_certificate_failed",
                            "exclude_err_codes": [err_code],
                            "validation_certificate_failure_fields": failure_fields,
                            "record_count": int(len(rollout.records)),
                            "expand_attempt_count": int(expand_attempt_count),
                            "expand_success_count": int(expand_success_count),
                        }
                    )
                    _write_jsonl_entry(filter_stats_handle, diag_entry)
                    rejected_written += _write_rejected_rollout(
                        rollout.records,
                        status="validation_certificate_failed",
                        err_codes=[err_code],
                    )
                    _emit_qid_end(
                        qid,
                        status="validation_certificate_filtered",
                        err_codes=[err_code],
                        validation_certificate_failure_fields=failure_fields,
                    )
                    continue
                for rec in rollout.records:
                    rec["validation_certificate"] = copy.deepcopy(
                        validation_certificate
                    )

            if admission_tokenizer is not None:
                try:
                    token_admission = _rollout_token_admission(
                        rollout.records,
                        tokenizer=admission_tokenizer,
                        max_seq_len=token_max_seq_len,
                        system_text=str(args.token_system_text or ""),
                        enable_thinking=admission_enable_thinking,
                        tokenizer_identity=admission_tokenizer_identity,
                        tokenizer_digest=admission_tokenizer_digest,
                    )
                except Exception as exc:
                    token_admission = {
                        "schema_version": "actview_raw_episode_token_admission_v1",
                        "token_contract_version": TOKEN_CONTRACT_VERSION,
                        "accepted": False,
                        "reason": "token_contract_error",
                        "detail": f"{type(exc).__name__}:{exc}",
                        "record_count": int(len(rollout.records)),
                        "eligible_record_count": 0,
                        "row_lengths": [],
                        "row_lengths_sha256": hashlib.sha256(b"[]").hexdigest(),
                        "max_row_tokens": 0,
                        "max_seq_len": token_max_seq_len,
                        "enable_thinking": admission_enable_thinking,
                        "system_text_sha256": hashlib.sha256(
                            str(args.token_system_text or "").encode("utf-8")
                        ).hexdigest(),
                        "tokenizer": copy.deepcopy(admission_tokenizer_identity),
                        "tokenizer_digest": admission_tokenizer_digest,
                    }
                diag_entry["token_admission"] = copy.deepcopy(token_admission)
                if not bool(token_admission.get("accepted")):
                    warning_filtered += 1
                    reason = str(token_admission.get("reason") or "unknown")
                    err_code = f"token_contract:{reason}"
                    _write_terminal_exclusion_warning(
                        qid=qid,
                        question=sample.question,
                        err_codes=[err_code],
                        phase="episode_admission",
                        step_kind="token_contract",
                        extra={"token_admission": copy.deepcopy(token_admission)},
                    )
                    diag_entry.update(
                        {
                            "status": "excluded",
                            "exclude_reason": reason,
                            "exclude_err_codes": [err_code],
                            "record_count": int(len(rollout.records)),
                            "expand_attempt_count": int(expand_attempt_count),
                            "expand_success_count": int(expand_success_count),
                        }
                    )
                    _write_jsonl_entry(filter_stats_handle, diag_entry)
                    rejected_written += _write_rejected_rollout(
                        rollout.records,
                        status=reason,
                        err_codes=[err_code],
                    )
                    _emit_qid_end(
                        qid,
                        status="token_contract_filtered",
                        err_codes=[err_code],
                        max_row_tokens=int(token_admission.get("max_row_tokens") or 0),
                        max_seq_len=token_max_seq_len,
                    )
                    continue
                compact_admission = _compact_token_admission(token_admission)
                for rec in rollout.records:
                    rec["token_admission"] = copy.deepcopy(compact_admission)
            # 额外输出文本日志，按 JSONL 顺序写在 steps.txt
            try:
                rollout._write_full_log(rollout.records)
            except Exception:
                pass

            for rec in rollout.records:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += len(rollout.records)
            fout.flush()
            diag_entry.update(
                {
                    "status": "kept",
                    "exclude_reason": "",
                    "exclude_err_codes": [],
                    "record_count": int(len(rollout.records)),
                    "expand_attempt_count": int(expand_attempt_count),
                    "expand_success_count": int(expand_success_count),
                }
            )
            _write_jsonl_entry(filter_stats_handle, diag_entry)
            _emit_qid_end(
                qid,
                status="kept",
                record_count=len(rollout.records),
                warning_count=len(rollout.warning_events),
            )
            if upload_manager:
                upload_manager.notify_question_finished()
            elif progress_tracker_only and hf_progress_path is not None:
                _update_progress_file(hf_progress_path, args.hf_upload_batch_questions, 1)

            if processed % max(1, args.log_every) == 0:
                logging.info(
                    "processed=%d written=%d rejected_written=%d skipped=%d skip_list=%d skip_not_in_only=%d warn_filtered=%d output=%s",
                    processed,
                    written,
                    rejected_written,
                    skipped,
                    skipped_by_list,
                    skipped_not_in_only,
                    warning_filtered,
                    out_path,
                )

    if upload_manager:
        upload_manager.finalize(upload_warnings=True)

    logging.info(
        "Done processed=%d written=%d rejected_written=%d skipped=%d skip_list=%d skip_not_in_only=%d warn_filtered=%d output=%s rejected_output=%s warn_log=%s filter_stats=%s expand_diag=%s",
        processed,
        written,
        rejected_written,
        skipped,
        skipped_by_list,
        skipped_not_in_only,
        warning_filtered,
        out_path,
        rejected_output_path,
        warn_output_path,
        filter_stats_output_path,
        expand_diag_output_path,
    )
    profile_writer.emit(
        "run.end",
        level="basic",
        processed=processed,
        written=written,
        rejected_written=rejected_written,
        skipped=skipped,
        skip_list=skipped_by_list,
        skip_not_in_only=skipped_not_in_only,
        warn_filtered=warning_filtered,
        output=str(out_path),
        rejected_output=(
            str(rejected_output_path)
            if rejected_output_path is not None
            else None
        ),
        warn_output=str(warn_output_path),
        profile_output=str(profile_output_path),
        grouping_llm_calls_output=str(grouping_llm_calls_output_path),
    )


if __name__ == "__main__":
    main()
