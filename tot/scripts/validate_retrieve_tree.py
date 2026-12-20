"""Compare supplied roots with retrieve_tree through the real public tool.

Pass A calls GraphAgentEnv.reset/step for every source root and checks the
complete result after execution. Pass B resets and runs the existing
PlanRollout, including its shared Expand decisions and complete final_parity.
The source IDs are checker inputs only; they never enter a retrieval request.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import copy
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping

from tot.env.graph_agent_env import GraphAgentEnv, _coerce_sample
from tot.planner.plan_actions import plan_action_adapter, retrieval_root_steps
from tot.protocol.catalog import SCHEMA_DISCLOSURE_VERSION, SchemaScope
from tot.runtime_contract import capture_runtime_configuration
from tot.sft.retrieval_query_alignment import (
    load_alignment_manifest, plan_root_descriptors, validate_plan_alignment, write_alignment_manifest,
)


MODES = ("provided_roots_v1", "retrieve_tree")


@contextmanager
def validation_environment(mode: str):
    """One fixed runtime setting for the two compared starting policies."""
    settings = {
        "TOT_STARTING_POINT_POLICY": mode,
        "TOT_ORACLE_PLAN_RUNTIME": "0",
        "TOT_QUESTION_UNDERSTANDING": "legacy",
        "TOT_THOUGHT_MODE": "neutral",
        "TOT_OBSERVATION_STYLE": "compact_v1",
        "PLAN_THOUGHT_MODE": "runtime_neutral",
        "TOT_QUIET_RUN": "1",
        "TOT_ANCHOR_POOL_IN_PROMPT": None,
        "TOT_CLASS_POOL_IN_PROMPT": None,
        "TOT_KQAPRO_ENTITY_POOL_IN_PROMPT": None,
        "TOT_RETRIEVE_ANCHOR_POOL": None,
    }
    previous = {key: os.environ.get(key) for key in settings}
    try:
        for key, value in settings.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _complete_members(backend: Any, expression: Mapping, expected_size: int) -> tuple[str, ...]:
    """Check the real expression, never an observation's member preview."""
    if expected_size < 0:
        raise ValueError("candidate_count_unavailable")
    result = backend.materialize_backend_expr(copy.deepcopy(dict(expression)), sample_limit=expected_size + 1)
    if result.get("status") not in {"ok", "empty"}:
        raise ValueError("candidate_materialization_failed:" + str(result.get("status")))
    if result.get("members_limited") is not False:
        raise ValueError("candidate_materialization_incomplete")
    members = tuple(str(identifier) for identifier in result.get("members") or ())
    if len(set(members)) != len(members) or len(members) != expected_size:
        raise ValueError("candidate_count_mismatch")
    if int(result.get("exact_size", expected_size)) != expected_size:
        raise ValueError("candidate_count_mismatch")
    return members


def _source_root_ids(backend, step) -> tuple[str, ...]:
    """Original root denotation, evaluated outside the retrieval tool."""
    if str(step.get("kind") or "").lower() == "retrieve":
        identifier = str((step.get("retrieve") or {}).get("anchor_id") or "").strip()
        if not identifier:
            raise ValueError("source_root_missing_id")
        return (identifier,)
    # Preserve KoPL Find's complete same-name collection, not a teacher QID.
    result = backend.execute_typed_action(
        "Project", copy.deepcopy(step["project"]),
        input_handles={"by_arg": {}, "by_id": {}}, sample_limit=1,
    )
    if result.get("status") not in {"ok", "empty"}:
        raise ValueError("source_root_unavailable")
    expression = result.get("backend_expr")
    if not isinstance(expression, Mapping):
        raise ValueError("source_root_expression_missing")
    return _complete_members(backend, expression, int(result["exact_size"]))


def _public_root_action(agent, step, retrieval_queries=None):
    state = getattr(getattr(agent, "_current", None), "state", None) or {}
    view = agent._plan_action_execution_view(state)
    if retrieval_queries is not None:
        view = replace(view, retrieval_queries=retrieval_queries)
    materialized = plan_action_adapter.materialize(step, view)
    if materialized is None or materialized.planner_action is None:
        raise ValueError("retrieval_query_unavailable")
    return materialized.wire_action


def _tree_inventory_complete(frontier: Mapping) -> bool | None:
    """Runtime frontiers omit False; absent/unknown frontiers stay unknown."""
    if "inventory_complete" in frontier:
        return frontier["inventory_complete"]
    if (frontier.get("schema_version") == SCHEMA_DISCLOSURE_VERSION
            and isinstance(frontier.get("scope"), Mapping)):
        try:
            SchemaScope(frontier["scope"].get("kind"), frontier["scope"].get("id"))
        except ValueError:
            return None
        return False
    return None


def _root_result(agent, expected_ids, *, set_id=None, require_retrieval_receipt=True) -> dict:
    state = getattr(getattr(agent, "_current", None), "state", None) or {}
    set_id = str(set_id or (state.get("__last_meta_status__") or {}).get("set") or state.get("last_set_id") or "")
    meta = (state.get("sets_meta") or {}).get(set_id) or {}
    expression = meta.get("backend_expr")
    if not isinstance(expression, Mapping):
        raise ValueError("candidate_expression_missing")
    count = int(meta.get("exact_size", meta.get("size", -1)))
    expected_ids = tuple(expected_ids)
    if expression.get("op") == "retrieval_ref" or (
            not require_retrieval_receipt and callable(getattr(agent.gfunc, "backend_expr_membership", None))):
        # The persistent membership owner validates this immutable reference.
        # Ask the full expression for held-out membership and count; never
        # download a million rows merely to inspect a few source identities.
        count_result = agent.gfunc.count_backend_expr(copy.deepcopy(dict(expression)))
        if count < 0 or count_result.get("status") != "ok" or count_result.get("value") != count:
            raise ValueError("candidate_count_mismatch")
        membership = agent.gfunc.backend_expr_membership(copy.deepcopy(dict(expression)), expected_ids)
        if membership.get("status") != "ok" or membership.get("complete") is not True:
            raise ValueError("candidate_membership_incomplete")
        matched = set(membership.get("matched_ids") or ())
        if not matched <= set(expected_ids):
            raise ValueError("candidate_membership_scope_mismatch")
        missing = sorted(set(expected_ids) - matched)
        members_digest = None
        verification = "backend_expression_membership_and_count"
    else:
        members = _complete_members(agent.gfunc, expression, count)
        missing = sorted(set(expected_ids) - set(members))
        members_digest = hashlib.sha256(json.dumps(sorted(members), ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
        verification = "complete_materialization_count_and_digest"
    receipt = meta.get("retrieval_receipt") or {}
    if require_retrieval_receipt and getattr(getattr(agent, "starting_point_policy", None), "name", None) == "retrieve_tree" and not receipt:
        raise ValueError("retrieval_receipt_missing")
    if receipt and receipt.get("complete") is not True:
        raise ValueError("retrieval_receipt_incomplete")
    if receipt and (receipt.get("candidate_count") != count or not receipt.get("candidate_digest")
                    or (members_digest is not None and receipt.get("candidate_digest") != members_digest)):
        raise ValueError("retrieval_receipt_mismatch")
    surface = meta.get("set_relation_surface") or {}
    frontier = surface.get("schema_frontier") or {}
    omitted = (surface.get("debug") or {}).get("inventory_omitted_count")
    if not frontier:
        # Typed Union publishes through navigation, without copying its
        # surface into set metadata. Read that existing record; never build
        # a new tree in the checker or charge it outside the tool timer.
        for record in (state.get("schema_navigation") or {}).values():
            view = record.get("view") or {}
            if view.get("scope_kind") == "entity_set" and view.get("set_id") == set_id:
                frontier, omitted = view, record.get("inventory_omitted_count")
                break
    return {
        "set_id": set_id, "candidate_count": count, "complete": True,
        "members_sha256": members_digest,
        "membership_verification": verification,
        "backend_reference": expression.get("ref"),
        "expected_ids": list(expected_ids), "missing_ids": missing, "covered": not missing,
        "source_root_empty": not bool(expected_ids), "empty_result": count == 0,
        "retrieval_receipt": copy.deepcopy(receipt),
        "tree_inventory_complete": _tree_inventory_complete(frontier),
        "tree_inventory_omitted_count": omitted,
    }


def probe_roots(env, sample, steps, *, timeout_seconds: float, retrieval_queries=None) -> list[dict]:
    """Every root gets an independent real reset, including failed roots."""
    from tot.sft.generate_freebase_plan_sft import ensure_action_phase, _question_timeout_guard

    rows = []
    for position, step in retrieval_root_steps(steps):
        row = {"plan_position": position, "plan_uid": str(step.get("uid") if step.get("uid") is not None else position),
               "covered": False, "status": "root_execution_failed", "tool_wall_seconds": None}
        try:
            with _question_timeout_guard(timeout_seconds, qid=sample.qid):
                env.reset(sample_obj=sample)
                action = _public_root_action(env.agent, step, retrieval_queries)
                row["action"] = action
                _, _, done = ensure_action_phase(env, None)
                if done:
                    raise ValueError("episode_ended_before_root")
                started = time.perf_counter()
                try:
                    _, _, _, info = env.step(action)
                finally:
                    row["tool_wall_seconds"] = time.perf_counter() - started
                if info.get("err_code"):
                    # Preserve backend/tree diagnostics without conflating an
                    # execution failure with a successfully searched empty S.
                    retrieval_error = (info.get("meta") or {}).get("retrieval_error")
                    if retrieval_error:
                        row["retrieval_error"] = copy.deepcopy(retrieval_error)
                    raise ValueError(str(info["err_code"]))
                # The checker obtains source identities only after the tool ran.
                expected_ids = _source_root_ids(env.agent.gfunc, step)
                row.update(_root_result(env.agent, expected_ids))
                row["status"] = "passed" if row["covered"] else ("empty_result" if row["candidate_count"] == 0 else "root_not_recalled")
        except TimeoutError as exc:
            row.update(status="timeout", error=str(exc))
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}:{exc}"
        rows.append(row)
    return rows


def failure_category(row: Mapping) -> str:
    if row.get("error"):
        return str(row.get("error_category") or "execution_failed")
    if any(root.get("tree_inventory_complete") is not True
           or (root.get("tree_inventory_omitted_count") or 0) > 0
           for root in row.get("roots") or () if root.get("complete")):
        return "tree_inventory_incomplete"
    if ((row.get("final_parity") or {}).get("passed") and not row.get("warnings")
            and row.get("all_gt_roots_covered") is False):
        return "answer_correct_without_all_gt_roots"
    if any(root.get("status") != "passed" for root in row.get("roots") or ()):
        return "root_not_recalled" if any(root.get("status") in {"root_not_recalled", "empty_result"}
                                         for root in row["roots"]) else "root_execution_failed"
    if row.get("warnings"):
        return "structure_or_action_failed"
    if not (row.get("final_parity") or {}).get("passed"):
        return "final_answer_mismatch"
    return "passed"


def _run_continuation(env, sample, bundle, steps, trace_path, *, retrieval_queries=None, progress=None):
    """The existing teacher/Expand/final-parity pipeline has one execution path."""
    from tot.sft.generate_freebase_plan_sft import PlanRollout

    rollout = PlanRollout(env, sample.question, sample.qid, sample.answer,
                          sample_obj=sample, plan_bundle=bundle, retrieval_queries=retrieval_queries)
    started = time.perf_counter()
    try:
        rollout.run(copy.deepcopy(steps))
    finally:
        elapsed = time.perf_counter() - started
        if progress is not None:
            progress.update(synthesis_wall_seconds=elapsed, warnings=copy.deepcopy(rollout.warning_events))
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        with trace_path.open("w", encoding="utf-8") as stream:
            for record in rollout.records:
                stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    parity = rollout.final_parity(steps)
    root_bindings = []
    if retrieval_queries is not None:
        state = env.agent._current.state
        for _, step in retrieval_root_steps(steps):
            actual = env.agent._resolve_set_id_for_meta_lookup(state, rollout._resolve_ref(step["produces"]))
            root_bindings.append({"plan_uid": str(step["uid"]), "produces": step["produces"],
                "set_id": actual, "query": retrieval_queries[str(step["uid"])],
                "retrieval_receipt": copy.deepcopy((state.get("sets_meta", {}).get(actual) or {}).get("retrieval_receipt"))})
    return {
        "continuation_root_bindings": root_bindings,
        "synthesis_wall_seconds": elapsed, "warnings": copy.deepcopy(rollout.warning_events),
        "action_count": sum(record.get("phase") == "action" for record in rollout.records),
        "expand_count": sum((record.get("action_json") or {}).get("name") in {"Expand", "ExpandSeq"}
                            for record in rollout.records),
        "final_parity": parity,
        "continuation_passed": bool(parity.get("passed")) and not rollout.warning_events,
    }


def validate_sample(env, sample, *, timeout_seconds: float, trace_path: Path,
                    alignment_record=None, require_alignment=False) -> dict:
    from tot.sft.generate_freebase_plan_sft import _question_timeout_guard

    row = {"qid": sample.qid, "question": sample.question, "mode": env.agent.starting_point_policy.name,
           "query_source": "frozen_root_alignment" if require_alignment else "source_public_name",
           "root_binding_strategy": "source_root_aligned", "roots": [], "warnings": [],
           "synthesis_wall_seconds": None, "final_parity": {"passed": False}}
    started = time.perf_counter()
    retrieval_queries = None
    try:
        with _question_timeout_guard(timeout_seconds, qid=sample.qid):
            env.reset(sample_obj=sample)
            bundle = copy.deepcopy(getattr(env, "_last_plan_bundle", None) or {})
            steps = bundle.get("linear") or []
            if not steps or bundle.get("runtime_plan_status", "executable") != "executable":
                raise ValueError("source_plan_unavailable:" + str(bundle.get("runtime_plan_status")))
            row["source_root_count"] = sum(1 for _ in retrieval_root_steps(steps))
            if require_alignment:
                if alignment_record is not None and alignment_record.get("qid") != sample.qid:
                    raise ValueError("retrieval_query_alignment:qid_mismatch")
                retrieval_queries = validate_plan_alignment(steps, sample.question, alignment_record)
                row["query_alignment"] = copy.deepcopy(alignment_record["roots"])
                row["alignment_provenance"] = copy.deepcopy(alignment_record.get("provenance"))
            elif row["mode"] == "retrieve_tree":
                # Canonical-name measurements are an explicit checker-only
                # reference. Production teachers cannot fall back to it.
                view = env.agent._plan_action_execution_view(env.agent._current.state)
                retrieval_queries = {root["step_uid"]: root["public_name"]
                                     for root in plan_root_descriptors(steps, view.label_for)}
        row["roots"] = probe_roots(env, sample, steps, timeout_seconds=timeout_seconds,
                                   retrieval_queries=retrieval_queries)
        row["all_gt_roots_covered"] = (all(root["covered"] for root in row["roots"])
                                       if row["roots"] else None)
        with _question_timeout_guard(timeout_seconds, qid=sample.qid):
            env.reset(sample_obj=sample)
            row.update(_run_continuation(env, sample, bundle, steps, trace_path,
                                         retrieval_queries=retrieval_queries, progress=row))
    except TimeoutError as exc:
        row.update(error_category="timeout", error=str(exc))
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}:{exc}"
        if str(exc).startswith("retrieval_query_alignment:"):
            row["error_category"] = "query_unaligned" if "unmatched_roots:" in str(exc) else "query_alignment_invalid"
    row["total_wall_seconds"] = time.perf_counter() - started
    row["final_answer_passed_without_all_gt_roots"] = bool(
        row.get("all_gt_roots_covered") is False and (row.get("final_parity") or {}).get("passed"))
    row["status"] = failure_category(row)
    return row


def _latencies(values):
    ordered = sorted(float(value) for value in values if value is not None)
    def percentile(p):
        return ordered[max(0, math.ceil(len(ordered) * p) - 1)] if ordered else None
    return {"count": len(ordered), "total_seconds": sum(ordered), "p50_seconds": percentile(.5), "p95_seconds": percentile(.95)}


def summarize(rows: list[dict], mode: str) -> dict:
    selected = [row for row in rows if row["mode"] == mode]
    roots = [root for row in selected for root in row.get("roots") or ()]
    rooted = [row for row in selected if row.get("roots")]
    no_entity_roots = sum(row.get("source_root_count") == 0 for row in selected)
    root_question_denominator = len(selected) - no_entity_roots
    all_roots_covered = sum(
        bool(row.get("roots"))
        and row.get("source_root_count", len(row.get("roots") or ()))
        == len(row.get("roots") or ())
        and all(root.get("status") == "passed" for root in row.get("roots") or ())
        for row in selected
    )
    parity_passed = sum((row.get("final_parity") or {}).get("passed") is True for row in selected)
    rollout_passed = sum(bool(row.get("continuation_passed")) for row in selected)
    tool_rows = roots
    return {
        "questions": len(selected), "roots": len(roots),
        "roots_covered": sum(root.get("status") == "passed" for root in roots),
        "root_coverage": sum(root.get("status") == "passed" for root in roots) / len(roots) if roots else None,
        "questions_with_entity_roots": len(rooted), "questions_all_roots_covered": all_roots_covered,
        "question_root_denominator": root_question_denominator,
        "question_root_coverage": all_roots_covered / root_question_denominator if root_question_denominator else None,
        "questions_without_entity_roots": no_entity_roots,
        "root_check_unavailable_questions": sum("source_root_count" not in row for row in selected),
        "root_coverage_scope": "measured_root_steps; unavailable questions remain in question_root_coverage denominator",
        "full_answer_passed": parity_passed,
        "full_answer_pass_rate": parity_passed / len(selected) if selected else None,
        "rollout_passed": rollout_passed,
        "rollout_pass_rate": rollout_passed / len(selected) if selected else None,
        "final_answer_passed_without_all_gt_roots": sum(row.get("final_answer_passed_without_all_gt_roots") is True for row in selected),
        "failure_counts": dict(Counter(row["status"] for row in selected)),
        "root_failure_counts": dict(Counter(root["status"] for root in roots)),
        "tree_inventory_incomplete_roots": sum(
            root.get("tree_inventory_complete") is False
            or (root.get("tree_inventory_omitted_count") or 0) > 0 for root in roots),
        "tree_inventory_unavailable_roots": sum(root.get("tree_inventory_complete") is None for root in roots),
        "empty_result_roots": sum(root.get("empty_result") is True for root in roots),
        "empty_source_roots": sum(root.get("source_root_empty") is True for root in roots),
        "tool_wall": _latencies(root.get("tool_wall_seconds") for root in tool_rows),
        "synthesis_wall": _latencies(row.get("synthesis_wall_seconds") for row in selected),
        "total_wall": _latencies(row.get("total_wall_seconds") for row in selected),
        "candidate_counts": [root.get("candidate_count") for root in roots],
    }


def _load_samples(path: Path, backend: str, qids: set[str], limit: int):
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:
        payload = json.loads(path.read_text())
        rows = payload if isinstance(payload, list) else next((payload[key] for key in ("data", "Data", "questions", "Questions")
                                                              if isinstance(payload.get(key), list)), [])
    samples = [_coerce_sample(row, backend=backend) for row in rows if isinstance(row, dict)]
    samples = [sample for sample in samples if sample is not None and (not qids or sample.qid in qids)]
    return samples[:limit] if limit > 0 else samples


def _export_alignment_input(env, sample, timeout_seconds: float):
    """Export one unchanged source plan, retaining ordinary per-QID failures."""
    from tot.sft.generate_freebase_plan_sft import _question_timeout_guard

    stage = "env_reset"
    try:
        with _question_timeout_guard(timeout_seconds, qid=sample.qid):
            env.reset(sample_obj=sample)
            bundle = env._last_plan_bundle or {}
            plan = bundle.get("linear") or []
            if not plan or bundle.get("runtime_plan_status", "executable") != "executable":
                return None, {"qid": sample.qid, "question": sample.question,
                    "status": "source_plan_rejected", "reason": "source_plan_unavailable",
                    "compiler_status": bundle.get("compiler_status"),
                    "runtime_plan_status": bundle.get("runtime_plan_status"),
                    "gated_reasons": bundle.get("gated_reasons") or [],
                    "validation_issues": bundle.get("plan_validation_issues") or []}
            stage = "public_root_labels"
            view = env.agent._plan_action_execution_view(env.agent._current.state)
            roots = plan_root_descriptors(plan, view.label_for)
            missing = [root["step_uid"] for root in roots
                       if not isinstance(root.get("public_name"), str) or not root["public_name"].strip()
                       or ("anchor_id" in root["target"]
                           and view.normalize_entity(root["public_name"]) == view.normalize_entity(root["target"]["anchor_id"]))]
            if missing:
                return None, {"qid": sample.qid, "question": sample.question,
                    "status": "public_label_missing", "reason": "root_public_name_missing",
                    "root_uids": missing}
            labels = {root["target"]["anchor_id"]: root["public_name"] for root in roots
                      if "anchor_id" in root["target"]}
            return {"qid": sample.qid, "question": sample.question, "plan": plan, "labels": labels}, None
    except TimeoutError as exc:
        return None, {"qid": sample.qid, "question": sample.question,
            "status": "question_timeout", "reason": "question_timeout", "stage": stage,
            "error": f"{type(exc).__name__}:{exc}"}
    except Exception as exc:
        return None, {"qid": sample.qid, "question": sample.question,
            "status": "source_plan_failed", "reason": "source_plan_export_failed", "stage": stage,
            "error": f"{type(exc).__name__}:{exc}"}


def main(argv=None, *, modes=MODES):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--kg-backend", choices=("kqapro", "freebase_sparql"), required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--kqapro-kb-path", type=Path)
    parser.add_argument("--freebase-sparql-url")
    parser.add_argument("--index-dir", required=True, type=Path)
    parser.add_argument("--retrieval-query-alignment", type=Path,
                        help="Frozen per-original-root question spans, shared with retrieve_tree SFT.")
    parser.add_argument("--export-alignment-inputs", type=Path,
                        help="Compile source plans and export offline alignment inputs, without running retrieval/rollout.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--qids", type=Path)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--question-timeout-seconds", type=float, default=180)
    args = parser.parse_args(argv)
    if args.export_alignment_inputs:
        modes = ("provided_roots_v1",)
    if not modes or any(mode not in MODES for mode in modes):
        raise ValueError("validation_mode_invalid")
    from tot.sft.generate_freebase_plan_sft import ConstantLLM, build_agent
    qids = set(args.qids.read_text().split()) if args.qids else set()
    samples = _load_samples(args.samples, args.kg_backend, qids, args.limit)
    if not samples:
        raise ValueError("validation_cohort_empty")
    alignment_bytes = args.retrieval_query_alignment.read_bytes() if args.retrieval_query_alignment else None
    query_records = load_alignment_manifest(args.retrieval_query_alignment) if args.retrieval_query_alignment else {}
    if args.retrieval_query_alignment and args.retrieval_query_alignment.read_bytes() != alignment_bytes:
        raise ValueError("retrieval_query_alignment:manifest_changed_during_load")
    query_metadata = ({"path": str(args.retrieval_query_alignment),
                       "sha256": hashlib.sha256(alignment_bytes).hexdigest()}
                      if args.retrieval_query_alignment else None)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "cohort.qids.txt").write_text("\n".join(sample.qid for sample in samples) + "\n")
    rows, runtime, export_rejections = [], {}, []
    export_fatal_error = None
    rejection_path = args.output_dir / "alignment_export_rejections.jsonl"
    if args.export_alignment_inputs:
        rejection_path.write_text("", encoding="utf-8")

    def reject_export(row):
        export_rejections.append(row)
        with rejection_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    with (args.output_dir / "results.jsonl").open("w", encoding="utf-8") as stream:
        for mode in modes:
            with validation_environment(mode):
                started = time.perf_counter()
                try:
                    agent = build_agent(args.dataset_name, args.data_dir or args.samples.parent, ConstantLLM(),
                        hide_plan_hints=True, kg_backend=args.kg_backend,
                        kqapro_kb_path=str(args.kqapro_kb_path) if args.kqapro_kb_path else None,
                        freebase_sparql_url=args.freebase_sparql_url, execution_contract="online",
                        relation_filter_mode="off", stage_budget=64,
                        runtime_options={"max_steps": 512, **({"index_dir": str(args.index_dir)} if mode == "retrieve_tree" else {})})
                    env = GraphAgentEnv(agent, dataset_name=args.dataset_name, dataset=[])
                    runtime[mode] = {"configuration": capture_runtime_configuration(agent),
                                     "initialization_wall_seconds": time.perf_counter() - started}
                    for sample in samples:
                        safe_id = hashlib.sha256(sample.qid.encode()).hexdigest()[:20]
                        trace_path = args.output_dir / "trajectories" / mode / f"{safe_id}.jsonl"
                        if args.export_alignment_inputs:
                            row, rejection = _export_alignment_input(env, sample, args.question_timeout_seconds)
                            if rejection is not None:
                                reject_export(rejection)
                            else:
                                rows.append(row)
                            print(json.dumps({"qid": sample.qid, "status": rejection["status"] if rejection else "exported"}), flush=True)
                            continue
                        require_alignment = bool(args.retrieval_query_alignment and mode == "retrieve_tree")
                        row = validate_sample(env, sample, timeout_seconds=args.question_timeout_seconds, trace_path=trace_path,
                            alignment_record=query_records.get(sample.qid), require_alignment=require_alignment)
                        rows.append(row)
                        stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                        stream.flush()
                        print(json.dumps({"mode": mode, "qid": sample.qid, "status": row["status"]}), flush=True)
                except Exception as exc:
                    error = f"{type(exc).__name__}:{exc}"
                    runtime.setdefault(mode, {})["initialization_error" if not runtime.get(mode) else "loop_error"] = error
                    if args.export_alignment_inputs:
                        export_fatal_error = error
                        completed = {row["qid"] for row in rows + export_rejections}
                        for sample in samples:
                            if sample.qid not in completed:
                                reject_export({"qid": sample.qid, "question": sample.question,
                                    "status": "initialization_failed", "reason": "alignment_export_initialization_failed",
                                    "error": error})
                        continue
                    completed = {row["qid"] for row in rows if args.export_alignment_inputs or row["mode"] == mode}
                    for sample in samples:
                        if sample.qid in completed:
                            continue
                        row = {"mode": mode, "qid": sample.qid, "status": "initialization_failed",
                               "error": error, "roots": []}
                        rows.append(row)
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
    if args.export_alignment_inputs:
        write_alignment_manifest(args.export_alignment_inputs, rows)
        metadata = {"status": "initialization_failed" if export_fatal_error else "completed",
                    "questions": len(samples), "exported": len(rows), "rejected": len(export_rejections),
                    "rejection_counts": dict(Counter(row["reason"] for row in export_rejections)),
                    "alignment_inputs": str(args.export_alignment_inputs), "rejections": str(rejection_path),
                    "cohort_qids": str(args.output_dir / "cohort.qids.txt"),
                    "samples_sha256": hashlib.sha256(args.samples.read_bytes()).hexdigest(),
                    "backend_snapshot_hash": os.getenv("TOT_FREEBASE_SNAPSHOT_HASH", ""), "runtime": runtime}
        (args.output_dir / "export_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str) + "\n")
        print(json.dumps(metadata, ensure_ascii=False, default=str))
        if export_fatal_error:
            raise ValueError("alignment_input_export_failed:" + str(runtime))
        return
    report = {"query_source": "frozen_root_alignment" if args.retrieval_query_alignment else "source_public_name", "baseline": "supplied_roots_reference",
              "query_alignment_manifest": query_metadata,
              "root_binding_strategy": "source_root_aligned",
              "reasoning_policy": "GT continuation with shared Expand; not autonomous QA",
              "autonomous_qa_evaluated": False,
              "evaluated_modes": list(modes),
              "model_autonomous_query_evaluated": False, "cohort_qids": [sample.qid for sample in samples],
              "production_validation_certificate_evaluated": False,
              "samples_sha256": hashlib.sha256(args.samples.read_bytes()).hexdigest(), "runtime": runtime,
              "modes": {mode: summarize(rows, mode) for mode in modes}}
    (args.output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n")
    print(json.dumps(report["modes"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
