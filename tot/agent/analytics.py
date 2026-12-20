from __future__ import annotations

import hashlib
import json
import os
import time
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

from tot.utils.trace_retention import (
    DEFAULT_TRACE_RETENTION_POLICY,
    normalize_success_sample_rate,
    normalize_trace_retention_policy,
)
from tot.protocol.trace_contract import runtime_trace_envelope
from tot.protocol.dataset_identity import schema_disclosure_provenance, with_schema_dataset_identity
from tot.runtime_contract import capture_runtime_configuration


class StageAnalytics:
    """Track stage transitions and per-action metadata for downstream analysis."""

    def __init__(self, agent):
        self.agent = agent
        self.reset()

    # ---------- lifecycle ----------
    def reset(self) -> None:
        self.action_counter: int = 0
        self.llm_counter: int = 0
        self.stage_timeline: List[Dict[str, Any]] = []
        self.stage_map: Dict[int, Dict[str, Any]] = {}
        self.action_events: List[Dict[str, Any]] = []
        # Full (unclipped) action events for offline reconstruction; NOT included in export().
        self.action_events_full: List[Dict[str, Any]] = []
        # Full LLM call trace (prompt + raw/clean outputs + optional oracle metadata).
        # This is intended for offline SFT/DPO synthesis; NOT included in export().
        self.llm_events: List[Dict[str, Any]] = []
        self.stats: Dict[str, Any] = {

            "duplicate_thoughts": 0,
        }

    # ---------- helpers ----------
    def _clip_text(self, text: Any, limit: int = 800) -> str:
        if isinstance(text, bytes):
            text = text.decode("utf-8", errors="replace")
        elif not isinstance(text, str):
            text = "" if text is None else str(text)
        if len(text) <= limit:
            return text
        return text[:limit] + "..."

    def current_stage_info(self):
        mgr = getattr(self.agent, "stage_mgr", None)
        if mgr and getattr(mgr, "stack", None):
            if mgr.stack:
                return mgr.stack[-1]
        return None

    def note_duplicate_thought(self) -> None:
        self.stats["duplicate_thoughts"] = self.stats.get("duplicate_thoughts", 0) + 1

    # ---------- llm logging ----------
    def record_llm_event(
        self,
        *,
        phase: str,
        prompt_text: str,
        raw_output: Any,
        clean_output: Any,
        meta: Optional[Dict[str, Any]] = None,
    ) -> int:
        """
        Record one LLM call.
        Returns a 1-based index that can be used to attach parse results later.
        """
        self.llm_counter += 1
        idx = self.llm_counter
        event: Dict[str, Any] = {
            "index": idx,
            "phase": phase,
            "prompt_text": prompt_text,
            "raw_output": raw_output,
            "clean_output": clean_output,
        }
        if meta:
            event.update(meta)
        self.llm_events.append(event)
        return idx

    def attach_llm_parse_result(
        self,
        llm_event_index: int,
        *,
        parsed_action: Optional[Dict[str, Any]] = None,
        parse_error: Optional[str] = None,
    ) -> None:
        """Attach parsed action (or parse error) to a previously recorded LLM event."""
        if not llm_event_index:
            return
        # events are stored 1-based in "index"
        pos = llm_event_index - 1
        if pos < 0 or pos >= len(self.llm_events):
            return
        if parsed_action is not None:
            self.llm_events[pos]["parsed_action"] = deepcopy(parsed_action)
        if parse_error is not None:
            self.llm_events[pos]["parse_error"] = str(parse_error)

    # ---------- stage hooks ----------
    def on_stage_start(self, stage_info) -> int:
        milestone = stage_info.milestone or {}

        det = getattr(self.agent, "detector", None)
        step_dict: Optional[Dict[str, Any]] = None
        step_idx: Optional[int] = None
        if det and getattr(det, "enabled", False) and hasattr(det, "current_step"):
            try:
                step_dict = det.current_step()
            except Exception:
                step_dict = None
            if step_dict and hasattr(det, "steps"):
                uid = step_dict.get("uid")
                if uid is not None:
                    try:
                        step_idx = next(
                            i for i, st in enumerate(getattr(det, "steps", [])) if st.get("uid") == uid
                        )
                    except StopIteration:
                        step_idx = None

        entry: Dict[str, Any] = {
            "timeline_idx": len(self.stage_timeline),
            "stage_stack_k": getattr(stage_info, "k", None),
            "stage_info_id": id(stage_info),
            "milestone_idx": milestone.get("idx"),
            "current_type": milestone.get("cur"),
            "next_type": milestone.get("nxt"),
            "relations": list(milestone.get("rels") or []),
            "stage_hint": getattr(stage_info, "stage_hint", ""),
            "enter_action_idx": getattr(stage_info, "enter_action_idx", self.action_counter),
            "enter_ts": getattr(stage_info, "enter_time", time.time()),
            "status": "active",
            "actions": [],

        }

        if step_dict:
            plan_meta = {
                "uid": step_dict.get("uid"),
                "kind": step_dict.get("kind"),
                "produces": step_dict.get("produces"),
                "requires": list(step_dict.get("requires") or []),
            }
            if "retrieve" in step_dict:
                plan_meta["retrieve"] = step_dict.get("retrieve")
            if "hop" in step_dict:
                plan_meta["hop"] = step_dict.get("hop")
            if step_idx is not None:
                plan_meta["index"] = step_idx
            entry["plan_step"] = plan_meta
        else:
            entry["plan_step"] = None

        self.stage_timeline.append(entry)
        self.stage_map[id(stage_info)] = entry
        stage_info.timeline_idx = entry["timeline_idx"]
        return entry["timeline_idx"]

    def on_stage_complete(self, stage_info, finished_uid, *, reason: str = "") -> int:
        entry = self.stage_map.get(id(stage_info))
        if not entry:
            return -1
        if entry.get("status") == "completed":
            return entry["timeline_idx"]

        exit_idx = getattr(stage_info, "exit_action_idx", None)
        if exit_idx is None:
            exit_idx = self.action_counter
        exit_ts = time.time()
        entry["status"] = "completed"
        entry["exit_action_idx"] = exit_idx
        entry["exit_ts"] = exit_ts
        entry["exit_reason"] = reason or getattr(stage_info, "exit_reason", "")
        entry["completed_uid"] = finished_uid
        entry["duration_actions"] = exit_idx - entry.get("enter_action_idx", exit_idx)
        enter_ts = entry.get("enter_ts")
        entry["duration_seconds"] = (exit_ts - enter_ts) if enter_ts else None

        stage_info.exit_action_idx = exit_idx
        stage_info.exit_time = exit_ts
        if reason:
            stage_info.exit_reason = reason

        return entry["timeline_idx"]

    def finalize_active_stage(self, *, reason: str = "finished", finished_uid: Any = None) -> None:
        stage = self.current_stage_info()
        if not stage:
            return
        self.on_stage_complete(stage, finished_uid, reason=reason)

    # ---------- action logging ----------
    def record_action_event(
        self,
        *,
        phase: str,
        action_obj: Optional[Dict[str, Any]],
        raw_action: Optional[str],
        observation: str,
        err_code: Optional[str],
        success: bool,
        done: bool,
        stage_before,
        stage_after,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self.action_counter += 1
        idx = self.action_counter

        before_entry = self.stage_map.get(id(stage_before)) if stage_before else None
        after_entry = self.stage_map.get(id(stage_after)) if stage_after else None

        event: Dict[str, Any] = {
            "index": idx,
            "phase": phase,
            "action_name": action_obj.get("name") if isinstance(action_obj, dict) else None,
            "action_args": action_obj.get("args") if isinstance(action_obj, dict) else None,
            "raw_action": raw_action,
            "observation": self._clip_text(observation, limit=1200),
            "error_code": err_code,
            "success": bool(success),
            "done": bool(done),

            "stage_before": before_entry["timeline_idx"] if before_entry else None,
            "stage_after": after_entry["timeline_idx"] if after_entry else None,
            "stage_transition": (
                before_entry
                and after_entry
                and before_entry["timeline_idx"] != after_entry["timeline_idx"]
            ),
        }
        try:
            runtime_evidence = self.agent._action_event_runtime_evidence()
        except Exception:
            runtime_evidence = {}
        if runtime_evidence:
            event["runtime_evidence"] = runtime_evidence
        if meta:
            event.update(meta)

        # Full event for offline reconstruction (kept separate to avoid bloating analysis.json).
        full_event = dict(event)
        full_event["observation_full"] = observation
        self.action_events_full.append(full_event)

        if before_entry:
            before_entry.setdefault("actions", []).append(idx)
        if after_entry and after_entry is not before_entry:
            after_entry.setdefault("actions", [])

        self.action_events.append(event)
        return event

    # ---------- export ----------
    def export(self) -> Dict[str, Any]:
        return {
            "stage_timeline": deepcopy(self.stage_timeline),
            "action_events": deepcopy(self.action_events),
            "stats": dict(self.stats),
        }

    def _trace_retention_policy(self) -> str:
        return normalize_trace_retention_policy(
            os.getenv("TOT_TRACE_RETENTION_POLICY", DEFAULT_TRACE_RETENTION_POLICY)
        )

    @staticmethod
    def _trace_success_sample_rate() -> float:
        return normalize_success_sample_rate(
            os.getenv("TOT_TRACE_SUCCESS_SAMPLE_RATE", "0"),
            default=0.0,
        )

    def _trace_success_sampled(self, rate: float) -> Tuple[bool, float]:
        qid = str(getattr(self.agent, "_qid", "") or "").strip()
        digest = hashlib.sha256(qid.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:8], "big") / float(1 << 64)
        return bucket < rate, bucket

    @staticmethod
    def _drop_proxy_successes() -> bool:
        return str(
            os.getenv("TOT_DROP_PROXY_SUCCESSES", "0") or "0"
        ).strip().lower() in {"1", "true", "yes", "on"}

    @staticmethod
    def _canonical_action_text(action: Any) -> str:
        if not isinstance(action, dict):
            return ""
        try:
            return json.dumps(action, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        except Exception:
            return str(action)

    def _action_event_by_index(self) -> Dict[int, Dict[str, Any]]:
        out: Dict[int, Dict[str, Any]] = {}
        for evt in self.action_events_full:
            if not isinstance(evt, dict):
                continue
            try:
                idx = int(evt.get("index"))
            except Exception:
                continue
            out[idx] = evt
        return out

    def _iter_trace_turns(self) -> List[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]]:
        action_by_index = self._action_event_by_index()
        action_events = [evt for evt in self.action_events_full if isinstance(evt, dict)]
        turns: List[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]] = []
        action_pos = 0
        for llm_evt in self.llm_events:
            if not isinstance(llm_evt, dict):
                continue
            phase = str(llm_evt.get("phase") or "")
            if phase != "action":
                continue
            action_evt = None
            try:
                before = int(llm_evt.get("action_counter_before"))
            except Exception:
                before = None
            if before is not None:
                action_evt = action_by_index.get(before + 1)
            if action_evt is None and action_pos < len(action_events):
                action_evt = action_events[action_pos]
            action_pos += 1
            turns.append((llm_evt, action_evt if isinstance(action_evt, dict) else None))
        return turns

    @staticmethod
    def _runtime_semantically_attested(action_event: Any) -> bool:
        if not isinstance(action_event, dict) or not bool(action_event.get("success")):
            return False
        runtime = action_event.get("runtime_evidence")
        attestation = (
            runtime.get("semantic_attestation")
            if isinstance(runtime, dict)
            else None
        )
        return bool(
            isinstance(attestation, dict)
            and attestation.get("program_verified") is True
            and attestation.get("ok") is True
        )

    @staticmethod
    def _dynamic_gt_from_snapshot(snapshot: Any) -> Tuple[Optional[Dict[str, Any]], str, str]:
        if not isinstance(snapshot, dict):
            return None, "", "snapshot_missing"
        dyn = snapshot.get("dynamic_gt") if isinstance(snapshot.get("dynamic_gt"), dict) else {}
        action = dyn.get("action")
        source = str(dyn.get("source") or "").strip()
        if dyn.get("available") and isinstance(action, dict):
            return deepcopy(action), source or "dynamic_gt", ""
        reason = str(dyn.get("unavailable_reason") or "")
        return None, source, reason

    @staticmethod
    def _deviation_type(source: str, parsed_action: Any, *, parse_error: bool = False, error_code: Any = None) -> str:
        if parse_error:
            return "parse_error"
        if error_code:
            return "error_code"
        parsed_name = str((parsed_action or {}).get("name") or "").strip() if isinstance(parsed_action, dict) else ""
        if source == "relation_expand":
            return "missing_expand" if parsed_name not in {"Expand", "ExpandSeq"} else "wrong_expand"
        if source == "large_set_view":
            return "missing_set_view" if parsed_name != "SetView" else "wrong_set_view"
        if source == "large_set_bucket_select":
            return "missing_bucket_select" if parsed_name != "SelectSetBuckets" else "wrong_bucket_select"
        if source == "finish":
            return "missing_finish" if parsed_name != "Finish" else "wrong_finish"
        if source == "plan_action":
            return "wrong_plan_action"
        return "wrong_action"

    def compute_trace_retention_summary(self) -> Dict[str, Any]:
        policy = self._trace_retention_policy()
        turns = self._iter_trace_turns()

        first_deviation: Optional[Dict[str, Any]] = None
        dynamic_sources: List[str] = []
        snapshot_count = 0

        for llm_evt, action_evt in turns:
            snapshot = llm_evt.get("decision_snapshot") if isinstance(llm_evt, dict) else None
            if isinstance(snapshot, dict):
                snapshot_count += 1
            gt_action, gt_source, _unavailable_reason = self._dynamic_gt_from_snapshot(snapshot)
            if gt_source and gt_source not in dynamic_sources:
                dynamic_sources.append(gt_source)

            error_code = action_evt.get("error_code") if isinstance(action_evt, dict) else None
            parse_error = bool(llm_evt.get("parse_error"))
            parsed_action = llm_evt.get("parsed_action")
            is_deviation = False
            dev_type = ""
            if parse_error:
                is_deviation = True
                dev_type = self._deviation_type(gt_source, parsed_action, parse_error=True)
            elif error_code:
                is_deviation = True
                dev_type = self._deviation_type(gt_source, parsed_action, error_code=error_code)
            elif isinstance(gt_action, dict):
                mismatch = self._canonical_action_text(parsed_action) != self._canonical_action_text(gt_action)
                # Stage movement alone is not semantic evidence: weak detectors can
                # advance after a same-kind action with the wrong relation or literal.
                is_deviation = bool(
                    mismatch
                    and not self._runtime_semantically_attested(action_evt)
                )
                if is_deviation:
                    dev_type = self._deviation_type(gt_source, parsed_action)

            if is_deviation and first_deviation is None:
                first_deviation = {
                    "first_deviation_llm_event_index": llm_evt.get("index"),
                    "first_deviation_action_index": action_evt.get("index") if isinstance(action_evt, dict) else None,
                    "first_deviation_type": dev_type or "deviation",
                    "first_deviation_dynamic_gt_source": gt_source or None,
                }

        has_first_deviation = first_deviation is not None
        terminal_outcome = getattr(self.agent, "terminal_outcome", None)
        terminal_category = (
            str(terminal_outcome.get("category") or "").strip()
            if isinstance(terminal_outcome, dict)
            else ""
        )
        terminal_failure = terminal_category.endswith("_failure")
        evaluator_mode = str(
            getattr(
                self.agent,
                "score_eval_mode",
                getattr(self.agent, "eval_mode", ""),
            )
            or ""
        ).strip().lower()
        evaluator_backend = str(
            getattr(
                self.agent,
                "score_eval_backend",
                getattr(self.agent, "eval_backend", ""),
            )
            or ""
        ).strip().lower()
        score = getattr(self.agent, "score", None)
        try:
            numeric_score = float(score) if score is not None else None
        except (TypeError, ValueError):
            numeric_score = None
        score_error = str(getattr(self.agent, "score_error", "") or "").strip()
        strict_attestation = getattr(
            self.agent, "official_strict_evaluator_attestation", None
        )
        certified_correct = bool(
            terminal_category == "task_success"
            and isinstance(strict_attestation, dict)
            and strict_attestation.get("evaluable") is True
            and strict_attestation.get("exact_match") is True
        )
        success_sample_rate: Optional[float] = None
        success_sample_bucket: Optional[float] = None
        drop_proxy_successes = self._drop_proxy_successes()
        if policy == "all":
            keep = True
            reason = "policy_all"
        elif policy == "none":
            keep = False
            reason = "policy_none"
        elif terminal_category == "system_failure":
            keep = False
            reason = "system_failure_compact"
        elif terminal_category == "task_success":
            if not certified_correct and not drop_proxy_successes:
                keep = True
                reason = "success_uncertified_pending_strict_eval"
            else:
                success_sample_rate = self._trace_success_sample_rate()
                keep, success_sample_bucket = self._trace_success_sampled(success_sample_rate)
                if keep:
                    reason = "task_success_sampled"
                else:
                    reason = "task_success_not_sampled" if certified_correct else "success_proxy_drop_explicit"
        else:
            keep = True
            reason = "terminal_failure" if terminal_failure else "terminal_outcome_unverified"

        summary: Dict[str, Any] = {
            "schema_version": "tot.trace_retention_decision.v1",
            "policy": policy,
            "keep_full_trace": bool(keep),
            "retention_reason": reason,
            "has_first_deviation": bool(has_first_deviation),
            "dynamic_gt_sources_seen": list(dynamic_sources),
            "decision_snapshot_count": int(snapshot_count),
            "action_turn_count": int(len(turns)),
            "terminal_category": terminal_category or None,
            "terminal_failure": bool(terminal_failure),
            "drop_proxy_successes": drop_proxy_successes,
            "success_certification": {
                "kind": (
                    "official_strict"
                    if certified_correct
                    else (
                        "runtime_proxy"
                        if terminal_category == "task_success"
                        else "not_success"
                    )
                ),
                "certified_correct": certified_correct,
                "official_strict_attestation": deepcopy(
                    strict_attestation
                    if isinstance(strict_attestation, dict)
                    else None
                ),
                "evaluator_mode": evaluator_mode or None,
                "evaluator_backend": evaluator_backend or None,
                "score": numeric_score,
                "score_error": score_error or None,
            },
        }
        if success_sample_rate is not None:
            summary["success_sample_rate"] = success_sample_rate
            summary["success_sample_bucket"] = success_sample_bucket
        if first_deviation:
            summary.update(first_deviation)
        return summary

    def export_trace(
        self,
        include_decision_snapshots: bool = True,
        *,
        retention_summary: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Export a structured trace for offline SFT/DPO synthesis.
        This intentionally includes large fields (full prompts / observations) and is NOT meant
        to be embedded into the per-qid analysis.json.
        """
        agent = self.agent
        llm_events = deepcopy(self.llm_events)
        if not include_decision_snapshots:
            for event in llm_events:
                if isinstance(event, dict):
                    event.pop("decision_snapshot", None)
                    event.pop("decision_snapshot_error", None)
        online_oracle_free = not bool(
            getattr(agent, "oracle_plan_runtime", False)
        )
        summary: Dict[str, Any] = {
                "qid": getattr(agent, "_qid", None),
                "question": getattr(agent, "question", None),
                "finished": bool(getattr(agent, "finished", False)),
                "stopped": bool(getattr(agent, "stopped", False)),
                "terminal_outcome": deepcopy(
                    getattr(agent, "terminal_outcome", None)
                ),
        }
        if not online_oracle_free:
            summary.update(
                {
                    "compiler_status": getattr(agent, "compiler_status", None),
                    "runtime_plan_status": getattr(
                        agent, "runtime_plan_status", None
                    ),
                }
            )
        trace: Dict[str, Any] = {
            "runtime_configuration": capture_runtime_configuration(agent),
            "runtime_starting_points": deepcopy(getattr(agent, "runtime_starting_points", None)),
            "summary": summary,
            "trace_retention": deepcopy(
                retention_summary
                if retention_summary is not None
                else self.compute_trace_retention_summary()
            ),
            "llm_events": llm_events,
            "action_events_full": deepcopy(self.action_events_full),
            "obs_entries": deepcopy(getattr(agent, "_obs_entries", []) or []),
            "pinned_steps": deepcopy(getattr(agent, "_pinned_steps", {}) or {}),
            "pinned_order": deepcopy(getattr(agent, "_pinned_order", []) or []),
        }
        # Optional debug aids (best-effort).
        optional_debug_keys = (
            ("_compressed_map",)
            if online_oracle_free
            else ("_compressed_map", "_plan_step_to_exec_step")
        )
        for key in optional_debug_keys:
            if hasattr(agent, key):
                try:
                    trace[key.lstrip("_")] = deepcopy(getattr(agent, key))
                except Exception:
                    pass
        # Bind the schema actually loaded for this episode. Export must not
        # instantiate a provider or query the backend to invent provenance.
        navigator = getattr(agent, "_schema_navigator_instance", None)
        if navigator is not None:
            from tot.runtime_starting_points import StartingPointPolicy
            starting_policy = getattr(agent, "starting_point_policy", StartingPointPolicy())
            presentation = getattr(agent, "observation_presentation", None)
            history_policy = getattr(agent, "history_policy", None)
            reference_mode = getattr(agent, "resource_reference_mode", "id")
            identity_key = (navigator.taxonomy.digest,
                            presentation.to_dict()["digest"] if presentation else None,
                            history_policy, reference_mode, getattr(agent, "category_reference_mode", "id"),
                            starting_policy.name)
            cached = getattr(self, "_schema_identity_cache", None)
            if cached is None or cached[0] != identity_key:
                cached = (identity_key, schema_disclosure_provenance(
                    navigator.taxonomy, presentation=presentation, history_policy=history_policy,
                    resource_reference_mode=reference_mode,
                    category_reference_mode=getattr(agent, "category_reference_mode", "id"),
                    starting_point_policy=starting_policy,
                ))
                self._schema_identity_cache = cached
            trace = with_schema_dataset_identity(cached[1], trace)
        return runtime_trace_envelope(trace) if online_oracle_free else trace

    def export_trace_manifest(
        self,
        *,
        retention_summary: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Return a bounded record with no prompts, observations, or snapshots."""

        agent = self.agent
        question = str(getattr(agent, "question", "") or "")
        return {
            "summary": {
                "qid": getattr(agent, "_qid", None),
                "question": question,
                "question_chars": len(question),
                "finished": bool(getattr(agent, "finished", False)),
                "stopped": bool(getattr(agent, "stopped", False)),
                "score": getattr(agent, "score", None),
                "score_eval_mode": getattr(
                    agent,
                    "score_eval_mode",
                    getattr(agent, "eval_mode", None),
                ),
                "score_eval_backend": getattr(
                    agent,
                    "score_eval_backend",
                    getattr(agent, "eval_backend", None),
                ),
                "score_error": getattr(agent, "score_error", None),
                "terminal_outcome": deepcopy(
                    getattr(agent, "terminal_outcome", None)
                ),
                "compiler_status": getattr(agent, "compiler_status", None),
                "runtime_plan_status": getattr(
                    agent, "runtime_plan_status", None
                ),
            },
            "trace_retention": deepcopy(
                retention_summary
                if retention_summary is not None
                else self.compute_trace_retention_summary()
            ),
        }

    # ---------- human-readable rendering ----------
    def _describe_plan_step(self, step: Dict[str, Any], index: int) -> str:
        kind = str(step.get("kind") or "").upper()
        uid = step.get("uid")
        produces = step.get("produces")
        requires = step.get("requires")
        parts: List[str] = [f"{index}. {kind}"]
        if uid is not None:
            parts.append(f"uid={uid}")
        if produces is not None:
            parts.append(f"produces={produces}")
        if requires:
            parts.append(f"requires={requires}")
        if kind == "RETRIEVE" and "retrieve" in step:
            parts.append(f"retrieve={step['retrieve']}")
        if kind == "HOP" and "hop" in step:
            parts.append(f"hop={step['hop']}")
        if kind in {"NODE_FEATURE", "NODE_FEATURE_SCAN"} and "node_feature" in step:
            parts.append(f"node_feature={step['node_feature']}")
        if kind == "NODE_FEATURE_SCAN" and "node_feature_scan" in step:
            parts.append(f"node_feature_scan={step['node_feature_scan']}")
        return " | ".join(parts)

    def _indent_block(self, text: str, indent: str = "    ") -> str:
        return "\n".join(f"{indent}{line}" for line in text.splitlines())

    def render_text(self, *, question: str = "", plan_steps: Optional[List[Dict[str, Any]]] = None) -> str:
        lines: List[str] = []
        if question:
            lines.append(f"Question: {question}")
            lines.append("")

        if plan_steps is None:
            det = getattr(self.agent, "detector", None)
            if det and getattr(det, "enabled", False):
                plan_steps = list(getattr(det, "steps", []) or [])
            else:
                plan_steps = []

        if plan_steps:
            lines.append("Plan Steps:")
            for idx, step in enumerate(plan_steps):
                lines.append(f"  {self._describe_plan_step(step, idx)}")
            lines.append("")

        lines.append("Action Timeline:")
        if not self.action_events:
            lines.append("  (no actions recorded)")
        else:
            for evt in self.action_events:
                idx = evt.get("index")
                phase = evt.get("phase")
                name = evt.get("action_name") or "N/A"
                success = "✓" if evt.get("success") else "✗"
                error = evt.get("error_code") or "-"
                lines.append(f"  #{idx} [{phase}] {name} ({success}, error={error})")

                args = evt.get("action_args")
                if args:
                    lines.append(f"    Args: {args}")

                raw_action = evt.get("raw_action")
                if raw_action:
                    lines.append("    Action JSON:")
                    lines.append(self._indent_block(raw_action))

                stage_entry = None
                if evt.get("stage_before") is not None:
                    stage_entry = self.stage_timeline[evt["stage_before"]]
                elif evt.get("stage_after") is not None:
                    stage_entry = self.stage_timeline[evt["stage_after"]]

                if stage_entry:
                    plan_meta = stage_entry.get("plan_step")
                    if plan_meta:
                        plan_desc = self._describe_plan_step(
                            plan_meta, plan_meta.get("index", -1)
                        )
                        lines.append(f"    Plan expectation: {plan_desc}")
                    hint = stage_entry.get("stage_hint")
                    if hint:
                        lines.append("    Stage hint:")
                        lines.append(self._indent_block(hint))

                observation = evt.get("observation") or ""
                if observation:
                    lines.append("    Observation:")
                    lines.append(self._indent_block(observation))

                if evt.get("done"):
                    lines.append("    [Episode marked done]")
                lines.append("")

        return "\n".join(lines).rstrip() + "\n"
