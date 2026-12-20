"""Streaming, receipt-only Schema Disclosure v2 preflight aggregation.

No backend, prompt inference, action synthesis, or benchmark policy lives here.
Missing observations remain missing; every rate exposes its denominator.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import json
import math
from typing import Any, Iterable, Mapping

from .schema_transitions import SCHEMA_TRANSITION_VERSION, metadata_digest


METRIC_DEFINITIONS = {
    "direct_field_surface_rate": "scope/view projections first observed with direct filter/order entries / observed field-capable scope/view projections",
    "semantic_field_navigation_rate": "scope/view projections first observed with non-page filter/order categories / observed field-capable scope/view projections",
    "average_field_expand_depth": "sum of successful field category semantic depths from taxonomy receipts / such expands with recorded depth (root depth 0, pages excluded)",
    "max_field_expand_depth": "maximum recorded successful field category semantic depth; null without depth receipts",
    "page_browse_rate": "field-capable scope/view projections with a visited page / observed field-capable scope/view projections",
    "average_pages_browsed": "distinct visited field pages, per scope/view projection / observed field-capable scope/view projections (including zero-page projections)",
    "max_page_chain": "maximum distinct visited pages in one observed field page session; null without page sessions",
    "schema_entry_unreachable_rate": "episodes with an explicit schema_entry_unreachable error / observed episodes",
    "unsupported_gold_only_value_rate": "episodes with an explicit unsupported_gold_only_value error/source / observed episodes",
    "feature_reference_rate": "semantic steps with an explicit scalar FeatureReference or dynamic_bounds source / semantic steps with a transition envelope",
    "target_set_nodefeature_rate": "constant Filter steps with an associated prerequisite NodeFeature reading that target set / observed constant Filter steps",
    "orderby_nodefeature_rate": "OrderBy steps with any associated prerequisite NodeFeature / observed OrderBy steps",
    "taxonomy_digest_mismatch_count": "distinct observed episode/error occurrences with taxonomy_digest_mismatch; null without any episode",
    "schema_inventory_latency": "mean elapsed_ms / schema inventory operation receipts carrying a finite nonnegative elapsed_ms",
    "schema_inventory_backend_error_rate": "failed schema inventory operations / schema inventory receipts with an explicit terminal status",
}


def _field(row: Mapping[str, Any]) -> bool:
    return bool(set(row.get("capabilities") or ()) & {"filter", "order"})


def _has_reference(value: Any) -> bool:
    if isinstance(value, Mapping):
        if value.get("kind") == "feature_reference":
            return True
        if isinstance(value.get("dynamic_bounds"), Mapping):
            bounds = value["dynamic_bounds"]
            if bounds.get("reference_set") or bounds.get("from_set") or bounds.get("id") or bounds.get("ids"):
                return True
        return any(_has_reference(child) for child in value.values())
    return isinstance(value, (list, tuple)) and any(_has_reference(child) for child in value)


def _errors(value: Any) -> set[str]:
    result: set[str] = set()
    if isinstance(value, Mapping):
        for key, child in value.items():
            if key in {"err_code", "error_code", "reason", "exclude_reason", "source", "exclude_err_codes", "err_codes"}:
                for item in child if isinstance(child, (list, tuple)) else [child]:
                    if isinstance(item, str) and item:
                        result.add(item)
            elif key in {"grounding_plan", "grounding_diagnostic", "schema_transition"}:
                result.update(_errors(child))
    return result


class SchemaMetricsCollector:
    """Keep bounded structured identities, not context strings or backend logs."""

    def __init__(self) -> None:
        self.episodes: set[str] = set()
        self.errors: dict[str, set[str]] = {}
        self.transitions: set[tuple] = set()
        self.steps: dict[tuple, dict] = {}
        self.surfaces: dict[tuple, dict] = {}
        self.sessions: dict[tuple, set] = {}
        self.depths: list[int] = []
        self.latencies: list[float] = []
        self.inventory: dict[tuple, str] = {}
        self.coverage = Counter()

    def _inventory_events(self, events: Iterable[Mapping[str, Any]], *, episode: str, record_key: Any) -> None:
        for index, event in enumerate(events):
            event_key = (episode, event.get("event_id") or (record_key, index))
            if event_key in self.inventory:
                continue
            status = str(event.get("status") or "")
            self.inventory[event_key] = status
            elapsed = event.get("elapsed_ms")
            if type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0:
                self.latencies.append(float(elapsed))
            else:
                self.coverage["inventory_receipts_without_latency"] += 1

    def add_record(self, row: Mapping[str, Any], *, episode_id: str | None = None) -> None:
        episode = str(episode_id or row.get("qid") or "")
        if not episode:
            self.coverage["rows_without_episode_id"] += 1
            return
        self.episodes.add(episode)
        meta = row.get("meta") or row.get("metadata") or {}
        self.errors.setdefault(episode, set()).update(_errors(row) | _errors(meta))
        # Production warnings group compact per-code records under this key.
        # Consume those receipts too, not just flat unit-test warning rows.
        for warning in row.get("warning_steps") or ():
            if isinstance(warning, Mapping):
                self.add_record(warning, episode_id=episode)
        # Reset/schema failures can occur before any semantic transition exists.
        # Their measured receipts remain useful in warnings/filter_stats shards.
        self._inventory_events(row.get("schema_inventory_events") or meta.get("schema_inventory_events") or (),
                               episode=episode, record_key=(row.get("step_index"), row.get("err_code")))
        envelope = row.get("schema_transition") or meta.get("schema_transition")
        if not isinstance(envelope, Mapping):
            if row.get("phase") == "action":
                self.coverage["action_rows_without_transition"] += 1
                # Terminal execution and compact diagnostic receipts are not
                # missing schema-disclosure transitions. Keep the total for
                # compatibility, but expose its composition without inferring
                # actions from prompt text or treating missing data as success.
                action = row.get("action_json")
                name = action.get("name") if isinstance(action, Mapping) else None
                if name == "Finish":
                    kind = "terminal_action"
                elif name:
                    kind = "nonterminal_action"
                elif row.get("err_code") and not action and not row.get("action"):
                    kind = "diagnostic"
                else:
                    kind = "unclassified_action"
                self.coverage[f"{kind}_rows_without_transition"] += 1
            # Warnings/filter_stats still contribute honest episode/error counts.
            return
        if envelope.get("schema_version") != SCHEMA_TRANSITION_VERSION:
            self.coverage["unsupported_transition_versions"] += 1
            return
        unsigned = {key: value for key, value in envelope.items() if key != "transition_digest"}
        if envelope.get("transition_digest") != metadata_digest(unsigned):
            raise ValueError("schema_metrics_transition_digest_mismatch")
        key = (episode, row.get("step_index", row.get("transition_id", "")), envelope["transition_digest"])
        if key in self.transitions:
            self.coverage["duplicate_transition_rows"] += 1
            return
        self.transitions.add(key)
        self.coverage["transition_rows"] += 1
        self.errors[episode].update(_errors(envelope))
        step_key = (episode, str(envelope.get("semantic_step_id") or ""))
        semantic = envelope.get("semantic_action") or {}
        is_reference = _has_reference(envelope.get("semantic_intent")) or _has_reference(semantic)
        step = {"action": semantic, "reference": is_reference, "target_nf": False, "nf": False}
        if envelope.get("semantic_intent_digest"):
            step = self.steps.setdefault(step_key, step)
        else:
            self.coverage["transitions_without_semantic_intent"] += 1
        step["reference"] |= is_reference
        action = envelope.get("action") or {}
        if action.get("name") == "NodeFeature" and envelope.get("prerequisite_for"):
            step["nf"] = True
            target = (semantic.get("args") or {}).get("from_set")
            step["target_nf"] |= bool(target and (action.get("args") or {}).get("from_set") == target)
        for side in ("schema_before", "schema_after"):
            for scope, surface in (envelope.get(side) or {}).items():
                view_key = (episode, scope, str(surface.get("view_digest") or ""))
                if not surface.get("has_field_candidates"):
                    continue
                view = self.surfaces.setdefault(view_key, {
                    "direct": bool(surface.get("direct_field_entry_count")),
                    "semantic": bool(surface.get("semantic_field_category_count")), "pages": set(),
                })
                for cursor in surface.get("page_cursors") or ():
                    if cursor.get("field_capable") is not True:
                        session_key = (*view_key, cursor.get("parent_category_id"))
                        if session_key not in self.sessions:
                            continue
                    session_key = (*view_key, cursor.get("parent_category_id"))
                    pages = self.sessions.setdefault(session_key, set())
                    visited = {str(page) for page in cursor.get("seen_page_ids") or () if page}
                    if cursor.get("current_page_id"):
                        visited.add(str(cursor["current_page_id"]))
                    pages.update(visited)
                    view["pages"].update(visited)
        if envelope.get("success") is True:
            for category in envelope.get("selected_categories") or ():
                depth = category.get("semantic_depth")
                if _field(category) and not category.get("is_page"):
                    if type(depth) is int and depth >= 0:
                        self.depths.append(depth)
                    else:
                        self.coverage["field_expands_without_depth"] += 1
        self._inventory_events(envelope.get("schema_inventory_events") or (), episode=episode, record_key=key)
    def summary(self) -> dict:
        metrics = {}

        def rate(name: str, numerator: int | float, denominator: int) -> None:
            metrics[name] = {"value": numerator / denominator if denominator else None,
                             "numerator": numerator, "denominator": denominator,
                             "definition": METRIC_DEFINITIONS[name]}

        def maximum(name: str, values: list[int]) -> None:
            metrics[name] = {"value": max(values) if values else None, "samples": len(values),
                             "definition": METRIC_DEFINITIONS[name]}

        views = list(self.surfaces.values())
        rate("direct_field_surface_rate", sum(view["direct"] for view in views), len(views))
        rate("semantic_field_navigation_rate", sum(view["semantic"] for view in views), len(views))
        rate("average_field_expand_depth", sum(self.depths), len(self.depths))
        maximum("max_field_expand_depth", self.depths)
        rate("page_browse_rate", sum(bool(view["pages"]) for view in views), len(views))
        rate("average_pages_browsed", sum(len(view["pages"]) for view in views), len(views))
        maximum("max_page_chain", [len(pages) for pages in self.sessions.values()])
        for name, code in (("schema_entry_unreachable_rate", "schema_entry_unreachable"),
                           ("unsupported_gold_only_value_rate", "unsupported_gold_only_value")):
            rate(name, sum(any(code in error.split(":") for error in errors) for errors in self.errors.values()), len(self.episodes))
        steps = list(self.steps.values())
        rate("feature_reference_rate", sum(step["reference"] for step in steps), len(steps))
        constant_filters = [step for step in steps if step["action"].get("name") == "Filter" and not step["reference"]]
        orderbys = [step for step in steps if step["action"].get("name") == "OrderBy"]
        rate("target_set_nodefeature_rate", sum(step["target_nf"] for step in constant_filters), len(constant_filters))
        rate("orderby_nodefeature_rate", sum(step["nf"] for step in orderbys), len(orderbys))
        metrics["taxonomy_digest_mismatch_count"] = {
            "value": sum(sum("taxonomy_digest_mismatch" in error.split(":") for error in errors) for errors in self.errors.values()) if self.episodes else None,
            "observed_episodes": len(self.episodes), "definition": METRIC_DEFINITIONS["taxonomy_digest_mismatch_count"],
        }
        rate("schema_inventory_latency", sum(self.latencies), len(self.latencies))
        statuses = list(self.inventory.values())
        terminal = {"ok", "empty", "complete", "incomplete", "limited", "failed", "error"}
        rate("schema_inventory_backend_error_rate", sum(status in {"failed", "error"} for status in statuses),
             sum(status in terminal for status in statuses))
        return {"schema_version": "tot.schema_preflight_metrics.v2", "metrics": metrics,
                "coverage": {"episodes": len(self.episodes), "semantic_steps": len(self.steps),
                             "field_scope_views": len(views), "inventory_receipts": len(self.inventory),
                             **dict(self.coverage)}}


def artifact_paths(inputs: Iterable[str | Path]) -> list[Path]:
    """Only direct JSONL artifacts; never recursively open contexts/trace logs."""
    paths: set[Path] = set()
    for item in inputs:
        path = Path(item)
        if path.is_dir():
            for candidate in path.glob("*.jsonl"):
                name = candidate.name
                if not any(token in name for token in ("expand_diag", "grouping", "profile", "trace", "llm_calls")):
                    paths.add(candidate.resolve())
        elif path.is_file():
            paths.add(path.resolve())
        else:
            raise FileNotFoundError(path)
    return sorted(paths)


def collect_artifacts(inputs: Iterable[str | Path]) -> dict:
    collector = SchemaMetricsCollector()
    paths = artifact_paths(inputs)
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, Mapping):
                    raise ValueError(f"{path}:{line_number}:expected_object")
                qid = str(row.get("qid") or "")
                collector.add_record(row, episode_id=str(path.parent) + ":" + qid if qid else None)
    return {**collector.summary(), "input_files": [str(path) for path in paths]}
