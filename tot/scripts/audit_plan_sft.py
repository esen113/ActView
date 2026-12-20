from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


_SET_HANDLE_RE = re.compile(r"^(?:B\d+/)?S\d+$")
_VISIBLE_ARG_KEYS = {
    "attr",
    "category",
    "category_id",
    "from_set",
    "left_set",
    "mid",
    "relation",
    "right_set",
    "set_id",
    "source_set",
    "type",
}
_FORBIDDEN_STATE_MARKERS = (
    "action_gt_text",
    "gold logical form",
    "gold sparql",
    "ground truth action",
    "ground truth answer",
    "next oracle action",
    "oracle plan",
)


def _read_qids(path: Path) -> set[str]:
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def _iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected JSON object")
            row["__line_number"] = line_number
            yield row


def _warning_qids(path: Path) -> tuple[set[str], int]:
    qids: set[str] = set()
    rows = 0
    if not path.exists():
        return qids, rows
    for row in _iter_jsonl(path):
        rows += 1
        qid = str(row.get("qid") or "").strip()
        if qid:
            qids.add(qid)
    return qids, rows


def _flatten_visible_args(value: Any, *, key: str = "") -> Iterable[tuple[str, str]]:
    if isinstance(value, dict):
        for child_key, child in value.items():
            yield from _flatten_visible_args(child, key=str(child_key))
        return
    if isinstance(value, (list, tuple)):
        for child in value:
            yield from _flatten_visible_args(child, key=key)
        return
    if key not in _VISIBLE_ARG_KEYS or value is None:
        return
    text = str(value).strip()
    if text:
        yield key, text


def _argument_is_visible(key: str, value: str, state: str) -> bool:
    if value in state:
        return True
    # Set handles are token-like and must be independently visible.  A boundary
    # check prevents S1 from being accepted merely because S10 is present.
    if _SET_HANDLE_RE.fullmatch(value):
        return bool(re.search(rf"(?<![A-Za-z0-9_/]){re.escape(value)}(?![A-Za-z0-9_])", state))
    # Freebase prompts may render /m/foo and m.foo interchangeably.
    if key == "mid":
        aliases = {value}
        if value.startswith("m."):
            aliases.add("/m/" + value[2:])
        elif value.startswith("/m/"):
            aliases.add("m." + value[3:])
        return any(alias in state for alias in aliases)
    return False


def audit_plan_sft(
    *,
    sft_path: Path,
    warnings_path: Path,
    selected_qids_path: Path,
    expected_selected_count: int = 0,
    min_retention: float = 0.0,
) -> Dict[str, Any]:
    selected = _read_qids(selected_qids_path)
    warning_qids, warning_rows = _warning_qids(warnings_path)
    rows_by_qid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    phase_counts: Counter[str] = Counter()
    step_kind_counts: Counter[str] = Counter()
    action_name_counts: Counter[str] = Counter()
    unexpected_qids: set[str] = set()
    invalid_actions: List[Dict[str, Any]] = []
    visibility_failures: List[Dict[str, Any]] = []
    leak_rows: List[Dict[str, Any]] = []
    legacy_visibility_rows: List[Dict[str, Any]] = []
    duplicate_positions: List[Dict[str, Any]] = []
    seen_positions: set[tuple[str, str, int]] = set()
    total_rows = 0

    for row in _iter_jsonl(sft_path):
        total_rows += 1
        qid = str(row.get("qid") or "").strip()
        phase = str(row.get("phase") or "").strip()
        step_kind = str(row.get("step_kind") or "").strip()
        state = str(row.get("state") or "")
        line_number = int(row.pop("__line_number"))
        phase_counts[phase] += 1
        step_kind_counts[step_kind] += 1
        rows_by_qid[qid].append(row)
        if qid not in selected:
            unexpected_qids.add(qid)
        try:
            step_index = int(row.get("step_index"))
        except (TypeError, ValueError):
            step_index = -1
        position = (qid, phase, step_index)
        if position in seen_positions:
            duplicate_positions.append(
                {"qid": qid, "phase": phase, "step_index": step_index, "line": line_number}
            )
        seen_positions.add(position)

        lowered_state = state.lower()
        markers = [marker for marker in _FORBIDDEN_STATE_MARKERS if marker in lowered_state]
        if markers:
            leak_rows.append({"qid": qid, "line": line_number, "markers": markers})
        if "legacy_visibility_inference" in json.dumps(row, ensure_ascii=False):
            legacy_visibility_rows.append({"qid": qid, "line": line_number})

        if phase != "action":
            continue
        try:
            action = json.loads(str(row.get("action") or ""))
        except Exception as exc:
            invalid_actions.append({"qid": qid, "line": line_number, "reason": str(exc)})
            continue
        if not isinstance(action, dict) or not isinstance(action.get("args", {}), dict):
            invalid_actions.append({"qid": qid, "line": line_number, "reason": "invalid_shape"})
            continue
        action_name = str(action.get("name") or "").strip()
        if not action_name:
            invalid_actions.append({"qid": qid, "line": line_number, "reason": "missing_name"})
            continue
        action_name_counts[action_name] += 1
        meta = row.get("meta") or {}
        if "evidence_attestation" in meta or row.get("resource_reference_mode") == "named_v2":
            # Current records carry the actual pre-action public frontier.
            # Reuse runtime authorization: a legal named query need not have
            # its query string literally present in the rendered prompt.
            from tot.protocol.authorization import authorize
            from tot.protocol.evidence import load_evidence_attestation

            try:
                frontier = load_evidence_attestation(meta.get("evidence_attestation"))
                if frontier.question != str(row.get("question") or ""):
                    raise ValueError("evidence_attestation_question_mismatch")
                if row.get("action_json") is not None and row["action_json"] != action:
                    raise ValueError("supervised_action_mismatch")
                decision = authorize(action, frontier)
                if not decision.allowed:
                    raise ValueError(decision.reason)
            except (TypeError, ValueError) as exc:
                visibility_failures.append({"qid": qid, "line": line_number,
                    "action": action_name, "key": "public_authorization", "value": str(exc)})
            continue
        for key, value in _flatten_visible_args(action.get("args") or {}):
            if not _argument_is_visible(key, value, state):
                visibility_failures.append(
                    {
                        "qid": qid,
                        "line": line_number,
                        "action": action_name,
                        "key": key,
                        "value": value,
                    }
                )

    generated_qids = set(rows_by_qid)
    sequence_failures: List[Dict[str, Any]] = []
    non_finish_qids: List[str] = []
    for qid, rows in rows_by_qid.items():
        phases = [str(row.get("phase") or "") for row in rows]
        expected = ["thought" if index % 2 == 0 else "action" for index in range(len(rows))]
        indices: List[int] = []
        for row in rows:
            try:
                indices.append(int(row.get("step_index")))
            except (TypeError, ValueError):
                indices.append(-1)
        if phases != expected or indices != list(range(len(rows))):
            sequence_failures.append(
                {"qid": qid, "phases": phases[:12], "indices": indices[:12], "rows": len(rows)}
            )
        action_rows = [row for row in rows if row.get("phase") == "action"]
        terminal_name = ""
        terminal_done = False
        if action_rows:
            try:
                terminal_name = str(json.loads(str(action_rows[-1].get("action") or "")).get("name") or "")
            except Exception:
                terminal_name = ""
            terminal_done = action_rows[-1].get("done") is True
        if terminal_name != "Finish" or not terminal_done:
            non_finish_qids.append(qid)

    failures: List[str] = []
    if expected_selected_count and len(selected) != expected_selected_count:
        failures.append("selected_qid_count_mismatch")
    if not total_rows:
        failures.append("empty_sft")
    if unexpected_qids:
        failures.append("unexpected_qids")
    if generated_qids & warning_qids:
        failures.append("warning_qids_present_in_sft")
    if generated_qids | warning_qids != selected:
        failures.append("selected_qids_not_partitioned")
    if invalid_actions:
        failures.append("invalid_actions")
    if visibility_failures:
        failures.append("action_arguments_not_visible")
    if leak_rows:
        failures.append("oracle_leakage")
    if legacy_visibility_rows:
        failures.append("legacy_visibility_inference")
    if duplicate_positions:
        failures.append("duplicate_phase_position")
    if sequence_failures:
        failures.append("invalid_thought_action_sequence")
    if non_finish_qids:
        failures.append("trajectory_without_terminal_finish")
    retention = len(generated_qids) / max(1, len(selected))
    if retention < min_retention:
        failures.append("retention_below_threshold")

    return {
        "passed": not failures,
        "failures": failures,
        "selected_qids": len(selected),
        "generated_qids": len(generated_qids),
        "warning_qids": len(warning_qids),
        "warning_rows": warning_rows,
        "retention": retention,
        "rows": total_rows,
        "phase_counts": dict(sorted(phase_counts.items())),
        "step_kind_counts": dict(sorted(step_kind_counts.items())),
        "action_name_counts": dict(sorted(action_name_counts.items())),
        "unexpected_qids": sorted(unexpected_qids),
        "missing_selected_qids": sorted(selected - generated_qids - warning_qids),
        "invalid_actions": invalid_actions[:50],
        "visibility_failure_count": len(visibility_failures),
        "visibility_failure_qids": sorted(
            {
                str(item.get("qid") or "").strip()
                for item in visibility_failures
                if str(item.get("qid") or "").strip()
            }
        ),
        "visibility_failures": visibility_failures[:50],
        "leak_rows": leak_rows[:50],
        "legacy_visibility_rows": legacy_visibility_rows[:50],
        "duplicate_positions": duplicate_positions[:50],
        "sequence_failures": sequence_failures[:50],
        "non_finish_qids": sorted(non_finish_qids)[:100],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict structural and visibility audit for plan SFT JSONL.")
    parser.add_argument("--sft", type=Path, required=True)
    parser.add_argument("--warnings", type=Path, required=True)
    parser.add_argument("--selected-qids", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-selected-count", type=int, default=0)
    parser.add_argument("--min-retention", type=float, default=0.0)
    args = parser.parse_args()

    report = audit_plan_sft(
        sft_path=args.sft,
        warnings_path=args.warnings,
        selected_qids_path=args.selected_qids,
        expected_selected_count=args.expected_selected_count,
        min_retention=args.min_retention,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise SystemExit("plan SFT audit failed: " + ", ".join(report["failures"]))


if __name__ == "__main__":
    main()
