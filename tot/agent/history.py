"""Project the public action history for the prompt and action authorizer."""

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from tot.runtime_contract import HistoryPolicy
from tot.utils.immutable_json import freeze_json, iter_canonical_json_bytes


@dataclass(frozen=True)
class HistoryRecord:
    number: int
    action: Optional[Mapping[str, Any]]
    entry: Mapping[str, Any]
    error: Optional[str]

    def full_text(self) -> str:
        return f"Action: {self.entry['action_json']}\nObservation: {self.entry['text']}"

    def summary(self) -> str:
        if self.error:
            return f"error={self.error}"
        results = []
        for result in self.entry.get("typed_results", ()):
            size = result.get("exact_size")
            size_text = f"{size} (exact)" if result.get("size_exact") is True and type(size) is int else "unknown"
            results.append(f"{result.get('display_id', '')} | kind={result.get('kind', 'unknown')} | "
                           f"size={size_text} | execution={result.get('execution_status', 'unknown')}")
        for group in ("shown_sets", "shown_nodes"):
            for surface in self.entry.get(group, {}).values():
                for attr, read in surface.get("feature_reads", {}).items():
                    results.append(f"field={attr} | read={read.get('status', 'unknown')} | "
                                   f"complete={read.get('complete', 'unknown')} | returned={len(read.get('values', ()))}")
        return "; ".join(results) or "execution succeeded"

    def compressed_action(self) -> str:
        text = self.entry["action_json"]
        if len(text) <= 320:
            return text

        def digest(value):
            hashed = hashlib.sha256()
            for chunk in iter_canonical_json_bytes(value):
                hashed.update(chunk)
            return hashed.hexdigest()

        if self.action is None:
            return "<unparseable action; sha256=" + digest(text) + ">"
        args = {}
        for key, value in self.action.get("args", {}).items():
            encoded = json.dumps(value, ensure_ascii=False)
            args[key] = value if len(encoded) <= 100 else {
                "omitted_chars": len(encoded), "sha256": digest(value),
            }
        return json.dumps({"name": self.action.get("name"), "args": args}, ensure_ascii=False)


def _readonly_history(rows):
    text = "\n".join(rows)
    return (f"===== Read-only History (chars={len(text)}) =====\n{text}"
            "\n===== End Read-only History =====")


@dataclass(frozen=True)
class HistoryView:
    policy: HistoryPolicy
    path: tuple
    attempts: tuple

    @property
    def entries(self):
        return tuple(record.entry for record in self.path[-self.policy.window:])

    def render(self) -> str:
        visible = self.path[-self.policy.window:]
        if self.policy.retain_attempts and self.attempts:
            active = {row.number for row in self.path}
            visible_ids = {row.number for row in visible}
            blocks, diagnostic = [], []
            for record in self.attempts:
                if record.number not in visible_ids:
                    status = "current path; summary only" if record.number in active else "not on current path"
                    diagnostic.append(f"Step T{record.number} [{status}; read only]:\n"
                                      f"Action: {record.entry['action_json']}\n"
                                      f"Observation summary: {record.summary()}")
                    continue
                if diagnostic:
                    blocks.append(_readonly_history(diagnostic))
                    diagnostic = []
                blocks.append(f"Step T{record.number} [current path; full observation]:\n{record.full_text()}")
            if diagnostic:
                blocks.append(_readonly_history(diagnostic))
            return "\n".join(blocks)
        hidden = self.path[:-self.policy.window]
        blocks = []
        if hidden:
            blocks.append(f"History: {len(hidden)} earlier actions compressed.")
            blocks.extend(f"Step {index}: {record.compressed_action()} | output compressed"
                          for index, record in enumerate(hidden, 1))
        blocks.extend(record.full_text() for record in visible)
        return "\n".join(blocks) or "Context history: (no prior observations)"


class DecisionHistory:
    """Store each public receipt once and select its branch through SearchNode."""

    def __init__(self):
        self._attempts = []

    def record(self, node, entry, *, error=None):
        if entry["step_idx"] != node.step_no:
            raise RuntimeError("history_output_record_mismatch")
        record = HistoryRecord(len(self._attempts) + 1, freeze_json(node.last_action), freeze_json(entry), error)
        self._attempts.append(record)
        node.history_record = record
        return record.number

    def view(self, node, policy: HistoryPolicy) -> HistoryView:
        path = []
        while node is not None:
            if node.history_record is not None:
                path.append(node.history_record)
            node = node.parent
        return HistoryView(policy, tuple(reversed(path)), tuple(self._attempts))
