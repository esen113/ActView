"""Opt-in rollout termination from recorded public action errors.

This owner never trims history or changes graph execution. Scripted replay
can still execute corrected branches through Finish using the saved traces.
"""
from __future__ import annotations

from tot.protocol.actions import ActionSchemaError, action_registry
from tot.source_outcome import SYSTEM_FAILURE_CODES


def repeated_error_key(event):
    """Keep error codes exact; use the registry for aliases and source scopes."""
    error = str(event.get("error_code") or "").strip()
    if (not error or event.get("success") or event.get("done")
            or error.lower() in SYSTEM_FAILURE_CODES):
        return None
    try:
        action = action_registry.canonicalize({
            "name": event.get("action_name"), "args": event.get("action_args") or {},
        })
        name, args = action["name"], action["args"]
        refs = (action_registry.set_references(name, args)
                + action_registry.entity_references(name, args))
    except (ActionSchemaError, KeyError, TypeError, ValueError):
        return None
    scopes = {(r.kind, str(r.value)) for r in refs}
    steps = args.get("steps", []) if name == "ExpandSeq" else [args]
    if not isinstance(steps, (list, tuple)):
        return None
    for step in steps:
        if not isinstance(step, dict):
            return None
        scoped = step.get("args") if isinstance(step.get("args"), dict) else step
        if scoped.get("catalog_scope"):
            scopes.add(("catalog", str(scoped["catalog_scope"])))
    if name == "RetrieveNode":
        scopes.add(("lookup", str(args.get("keyword") or "")))
    # Expand and its atomic batched form navigate the same source surfaces.
    family = "Expand" if name in {"Expand", "ExpandSeq"} else name
    direction = str(args.get("direction") or args.get("dir") or "")
    if direction:
        family += ":" + direction
    return family, tuple(sorted(scopes)) or (("episode", "global"),), error


class RepeatedErrorStop:
    def __init__(self, threshold=0):
        self.threshold = int(threshold)
        if self.threshold < 0:
            raise ValueError("repeated_error_stop_n must be nonnegative")
        self.key = None
        self.count = 0
        self.first_index = None
        self.triggered = False

    def observe(self, event):
        if not self.threshold or self.triggered:
            return None
        key = repeated_error_key(event)
        if key is None:
            self.key, self.count, self.first_index = None, 0, None
            return None
        if key == self.key:
            self.count += 1
        else:
            self.key, self.count = key, 1
            self.first_index = event.get("index")
        if self.count < self.threshold:
            return None
        self.triggered = True
        return {"policy": "same_scope_action_error_v1", "threshold": self.threshold,
                "consecutive_errors": self.count, "action_family": key[0],
                "scope": [list(x) for x in key[1]], "error_code": key[2],
                "first_action_index": self.first_index,
                "last_action_index": event.get("index"),
                "transition_id": event.get("transition_id")}
