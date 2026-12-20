"""Optional backend diagnostics, separate from query and action semantics.

The synchronous sink persists the latest in-flight query *before* transport.
Only digests and a public action are retained; no query text or result values.
An absent observer is a no-op, including on ordinary unmonitored inference.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import Any, Callable, Mapping


_QUERY_OUTCOMES = ContextVar("backend_query_outcomes", default=())


@contextmanager
def capture_query_outcomes():
    """Bounded physical failure receipt, independent of a persistent audit sink."""
    receipt = {"calls": 0, "failures": 0}
    token = _QUERY_OUTCOMES.set((*_QUERY_OUTCOMES.get(), receipt))
    try:
        yield receipt
    finally:
        _QUERY_OUTCOMES.reset(token)


def _digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class BackendQueryObserver:
    """One per worker/backend, with a replace-latest (not append-log) sink."""

    def __init__(self, sink: Callable[[Mapping[str, Any]], None]):
        self.sink = sink
        self._expression = ContextVar("backend_query_expression", default=None)
        self.action: dict[str, Any] = {}
        self.source_expression_digests: dict[str, str] = {}
        self.inventory_events: list[dict[str, Any]] = []
        self.sequence = 0
        self.action_index: int | None = None
        self._inventory_sequence = 0
        self._inventory_session = uuid.uuid4().hex
        self._inventory_captures = ContextVar("backend_inventory_captures", default=())
        self._performance_phase = ContextVar("backend_performance_phase", default=None)
        self._query_depth = ContextVar("backend_query_depth", default=0)
        self._logical_query_calls = 0
        self._logical_query_elapsed_ms = 0.0
        self._audit_write_ms = 0.0
        self._query_failures = 0

    def _publish(self, payload: Mapping[str, Any]) -> None:
        started = time.perf_counter()
        try:
            self.sink(payload)
        finally:
            self._audit_write_ms += (time.perf_counter() - started) * 1000

    def performance_snapshot(self) -> dict[str, Any]:
        """Cumulative counters; use differences, never interpret sequence as per-QID.

        A nested HTTP fallback is another observed call, not another logical
        query. Logical elapsed time includes nested transport/fallback work.
        Audit write time is separately reported; timings are not additive.
        """
        return {"observed_query_calls": self.sequence,
                "query_failures": self._query_failures,
                "logical_query_calls": self._logical_query_calls,
                "query_elapsed_ms": self._logical_query_elapsed_ms,
                "audit_write_ms": self._audit_write_ms}

    def _performance_payload(self) -> dict[str, Any]:
        phase = self._performance_phase.get()
        if phase is None:
            return {}
        name, counters = phase
        # Only fixed, small numeric counters; never retain SQL, values or nodes.
        return {"performance_phase": name,
                "performance_counters": {
                    str(key): value for key, value in list(counters.items())[:32]
                    if isinstance(value, (int, float)) and not isinstance(value, bool)
                },
                "query_performance": self.performance_snapshot()}

    def _publish_performance_phase(self) -> None:
        try:
            self._publish({**self._action_payload(), **self._performance_payload(),
                           "query_state": "awaiting_query"})
        except Exception:
            # Optional timing must not fail CPU-only work or mask its error.
            # Mandatory pre-transport query audit below remains fail-closed.
            pass

    @contextmanager
    def performance_phase(self, name: str, counters: Mapping[str, Any] | None = None):
        """Persist coarse phase transitions, not per-node progress log records.

        The live numeric mapping is sampled by the existing query heartbeat,
        so a hard-killed worker still identifies its last phase and progress.
        """
        token = self._performance_phase.set((str(name), counters if counters is not None else {}))
        try:
            self._publish_performance_phase()
            yield
        finally:
            self._performance_phase.reset(token)
            self._publish_performance_phase()

    def reset(self) -> None:
        self.action = {}
        self.source_expression_digests = {}
        self.inventory_events = []
        self.action_index = None

    def begin_action(self, action: Mapping[str, Any], *, index: int | None = None,
                     source_expressions: Mapping[str, Any] | None = None) -> None:
        self.action = copy.deepcopy(dict(action))
        self.action_index = index
        self.source_expression_digests = {
            str(key): _digest(value) for key, value in (source_expressions or {}).items()
        }
        self.inventory_events = []
        self._publish({**self._action_payload(), "query_state": "awaiting_query",
                   "query_digest": None, "query_type": None,
                   "backend_expression_digest": None, "query_sequence": None})

    @contextmanager
    def capture_inventory(self, phase: str = "reset"):
        """Capture one bounded lifecycle scope, across action-buffer resets.

        The caller persists this compact list once the scope returns or raises.
        Query text/results are never retained; begin_action/reset still clear
        the ordinary per-action buffer without losing this in-flight capture.
        """
        events: list[dict[str, Any]] = []
        captures = self._inventory_captures.get()
        token = self._inventory_captures.set((*captures, (str(phase), events)))
        try:
            yield events
        finally:
            self._inventory_captures.reset(token)

    def record_inventory(self, receipt: Mapping[str, Any]) -> None:
        """One identity allows warning/stats copies to be deduplicated."""
        self._inventory_sequence += 1
        captures = self._inventory_captures.get()
        event = {
            **copy.deepcopy(dict(receipt)),
            "event_id": f"{self._inventory_session}:inventory:{self._inventory_sequence}",
            "phase": captures[-1][0] if captures else "action",
        }
        self.inventory_events.append(event)
        for _phase, events in captures:
            events.append(copy.deepcopy(event))

    def _action_payload(self) -> dict[str, Any]:
        return {"current_action": copy.deepcopy(self.action), "action_index": self.action_index,
                "action_digest": _digest(self.action) if self.action else None,
                "source_expression_digests": dict(self.source_expression_digests)}

    @contextmanager
    def expression(self, value: Any, operation: str):
        token = self._expression.set({"backend_expression_digest": _digest(value),
                                      "query_operation": operation})
        try:
            yield
        finally:
            self._expression.reset(token)

    @contextmanager
    def query(self, query: str, transport: str):
        self.sequence += 1
        # Freebase queries put PREFIX/BASE declarations before the query form.
        head = re.sub(r"(?im)^\s*(?:PREFIX\s+[^\s]+\s*<[^>]*>|BASE\s*<[^>]*>|#[^\n]*)\s*", "", query)
        form = re.match(r"\s*(SELECT|ASK|CONSTRUCT|DESCRIBE)\b", head, re.I)
        payload = {
            **self._action_payload(), **(self._expression.get() or {}),
            **self._performance_payload(),
            "query_digest": hashlib.sha256(query.encode("utf-8")).hexdigest(),
            "query_type": form.group(1).lower() if form else "sparql",
            "query_transport": transport, "query_sequence": self.sequence,
            "query_state": "running", "query_started_wall_time": time.time(),
            "query_shape": {
                "order_by": bool(re.search(r"\bORDER\s+BY\b", query, re.I)),
                "str_sort": bool(re.search(r"\bORDER\s+BY[^\n]*\bSTR\s*\(", query, re.I)),
                "distinct": bool(re.search(r"\bSELECT\s+DISTINCT\b", query, re.I)),
                "limit": bool(re.search(r"\bLIMIT\s+\d+", query, re.I)),
            },
        }
        # A persistence failure must prevent the unaudited query, not be swallowed.
        self._publish(payload)
        depth = self._query_depth.get()
        depth_token = self._query_depth.set(depth + 1)
        if depth == 0:
            self._logical_query_calls += 1
        started = time.perf_counter()
        try:
            yield
        except BaseException as exc:
            self._query_failures += 1
            self._publish({**payload, **self._performance_payload(), "query_state": "failed", "query_error_type": type(exc).__name__,
                       "query_elapsed_ms": (time.perf_counter() - started) * 1000})
            raise
        else:
            self._publish({**payload, **self._performance_payload(), "query_state": "completed",
                       "query_elapsed_ms": (time.perf_counter() - started) * 1000})
        finally:
            if depth == 0:
                self._logical_query_elapsed_ms += (time.perf_counter() - started) * 1000
            self._query_depth.reset(depth_token)


def observe_backend_query(transport: str):
    def decorate(function):
        @wraps(function)
        def wrapped(self, query, *args, **kwargs):
            observer = getattr(self, "_query_observer", None)
            receipts = _QUERY_OUTCOMES.get()
            for receipt in receipts:
                receipt["calls"] += 1
            try:
                if observer is None:
                    return function(self, query, *args, **kwargs)
                with observer.query(query, transport):
                    return function(self, query, *args, **kwargs)
            except BaseException:
                for receipt in receipts:
                    receipt["failures"] += 1
                raise
        return wrapped
    return decorate


def observe_backend_expression(operation: str, parameter: str = "expr"):
    def decorate(function):
        @wraps(function)
        def wrapped(self, *args, **kwargs):
            observer = getattr(self, "_query_observer", None)
            if observer is None:
                return function(self, *args, **kwargs)
            expression = args[0] if args else kwargs.get(parameter)
            started = time.perf_counter()
            first_query_sequence = observer.sequence
            result = None
            try:
                with observer.expression(expression, operation):
                    result = function(self, *args, **kwargs)
                    return result
            finally:
                if operation == "schema_inventory":
                    receipt = result if isinstance(result, Mapping) else {}
                    observer.record_inventory({
                        "elapsed_ms": (time.perf_counter() - started) * 1000,
                        "status": receipt.get("status", "failed"),
                        "error_code": receipt.get("reason", "") if receipt else "backend_schema_inventory_failed",
                        "backend_expression_digest": _digest(expression),
                        "query_count": observer.sequence - first_query_sequence,
                        "query_digests": list(receipt.get("query_digests") or ()) if observer.sequence > first_query_sequence else [],
                    })
        return wrapped
    return decorate


QUERY_AUDIT_FIELDS = (
    "current_action", "action_index", "action_digest", "source_expression_digests",
    "backend_expression_digest", "query_digest", "query_type", "query_operation",
    "query_transport", "query_sequence", "query_state", "query_started_wall_time",
    "query_elapsed_ms", "query_error_type",
    "query_shape", "performance_phase", "performance_counters", "query_performance",
)


def query_audit_fields(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Copy the same compact contract into heartbeat, incident and exclusion."""
    return {key: copy.deepcopy(payload[key]) for key in QUERY_AUDIT_FIELDS if key in payload}
