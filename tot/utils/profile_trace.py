from __future__ import annotations

import json
import os
import socket
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from typing import Any, Dict, Iterator, Optional


_LEVELS = {"off": 0, "basic": 1, "verbose": 2, "trace": 3}
_ACTIVE_PROFILE = ContextVar("active_aggregate_profile", default=None)
_AGGREGATE_KEY_LIMIT = 128
_PROFILE_CONTEXT_FIELDS = frozenset({
    "qid", "phase", "logical_step_index", "plan_step_index", "action_index",
    "step_kind", "plan_uid", "step_no",
})


def _normalize_level(level: Optional[str]) -> str:
    raw = str(level or "off").strip().lower()
    return raw if raw in _LEVELS else "off"


def _level_value(level: Optional[str]) -> int:
    return _LEVELS.get(_normalize_level(level), 0)


def _aggregate_key(name: str) -> bool:
    return (isinstance(name, str) and 0 < len(name) <= 80
            and all(char.isascii() and (char.isalnum() or char in "._") for char in name))


@contextmanager
def profile_scope(writer: Any, payload: Optional[Dict[str, Any]] = None) -> Iterator[None]:
    """Aggregate nested operations in the existing writer; one outer write.

    Timings are inclusive, not additive across nested operations. Process CPU
    can include native threads. Diagnostics never enter runtime state,
    observations or authority digests.
    """
    if _ACTIVE_PROFILE.get() is not None:
        yield
        return
    try:
        enabled = writer is not None and writer.enabled("basic")
    except Exception:
        enabled = False
    if not enabled:
        yield
        return
    context = {key: value for key, value in (payload if isinstance(payload, dict) else {}).items()
               if key in _PROFILE_CONTEXT_FIELDS
               and (type(value) in (int, bool) or isinstance(value, str) and len(value) <= 256)}
    aggregate = {"timings": {}, "counters": {}}
    started = time.perf_counter_ns()
    cpu_started = time.process_time_ns()
    token = _ACTIVE_PROFILE.set(aggregate)
    try:
        yield
    finally:
        _ACTIVE_PROFILE.reset(token)
        duration_ns = time.perf_counter_ns() - started
        process_cpu_ns = time.process_time_ns() - cpu_started
        if aggregate["timings"] or aggregate["counters"]:
            try:
                writer.emit("runtime.aggregate", level="basic", **context,
                            timing_semantics="inclusive", duration_ns=duration_ns,
                            process_cpu_ns=process_cpu_ns, **aggregate)
            except Exception:
                # A diagnostic sink must not change return values or mask the
                # exception raised by the operation being observed.
                pass


@contextmanager
def profile_operation(name: str) -> Iterator[None]:
    """Time one fixed-name operation in memory, or do nothing when disabled."""
    aggregate = _ACTIVE_PROFILE.get()
    if aggregate is None or not _aggregate_key(name):
        yield
        return
    timings = aggregate["timings"]
    if name not in timings and len(timings) >= _AGGREGATE_KEY_LIMIT:
        yield
        return
    metric = timings.setdefault(name, {"calls": 0, "failures": 0, "total_ns": 0, "max_ns": 0})
    started = time.perf_counter_ns()
    succeeded = False
    try:
        yield
        succeeded = True
    finally:
        elapsed = time.perf_counter_ns() - started
        metric["calls"] += 1
        metric["failures"] += int(not succeeded)
        metric["total_ns"] += elapsed
        metric["max_ns"] = max(metric["max_ns"], elapsed)


def profile_count(name: str, amount: int = 1) -> None:
    """Add an existing integer measurement without traversing its source."""
    aggregate = _ACTIVE_PROFILE.get()
    if aggregate is None or type(amount) is not int or not _aggregate_key(name):
        return
    counters = aggregate["counters"]
    if name not in counters and len(counters) >= _AGGREGATE_KEY_LIMIT:
        return
    counters[name] = counters.get(name, 0) + amount


def profiled(name: str, *, writer_attr: str = "_profile_writer"):
    """Profile a bound entry point; nested entry points reuse its writer."""
    def decorate(function):
        @wraps(function)
        def wrapped(self, *args, **kwargs):
            if _ACTIVE_PROFILE.get() is not None:
                with profile_operation(name):
                    return function(self, *args, **kwargs)
            writer = getattr(self, writer_attr, None)
            try:
                enabled = writer is not None and writer.enabled("basic")
            except Exception:
                enabled = False
            if not enabled:
                return function(self, *args, **kwargs)
            getter = getattr(self, "_profile_payload", None)
            try:
                payload = getter() if callable(getter) else getattr(self, "_profile_context", {})
            except Exception:
                payload = {}
            with profile_scope(writer, payload=payload):
                with profile_operation(name):
                    return function(self, *args, **kwargs)
        return wrapped
    return decorate


class _NullSpan:
    def set(self, **_: Any) -> None:
        return


class NullProfileWriter:
    def __init__(self) -> None:
        self.path: Optional[Path] = None
        self.run_id = ""
        self.level = "off"

    def enabled(self, level: str = "basic") -> bool:
        return False

    def emit(self, event: str, *, level: str = "basic", **payload: Any) -> None:
        return

    @contextmanager
    def span(self, event: str, *, level: str = "basic", **payload: Any) -> Iterator[_NullSpan]:
        yield _NullSpan()


class JSONLProfileWriter:
    def __init__(self, path: Path, *, run_id: Optional[str] = None, level: str = "trace") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = str(run_id or uuid.uuid4().hex)
        self.level = _normalize_level(level)
        self.pid = os.getpid()
        self.host = socket.gethostname()
        self._lock = threading.Lock()

    def enabled(self, level: str = "basic") -> bool:
        return _level_value(self.level) >= _level_value(level)

    def emit(self, event: str, *, level: str = "basic", **payload: Any) -> None:
        if not self.enabled(level):
            return
        rec: Dict[str, Any] = {
            "event": str(event or "").strip(),
            "level": _normalize_level(level),
            "ts_ns": time.perf_counter_ns(),
            "wall_ns": time.time_ns(),
            "run_id": self.run_id,
            "pid": self.pid,
            "host": self.host,
        }
        rec.update(payload)
        line = json.dumps(rec, ensure_ascii=False)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as fout:
                fout.write(line + "\n")

    @contextmanager
    def span(self, event: str, *, level: str = "basic", **payload: Any) -> Iterator[Any]:
        if not self.enabled(level):
            yield _NullSpan()
            return
        start_ns = time.perf_counter_ns()
        self.emit(f"{event}.start", level=level, **payload)
        extra: Dict[str, Any] = {}

        class _Span:
            def set(self, **kwargs: Any) -> None:
                extra.update(kwargs)

        ok = False
        exc_payload: Dict[str, Any] = {}
        try:
            yield _Span()
            ok = True
        except Exception as exc:
            exc_payload = {
                "exception_type": exc.__class__.__name__,
                "exception_message": str(exc),
            }
            raise
        finally:
            end_ns = time.perf_counter_ns()
            self.emit(
                f"{event}.end",
                level=level,
                duration_ms=(end_ns - start_ns) / 1e6,
                ok=ok,
                **payload,
                **extra,
                **exc_payload,
            )


def create_profile_writer(path: Optional[Path], *, level: Optional[str] = None, run_id: Optional[str] = None) -> Any:
    if path is None:
        return NullProfileWriter()
    norm_level = _normalize_level(level or os.getenv("TOT_PROFILE_LEVEL", "off"))
    if norm_level == "off":
        return NullProfileWriter()
    return JSONLProfileWriter(Path(path), run_id=run_id, level=norm_level)
