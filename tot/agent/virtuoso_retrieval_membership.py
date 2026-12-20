"""Persistent retrieval scopes, isolated from the default RDF dataset.

Only queries containing the private quad-map marker select this storage.
Membership rows remain SQL data; their mapped objects are IRI *strings*, not
entity IRIs, so ordinary forward/reverse entity patterns cannot observe them.
The result marker is published after all members and survives worker restarts.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import os
import tempfile
from contextlib import contextmanager
from functools import wraps
from typing import Any, Iterable, Mapping
from urllib.parse import parse_qsl, urlsplit

from tot.utils.immutable_json import freeze_json


STORAGE_IRI = "urn:tot:retrieval:v1:storage"
DEFAULT_MAP_IRI = "http://www.openlinksw.com/schemas/virtrdf#DefaultQuadMap"
MAP_IRI = "urn:tot:retrieval:v1:member-map"
GRAPH_IRI = "urn:tot:retrieval:v1:members"
MEMBER_IRI = "urn:tot:retrieval:v1:member"
RESULT_PREFIX = "urn:tot:retrieval:v1:result:"
RESULT_CLASS_IRI = "urn:tot:retrieval:v1:result-iri"
MEMBER_TABLE = "DB.DBA.TOT_RETRIEVAL_MEMBER_V1"
RESULT_TABLE = "DB.DBA.TOT_RETRIEVAL_RESULT_V1"
_SETUP_LOCK = threading.Lock()
_REF_RE = re.compile(r"[0-9a-f]{64}")


@contextmanager
def _serialized_setup():
    # Virtuoso's system-catalog DDL can race across rollout worker processes.
    # Serialize first deployment on this host; multi-host deployments provision
    # this same storage once before starting their workers.
    try:
        import fcntl
    except ImportError as exc:
        raise RuntimeError("retrieval_membership_setup_requires_posix_lock") from exc
    if not hasattr(os, "getuid"):
        raise RuntimeError("retrieval_membership_setup_requires_posix_lock")
    lock_path = os.path.join(tempfile.gettempdir(), f"tot-retrieval-setup-{os.getuid()}.lock")
    with _SETUP_LOCK, open(lock_path, "a") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def retrieval_storage_query(query: str) -> str:
    """Select the private mapping only for an explicit retrieval expression."""
    if f"QUAD MAP <{MAP_IRI}>" not in query:
        return query
    directive = f"DEFINE input:storage <{STORAGE_IRI}>\n"
    return query if query.startswith(directive) else directive + query


def retrieval_http_dataset_parameters(query: str, endpoint: str) -> dict[str, str]:
    """Keep an explicit HTTP dataset while exposing its private scope map.

    Without protocol dataset parameters, the selected storage already exposes
    the map. Adding a named graph alone would instead empty the default graph.
    """
    if f"QUAD MAP <{MAP_IRI}>" not in query:
        return {}
    dataset = parse_qsl(urlsplit(endpoint).query, keep_blank_values=True)
    if not any(key in {"default-graph-uri", "named-graph-uri"} for key, _ in dataset):
        return {}
    if ("named-graph-uri", GRAPH_IRI) in dataset:
        return {}
    return {"named-graph-uri": GRAPH_IRI}


def select_retrieval_storage(function):
    """Transform before transport observers hash the actual submitted query."""
    @wraps(function)
    def execute(self, query, *args, **kwargs):
        return function(self, retrieval_storage_query(query), *args, **kwargs)
    return execute


class VirtuosoRetrievalMembership:
    def __init__(self, connection: Any, *, batch_size: int = 1024):
        if batch_size <= 0:
            raise ValueError("retrieval_membership_batch_size_invalid")
        self.connection = connection
        self.batch_size = batch_size
        self._ready = False

    def _setup(self) -> None:
        if self._ready:
            return
        with _serialized_setup():
            cursor = self.connection.cursor()
            try:
                for table, columns in (
                    (MEMBER_TABLE, "RESULT_ID varchar(64) not null, MEMBER_URI varchar(2048) not null, primary key (RESULT_ID, MEMBER_URI)"),
                    (RESULT_TABLE, "RESULT_ID varchar(64) not null primary key, MEMBER_COUNT bigint not null"),
                ):
                    cursor.execute("select count(*) from DB.DBA.SYS_KEYS where KEY_TABLE = ?", table)
                    if not int(cursor.fetchone()[0]):
                        try:
                            cursor.execute(f"create table {table} ({columns})")
                        except Exception as exc:
                            if not getattr(exc, "args", ()) or exc.args[0] != "42S01":
                                raise
                cursor.execute(
                    'SPARQL SELECT (COUNT(*) AS ?n) WHERE { GRAPH <http://www.openlinksw.com/schemas/virtrdf#> { '
                    f'<{STORAGE_IRI}> a <http://www.openlinksw.com/schemas/virtrdf#QuadStorage> }} }}'
                )
                if not bool(cursor.fetchone()[0]):
                    cursor.execute(
                        f'SPARQL create iri class <{RESULT_CLASS_IRI}> "{RESULT_PREFIX}%s" (in result_id varchar not null)'
                    )
                    cursor.execute(
                        f'SPARQL create quad storage <{STORAGE_IRI}> from {MEMBER_TABLE} as members {{ '
                        f'create <{DEFAULT_MAP_IRI}> using storage '
                        '<http://www.openlinksw.com/schemas/virtrdf#DefaultQuadStorage> . '
                        f'create <{MAP_IRI}> as graph <{GRAPH_IRI}> {{ '
                        f'<{RESULT_CLASS_IRI}>(members.RESULT_ID) <{MEMBER_IRI}> members.MEMBER_URI . }} . }}'
                    )
                cursor.execute(f'grant select on {MEMBER_TABLE} to "SPARQL"')
                self._ready = True
            finally:
                cursor.close()

    def _stored_count(self, ref: str) -> int | None:
        cursor = self.connection.cursor()
        try:
            cursor.execute(f"select MEMBER_COUNT from {RESULT_TABLE} where RESULT_ID = ?", ref)
            row = cursor.fetchone()
            return int(row[0]) if row is not None else None
        finally:
            cursor.close()

    def _validated_reference(self, expression: Mapping[str, Any]) -> tuple[str, int]:
        if not isinstance(expression, Mapping):
            raise ValueError("retrieval_membership_reference_invalid")
        ref, size = expression.get("ref"), expression.get("size")
        if not isinstance(ref, str) or not _REF_RE.fullmatch(ref) or type(size) is not int or size < 0:
            raise ValueError("retrieval_membership_reference_invalid")
        self._setup()
        if self._stored_count(ref) != size:
            raise ValueError("retrieval_membership_reference_unavailable")
        return ref, size

    def iter_member_ranges(self, expression: Mapping[str, Any], *, batch_size: int = 50000):
        """Partition the published scope; only exhausted iteration proves coverage.

        SQL returns a count and maximum URI for each indexed keyset page,
        never its members. Consumers must exhaust this iterator before using
        its ranges as a complete inventory. A final empty page and the
        published count independently check completion; no prefix is cached.
        """
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("retrieval_membership_range_batch_size_invalid")
        ref, size = self._validated_reference(expression)
        cursor = self.connection.cursor()
        lower, total = None, 0
        try:
            while True:
                after = " AND MEMBER_URI > ?" if lower is not None else ""
                parameters = (ref, lower) if lower is not None else (ref,)
                cursor.execute(
                    "SELECT MAX(page.MEMBER_URI), COUNT(*) FROM "
                    f"(SELECT TOP {batch_size} MEMBER_URI FROM {MEMBER_TABLE} "
                    f"WHERE RESULT_ID = ?{after} ORDER BY MEMBER_URI) page",
                    *parameters,
                )
                row = cursor.fetchone()
                if row is None or len(row) != 2:
                    raise RuntimeError("retrieval_membership_range_page_invalid")
                upper, count = row
                if type(count) is not int or count < 0 or count > batch_size:
                    raise RuntimeError("retrieval_membership_range_page_invalid")
                if not count:
                    if upper is not None:
                        raise RuntimeError("retrieval_membership_range_page_invalid")
                    if total != size:
                        raise RuntimeError("retrieval_membership_range_count_mismatch")
                    return
                if not isinstance(upper, str) or not upper or (lower is not None and upper <= lower):
                    raise RuntimeError("retrieval_membership_range_boundary_invalid")
                total += count
                if total > size:
                    raise RuntimeError("retrieval_membership_range_count_mismatch")
                yield {"lower_exclusive": lower, "upper_inclusive": upper, "count": count}
                lower = upper
        finally:
            cursor.close()

    def register(self, member_uris: Iterable[str]) -> Mapping[str, Any]:
        members = tuple(sorted(set(member_uris)))
        raw = json.dumps(members, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ref = hashlib.sha256(raw).hexdigest()
        self._setup()
        stored = self._stored_count(ref)
        if stored is not None:
            if stored != len(members):
                raise ValueError("retrieval_membership_count_mismatch")
            return freeze_json({"op": "retrieval_ref", "ref": ref, "size": len(members)})
        if not self.connection.autocommit:
            raise RuntimeError("retrieval_membership_requires_idle_connection")
        cursor = self.connection.cursor()
        self.connection.autocommit = False
        try:
            for start in range(0, len(members), self.batch_size):
                cursor.executemany(
                    f"insert soft {MEMBER_TABLE} (RESULT_ID, MEMBER_URI) values (?, ?)",
                    [(ref, member) for member in members[start:start + self.batch_size]],
                )
                # A million-row transaction can exceed Virtuoso's after-image
                # limit. Unpublished prefixes have no executable reference;
                # retries insert the same content-addressed scope idempotently.
                self.connection.commit()
            cursor.execute(f"select count(*) from {MEMBER_TABLE} where RESULT_ID = ?", ref)
            if int(cursor.fetchone()[0]) != len(members):
                raise ValueError("retrieval_membership_count_mismatch")
            cursor.execute(f"insert soft {RESULT_TABLE} (RESULT_ID, MEMBER_COUNT) values (?, ?)", ref, len(members))
            self.connection.commit()
        except BaseException:
            self.connection.rollback()
            raise
        finally:
            cursor.close()
            self.connection.autocommit = True
        return freeze_json({"op": "retrieval_ref", "ref": ref, "size": len(members)})

    def pattern(
        self, expression: Mapping[str, Any], variable: str, literal_variable: str,
        *, metadata_only: bool = False, member_range: Mapping[str, Any] | None = None,
    ) -> str:
        ref, size = self._validated_reference(expression)
        range_filter = ""
        if member_range is not None:
            if not isinstance(member_range, Mapping) or set(member_range) != {
                    "lower_exclusive", "upper_inclusive", "count"}:
                raise ValueError("retrieval_membership_range_invalid")
            lower, upper, count = (member_range[key] for key in (
                "lower_exclusive", "upper_inclusive", "count"))
            if (not isinstance(upper, str) or not upper or type(count) is not int
                    or not 0 < count <= size or (lower is not None and (
                        not isinstance(lower, str) or not lower or upper <= lower))):
                raise ValueError("retrieval_membership_range_invalid")
            # This private VARCHAR maps to a plain string literal. STR retains
            # its lexical comparison and lets SQL push bounds into MEMBER_URI.
            bounds = [f"STR({literal_variable}) <= {json.dumps(upper)}"]
            if lower is not None:
                bounds.insert(0, f"STR({literal_variable}) > {json.dumps(lower)}")
            range_filter = "FILTER(" + " && ".join(bounds) + ") "
        # Native IDs keep reverse metadata joins on RDF_QUAD's object index.
        # Public SELECTs retain IRI(): ODBC exposes native IDs as #i numbers.
        iri = (f"bif:iri_to_id(STR({literal_variable}), 0)" if metadata_only
               else f"IRI(STR({literal_variable}))")
        return (
            f"QUAD MAP <{MAP_IRI}> {{ GRAPH <{GRAPH_IRI}> {{ "
            f"<{RESULT_PREFIX}{ref}> <{MEMBER_IRI}> {literal_variable} . }} }} "
            + range_filter + f"BIND({iri} AS {variable})"
        )
