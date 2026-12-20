# -*- coding: utf-8 -*-
"""
tot/agent/fb_graph_funcs.py

Freebase 图函数（Virtuoso/HTTP SPARQL），对齐“最小原语”执行接口：
  - retrieve(mid) -> Set[str]
  - follow(subjects, predicate, direction="fwd"|"rev") -> Set[str] 或 record list
  - filter(items, attr, op, value)               # 包含 overlap 语义：attr="overlap", value=(from_prop,to_prop,L,R)
  - order_by(items, attr, direction="ASC"|"DESC")
  - topk(items, k)
  - union(a, b) / intersect(a, b) / diff(a, b)
  - node_feature(items, attr, scope="to"|"mid"|"src")

保留并复用你原有的内部实现：
  - _sparql_rows / _get_node_data（节点全量三元组缓存）
  - hop_k / filter_value / filter_interval_overlap / sort_topk / set_union / set_intersect / set_diff
  - project_node / project_property（若上层需要“人类可读答案”或属性值）

依赖（其一即可）：
  * ODBC: FREEBASE_ODBC_DSN 或 FREEBASE_SQL_HOST/FREEBASE_SQL_PORT/FREEBASE_DBA_USER/FREEBASE_DBA_PASSWORD
  * HTTP: FREEBASE_SPARQL_URL（需要安装 requests）
并确保本体文件可用：
  - ontology/fb_roles.tsv（角色边清单）
  - ontology/reverse_properties.tsv（反向谓词映射）
"""
from __future__ import annotations
import copy
import os
import re
import time
import operator
from collections import defaultdict
from contextlib import contextmanager
from typing import Dict, List, Set, Optional, Union, Iterable, Tuple, Any
from datetime import datetime, timedelta
from decimal import Decimal, localcontext

from tot.protocol.literals import (
    NUMERIC_FIELD_CASTS,
    cast_numeric_literal,
    canonical_temporal,
    is_literal_datatype,
    numeric_datatype_kind,
    numeric_token_datatype,
    numeric_tolerance,
    parse_numeric_decimal,
    public_datatype_family,
    temporal_calendar_comparison_expr,
)
from tot.agent.backend_expr_semantics import (
    DEFAULT_FEATURE_READ_CANDIDATE_LIMIT,
    DEFAULT_FEATURE_READ_VALUE_ROW_LIMIT,
    freebase_predicate_capabilities,
)
from tot.ontology.freebase_schema import freebase_type_id, load_freebase_schema
from tot.agent.backend_query_observer import observe_backend_expression, observe_backend_query
from tot.utils.profile_trace import profile_count, profile_operation
from tot.utils.immutable_json import freeze_json
from tot.agent.virtuoso_retrieval_membership import (
    VirtuosoRetrievalMembership, retrieval_http_dataset_parameters, select_retrieval_storage,
)

import pyodbc
try:
    from requests import Timeout as _HTTPTimeout  # type: ignore
except Exception:  # 可选依赖
    _HTTPTimeout = Exception  # type: ignore

try:
    import requests
    _REQUESTS_CONN_ERROR = requests.ConnectionError
except Exception:  # 可选依赖
    requests = None
    _REQUESTS_CONN_ERROR = Exception

NS = "http://rdf.freebase.com/ns/"
PREFIX = "PREFIX fb: <http://rdf.freebase.com/ns/>\n"
DEFAULT_SCHEMA_INVENTORY_BATCH_SIZE = 128
DEFAULT_SCHEMA_INVENTORY_ROW_LIMIT = 10000
DEFAULT_PHYSICAL_PREDICATE_SCAN_ROW_LIMIT = 2000000
DEFAULT_NUMERIC_CAST_BATCH_SIZE = 128
DEFAULT_NUMERIC_CAST_QUERY_BYTES = 1048576
DEFAULT_RETRIEVAL_INLINE_BYTES = 65536
MAX_RETRIEVAL_INLINE_MEMBERS = 1000

try:
    from .backend_expr_semantics import (  # type: ignore
        BACKEND_EXPR_ID_ATTRS as _BACKEND_EXPR_ID_ATTRS,
        BACKEND_EXPR_OBJECT_FILTER_ATTRS as _BACKEND_EXPR_OBJECT_FILTER_ATTRS,
    )
except Exception:
    _BACKEND_EXPR_ID_ATTRS = {"id", "mid", "node_id"}
    _BACKEND_EXPR_OBJECT_FILTER_ATTRS = {
        "common.topic.notable_types",
        "government.government_position_held.basic_title",
        "type.object.type",
        "kg.object_profile.prominent_type",
    }


class _BackendExprUnsupported(ValueError):
    """Raised when a backend expression cannot be compiled without changing semantics."""


class _SparqlTimeoutError(TimeoutError):
    """Raised when Virtuoso returns an incomplete anytime-query result."""


class _BoundedFieldReadError(_BackendExprUnsupported):
    def __init__(self, receipt: Dict[str, Any]):
        super().__init__(receipt.get("reason") or "field_cast_read_incomplete")
        self.receipt = receipt


class _BackendExprCompileContext:
    def __init__(self, *, metadata_only: bool = False) -> None:
        self._counter = 0
        self.metadata_only = metadata_only
        self.retrieval_scope_count = 0
        self.binding_variables: Dict[str, str] = {}
        self.retained_variables: List[str] = []
        self.binding_capture_active = 0
        self.validate_only = False

    def var(self, prefix: str = "v") -> str:
        self._counter += 1
        safe = re.sub(r"[^A-Za-z0-9_]+", "_", str(prefix or "v")).strip("_") or "v"
        return f"?__be_{safe}_{self._counter}"


def _strip_ns(x: str) -> str:
    x = str(x)
    return x.replace(NS, "") if x.startswith(NS) else x


class _NodeIndexProxy:
    """让 FBGraphFuncs.graph_index 看起来像 dict：支持 .get / in / [key]"""

    def __init__(self, parent: "FBGraphFuncs"):
        self.parent = parent

    def get(self, node_id: str, default=None):
        data = self.parent._get_node_data(node_id)
        return data if data is not None else default

    def __contains__(self, node_id: object) -> bool:
        node_id = str(node_id)
        q = PREFIX + f"SELECT * WHERE {{ fb:{node_id} ?p ?o }} LIMIT 1"
        try:
            rows = self.parent._sparql_rows(q)
            return bool(rows)
        except Exception:
            return False

    def __getitem__(self, node_id: str):
        data = self.parent._get_node_data(node_id)
        if data is None:
            raise KeyError(node_id)
        return data


# ------------------ 比较/解析辅助 ------------------

_NUM_RE = re.compile(r"^-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?$")
_ISO_FMTS = [
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d",
    "%Y-%m",
    "%Y",
]


def _as_number(s: Optional[str]) -> Optional[float]:
    if s is None:
        return None
    s = str(s).strip().rstrip("%").replace(",", "")
    if _NUM_RE.match(s):
        try:
            return float(s)
        except Exception:
            return None
    return None


def _as_datetime(s: Optional[str]) -> Optional[datetime]:
    if s is None:
        return None
    s = str(s).strip()
    s = re.sub(r"(Z|[-+]\d\d:\d\d)$", "", s)
    for fmt in _ISO_FMTS:
        try:
            return datetime.strptime(s, fmt)
        except Exception:
            continue
    # 兼容 2011-01-01T00:00:00.000
    try:
        s2 = s.split(".")[0]
        return datetime.fromisoformat(s2)
    except Exception:
        return None


_YEAR_RE = re.compile(r"^[+-]?\d{4,}$")
_YEAR_MONTH_RE = re.compile(r"^([+-]?\d{4,})-(\d{2})$")
_DATE_RE = re.compile(r"^([+-]?\d{4,})-(\d{2})-(\d{2})$")
_DATETIME_RE = re.compile(
    r"^([+-]?\d{4,})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2})(?::(\d{2}))?$"
)


def _has_explicit_temporal_syntax(v: Any) -> bool:
    if v is None:
        return False
    s = str(v).strip()
    return bool(_YEAR_MONTH_RE.fullmatch(s) or _DATE_RE.fullmatch(s) or _DATETIME_RE.fullmatch(s))


def _signed_temporal_components(v: Any) -> Optional[Tuple[Tuple[int, ...], int]]:
    """Parse an ISO-like temporal value without requiring ``datetime`` support.

    Python's datetime rejects BCE years, while Freebase legitimately stores
    signed xsd:gYear values such as ``-1314-08:00``.  Return a comparable
    component tuple and its source precision for that fallback path.
    """

    if v is None:
        return None
    s = str(v).strip()
    if "^^" in s:
        s = s.split("^^", 1)[0].strip()
    if len(s) >= 2 and s[0] == s[-1] == '"':
        s = s[1:-1]
    s = re.sub(r"(Z|[-+]\d\d:\d\d)$", "", s)
    patterns = (
        (_DATETIME_RE, 6),
        (_DATE_RE, 3),
        (_YEAR_MONTH_RE, 2),
        (_YEAR_RE, 1),
    )
    for pattern, precision in patterns:
        match = pattern.fullmatch(s)
        if not match:
            continue
        raw = match.groups() if match.groups() else (match.group(0),)
        values = tuple(int(part or 0) for part in raw)
        padded = values + (1, 1, 0, 0, 0)[max(0, len(values) - 1) :]
        return padded[:6], precision
    return None


def _safe_datetime(*args: int) -> Optional[datetime]:
    try:
        return datetime(*args)
    except (OverflowError, ValueError):
        return None


def _add_datetime_delta(dt: datetime, delta: timedelta) -> Optional[datetime]:
    try:
        return dt + delta
    except OverflowError:
        return None


def _next_month_start(year: int, month: int) -> Optional[datetime]:
    if year < 1 or year > 9999 or month < 1 or month > 12:
        return None
    if month == 12:
        if year >= 9999:
            return None
        return _safe_datetime(year + 1, 1, 1)
    return _safe_datetime(year, month + 1, 1)


def _temporal_interval(v: Any) -> Optional[Tuple[datetime, datetime]]:
    if v is None:
        return None
    if isinstance(v, datetime):
        return (v, v + timedelta(microseconds=1))

    s = str(v).strip()
    if not s:
        return None
    s = re.sub(r"(Z|[-+]\d\d:\d\d)$", "", s)
    if "." in s and ("T" in s or " " in s):
        head, tail = s.split(".", 1)
        if tail.isdigit():
            s = head

    if _YEAR_RE.fullmatch(s):
        year = int(s)
        if year < 1 or year >= 9999:
            return None
        start = _safe_datetime(year, 1, 1)
        end = _safe_datetime(year + 1, 1, 1)
        if start is None or end is None:
            return None
        return (start, end)

    m = _YEAR_MONTH_RE.fullmatch(s)
    if m:
        year = int(m.group(1))
        month = int(m.group(2))
        start = _safe_datetime(year, month, 1)
        end = _next_month_start(year, month)
        if start is None or end is None:
            return None
        return (start, end)

    m = _DATE_RE.fullmatch(s)
    if m:
        start = _safe_datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if start is None:
            return None
        end = _add_datetime_delta(start, timedelta(days=1))
        if end is None:
            return None
        return (start, end)

    m = _DATETIME_RE.fullmatch(s)
    if m:
        second = int(m.group(6) or 0)
        start = _safe_datetime(
            int(m.group(1)),
            int(m.group(2)),
            int(m.group(3)),
            int(m.group(4)),
            int(m.group(5)),
            second,
        )
        if start is None:
            return None
        delta = timedelta(seconds=1 if m.group(6) is not None else 60)
        end = _add_datetime_delta(start, delta)
        if end is None:
            return None
        return (start, end)

    dt = _as_datetime(s)
    if dt is not None:
        return (dt, dt + timedelta(microseconds=1))
    return None


def _compare_temporal(lhs: Any, op: str, rhs: Any) -> Optional[bool]:
    li = _temporal_interval(lhs)
    ri = _temporal_interval(rhs)
    if li is None or ri is None:
        left_signed = _signed_temporal_components(lhs)
        right_signed = _signed_temporal_components(rhs)
        if left_signed is None or right_signed is None:
            return None
        left_key, left_precision = left_signed
        right_key, right_precision = right_signed
        # Keep this fallback scoped to signed/BCE years. Positive years retain
        # the interval semantics above, including partial-date containment.
        if left_key[0] > 0 and right_key[0] > 0:
            return None
        shared_precision = min(left_precision, right_precision)
        equal = left_key[:shared_precision] == right_key[:shared_precision]
        if op == "==":
            return equal
        if op == "!=":
            return not equal
        if op == "<":
            return left_key < right_key
        if op == "<=":
            return left_key <= right_key
        if op == ">":
            return left_key > right_key
        if op == ">=":
            return left_key >= right_key
        return None
    if not (_has_explicit_temporal_syntax(lhs) or _has_explicit_temporal_syntax(rhs)):
        return None

    ls, le = li
    rs, re_ = ri
    if op == "==":
        return ls >= rs and le <= re_
    if op == "!=":
        return not (ls >= rs and le <= re_)
    if op == "<":
        return le <= rs
    if op == "<=":
        return le <= re_
    if op == ">":
        return ls >= re_
    if op == ">=":
        return ls >= rs
    return None


def _cmp_key_for_value(v: Optional[str]) -> Tuple[int, Any]:
    if v is None:
        return (3, None)
    dt = _as_datetime(v)
    if dt is not None:
        return (0, dt)
    num = _as_number(v)
    if num is not None:
        return (1, num)
    return (2, str(v))


def _op_compare(lhs, op: str, rhs: str) -> bool:
    """支持 == != < <= > >= contains icontains regex 的通用比较。"""
    op = op.lower().strip()
    # 多值：任一值满足即真
    if isinstance(lhs, (list, tuple, set)):
        for x in lhs:
            if _op_compare(x, op, rhs):
                return True
        return False

    if op in ("contains", "icontains", "regex"):
        s = "" if lhs is None else str(lhs)
        if op == "contains":
            return str(rhs) in s
        if op == "icontains":
            try:
                return str(rhs).lower() in s.lower()
            except Exception:
                return False
        try:
            return re.search(rhs, s) is not None
        except re.error:
            return False

    temporal_cmp = _compare_temporal(lhs, op, rhs)
    if temporal_cmp is not None:
        return temporal_cmp

    lk = _cmp_key_for_value(lhs)
    rk = _cmp_key_for_value(rhs)

    if op == "==":
        if lk[0] == rk[0] and lk[0] in {0, 1}:
            return lk[1] == rk[1]
        return str(lhs) == str(rhs)
    if op == "!=":
        if lk[0] == rk[0] and lk[0] in {0, 1}:
            return lk[1] != rk[1]
        return str(lhs) != str(rhs)

    if lk[1] is None or rk[1] is None:
        lsv, rsv = ("" if lhs is None else str(lhs)), str(rhs)
        if op == "<":  return lsv <  rsv
        if op == "<=": return lsv <= rsv
        if op == ">":  return lsv >  rsv
        if op == ">=": return lsv >= rsv
        return False

    if op == "<":  return lk <  rk
    if op == "<=": return lk <= rk
    if op == ">":  return lk >  rk
    if op == ">=": return lk >= rk
    return False


def _get_from_record_or_node(
    g: "FBGraphFuncs", item: Union[str, Dict[str, Any]], predicate: str
):
    """
    从记录或节点上取某个字面量属性：
    - 记录：优先 mid_features[predicate]，其次 to_features[predicate]（必要时懒加载）。
    - 节点：读取该节点 features[predicate]。
    """
    pred_clean = str(predicate or "").strip()
    if pred_clean in ("id", "mid", "node_id"):
        if isinstance(item, dict):
            if "to" in item and item["to"] is not None:
                return str(item["to"])
            if "src" in item and item["src"] is not None:
                return str(item["src"])
            if "id" in item and item["id"] is not None:
                return str(item["id"])
            return None
        if item is None:
            return None
        return str(item)
    if isinstance(item, dict):
        if predicate in ("edge", "pred"):
            val = item.get(predicate)
            return None if val is None else str(val)
        mf = (item.get("mid_features") or {})
        if predicate in mf:
            return mf.get(predicate)
        tf = item.get("to_features")
        if tf is None and "to" in item:
            data = g._get_node_data(str(item["to"])) or {}
            tf = data.get("features") or {}
            item["to_features"] = tf
        if predicate in (tf or {}):
            return tf.get(predicate)
        # 懒加载：目标字段不在缓存时按需取值
        if "to" in item:
            g._ensure_feature(str(item["to"]), predicate)
            data = g._get_node_data(str(item["to"])) or {}
            tf2 = (data.get("features") or {})
            if predicate == "name" and "name" not in tf2:
                g._ensure_feature(str(item["to"]), "name")
                tf2 = (g._get_node_data(str(item["to"])) or {}).get("features", {}) or {}
            return tf2.get(predicate)
        if "src" in item:
            df = g._get_node_data(str(item["src"])) or {}
            if predicate not in (df.get("features") or {}):
                g._ensure_feature(str(item["src"]), predicate)
                df = g._get_node_data(str(item["src"])) or {}
            return (df.get("features") or {}).get(predicate)
        return None
    else:
        data = g._get_node_data(str(item)) or {}
        feats = (data.get("features") or {})
        if predicate not in feats:
            g._ensure_feature(str(item), predicate)
            feats = (g._get_node_data(str(item)) or {}).get("features", {}) or {}
        return feats.get(predicate)


# ------------------ 主类 ------------------

class FBGraphFuncs:
    """Freebase (Virtuoso) 图函数，与 Planner 的最小原语对齐。"""

    named_reference_class_field = "type.object.type"

    @staticmethod
    def _build_http_session():
        if requests is None:
            return None
        session = requests.Session()
        session.headers.update(
            {
                "Accept": "application/sparql-results+json",
                # Virtuoso closes some failed/large-query connections itself.
                # Do not return those sockets to urllib3's keep-alive pool.
                "Connection": "close",
            }
        )
        return session

    def _reset_http_session(self) -> None:
        current = getattr(self, "_http", None)
        if current is not None:
            try:
                current.close()
            except Exception:
                pass
        self._http = (
            self._build_http_session()
            if requests is not None and self.sparql_url
            else None
        )

    def __init__(
        self,
        *,
        odbc_dsn: Optional[str] = None,
        odbc_host: Optional[str] = None,
        odbc_port: Optional[int] = None,
        odbc_user: str | None = None,
        odbc_pwd: str | None = None,
        sparql_url: Optional[str] = None,
        ontology_dir: str = "tot/ontology",
        enable_filter_icontains_fallback: bool = False,
        schema_inventory_batch_size: int = DEFAULT_SCHEMA_INVENTORY_BATCH_SIZE,
        schema_inventory_row_limit: int = DEFAULT_SCHEMA_INVENTORY_ROW_LIMIT,
        schema_physical_predicate_scan_row_limit: int = DEFAULT_PHYSICAL_PREDICATE_SCAN_ROW_LIMIT,
        feature_read_candidate_limit: int = DEFAULT_FEATURE_READ_CANDIDATE_LIMIT,
        feature_read_value_row_limit: int = DEFAULT_FEATURE_READ_VALUE_ROW_LIMIT,
        retrieval_inline_bytes: int = DEFAULT_RETRIEVAL_INLINE_BYTES,
    ) -> None:
        # 1) 读环境或参数
        self._odbc_timeout_s = int(os.getenv("FREEBASE_ODBC_TIMEOUT", "10"))
        self._odbc_result_timeout_ms = int(
            os.getenv(
                "FREEBASE_ODBC_RESULT_TIMEOUT_MS",
                str(max(1, self._odbc_timeout_s) * 1000),
            )
        )
        self._http_timeout = int(os.getenv("FREEBASE_HTTP_TIMEOUT", "12"))
        self._http_max_retry = int(os.getenv("FREEBASE_HTTP_MAX_RETRY", "1"))
        self._node_triple_limit = int(os.getenv("FB_MAX_TRIPLES_PER_NODE", "800"))
        self._hop_limit = int(os.getenv("FB_HOP_PER_STEP_LIMIT", "500"))
        self._role_penetration = bool(int(os.getenv("FB_ROLE_PENETRATION", "0")))
        self._role_penetration_max = int(os.getenv("FB_ROLE_PENETRATION_MAX", "100"))
        self._list_pred_limit = int(os.getenv("FB_LIST_PRED_LIMIT", "2000"))
        self._schema_inventory_batch_size = int(schema_inventory_batch_size)
        self._schema_inventory_row_limit = int(schema_inventory_row_limit)
        self._schema_physical_predicate_scan_row_limit = int(schema_physical_predicate_scan_row_limit)
        if self._schema_physical_predicate_scan_row_limit <= 0:
            raise ValueError("schema_physical_predicate_scan_budget_invalid")
        if min(self._schema_inventory_batch_size, self._schema_inventory_row_limit) <= 0:
            raise ValueError("schema_inventory_budget_invalid")
        self._feature_read_candidate_limit = int(feature_read_candidate_limit)
        self._feature_read_value_row_limit = int(feature_read_value_row_limit)
        self._retrieval_inline_bytes = int(retrieval_inline_bytes)
        if self._retrieval_inline_bytes <= 0:
            raise ValueError("retrieval_inline_budget_invalid")
        if min(self._feature_read_candidate_limit, self._feature_read_value_row_limit) <= 0:
            raise ValueError("feature_read_budget_invalid")
        # Action semantics belong to the runtime contract.  In particular,
        # exact equality must not silently become substring matching.
        self.enable_filter_icontains_fallback = bool(
            enable_filter_icontains_fallback
        )

        odbc_dsn = odbc_dsn or os.getenv("FREEBASE_ODBC_DSN")
        odbc_host = odbc_host or os.getenv("FREEBASE_SQL_HOST", "localhost")
        odbc_port = int(odbc_port or os.getenv("FREEBASE_SQL_PORT", "1111"))
        odbc_user = (odbc_user or os.getenv("FREEBASE_DBA_USER") or "dba")
        odbc_pwd = (odbc_pwd or os.getenv("FREEBASE_DBA_PASSWORD") or "dba")

        # 2) 连接 ODBC（单例）
        if not hasattr(FBGraphFuncs, "_ODBC"):
            if odbc_dsn:
                conn = pyodbc.connect(
                    f"DSN={odbc_dsn};UID={odbc_user};PWD={odbc_pwd};CHARSET=UTF-8",
                    autocommit=True,
                )
            else:
                conn = pyodbc.connect(
                    f"DRIVER=Virtuoso;HOST={odbc_host}:{odbc_port};UID={odbc_user};PWD={odbc_pwd};CHARSET=UTF-8",
                    autocommit=True,
                )
            conn.setdecoding(pyodbc.SQL_CHAR, encoding="utf8")
            conn.setdecoding(pyodbc.SQL_WCHAR, encoding="utf8")
            conn.setencoding(encoding="utf8")
            FBGraphFuncs._ODBC = conn
        self._conn = FBGraphFuncs._ODBC
        # ``cursor.timeout`` is not reliably enforced by the Virtuoso ODBC
        # driver for complex SPARQL.  The server-side anytime-query deadline
        # prevents one query from blocking both the rollout and the endpoint.
        timeout_cur = self._conn.cursor()
        try:
            timeout_cur.execute(
                f"set result_timeout = {max(1000, self._odbc_result_timeout_ms)}"
            )
        finally:
            timeout_cur.close()
        self._cur = self._conn.cursor()
        try:
            self._cur.timeout = self._odbc_timeout_s
        except Exception:
            pass

        # 3) 读本体/映射（可选）
        schema = load_freebase_schema(ontology_dir)
        self.roles = schema.roles
        self.property_domain_map = schema.property_domain_map
        self.property_range_map = schema.property_range_map
        self.properties_by_domain = schema.properties_by_domain
        self.properties_by_range = schema.properties_by_range
        self.type_parents = schema.type_parents
        self.reverse_map: Dict[str, Union[str, tuple, list]] = schema.reverse_map
        self.property_declarations = schema.property_declarations
        self.declaration_source = schema.declaration_source
        self.physical_predicate_source = schema.physical_predicate_source
        self.physical_type_source = schema.physical_type_source
        self.physical_type_occurrences = schema.physical_type_occurrences
        self.identity_source = schema.identity_source
        self.identity_declarations = schema.identity_declarations

        # 4) 缓存与接口
        self._node_cache: Dict[str, Dict[str, Dict[str, List[str]] | Dict[str, Any]]] = {}
        self.graph_index = _NodeIndexProxy(self)
        self._label_to_mid: Dict[str, Set[str]] = defaultdict(set)
        self._mid_to_label: Dict[str, str] = {}

        # 5) 关系全集
        self.rel_types: List[str] = []

        # 6) 可选：类型对齐词表
        self._type_vocab: Set[str] = set()

        # 2) HTTP 会话（可选，存在 URL 且安装 requests 时启用）
        self.sparql_url = sparql_url or os.getenv("FREEBASE_SPARQL_URL")
        self._profile_writer = getattr(self, "_profile_writer", None)
        self._profile_context = getattr(self, "_profile_context", {}) or {}
        self._http = (
            self._build_http_session()
            if requests is not None and self.sparql_url
            else None
        )

    def _profile_payload(self, **extra: Any) -> Dict[str, Any]:
        payload = {}
        ctx = getattr(self, "_profile_context", None)
        if isinstance(ctx, dict):
            payload.update({k: v for k, v in ctx.items() if v is not None})
        payload.update({k: v for k, v in extra.items() if v is not None})
        return payload

    def _profile_emit(self, event: str, *, level: str = "trace", **extra: Any) -> None:
        writer = getattr(self, "_profile_writer", None)
        if writer is None:
            return
        try:
            writer.emit(event, level=level, **self._profile_payload(**extra))
        except Exception:
            pass

    # ---------- 兼容方法 ----------
    def property_expected_type(self, predicate: str) -> Optional[str]:
        """Return the public ontology range for a Freebase property."""
        key = _strip_ns(str(predicate or "").strip())
        return (getattr(self, "property_range_map", {}) or {}).get(key)

    def _normalize_type_key(self, k: str) -> str:
        if not isinstance(k, str):
            k = "" if k is None else str(k)
        s = k.strip().lower()
        for suf in ("_nodes", "_node", " nodes", " node"):
            if s.endswith(suf):
                s = s[: -len(suf)]
        if len(s) > 1 and s.endswith("s"):
            s = s[:-1]
        return s

    def set_type_vocabulary(self, vocab: Optional[Set[str]]) -> None:
        self._type_vocab = set(vocab or [])

    def set_reverse_map(self, reverse_map: Optional[Dict[str, Union[str, tuple, list]]]) -> None:
        """Merge relation inverses without discarding the Freebase ontology.

        ``GraphAgent`` also uses a dataset-level ``REVERSE_MAP`` for legacy
        direction/type hints.  That map may be empty, or contain non-relation
        tuple values, and must not replace the physical inverse-property map
        loaded from ``reverse_properties.tsv`` by this backend.
        """
        merged = dict(getattr(self, "reverse_map", {}) or {})
        for relation, inverse in (reverse_map or {}).items():
            relation_s = str(relation or "").strip()
            if not relation_s or not isinstance(inverse, str):
                continue
            inverse_s = inverse.strip()
            if inverse_s:
                merged[relation_s] = inverse_s
        self.reverse_map = merged
        for cache_name in ("_forward_rel_cache", "_rel_counts_cache"):
            cache = getattr(self, cache_name, None)
            if isinstance(cache, dict):
                cache.clear()

    def set_id_prefix_fallback(self, enabled: bool) -> None:  # 接口占位
        pass

    # ---------- 标签缓存 ----------
    def _normalize_label_value(self, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            s = value.strip()
            if len(s) >= 2 and s.startswith('"') and s.endswith('"'):
                s = s[1:-1]
            return s
        if isinstance(value, (list, tuple, set)):
            for item in value:
                cand = self._normalize_label_value(item)
                if cand:
                    return cand
            return ""
        if isinstance(value, dict):
            for key in ("value", "name", "text", "label"):
                if key in value:
                    cand = self._normalize_label_value(value[key])
                    if cand:
                        return cand
            return ""
        return str(value).strip()

    def _remember_label(self, mid: str, label: Any) -> None:
        mid_clean = str(mid or "").strip()
        if mid_clean.startswith("ns:"):
            mid_clean = mid_clean[3:]
        if not mid_clean or not mid_clean.startswith(("m.", "g.")):
            return
        label_norm = self._normalize_label_value(label)
        if not label_norm:
            return
        prev = self._mid_to_label.get(mid_clean)
        if prev and prev.lower() != label_norm.lower():
            bucket = self._label_to_mid.get(prev.lower())
            if bucket:
                bucket.discard(mid_clean)
        self._mid_to_label[mid_clean] = label_norm
        self._label_to_mid[label_norm.lower()].add(mid_clean)

    def _lookup_mid_by_label(self, label: Any) -> Optional[str]:
        lab = self._normalize_label_value(label)
        if not lab:
            return None
        mids = self._label_to_mid.get(lab.lower())
        if not mids:
            return None
        for mid in mids:
            if mid:
                return mid
        return None

    def _canonical_filter_value(self, predicate: str, value: Any) -> str:
        raw = value
        if not isinstance(raw, str):
            raw = str(raw)
        cand = raw.strip()
        if cand.startswith("ns:"):
            cand = cand[3:]
        if cand.startswith(("m.", "g.")):
            return cand
        # Only canonicalise labels -> mids for id-like predicates.
        # For literal predicates like name/alias/date/number, this mapping can
        # incorrectly turn a string match into a mid and break filtering.
        if str(predicate).strip() in {"id", "mid", "node_id"}:
            mid = self._lookup_mid_by_label(cand)
            if mid:
                return mid
        return cand

    def ensure_node_type(self, node_id: str) -> str:
        info = self._get_node_data(node_id) or {}
        feats = info.get("features") or {}
        node_type = feats.get("node_type")
        if node_type:
            return node_type
        types = self.get_type(node_id)
        if types:
            node_type = types[0]
            feats["node_type"] = node_type
        else:
            node_type = ""
        return node_type

    def get_type(self, node_id: str) -> List[str]:
        q = PREFIX + f"SELECT DISTINCT ?t WHERE {{ fb:{node_id} fb:type.object.type ?t }}"
        rows = self._sparql_rows(q)
        return [_strip_ns(r[0]) for r in rows] if rows else []

    def autofill_node_types(self) -> None:
        for nid in list(self._node_cache.keys()):
            self.ensure_node_type(nid)

    # ---------- 通用 SPARQL ----------
    def _retrieval_membership(self):
        store = getattr(self, "_retrieval_membership_instance", None)
        if store is None:
            store = VirtuosoRetrievalMembership(self._conn)
            self._retrieval_membership_instance = store
        return store

    def retrieval_result_expr(self, members, receipt):
        """Freeze all hits; large scopes join persistent SQL membership rows."""
        source_members = tuple(members)
        if any(not isinstance(member, str) or member != self._fb_id(member) for member in source_members):
            raise ValueError("retrieval_result_noncanonical_member")
        if any(not self._is_fb_id(member) for member in source_members):
            raise ValueError("retrieval_result_unsupported_member")
        ids = tuple(sorted(set(source_members)))
        if len(ids) != len(source_members):
            raise ValueError("retrieval_result_duplicate_member")
        budget = int(getattr(self, "_retrieval_inline_bytes", DEFAULT_RETRIEVAL_INLINE_BYTES))
        query_bytes = sum(len(self._fb_resource_term("ns:" + member).encode("utf-8")) + 1 for member in ids)
        # Virtuoso can turn a large inline VALUES join into an oversized
        # built-in call even when its serialized query fits the byte budget.
        # Use the existing complete membership store before that rewrite.
        if len(ids) <= MAX_RETRIEVAL_INLINE_MEMBERS and query_bytes <= budget:
            return freeze_json({"op": "ids", "ids": ids})
        return self._retrieval_membership().register(NS + member for member in ids)

    def backend_expr_membership(self, expr, expected_ids):
        """Read the full bounded intersection without sorting the source set."""
        ids = sorted({self._fb_id(member) for member in expected_ids})
        if not ids:
            return {"status": "ok", "complete": True, "matched_ids": []}
        result = self.materialize_bounded_candidates(
            {"op": "intersect", "inputs": [{"op": "ids", "ids": ids}, expr]},
            candidate_limit=len(ids),
        )
        complete = (result.get("status") in {"ok", "empty"}
                    and result.get("complete") is True and not result.get("members_limited"))
        return {"status": "ok" if complete else "failed", "complete": complete,
                "matched_ids": sorted(result.get("members") or []) if complete else [],
                "reason": (result.get("debug") or {}).get("backend_error") or result.get("reason", "")}

    def _sparql_http_request_data(self, query: str) -> Dict[str, str]:
        # Application reads require a complete result. Some Virtuoso versions
        # emit HTTP 200 without warnings for an interrupted anytime query;
        # keep the existing client deadline and disable optional partial reads.
        return {"query": query, "timeout": "0",
                **retrieval_http_dataset_parameters(query, self.sparql_url)}

    @staticmethod
    def _sparql_http_payload(response) -> Dict[str, Any]:
        response.raise_for_status()
        if (response.status_code == 206
                or str(response.headers.get("X-SQL-State", "")).strip().upper() == "S1TAT"):
            raise _SparqlTimeoutError("Virtuoso returned an incomplete query result")
        return response.json()

    @select_retrieval_storage
    @observe_backend_query("http")
    def _sparql_result_http(self, query: str) -> Dict[str, Any]:
        """Execute one isolated HTTP query and retain RDF binding metadata."""
        if requests is None or not self.sparql_url:
            raise RuntimeError("Freebase HTTP SPARQL executor is unavailable")

        attempts = 1 + (1 if self._http_max_retry > 0 else 0)
        last_exc = None
        for attempt in range(attempts):
            client = self._build_http_session()
            if client is None:
                raise RuntimeError("Freebase HTTP SPARQL executor is unavailable")
            try:
                with client.post(
                    self.sparql_url,
                    data=self._sparql_http_request_data(query),
                    timeout=(self._http_timeout, self._http_timeout),
                ) as resp:
                    data = self._sparql_http_payload(resp)
                return data
            except (_REQUESTS_CONN_ERROR, _HTTPTimeout) as exc:
                last_exc = exc
                if attempt + 1 >= attempts:
                    raise
            finally:
                try:
                    client.close()
                except Exception:
                    pass
        if last_exc:
            raise last_exc
        raise RuntimeError("Freebase HTTP SPARQL query failed")

    @staticmethod
    def _sparql_binding_rows(data, *, with_metadata=False):
        """Decode SELECT bindings once, retaining unbound columns as None."""
        names = data.get("head", {}).get("vars", [])
        return [tuple(None if name not in binding else
                      dict(binding[name]) if with_metadata else binding[name]["value"]
                      for name in names)
                for binding in data.get("results", {}).get("bindings", [])]

    def sparql_rows_http(self, query: str):
        """Execute one isolated HTTP SPARQL query.

        Final denotation evaluation must not inherit cursor or result state
        from the rollout it validates, so this deliberately avoids the
        long-lived ODBC cursor used by graph actions.
        """
        data = self._sparql_result_http(query)
        return self._sparql_binding_rows(data)

    def sparql_cells_http(self, query: str):
        """Execute an isolated query while preserving RDF datatype metadata."""
        data = self._sparql_result_http(query)
        return self._sparql_binding_rows(data, with_metadata=True)

    @select_retrieval_storage
    @observe_backend_query("odbc_with_http_fallback")
    def _sparql_rows(self, query: str):
        try:
            self._cur.execute("SPARQL " + query)
            # pyodbc.Row supports positional access but is not a tuple/list.
            # Normalize the driver container at the one transport boundary,
            # matching HTTP rows without changing cells, arity or RDF values.
            return [tuple(row) for row in self._cur.fetchall()]
        except Exception as _odbc_exc:
            # ODBC 失败才走 HTTP fallback
            if not self._http or not self.sparql_url:
                raise
            attempts = 1 + (1 if self._http_max_retry > 0 else 0)
            last_exc = None
            for i in range(attempts):
                client = self._http
                if client is None:
                    raise _odbc_exc
                try:
                    # POST keeps large backend expressions out of the request
                    # target. A fresh, non-persistent connection per fallback
                    # prevents server-closed sockets from accumulating in
                    # CLOSE-WAIT and stalling a long rollout.
                    with client.post(
                        self.sparql_url,
                        data=self._sparql_http_request_data(query),
                        timeout=(self._http_timeout, self._http_timeout),
                    ) as resp:
                        data = self._sparql_http_payload(resp)
                    return self._sparql_binding_rows(data)
                except (_REQUESTS_CONN_ERROR, _HTTPTimeout) as e:
                    last_exc = e
                    if i + 1 >= attempts:
                        raise
                    continue
                except Exception:
                    raise
                finally:
                    self._reset_http_session()
            if last_exc:
                raise last_exc
            raise

    # ---------- 节点全量三元组 ----------
    def _preferred_english_name(self, node_id: str) -> str:
        """Return an exact ``@en`` name when Freebase provides one.

        Freebase often stores several regional English and translated names.
        The unrestricted triple query has no stable row order, so using its
        first literal can turn a correct entity into a label mismatch.
        """
        nid = str(node_id or "").strip()
        cache = getattr(self, "_preferred_english_name_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._preferred_english_name_cache = cache
        if nid in cache:
            return str(cache[nid] or "")
        scoped = getattr(self, "_metadata_predicate_cache", None)
        if scoped is not None and (nid, "preferred_name") in scoped:
            value = str(scoped[(nid, "preferred_name")] or "")
            cache[nid] = value
            profile_count("metadata.preferred_name_cache_hit")
            return value
        query = (
            PREFIX
            + f'SELECT ?o WHERE {{ fb:{nid} fb:type.object.name ?o . '
            + 'FILTER(lang(?o) = "en") } ORDER BY STR(?o) LIMIT 1'
        )
        try:
            rows = self._sparql_rows(query) or []
            value = str(rows[0][0]).strip() if rows and rows[0] else ""
        except Exception:
            value = ""
        cache[nid] = value
        return value

    def get_preferred_name(self, node_id: str) -> str:
        """Return a deterministic display name, falling back to any locale."""
        nid = str(node_id or "").strip()
        preferred = self._preferred_english_name(nid)
        if preferred:
            return preferred
        info = self._get_node_data(nid) or {}
        features = info.get("features") or {}
        values = features.get("name") or features.get("type.object.name") or []
        return self._normalize_label_value(values)

    def _get_node_data(self, node_id: str) -> Optional[Dict[str, Dict]]:
        nid = str(node_id)
        if nid in self._node_cache:
            return self._node_cache[nid]

        limit = self._node_triple_limit
        q = PREFIX + f"SELECT ?p ?o WHERE {{ fb:{nid} ?p ?o }} LIMIT {limit}"
        try:
            rows = self._sparql_rows(q)
        except Exception:
            rows = []

        neighbors: Dict[str, List[str]] = {}
        # 字面量多值容器：pred -> List[str]
        features: Dict[str, List[str]] = {}

        for p, o in rows:
            rel = _strip_ns(p)
            if rel == "type.object.type":
                continue
            o_str = str(o)
            if o_str.startswith(NS):
                oid = _strip_ns(o_str)
                neighbors.setdefault(rel, []).append(oid)
            else:
                val = o_str
                lang = None
                if "@" in val:
                    m = re.search(r"@([A-Za-z\-]+)$", val)
                    if m:
                        lang = m.group(1)
                        val = val[: -(len(lang) + 1)]
                val = re.sub(r"(-|\+)\d\d:\d\d$", "", val)
                features.setdefault(rel, []).append(val)
                if lang:
                    # 多值场景下语言标保留第一条（如需更细可改 list）
                    k = f"{rel}_lang"
                    if k not in features:
                        features[k] = [lang]

        if "type.object.name" in features:
            preferred_name = self._preferred_english_name(nid)
            if preferred_name:
                existing_names = list(features["type.object.name"])
                features["type.object.name"] = [preferred_name] + [
                    value for value in existing_names if value != preferred_name
                ]
            if "name" not in features:
                features["name"] = features["type.object.name"][:1]

        seen = set(neighbors.keys())
        if seen:
            self.rel_types = sorted(set(self.rel_types + list(seen)))

        if "name" in features:
            self._remember_label(nid, features["name"])
        elif "type.object.name" in features:
            self._remember_label(nid, features["type.object.name"])

        info = {"neighbors": neighbors, "features": features}
        self._node_cache[nid] = info
        return info

    # ---------- 按需取值：仅取指定字面量谓词 ----------
    def _ensure_feature(self, node_id: str, pred: str) -> None:
        """
        若缓存里没有指定字面量谓词的值，则发一条轻量查询补齐：
          SELECT ?o WHERE { fb:<mid> fb:<pred> ?o . FILTER(isLiteral(?o)) } LIMIT {limit}
        多值写入（去重保序）；name 同步为首个。
        """
        nid = str(node_id)
        info = self._node_cache.get(nid)
        if info is None:
            info = self._get_node_data(nid) or {"neighbors": {}, "features": {}}
        feats: Dict[str, List[str]] = info.setdefault("features", {})  # type: ignore[assignment]
        actual_pred = "type.object.name" if pred == "name" else pred
        if actual_pred in feats:
            if pred == "name" and "name" not in feats:
                feats["name"] = feats.get(actual_pred, [])[:1]
            return
        limit = int(os.getenv("FB_FEATURE_VALUE_LIMIT", "200"))
        q = PREFIX + f"SELECT ?o WHERE {{ fb:{nid} fb:{actual_pred} ?o . FILTER(isLiteral(?o)) }} LIMIT {limit}"
        try:
            rows = self._sparql_rows(q) or []
        except Exception:
            rows = []
        vals = []
        for r in rows:
            v = re.sub(r"(-|\+)\d\d:\d\d$", "", str(r[0]))
            vals.append(v)
        if vals:
            feats[actual_pred] = list(dict.fromkeys(vals))  # 去重保序
            if actual_pred == "type.object.name" and "name" not in feats:
                feats["name"] = feats[actual_pred][:1]
        if actual_pred in {"name", "type.object.name"} and feats.get(actual_pred):
            self._remember_label(nid, feats[actual_pred])
        self._node_cache[nid] = info

    # ---------- 已有 API ----------
    @staticmethod
    def _predicate_inventory_pattern(subject: str, kind: str) -> str:
        test = {"relation": "isIRI", "field": "isLiteral"}[kind]
        return f"{subject} ?p ?o . FILTER({test}(?o))"

    def _list_predicates(self, node_id: str, kind: str) -> List[str]:
        mid = str(node_id)
        cache = getattr(self, "_metadata_predicate_cache", None)
        if cache is not None and (mid, kind) in cache:
            profile_count("metadata.inventory_cache_hit")
            return list(cache[(mid, kind)])
        q = (
            PREFIX
            + f"SELECT DISTINCT ?p WHERE {{ {self._predicate_inventory_pattern('fb:' + mid, kind)} }} "
            + f"LIMIT {self._list_pred_limit}"
        )
        try:
            rows = self._sparql_rows(q) or []
        except Exception:
            rows = []
        return sorted(_strip_ns(r[0]) for r in rows)

    def list_relations(self, node_id: str) -> List[str]:
        return self._list_predicates(node_id, "relation")

    def schema_property_declarations_page(self, *, after_id: str = "") -> Dict[str, Any]:
        """Read one complete page of explicitly declared property metadata.

        Offline snapshot import only; this does not extend the active ontology
        or authorize an action. A caller must consume every page on a stable
        database snapshot before claiming full declared-property coverage.
        Missing/multiple declarations remain explicit, never guessed. Transport
        errors, malformed responses and metadata overflow raise, rather than
        publishing partial rows or advancing the cursor.
        """
        batch_size = int(getattr(self, "_schema_inventory_batch_size", DEFAULT_SCHEMA_INVENTORY_BATCH_SIZE))
        row_limit = int(getattr(self, "_schema_inventory_row_limit", DEFAULT_SCHEMA_INVENTORY_ROW_LIMIT))
        if min(batch_size, row_limit) <= 0:
            raise ValueError("schema_inventory_budget_invalid")
        after = self._fb_id(after_id) if after_id else ""
        cursor_filter = (
            f"FILTER(STR(?property) > STR({self._fb_resource_term('ns:' + after)})) "
            if after else ""
        )
        query = (PREFIX + "SELECT DISTINCT ?property WHERE { "
                 "?property fb:type.object.type fb:type.property . "
                 f'FILTER(isIRI(?property) && STRSTARTS(STR(?property), "{NS}")) '
                 + cursor_filter + f"}} ORDER BY STR(?property) LIMIT {batch_size + 1}")
        rows = self._sparql_rows(query)
        if rows is None or len(rows) > batch_size + 1:
            raise ValueError("schema_declaration_page_invalid")
        ids = []
        for row in rows:
            if len(row) != 1 or not isinstance(row[0], str) or not row[0].startswith(NS):
                raise ValueError("schema_declaration_property_invalid")
            identifier = self._fb_id(row[0])
            self._fb_resource_term("ns:" + identifier)
            if identifier <= (ids[-1] if ids else after):
                raise ValueError("schema_declaration_cursor_not_monotonic")
            ids.append(identifier)
        has_more = len(ids) > batch_size
        ids = ids[:batch_size]
        predicates = {
            "type.property.schema": "domain_types",
            "type.property.expected_type": "range_types",
            "type.property.reverse_property": "reverse_properties",
        }
        public_text = {"type.object.name": "labels", "common.topic.alias": "aliases",
                       "common.topic.description": "descriptions"}
        records = {identifier: {"public_id": identifier, **{key: set() for key in (*predicates.values(), *public_text.values())}}
                   for identifier in ids}
        if ids:
            values = " ".join(self._fb_resource_term("ns:" + identifier) for identifier in ids)
            query = (PREFIX + "SELECT DISTINCT ?property ?predicate ?target "
                     + '(IF(isIRI(?target), "iri", "non_iri") AS ?target_kind) WHERE { '
                     + f"VALUES ?property {{ {values} }} VALUES ?predicate {{ "
                     + " ".join(self._rel_term(predicate) for predicate in (*predicates, *public_text))
                     + " } ?property ?predicate ?target . "
                     + 'FILTER(isIRI(?target) || LANG(?target) = "" || LANGMATCHES(LANG(?target), "en")) '
                     + f"}} LIMIT {row_limit + 1}")
            declarations = self._sparql_rows(query)
            if declarations is None:
                raise ValueError("schema_declaration_metadata_invalid")
            if len(declarations) > row_limit:
                raise ValueError("schema_declaration_metadata_overflow")
            for row in declarations:
                if (len(row) != 4 or any(not isinstance(cell, str) or not cell.startswith(NS) for cell in row[:2])):
                    raise ValueError("schema_declaration_metadata_invalid")
                identifier, predicate = (self._fb_id(cell) for cell in row[:2])
                if identifier not in records or predicate not in {*predicates, *public_text}:
                    raise ValueError("schema_declaration_metadata_scope_mismatch")
                if predicate in public_text:
                    if row[3] != "non_iri" or not isinstance(row[2], str):
                        raise ValueError("schema_declaration_text_invalid")
                    value = row[2].strip()
                    if value:
                        records[identifier][public_text[predicate]].add(value)
                    continue
                if row[3] != "iri" or not isinstance(row[2], str) or not row[2].startswith(NS):
                    raise ValueError("schema_declaration_metadata_invalid")
                target = self._fb_id(row[2])
                self._fb_resource_term("ns:" + target)
                records[identifier][predicates[predicate]].add(target)
        properties = []
        for identifier in ids:
            record = records[identifier]
            labels = sorted(record["labels"])
            label = labels[0] if labels else ""
            aliases = sorted((record["aliases"] | set(labels[1:])) - {label})
            descriptions = sorted(record["descriptions"])
            # Public schema prose only; a short deterministic display summary,
            # never a question-dependent explanation or a field-value sample.
            description = " ".join(descriptions[0].split())[:320].rstrip() if descriptions else ""
            properties.append({"public_id": identifier,
                               **{key: sorted(record[key]) for key in predicates.values()},
                               **({"label": label} if label else {}),
                               **({"aliases": aliases} if aliases else {}),
                               **({"description": description} if description else {})})
        return {
            "schema_version": "tot.freebase_property_declarations.v1",
            "complete": True,  # This page, not the entire database ontology.
            "properties": properties,
            "has_more": has_more,
            "next_cursor": ids[-1] if has_more else None,
        }

    def schema_identity_members(self, type_id: str, *, limit: int) -> Dict[str, Any]:
        """Offline complete-or-unavailable identity membership, never a sample menu.

        A budget overflow discards every candidate. This reads RDF type
        membership, not a target predicate's instance values. No per-question
        caller or gold target determines the scope.
        """
        if type(limit) is not int or limit <= 0:
            raise ValueError("identity_member_budget_invalid")
        term = self._fb_resource_term("ns:" + self._fb_id(type_id))
        rows = self._sparql_rows(PREFIX + "SELECT DISTINCT ?member WHERE { "
            + f"?member fb:type.object.type {term} . FILTER(isIRI(?member)) }} LIMIT {limit + 1}")
        if rows is None or len(rows) > limit + 1:
            raise ValueError("identity_member_response_invalid")
        if len(rows) > limit:
            return {"complete": False, "reason": "identity_range_overflow", "members": []}
        ids = []
        for row in rows:
            if len(row) != 1 or not isinstance(row[0], str) or not row[0].startswith(NS):
                raise ValueError("identity_member_namespace_invalid")
            identifier = self._fb_id(row[0])
            self._fb_resource_term("ns:" + identifier)
            ids.append(identifier)
        return {"complete": True, "members": sorted(set(ids))}

    def public_identity_metadata(self, resource_ids: Iterable[str]) -> List[Dict[str, Any]]:
        """Bounded KB-native names, aliases, RDF types and ontology keys only."""
        ids = sorted(set(resource_ids))
        batch_size = self._schema_inventory_batch_size
        if not ids or len(ids) > batch_size:
            raise ValueError("identity_metadata_scope_invalid")
        terms = " ".join(self._fb_resource_term("ns:" + self._fb_id(identifier), full_iri=True) for identifier in ids)
        props = {"type.object.name": "names", "common.topic.alias": "aliases",
                 "type.object.type": "types", "type.object.key": "ontology_keys"}
        rows = self._sparql_rows(PREFIX + 'SELECT DISTINCT ?s ?p ?o (IF(isIRI(?o), "iri", "literal") AS ?kind) WHERE { '
            + f"VALUES ?s {{ {terms} }} VALUES ?p {{ "
            + " ".join(self._rel_term(prop) for prop in props) + " } ?s ?p ?o . "
            + 'FILTER(isIRI(?o) || LANG(?o)="" || LANGMATCHES(LANG(?o),"en")) '
            + f"}} LIMIT {self._schema_inventory_row_limit + 1}")
        if rows is None or len(rows) > self._schema_inventory_row_limit:
            raise ValueError("identity_metadata_incomplete")
        records = {identifier: {key: set() for key in props.values()} for identifier in ids}
        for row in rows:
            if len(row) != 4 or any(not isinstance(cell, str) for cell in row):
                raise ValueError("identity_metadata_invalid")
            identifier, prop, value = self._fb_id(row[0]), self._fb_id(row[1]), row[2].strip()
            if identifier not in records or prop not in props:
                raise ValueError("identity_metadata_scope_mismatch")
            if prop == "type.object.type":
                if row[3] != "iri" or not value.startswith(NS):
                    raise ValueError("identity_metadata_type_invalid")
                value = self._fb_id(value)
            else:
                if row[3] != "literal":
                    raise ValueError("identity_metadata_text_invalid")
                if prop == "type.object.key" and not re.fullmatch(r"/[A-Za-z0-9_$-]+(?:/[A-Za-z0-9_$-]+)+", value):
                    continue  # Non-ontology keys do not declare a navigation path.
            if value:
                records[identifier][props[prop]].add(value)
        output = []
        for identifier, record in records.items():
            names = sorted(record.pop("names"))
            label = names[0] if names else ""
            aliases = sorted((record.pop("aliases") | set(names[1:])) - {label})
            output.append({"public_id": identifier, "label": label, "aliases": aliases,
                           **{key: sorted(values) for key, values in record.items()}})
        return output

    def public_identity_proposals(self, question: str):
        """Proposals cover the declared identity resource, not the entire graph."""
        from tot.protocol.identity import IdentityProposalIndex
        index = getattr(self, "_identity_proposal_index", None)
        if index is None:
            index = IdentityProposalIndex(name for row in (getattr(self, "identity_declarations", {}) or {}).values()
                                          for name in (row.label, *row.aliases))
            self._identity_proposal_index = index
        return index.propose(question)

    def public_identity_candidate_page(self, native_names, *, limit: int, after_id: str = "", resource_kind: str = "identities", object_predicate: str = "") -> Dict[str, Any]:
        """Read one stable page from exact native-name index joins."""
        import hashlib
        import json
        from tot.protocol.identity import identity_token, identity_query_batches

        if type(limit) is not int or limit <= 0:
            raise ValueError("identity_candidate_limit_invalid")
        if resource_kind not in {"identities", "classes"}:
            raise ValueError("named_reference_catalog_invalid")
        role_clause = "?s fb:type.object.type fb:type.type . " if resource_kind == "classes" else ""
        if object_predicate and object_predicate not in {"id", "mid", "node_id"}:
            # Global graph role, independent of current result membership. A
            # document or schema definition sharing a name is not necessarily
            # an object of this property. Bind only the already public field.
            role_clause += "FILTER EXISTS { ?name_owner " + self._rel_term(object_predicate) + " ?s } "
        names = tuple(sorted(set(native_names)))
        terms = [self._sparql_lit(name) + suffix for name in names for suffix in ("", "@en")]
        batches = identity_query_batches(terms, max_bytes=65536)
        found = set()
        for batch in batches:
            cursor = ("FILTER(STR(?s) > " + self._sparql_lit(NS + after_id) + ") " if after_id else "")
            query = (PREFIX + "SELECT DISTINCT ?s WHERE { VALUES ?name { " + " ".join(batch)
                     + " } VALUES ?p { fb:type.object.name fb:common.topic.alias } ?s ?p ?name . "
                     + role_clause + f"FILTER(isIRI(?s)) {cursor}}} ORDER BY ?s LIMIT {limit + 1}")
            rows = self._sparql_rows(query)
            if rows is None or len(rows) > limit + 1:
                return {"complete": False, "candidates": [], "reason": "identity_lookup_incomplete"}
            for row in rows:
                if len(row) != 1 or not isinstance(row[0], str) or not row[0].startswith(NS):
                    raise ValueError("identity_lookup_response_invalid")
                identifier = self._fb_id(row[0])
                if after_id and identifier <= after_id:
                    raise ValueError("identity_lookup_cursor_response_invalid")
                found.add(identifier)
        ids = sorted(found)[:limit]
        records = [row for start in range(0, len(ids), self._schema_inventory_batch_size)
                   for row in self.public_identity_metadata(ids[start:start + self._schema_inventory_batch_size])]
        if sorted(record["public_id"] for record in records) != ids:
            raise ValueError("identity_lookup_metadata_incomplete")
        candidates = []
        tokens = {identity_token(name) for name in names}
        for record in records:
            record = {key: value for key, value in record.items() if key != "ontology_keys"}
            matched = sorted(name for name in (record["label"], *record["aliases"]) if identity_token(name) in tokens)
            if not matched:
                raise ValueError("identity_lookup_mention_evidence_missing")
            candidates.append({**record, "matched_names": matched, "name_lookup_complete": False,
                               "source_digest": hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()})
        return {"complete": True, "candidates": candidates, "has_more": len(found) > limit,
                "next_after": ids[-1] if len(found) > limit else ""}

    def public_named_reference_page(self, name, *, kind, field="", cardinality="one", after_id="", limit=32):
        from tot.protocol.identity import identity_name_variants
        return self.public_identity_candidate_page(identity_name_variants(name), limit=limit,
                                                   after_id=after_id, resource_kind=kind, object_predicate=field)

    def public_identity_candidates(self, question: str, *, limit: int) -> Dict[str, Any]:
        """Independent question phrases, bounded index queries, a fair display page."""
        from tot.protocol.identity import (question_identity_mentions, identity_token, identity_name_variants,
                                           identity_query_batches, select_identity_candidate_page)

        if type(limit) is not int or limit <= 0:
            raise ValueError("identity_candidate_limit_invalid")
        mentions = question_identity_mentions(question)
        names = {identity_token(name) for name in mentions}
        variants = {variant for name in mentions for variant in identity_name_variants(name)}
        terms = [self._sparql_lit(name) + suffix for name in variants for suffix in ("", "@en")]
        batches = identity_query_batches(terms, max_bytes=65536)
        groups = defaultdict(set)
        for batch in batches:
            query = (PREFIX + "SELECT DISTINCT ?name WHERE { VALUES ?name { " + " ".join(batch)
                     + " } VALUES ?p { fb:type.object.name fb:common.topic.alias } ?s ?p ?name . FILTER(isIRI(?s)) "
                     + f"}} LIMIT {len(batch) + 1}")
            rows = self._sparql_rows(query)
            if rows is None or len(rows) > len(batch):
                return {"complete": False, "candidates": [], "reason": "identity_lookup_incomplete"}
            for row in rows:
                if len(row) != 1 or not isinstance(row[0], str) or identity_token(row[0]) not in names:
                    raise ValueError("identity_lookup_name_response_invalid")
                groups[identity_token(row[0])].add(row[0])
        pages = []
        records = {}
        for mention, native_names in sorted(groups.items()):
            page = self.public_identity_candidate_page(native_names, limit=limit)
            if page.get("complete") is not True:
                return {"complete": False, "candidates": [], "reason": "identity_lookup_incomplete"}
            for row in page["candidates"]:
                previous = records.get(row["public_id"])
                if previous:
                    row = {**row, "matched_names": sorted(set(previous["matched_names"]) | set(row["matched_names"]))}
                records[row["public_id"]] = row
            pages.append({"mention": mention, "native_names": sorted(native_names),
                          "candidate_ids": [row["public_id"] for row in page["candidates"]],
                          "has_more": page["has_more"], "next_after": page["next_after"]})
        selected = select_identity_candidate_page({page["mention"]: page["candidate_ids"] for page in pages}, limit=limit)
        return {"complete": True, "candidates": [records[identifier] for identifier in selected],
                "source": "kb_native_name_alias_lookup", "selection_policy": "independent_phrase_pages",
                "query_batches": len(batches), "groups": pages,
                "has_more": any(page["has_more"] for page in pages) or len(records) > len(selected)}

    def schema_physical_predicate_inventory(self) -> Dict[str, Any]:
        """Discover predicate IDs for an offline, non-activating schema export.

        This is not a set menu query. DISTINCT may visit the entire default
        SPARQL dataset; the result budget bounds returned metadata, not engine
        work. Existing transport deadlines apply. An overflow or failed read
        cannot publish a partial dictionary or advance a cursor. Only a later
        validated snapshot import may add these IDs to the frozen ontology.

        Physical occurrence declares neither a domain nor a numeric datatype.
        No node values, labels, counts or question-dependent scopes are read.
        """
        import hashlib

        row_limit = int(getattr(self, "_schema_inventory_row_limit", DEFAULT_SCHEMA_INVENTORY_ROW_LIMIT))
        scan_limit = int(getattr(self, "_schema_physical_predicate_scan_row_limit",
                                 DEFAULT_PHYSICAL_PREDICATE_SCAN_ROW_LIMIT))
        if min(row_limit, scan_limit) <= 0:
            raise ValueError("schema_inventory_budget_invalid")
        # Keep IRI decoding after DISTINCT. A namespace FILTER is pushed below
        # DISTINCT by Virtuoso and can decode every triple's predicate. Read a
        # complete bounded dictionary first, then filter namespaces locally.
        # This offline scan budget is separate from the ns/ dictionary budget.
        query = (PREFIX + "SELECT DISTINCT ?property WHERE { "
                 "?subject ?property ?object . "
                 f"}} LIMIT {scan_limit + 1}")
        rows = self._sparql_rows(query)
        if rows is None:
            raise ValueError("schema_physical_predicate_response_invalid")
        if len(rows) > scan_limit:
            raise ValueError("schema_physical_predicate_scan_overflow")
        identifiers = set()
        external = set()
        for row in rows:
            if (not isinstance(row, (tuple, list)) or len(row) != 1
                    or not isinstance(row[0], str)
                    or not re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", row[0])
                    or any(character.isspace() for character in row[0])):
                raise ValueError("schema_physical_predicate_identifier_invalid")
            iri = row[0]
            if not iri.startswith(NS):
                external.add(iri)
                continue
            identifier = self._fb_id(iri)
            self._fb_resource_term("ns:" + identifier)
            identifiers.add(identifier)
        if len(identifiers) > row_limit:
            raise ValueError("schema_physical_predicate_inventory_overflow")
        return {
            "schema_version": "tot.freebase_physical_predicate_inventory.v1",
            "coverage": "default_dataset_freebase_predicate_ids",
            "complete": True,
            "predicates": sorted(identifiers),
            "excluded_namespace_count": len(external),
            "query_digest": hashlib.sha256(query.encode("utf-8")).hexdigest(),
            "row_limit": row_limit,
            "scan_row_limit": scan_limit,
            "scan_row_count": len(rows),
            "snapshot_consistency": "not_transaction_verified",
        }

    def schema_physical_predicate_types(self, predicate_ids: Iterable[str]) -> Dict[str, Any]:
        """Offline occurrence metadata for one bounded predicate-ID batch.

        These are observed entity types and RDF datatypes, not property schema
        declarations. The query exposes no instance IDs or literal values.
        Each UNION branch extracts one dimension, avoiding a subject-type by
        object-type Cartesian product. Limits bound returned metadata only;
        popular predicates can still require expensive offline index scans.
        No menu or per-question execution path may invoke this method.
        """
        import hashlib

        batch_size = int(getattr(self, "_schema_inventory_batch_size", DEFAULT_SCHEMA_INVENTORY_BATCH_SIZE))
        row_limit = int(getattr(self, "_schema_inventory_row_limit", DEFAULT_SCHEMA_INVENTORY_ROW_LIMIT))
        if min(batch_size, row_limit) <= 0:
            raise ValueError("schema_inventory_budget_invalid")
        if isinstance(predicate_ids, (str, bytes)):
            raise ValueError("schema_physical_types_scope_invalid")
        ids = tuple(predicate_ids)
        if (not ids or len(ids) > batch_size
                or any(not isinstance(identifier, str) or self._fb_id(identifier) != identifier for identifier in ids)):
            raise ValueError("schema_physical_types_scope_invalid")
        ids = tuple(sorted(set(ids)))
        terms = " ".join(self._fb_resource_term("ns:" + identifier) for identifier in ids)
        values = f"VALUES ?property {{ {terms} }} "
        # A single-predicate retry exposes its constant to the optimizer;
        # VALUES remains the one projected property binding in every branch.
        triple = f"?subject {terms if len(ids) == 1 else '?property'} ?object . "
        type_relation = self._rel_term("type.object.type")
        subject_types = triple + f'?subject {type_relation} ?target . FILTER(isIRI(?target)) '
        object_types = triple + f'?object {type_relation} ?target . FILTER(isIRI(?object) && isIRI(?target)) '
        if len(ids) == 1:
            # Only membership matters after DISTINCT. A semijoin avoids
            # multiplying a subject's types by all its values on wide predicates.
            # Keep object types predicate-anchored: starting from all typed
            # objects is expensive when a predicate has no resource values.
            subject_types = (f'?subject {type_relation} ?target . FILTER(isIRI(?target)) '
                             + 'FILTER EXISTS { ' + triple + '} ')
        branches = [
            '{ ' + values + subject_types + 'BIND("subject_type" AS ?kind) }',
            '{ ' + values + object_types + 'BIND("object_type" AS ?kind) }',
            # Evaluate datatype once per distinct object, not once per edge.
            # The inner relation has no LIMIT and cannot discard a datatype.
            '{ { SELECT DISTINCT ?property ?object WHERE { ' + values + triple
            + 'FILTER(isLiteral(?object)) } } '
            'BIND(' + self._literal_datatype_expr("?object") + ' AS ?target) '
            'BIND("literal_datatype" AS ?kind) }',
            '{ ' + values + triple + 'FILTER(isIRI(?object)) '
            'BIND("resource_object" AS ?kind) BIND("iri" AS ?target) }',
        ]
        # A leaf retry can contain hundreds of millions of literal edges.
        # Keep its datatype projection on RDF metadata instead of decoding
        # every object's lexical value. This is an offline-only strategy;
        # per-question schema/value reads never call this exporter method.
        native_datatypes = None
        if len(ids) == 1:
            branches.pop(2)
            native_datatypes = self._schema_physical_literal_datatypes(ids[0], row_limit)
        # Keep each dimension's BIND/equivalence scope independent. Virtuoso's
        # flat UNION rewrite can fail in sparp_gp_deprecate before execution.
        # Per-branch DISTINCT is safe because the outer result already has
        # set semantics; no per-branch LIMIT may truncate an index dimension.
        projected_branches = (
            "{ SELECT DISTINCT ?property ?kind ?target WHERE " + branch + " }"
            for branch in branches
        )
        query = (PREFIX + "SELECT DISTINCT ?property ?kind ?target WHERE { "
                 + " UNION ".join(projected_branches) + f" }} LIMIT {row_limit + 1}")
        try:
            rows = self._sparql_rows(query)
        except _HTTPTimeout as exc:
            # The offline exporter consumes one backend timeout contract,
            # rather than decoding requests/ODBC messages in a second owner.
            if _HTTPTimeout is Exception:  # Optional HTTP transport is absent.
                raise
            raise _SparqlTimeoutError("schema physical type query timed out") from exc
        if rows is None:
            raise ValueError("schema_physical_types_response_invalid")
        if native_datatypes is not None:
            datatypes, native_digest = native_datatypes
            rows = list(rows) + [(NS + ids[0], "literal_datatype", value) for value in datatypes]
            query += "\n# native literal metadata digest: " + native_digest
        if len(rows) > row_limit:
            raise ValueError("schema_physical_types_inventory_overflow")
        keys = {"subject_type": "subject_types", "object_type": "object_types",
                "literal_datatype": "literal_datatypes"}
        records = {identifier: {key: set() for key in keys.values()} for identifier in ids}
        resource_objects = set()
        excluded = set()
        for row in rows:
            if (not isinstance(row, (tuple, list)) or len(row) != 3
                    or not all(isinstance(cell, str) for cell in row)
                    or not row[0].startswith(NS) or row[1] not in {*keys, "resource_object"}):
                raise ValueError("schema_physical_types_response_invalid")
            identifier, kind, target = self._fb_id(row[0]), row[1], row[2]
            if identifier not in records:
                raise ValueError("schema_physical_types_scope_mismatch")
            if kind == "resource_object":
                if target != "iri":
                    raise ValueError("schema_physical_types_target_invalid")
                resource_objects.add(identifier)
                continue
            if (not re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", target)
                    or any(character.isspace() for character in target)):
                raise ValueError("schema_physical_types_target_invalid")
            if kind != "literal_datatype":
                if not target.startswith(NS):
                    excluded.add(tuple(row))
                    continue
                target = self._fb_id(target)
                self._fb_resource_term("ns:" + target)
            records[identifier][keys[kind]].add(target)
        return {
            "schema_version": "tot.freebase_physical_predicate_types.v1",
            "coverage": "explicit_entity_types_and_rdf_datatypes_for_predicate_batch",
            "complete": True,
            "predicates": [{"public_id": identifier, "resource_objects": identifier in resource_objects, **{
                key: sorted(value) for key, value in records[identifier].items()
            }} for identifier in ids],
            "excluded_entity_type_rows": len(excluded),
            "query_digest": hashlib.sha256(query.encode("utf-8")).hexdigest(),
            "row_limit": row_limit,
            "snapshot_consistency": "not_transaction_verified",
        }

    def _schema_physical_literal_datatypes(self, identifier: str, row_limit: int):
        """Complete offline datatype projection without decoding boxed values.

        Let the SPARQL compiler retain the default dataset/ACL/quad mapping.
        AUTO exposes native RDF objects only inside the server-side derived
        table. Only distinct type/language metadata crosses the connection.
        Unboxed values retain the engine's datatype (including date subtypes).
        Boxed datatype codes are interpreted by the engine, not a Python map.
        """
        import hashlib
        import json

        source = ('DEFINE output:valmode "AUTO" ' + PREFIX
                  + 'SELECT ?object WHERE { ?subject '
                  + self._fb_resource_term("ns:" + identifier)
                  + ' ?object . FILTER(isLiteral(?object)) }')
        cursor = self._conn.cursor()
        statements = []

        def read(sql, params=(), limit=row_limit):
            statements.append((sql, params))
            try:
                cursor.execute(sql, *params)
                rows = [tuple(row) for row in cursor.fetchmany(limit + 1)]
            except pyodbc.Error as exc:
                if exc.args and exc.args[0] in {"S1TAT", "HYT00", "HYT01"}:
                    raise _SparqlTimeoutError("schema physical type query timed out") from exc
                raise
            messages = getattr(cursor, "messages", ())
            if messages:
                if "S1TAT" in str(messages):
                    raise _SparqlTimeoutError("schema physical type query returned incomplete rows")
                raise ValueError("schema_physical_types_driver_warning")
            if len(rows) > limit:
                raise ValueError("schema_physical_types_inventory_overflow")
            return rows

        try:
            compiled_rows = read("SELECT sparql_to_sql_text(?)", (source,), limit=1)
            if (len(compiled_rows) != 1 or len(compiled_rows[0]) != 1
                    or not isinstance(compiled_rows[0][0], str)):
                raise ValueError("schema_physical_types_response_invalid")
            profiles = read(
                f'SELECT DISTINCT TOP {row_limit + 1} '
                'rdf_box_type(q."object"), rdf_box_lang(q."object"), '
                'CASE WHEN is_rdf_box(q."object") THEN \'\' '
                'ELSE DB.DBA.RDF_DATATYPE_OF_OBJ(q."object") END '
                'FROM (' + compiled_rows[0][0] + ') AS q')
            datatypes = set()
            for row in profiles:
                if (len(row) != 3 or type(row[0]) is not int or type(row[1]) is not int
                        or not isinstance(row[2], str)):
                    raise ValueError("schema_physical_types_response_invalid")
            for row in sorted(set(profiles)):
                box_type, box_lang, native_type = row
                if native_type:
                    datatypes.add(native_type)
                    continue
                # The payload is a constant, never a KB instance value. A
                # point is also accepted by the geometry datatype's strict
                # constructor; datatype/language depend only on the metadata.
                # Do not hardcode Virtuoso's internal datatype/language IDs.
                resolved = read(
                    'SELECT DB.DBA.RDF_DATATYPE_OF_OBJ(v), DB.DBA.RDF_LANGUAGE_OF_OBJ(v) '
                    'FROM (SELECT rdf_box(st_point(0,0),?,?,0,1) AS v) AS metadata',
                    (box_type, box_lang), limit=1)
                if (len(resolved) != 1 or len(resolved[0]) != 2
                        or not isinstance(resolved[0][1], str)
                        or (not resolved[0][1] and not isinstance(resolved[0][0], str))):
                    raise ValueError("schema_physical_types_response_invalid")
                datatype, language = resolved[0]
                datatypes.add("http://www.w3.org/1999/02/22-rdf-syntax-ns#langString"
                              if language else datatype)
            return sorted(datatypes), hashlib.sha256(
                json.dumps(statements, sort_keys=True).encode("utf-8")).hexdigest()
        finally:
            cursor.close()

    @profile_operation("metadata.inventory_prefetch")
    def _prefetch_predicate_inventory(self, node_ids: List[str], cache: Dict) -> None:
        """Prefetch complete predicate sets only, never node values or types.

        A bounded VALUES query serves both legacy predicate getters. Partial,
        malformed or capped results cannot populate the cache. The original
        per-node getters remain the fallback, including their original LIMIT.
        """
        try:
            ids = list(dict.fromkeys(str(node) for node in node_ids))
            terms = {node: self._fb_resource_term("ns:" + node) for node in ids
                     if self._fb_id(node) == node}
            if len(terms) != len(ids) or not ids:
                return
            row_limit = int(getattr(self, "_schema_inventory_row_limit", DEFAULT_SCHEMA_INVENTORY_ROW_LIMIT))
            if row_limit <= 0:
                return
            values = "VALUES ?node { " + " ".join(terms.values()) + " } "
            branches = [
                '{ SELECT ?node ?p ("' + kind + '" AS ?kind) WHERE { '
                + values + self._predicate_inventory_pattern("?node", kind) + " } }"
                for kind in ("relation", "field")
            ]
            query = (PREFIX + "SELECT DISTINCT ?node ?p ?kind WHERE { "
                     + " UNION ".join(branches) + f" }} LIMIT {row_limit + 1}")
            profile_count("metadata.inventory_prefetch_queries")
            rows = self._sparql_rows(query) or []
            profile_count("metadata.inventory_prefetch_rows", len(rows))
            if len(rows) > row_limit:
                profile_count("metadata.inventory_prefetch_overflow")
                return
            predicates = {(node, kind): set() for node in ids for kind in ("relation", "field")}
            for row in rows:
                if len(row) != 3:
                    return
                node, predicate, kind = _strip_ns(row[0]), _strip_ns(row[1]), str(row[2])
                if (node, kind) not in predicates or not predicate:
                    return
                predicates[(node, kind)].add(predicate)
            # Do not replace the old unspecified subset at its per-kind cap.
            # Successful complete smaller inventories are order-independent.
            for key, found in predicates.items():
                if len(found) < self._list_pred_limit:
                    cache[key] = tuple(sorted(found))
        except Exception:
            profile_count("metadata.inventory_prefetch_failed")
            # This is an optimization, never an authority or a new failure.
            # A failed prefetch must leave ordinary per-node reads available.
            return

    @contextmanager
    def metadata_read_scope(self, node_ids: List[str], *, hydrate_limit: Optional[int] = None):
        """Yield the original node order with just-in-time bounded prefetch.

        Cache lifetime is this consumption scope, capacity is one configured
        inventory batch/row budget. No process-wide stale or unbounded cache.
        Non-hydrated result IDs still pass through unchanged and cause no IO.
        """
        previous = getattr(self, "_metadata_predicate_cache", None)
        cache: Dict = {}
        self._metadata_predicate_cache = cache
        batch_size = max(1, int(getattr(self, "_schema_inventory_batch_size", DEFAULT_SCHEMA_INVENTORY_BATCH_SIZE)))
        count = len(node_ids) if hydrate_limit is None else min(len(node_ids), max(0, int(hydrate_limit)))

        def ordered_nodes():
            for offset in range(0, len(node_ids), batch_size):
                cache.clear()
                candidates = node_ids[offset:min(offset + batch_size, count)] if offset < count else []
                if candidates:
                    self._prefetch_predicate_inventory(candidates, cache)
                    self._prefetch_preferred_names(candidates, cache)
                yield from node_ids[offset:offset + batch_size]

        try:
            yield ordered_nodes()
        finally:
            self._metadata_predicate_cache = previous

    @profile_operation("metadata.preferred_name_prefetch")
    def _prefetch_preferred_names(self, node_ids: List[str], cache: Dict) -> None:
        """Batch the existing exact-English, lexicographically first rule.

        MIN(STR(name)) is the same value as ORDER BY STR(name) LIMIT 1.
        Type selection and unsorted node-triple/value reads are untouched.
        """
        try:
            existing = getattr(self, "_preferred_english_name_cache", {})
            ids = list(dict.fromkeys(str(node) for node in node_ids if str(node) not in existing))
            terms = {node: self._fb_resource_term("ns:" + node) for node in ids
                     if self._fb_id(node) == node}
            if not ids or len(terms) != len(ids):
                return
            query = (PREFIX + "SELECT ?node (MIN(STR(?o)) AS ?name) WHERE { VALUES ?node { "
                     + " ".join(terms.values())
                     + ' } ?node fb:type.object.name ?o . FILTER(lang(?o) = "en") '
                     + f"}} GROUP BY ?node LIMIT {len(ids) + 1}")
            profile_count("metadata.preferred_name_prefetch_queries")
            rows = self._sparql_rows(query) or []
            if len(rows) > len(ids):
                return
            names = {}
            for row in rows:
                if len(row) != 2 or row[1] is None:
                    return
                node = _strip_ns(row[0])
                if node not in terms or node in names:
                    return
                names[node] = str(row[1]).strip()
            cache.update({(node, "preferred_name"): names.get(node, "") for node in ids})
        except Exception:
            profile_count("metadata.preferred_name_prefetch_failed")

    def list_forward_relations(self, node_id: str) -> List[str]:
        """Return relation ids that can be followed forward from ``node_id``.

        Freebase reverse properties are not consistently materialized in both
        directions.  An incoming physical ``p`` edge therefore also exposes
        its declared inverse as a forward-executable relation.  Keep this
        direction-aware inventory separate from ``list_relations_with_counts``
        because the latter intentionally includes physical predicates from
        both directions for prompt browsing.
        """
        mid = str(node_id or "").strip()
        if mid.startswith("ns:") or mid.startswith("fb:"):
            mid = mid[3:]
        if not mid:
            return []

        cache = getattr(self, "_forward_rel_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._forward_rel_cache = cache
        cached = cache.get(mid)
        if isinstance(cached, (list, tuple, set)):
            return sorted({str(rel) for rel in cached if str(rel).strip()})

        relations: Set[str] = set(self.list_relations(mid))
        query = (
            PREFIX
            + f"SELECT DISTINCT ?p WHERE {{ ?s ?p fb:{mid} . FILTER(isIRI(?s)) }} "
            + f"LIMIT {self._list_pred_limit}"
        )
        try:
            incoming_rows = self._sparql_rows(query) or []
        except Exception:
            incoming_rows = []
        for row in incoming_rows:
            if not row:
                continue
            physical = _strip_ns(row[0])
            inverse = self.reverse_map.get(physical)
            if isinstance(inverse, str) and inverse:
                relations.add(inverse)
        result = sorted(relations)
        cache[mid] = result
        return result

    def list_relations_with_counts(self, node_id: str) -> Dict[str, int]:
        """
        Return mapping ``relation -> degree`` for a node.

        IMPORTANT: Do NOT rely on `_get_node_data()` sampling for completeness.
        This method is used to render the "Candidates: relations=[...]" prompt view,
        which drives offline evidence checks (hop_rel_not_visible).

        For Freebase we treat relations as *bidirectional* visibility:
        - outgoing: fb:<mid>  ?p ?x
        - incoming: ?x        ?p fb:<mid>
        Both sides are needed so ReverseHop relations become visible in prompt.
        """

        mid = str(node_id or "").strip()
        if mid.startswith("ns:"):
            mid = mid[3:]
        if mid.startswith(NS):
            mid = _strip_ns(mid)
        if not mid:
            return {}

        cache = getattr(self, "_rel_counts_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            setattr(self, "_rel_counts_cache", cache)
        cached = cache.get(mid)
        if isinstance(cached, dict):
            return cached

        limit = int(getattr(self, "_list_pred_limit", 2000) or 2000)

        def _parse_count(v: Any) -> int:
            if v is None:
                return 0
            if isinstance(v, bool):
                return int(v)
            if isinstance(v, int):
                return v
            try:
                return int(v)
            except Exception:
                pass
            s = str(v)
            # Virtuoso may return typed literals like "14"^^<...>
            s = s.split("^^", 1)[0].strip().strip('"')
            m = re.search(r"\d+", s)
            if not m:
                return 0
            try:
                return int(m.group(0))
            except Exception:
                return 0

        counts: Dict[str, int] = {}
        query = (
            PREFIX
            + "SELECT ?p (COUNT(?x) AS ?c) WHERE { "
            + f"{{ fb:{mid} ?p ?x . FILTER(isIRI(?x)) }} "
            + "UNION "
            + f"{{ ?x ?p fb:{mid} . FILTER(isIRI(?x)) }} "
            + f"}} GROUP BY ?p LIMIT {limit}"
        )
        try:
            rows = self._sparql_rows(query) or []
        except Exception:
            rows = []
        for row in rows:
            if not row or len(row) < 2:
                continue
            p, c = row[0], row[1]
            rel = _strip_ns(p)
            if rel == "type.object.type":
                continue
            degree = _parse_count(c)
            counts[rel] = counts.get(rel, 0) + degree

        # Keep the main aggregation Virtuoso-compatible and collect only the
        # direction information needed for inverse aliases in a second query.
        incoming_query = (
            PREFIX
            + "SELECT ?p (COUNT(?x) AS ?c) WHERE { "
            + f"?x ?p fb:{mid} . FILTER(isIRI(?x)) "
            + f"}} GROUP BY ?p LIMIT {limit}"
        )
        try:
            incoming_rows = self._sparql_rows(incoming_query) or []
        except Exception:
            incoming_rows = []
        for row in incoming_rows:
            if not row or len(row) < 2:
                continue
            rel = _strip_ns(row[0])
            degree = _parse_count(row[1])
            if rel != "type.object.type":
                inverse = self.reverse_map.get(rel)
                if isinstance(inverse, str) and inverse:
                    counts[inverse] = counts.get(inverse, 0) + degree

        # Fallback for engines that fail GROUP BY / COUNT:
        # keep visibility correct even if counts are approximate.
        if not counts:
            rels: Set[str] = set()
            try:
                rels.update(self.list_relations(mid))
            except Exception:
                pass
            try:
                q_in = (
                    PREFIX
                    + f"SELECT DISTINCT ?p WHERE {{ ?s ?p fb:{mid} . FILTER(isIRI(?s)) }} "
                    + f"LIMIT {limit}"
                )
                rows_in = self._sparql_rows(q_in) or []
                for row in rows_in:
                    if not row:
                        continue
                    rel = _strip_ns(row[0])
                    rels.add(rel)
                    inverse = self.reverse_map.get(rel)
                    if isinstance(inverse, str) and inverse:
                        rels.add(inverse)
            except Exception:
                pass
            rels.discard("type.object.type")
            counts = {r: 1 for r in rels if r}

        cache[mid] = counts
        try:
            self.rel_types = sorted(set(getattr(self, "rel_types", []) + list(counts.keys())))
        except Exception:
            pass
        return counts

    def list_features(self, node_id: str) -> List[str]:
        return self._list_predicates(node_id, "field")

    def get_feature(self, node_id: str, feat: str):
        t0 = time.perf_counter()
        nid = str(node_id)
        info = self._get_node_data(nid) or {}
        feats = (info.get("features") or {})
        if feat not in feats:
            self._ensure_feature(nid, feat)
            feats = (self._node_cache.get(nid, {}) or {}).get("features", {}) or {}
        value = feats.get(feat)
        self._profile_emit(
            "graph.get_feature",
            node_id=nid,
            attr=str(feat),
            hit=bool(feat in feats),
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return value

    def _inverse_relation(self, relation: Any) -> Optional[str]:
        reverse_map = getattr(self, "reverse_map", {}) or {}
        inverse = reverse_map.get(str(relation or ""))
        if isinstance(inverse, str) and inverse and inverse != relation:
            return inverse
        return None

    def _logical_hop_pattern(
        self,
        source: str,
        target: str,
        relation: str,
        *,
        reverse: bool,
        strict_direction: bool = False,
    ) -> str:
        """Render a logical edge with its declared physical inverse fallback."""
        primary = (
            f"{target} fb:{relation} {source} ."
            if reverse
            else f"{source} fb:{relation} {target} ."
        )
        inverse = None if strict_direction else self._inverse_relation(relation)
        if not inverse:
            return primary
        alternate = (
            f"{source} fb:{inverse} {target} ."
            if reverse
            else f"{target} fb:{inverse} {source} ."
        )
        return f"{{ {primary} }} UNION {{ {alternate} }}"

    def hop_k(
        self,
        ids: List[str],
        rel: str,
        k: int = 1,
        reverse: bool = False,
        *,
        strict_direction: bool = False,
    ) -> Set[str]:
        """兼容早期 API 的纯节点 hop（role 边在开关允许时“穿透”到非中介节点）。"""
        t0 = time.perf_counter()
        cur: Set[str] = set(map(str, ids))
        rel = str(rel)
        for _ in range(int(k)):
            if not cur:
                break
            vals = " ".join(f"fb:{nid}" for nid in cur)
            source_var = "?o" if reverse else "?s"
            target_var = "?src" if reverse else "?tgt"
            pattern = self._logical_hop_pattern(
                source_var,
                target_var,
                rel,
                reverse=bool(reverse),
                strict_direction=bool(strict_direction),
            )
            query = (
                PREFIX
                + f"SELECT DISTINCT {target_var} WHERE {{ VALUES {source_var} {{ {vals} }} . {pattern} }} "
                + f"LIMIT {self._hop_limit}"
            )
            try:
                rows = self._sparql_rows(query)
            except Exception:
                rows = []
            nxt = {_strip_ns(r[0]) for r in rows}

            # 角色边“穿透”受开关与上限控制（默认关闭）
            if self._role_penetration and rel in self.roles and nxt:
                expanded: Set[str] = set()
                for mid in nxt:
                    data = self._get_node_data(mid) or {}
                    nbrs = (data.get("neighbors") or {})
                    for rname, lst in nbrs.items():
                        if rname == rel:
                            continue
                        for x in (lst or []):
                            if len(expanded) >= self._role_penetration_max:
                                break
                            expanded.add(x)
                        if len(expanded) >= self._role_penetration_max:
                            break
                nxt = expanded
            cur = nxt
        self._profile_emit(
            "graph.hop",
            rel=rel,
            reverse=bool(reverse),
            strict_direction=bool(strict_direction),
            k=int(k),
            src_size=len(set(map(str, ids))),
            dest_size=len(cur),
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            hop_limit=int(getattr(self, "_hop_limit", 0)),
        )
        return cur

    def hop_k_strict(self, ids: List[str], rel: str, k: int = 1, reverse: bool = False) -> Set[str]:
        """Execute the physical predicate direction exactly, without inverse aliases."""
        return self.hop_k(ids, rel, k=k, reverse=reverse, strict_direction=True)

    # ---------- 最小原语（执行） ----------

    # 1) RETRIEVE
    def retrieve(self, mid: str) -> Set[str]:
        return {str(mid)}

    # 2) HOP / FOLLOW
    def follow(
        self,
        subjects: Iterable[str],
        predicate: str,
        direction: str = "fwd",
        return_records: Optional[bool] = None,
    ) -> Union[Set[str], List[Dict[str, Any]]]:
        """
        沿边跳转：
          - 非 role 边：返回节点集合
          - role 边：返回记录列表（src, mid, to, mid_features, to_features）
        direction: "fwd" 前向；"rev" 反向
        """
        subj_set: Set[str] = set(map(str, subjects))
        if not subj_set:
            return [] if (return_records or (predicate in self.roles and return_records is not False)) else set()

        pred = str(predicate)
        direction = (direction or "fwd").lower()
        reverse = direction == "rev"
        vals = " ".join(f"fb:{nid}" for nid in subj_set)

        # 首跳：拿到对端节点（可能是中介）
        source_var = "?o" if reverse else "?s"
        target_var = "?src" if reverse else "?tgt"
        pattern = self._logical_hop_pattern(
            source_var,
            target_var,
            pred,
            reverse=reverse,
        )
        query = PREFIX + f"SELECT DISTINCT {target_var} WHERE {{ VALUES {source_var} {{ {vals} }} . {pattern} }}"
        try:
            rows = self._sparql_rows(query)
        except Exception:
            rows = []
        first_hop: Set[str] = {_strip_ns(r[0]) for r in rows}

        # 非 role 边：直接返回节点集合
        inverse_pred = self._inverse_relation(pred)
        is_role = pred in self.roles or bool(inverse_pred and inverse_pred in self.roles)
        if (not is_role) and (return_records is not True):
            return set(first_hop)

        # role 边：展开记录（src-mid-to）
        recs: List[Dict[str, Any]] = []
        for s in subj_set:
            q2_pattern = self._logical_hop_pattern(
                f"fb:{s}",
                "?mid",
                pred,
                reverse=reverse,
            )
            q2 = PREFIX + f"SELECT DISTINCT ?mid WHERE {{ {q2_pattern} }}"
            try:
                rows2 = self._sparql_rows(q2)
            except Exception:
                rows2 = []
            mids = [_strip_ns(r[0]) for r in rows2 if _strip_ns(r[0]) in first_hop]

            for mid in mids:
                data = self._get_node_data(mid) or {}
                mid_feats = data.get("features") or {}
                nbrs = data.get("neighbors") or {}
                for rname, lst in (nbrs.items() if nbrs else []):
                    if rname in {pred, inverse_pred}:
                        continue
                    for to in (lst or []):
                        recs.append(
                            {
                                "src": s,
                                "mid": mid,
                                "to": to,
                                "pred": pred,
                                "edge": rname,
                                "mid_features": dict(mid_feats),
                                "to_features": None,
                            }
                        )
        return recs

    # 3) 类型/边存在过滤（保留）
    def filter_has_type(self, nodes: Iterable[str], type_id: str) -> Set[str]:
        cand = set(map(str, nodes))
        if not cand:
            return set()
        t = str(type_id)
        vals = " ".join(f"fb:{nid}" for nid in cand)
        q = (
            PREFIX
            + "SELECT DISTINCT ?s WHERE { "
            + f"VALUES ?s {{ {vals} }} "
            + f"?s fb:type.object.type fb:{t} "
            + "}"
        )
        try:
            rows = self._sparql_rows(q) or []
        except Exception:
            rows = []
        return {_strip_ns(r[0]) for r in rows}

    def filter_has_edge(
        self,
        items: Union[Iterable[str], List[Dict[str, Any]]],
        predicate: str,
        obj_mid: str,
        reverse: bool = False,
    ) -> Union[Set[str], List[Dict[str, Any]]]:
        pred = str(predicate or "").strip()
        target = str(obj_mid or "").strip()
        if target.startswith("ns:"):
            target = target[3:]
        if target.startswith(NS):
            target = _strip_ns(target)

        if not pred or not target:
            return [] if (isinstance(items, list) and items and isinstance(items[0], dict)) else set()

        def _normalize_mid(x: Any) -> str:
            s = str(x or "").strip()
            if s.startswith("ns:"):
                s = s[3:]
            if s.startswith(NS):
                s = _strip_ns(s)
            return s

        # Record-list branch: filter by "to"/"mid" IDs.
        if isinstance(items, list) and items and isinstance(items[0], dict):
            ids: List[str] = []
            picked: List[Tuple[str, Dict[str, Any]]] = []
            for rec in items:
                nid = rec.get("to") if rec.get("to") is not None else rec.get("mid")
                nid_norm = _normalize_mid(nid)
                if nid_norm:
                    ids.append(nid_norm)
                    picked.append((nid_norm, rec))
            if not ids:
                return []
            keep_ids = self.filter_has_edge(ids, pred, target, reverse=reverse)
            keep_set = set(map(str, keep_ids)) if not isinstance(keep_ids, list) else set()
            return [rec for nid, rec in picked if nid in keep_set]

        cand = {_normalize_mid(x) for x in items}
        cand.discard("")
        if not cand:
            return set()

        vals = " ".join(f"fb:{nid}" for nid in cand)
        if reverse:
            # keep nid if fb:target fb:pred fb:nid
            q = (
                PREFIX
                + f"SELECT DISTINCT ?o WHERE {{ fb:{target} fb:{pred} ?o . VALUES ?o {{ {vals} }} }}"
            )
        else:
            # keep nid if fb:nid fb:pred fb:target
            q = (
                PREFIX
                + f"SELECT DISTINCT ?s WHERE {{ VALUES ?s {{ {vals} }} . ?s fb:{pred} fb:{target} }}"
            )
        try:
            rows = self._sparql_rows(q) or []
        except Exception:
            rows = []
        return {_strip_ns(r[0]) for r in rows if r and r[0]}

    # 3.5) Backend expression execution for complete set-level operations.
    # Existing member-list APIs remain the fallback path for legacy state.
    _BACKEND_EXPR_ID_ATTRS = _BACKEND_EXPR_ID_ATTRS
    _BACKEND_EXPR_OBJECT_FILTER_ATTRS = _BACKEND_EXPR_OBJECT_FILTER_ATTRS

    @staticmethod
    def _sparql_lit(value: Any) -> str:
        s = "" if value is None else str(value)
        s = s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
        return f'"{s}"'

    @staticmethod
    def _fb_id(value: Any) -> str:
        s = str(value or "").strip()
        if s.startswith("ns:"):
            s = s[3:]
        if s.startswith(NS):
            s = _strip_ns(s)
        return s

    @classmethod
    def _is_fb_id(cls, value: Any) -> bool:
        s = cls._fb_id(value)
        return bool(re.match(r"^[mg]\.[A-Za-z0-9_.$-]+$", s))

    @classmethod
    def _is_fb_resource(cls, value: Any, *, declared_reference: bool = False) -> bool:
        raw = str(value or "").strip()
        clean = cls._fb_id(raw)
        if cls._is_fb_id(clean):
            return True
        # An explicit reference type also supplies the resource namespace.
        # Untyped dotted names keep their ordinary name/literal semantics.
        explicitly_namespaced = declared_reference or raw.startswith("ns:") or raw.startswith(NS)
        return bool(
            explicitly_namespaced
            and re.fullmatch(r"[A-Za-z0-9_.$-]+", clean)
        )

    @classmethod
    def _fb_term(cls, value: Any) -> str:
        s = cls._fb_id(value)
        if not cls._is_fb_id(s):
            raise ValueError(f"invalid Freebase id: {value!r}")
        return cls._fb_resource_term(s)

    @classmethod
    def _fb_resource_term(cls, value: Any, *, full_iri: bool = False,
                          declared_reference: bool = False) -> str:
        s = cls._fb_id(value)
        if not cls._is_fb_resource(value, declared_reference=declared_reference):
            raise ValueError(f"invalid Freebase resource: {value!r}")
        # Freebase identifiers can contain dollar-encoded characters. They
        # are legal inside an IRI but not in SPARQL's unescaped PN_LOCAL.
        # Keep ordinary terms unchanged and serialize all other accepted IDs
        # as full IRIs; entity, relation and schema callers share this owner.
        if not full_iri and re.fullmatch(r"[A-Za-z0-9_](?:[A-Za-z0-9_.-]*[A-Za-z0-9_-])?", s):
            return f"fb:{s}"
        return f"<{NS}{s}>"

    @classmethod
    def _rel_term(cls, rel: Any) -> str:
        s = str(rel or "").strip()
        if s.startswith("ns:"):
            s = s[3:]
        if not re.match(r"^[A-Za-z0-9_.$-]+$", s):
            raise ValueError(f"invalid Freebase relation: {rel!r}")
        return cls._fb_resource_term("ns:" + s)

    @staticmethod
    def _backend_expr_status_result(
        status: str,
        *,
        expr: Optional[Dict[str, Any]] = None,
        members: Optional[List[str]] = None,
        members_limited: bool = False,
        reason: Optional[str] = None,
        debug: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload = {
            "status": str(status or "").strip().lower() or "failed",
            "members": list(members or []),
            "members_limited": bool(members_limited),
            "backend_expr": expr,
            "size": len(members or []),
            "debug": dict(debug or {}),
        }
        if reason:
            payload["reason"] = str(reason)
            payload["debug"]["reason"] = str(reason)
        return payload

    @staticmethod
    def _backend_clean_attr(attr: Any) -> str:
        s = str(attr or "").strip()
        if s.startswith("ns:"):
            s = s[3:]
        if s.startswith("fb:"):
            s = s[3:]
        if s == "name":
            return "type.object.name"
        return s

    @classmethod
    def _backend_is_id_attr(cls, attr: Any) -> bool:
        return cls._backend_clean_attr(attr) in cls._BACKEND_EXPR_ID_ATTRS

    @classmethod
    def _backend_is_known_object_attr(cls, attr: Any) -> bool:
        return cls._backend_clean_attr(attr) in cls._BACKEND_EXPR_OBJECT_FILTER_ATTRS

    @staticmethod
    def _backend_attr_last(attr: Any) -> str:
        return str(attr or "").strip().lower().rsplit(".", 1)[-1]

    @classmethod
    def _backend_is_date_like_attr(cls, attr: Any) -> bool:
        last = cls._backend_attr_last(attr)
        if not last:
            return False
        parts = {p for p in re.split(r"[^a-z0-9]+", last) if p}
        date_tokens = {
            "date",
            "year",
            "from",
            "to",
            "start",
            "started",
            "end",
            "ended",
            "time",
            "founded",
            "formation",
            "formed",
            "introduced",
            "opened",
            "closed",
            "established",
            "dissolved",
            "released",
            "release",
            "publication",
            "published",
            "issued",
            "broadcast",
            "launched",
            "birth",
            "death",
        }
        if parts & date_tokens:
            return True
        return any(tok in last for tok in ("date", "year", "start", "end", "time"))

    @classmethod
    def _backend_is_numeric_like_attr(cls, attr: Any) -> bool:
        last = cls._backend_attr_last(attr)
        if not last:
            return False
        parts = {p for p in re.split(r"[^a-z0-9]+", last) if p}
        numeric_tokens = {
            "number",
            "count",
            "rank",
            "population",
            "area",
            "height",
            "weight",
            "age",
            "score",
            "rating",
            "amount",
            "order",
            "ordinal",
            "value",
            "size",
            "duration",
            "length",
            "runtime",
            "second",
            "seconds",
            "millisecond",
            "milliseconds",
            "minute",
            "minutes",
            "hour",
            "hours",
            "total",
            "capacity",
            "elevation",
            "latitude",
            "longitude",
            "emission",
            "emissions",
            "rate",
        }
        if parts & numeric_tokens:
            return True
        return any(tok in last for tok in ("area", "amount", "runtime", "emission", "rate"))

    @staticmethod
    def _backend_temporal_prefix(value: Any) -> Optional[str]:
        temporal = canonical_temporal(value)
        return temporal.lexical if temporal is not None else None

    @classmethod
    def _backend_temporal_interval_bounds(cls, value: Any) -> Optional[Tuple[str, str]]:
        """Return an xsd:dateTime half-open interval at the input precision.

        Virtuoso's string form is datatype-dependent: equivalent gYear,
        gYearMonth, and date values do not reliably share the same STR prefix.
        Positive CE values can instead be compared after an xsd:dateTime cast.
        Signed/BCE years stay on the lexical fallback because Python datetime
        and some Virtuoso builds do not support them consistently.
        """

        prefix = cls._backend_temporal_prefix(value)
        if not prefix or prefix.startswith(("-", "+")):
            return None

        def _format(bound: datetime) -> str:
            return bound.strftime("%Y-%m-%dT%H:%M:%SZ")

        try:
            if _YEAR_RE.fullmatch(prefix):
                year = int(prefix)
                if not 1 <= year <= 9998:
                    return None
                return (_format(datetime(year, 1, 1)), _format(datetime(year + 1, 1, 1)))

            month_match = _YEAR_MONTH_RE.fullmatch(prefix)
            if month_match:
                year, month = (int(part) for part in month_match.groups())
                if not 1 <= year <= 9999:
                    return None
                lower = datetime(year, month, 1)
                if month == 12:
                    if year == 9999:
                        return None
                    upper = datetime(year + 1, 1, 1)
                else:
                    upper = datetime(year, month + 1, 1)
                return (_format(lower), _format(upper))

            date_match = _DATE_RE.fullmatch(prefix)
            if date_match:
                year, month, day = (int(part) for part in date_match.groups())
                lower = datetime(year, month, day)
                return (_format(lower), _format(lower + timedelta(days=1)))

            datetime_match = _DATETIME_RE.fullmatch(prefix)
            if datetime_match:
                year, month, day, hour, minute, second = datetime_match.groups()
                lower = datetime(
                    int(year),
                    int(month),
                    int(day),
                    int(hour),
                    int(minute),
                    int(second or 0),
                )
                precision = timedelta(seconds=1) if second is not None else timedelta(minutes=1)
                return (_format(lower), _format(lower + precision))
        except (TypeError, ValueError, OverflowError):
            return None
        return None

    @staticmethod
    def _backend_numeric_regex(var: str) -> str:
        return f"REGEX(STR({var}), \"^-?[0-9][0-9,]*(\\\\.[0-9]+)?([eE][-+]?[0-9]+)?%?$\")"

    @staticmethod
    def _backend_numeric_expr(var: str) -> str:
        return f"xsd:double(REPLACE(REPLACE(STR({var}), \"%$\", \"\"), \",\", \"\"))"

    @staticmethod
    def _backend_numeric_eq_tolerance(value: Any, datatype: str = "type.float") -> float:
        if numeric_datatype_kind(datatype) in {"integer", "decimal"}:
            return 0.0
        return float(numeric_tolerance(value, datatype or "type.float"))

    @classmethod
    def _numeric_comparison_bounds(
        cls, op: str, value: Any, datatype: str = "type.float",
    ) -> Tuple[Tuple[str, Decimal], ...]:
        """One numeric comparison policy for native SQL and bounded execution."""

        numeric = parse_numeric_decimal(value)
        if numeric is None:
            raise _BackendExprUnsupported("numeric_comparison_value_unsupported")
        op = "==" if op == "=" else op
        if op not in {"==", "<", "<=", ">", ">="}:
            raise _BackendExprUnsupported("numeric_comparison_operator_unsupported")
        tolerance = Decimal(str(cls._backend_numeric_eq_tolerance(value, datatype)))
        # Preserve the previous comparison treatment of integral boundaries;
        # equality still tolerates RDF float storage noise on float fields.
        if op != "==" and re.fullmatch(r"[-+]?\d+", str(value).strip().replace(",", "")):
            tolerance = Decimal(0)
        if not tolerance:
            return (("=" if op == "==" else op, numeric),)
        with localcontext() as context:
            context.prec = max(40, len(numeric.as_tuple().digits) + abs(numeric.as_tuple().exponent) + 10)
            lower, upper = numeric - tolerance, numeric + tolerance
        if op == "==":
            return ((">=", lower), ("<=", upper))
        return ((op, upper if op in {"<=", ">"} else lower),)

    @classmethod
    def _backend_numeric_compare_expr(
        cls,
        var: str,
        op: str,
        value: Any,
        datatype: str = "type.float",
    ) -> str:
        comparisons = " && ".join(
            f"{var} {operator} {format(bound, 'f')}"
            for operator, bound in cls._numeric_comparison_bounds(op, value, datatype)
        )
        return f"isNumeric({var}) && {comparisons}"

    def _numeric_filter_datatype(self, attr: Any, value_type: Any = "") -> str:
        declared = str(value_type or self.property_expected_type(self._backend_clean_attr(attr)) or "").strip()
        return declared if is_literal_datatype(declared) and numeric_datatype_kind(declared) else ""

    def _backend_filter_value_kind(
        self,
        attr: Any,
        value: Any,
        value_type: Any = "",
    ) -> str:
        attr_clean = self._backend_clean_attr(attr)
        if attr_clean in self._BACKEND_EXPR_ID_ATTRS:
            return "id"
        if attr_clean == "overlap":
            return "overlap"
        if attr_clean == "type.object.name":
            return "literal"
        declared_range = str(
            value_type or self.property_expected_type(attr_clean) or ""
        ).strip()
        if declared_range:
            return "literal" if is_literal_datatype(declared_range) else "object"
        if attr_clean in self._BACKEND_EXPR_OBJECT_FILTER_ATTRS or self._is_fb_resource(value):
            return "object"
        # Some predicates are absent from the local public ontology snapshot.
        # Exact equality can still be evaluated without guessing: match either
        # an RDF literal or an object whose public English name is identical.
        return "object_or_literal"

    def _backend_order_datatype(
        self,
        attr: Any,
        value_type: Any = "",
    ) -> Tuple[str, str]:
        declared = str(value_type or "").strip()
        if declared:
            return declared, "public_action"
        expected = str(self.property_expected_type(str(attr or "")) or "").strip()
        if expected:
            return expected, "public_property_range"
        return "", ""

    def _backend_order_kind(self, attr: Any, value_type: Any = "") -> str:
        s = str(attr or "").strip().lower()
        if not s:
            raise _BackendExprUnsupported("orderby_missing_attr")
        declared, _datatype_source = self._backend_order_datatype(attr, value_type)
        declared = declared.lower()
        if any(token in declared for token in ("datetime", "date", "gyear", "time")):
            return "date"
        if any(
            token in declared
            for token in ("float", "double", "decimal", "integer", "int", "number", "numeric")
        ):
            return "numeric"
        if any(token in declared for token in ("string", "text", "langstring")):
            return "string"
        last = s.rsplit(".", 1)[-1]
        if s in {"name", "type.object.name", "fb:type.object.name"} or last in {"name", "title", "label"}:
            return "string"
        if FBGraphFuncs._backend_is_numeric_like_attr(s):
            return "numeric"
        if FBGraphFuncs._backend_is_date_like_attr(s):
            return "date"
        raise _BackendExprUnsupported("orderby_attr_type_unknown")

    def _backend_overlap_where(
        self, expr: Dict[str, Any], var: str, ctx: _BackendExprCompileContext,
        *, include_missing: bool,
    ) -> str:
        """Compile fixed and related intervals without reading their values.

        Both reference endpoints bind to the same reference node inside one
        correlated EXISTS. Independent reference records are alternatives, not
        a min/max envelope, and do not multiply the output candidates.
        """
        value = expr.get("value")
        if not isinstance(value, (list, tuple)) or len(value) != 4:
            raise _BackendExprUnsupported("overlap_value_invalid")
        start_pred, end_pred, lo, hi = value
        # Validate schema terms even for a provably empty reference scope.
        start_rel = self._rel_term(self._backend_clean_attr(start_pred))
        end_rel = self._rel_term(self._backend_clean_attr(end_pred))
        overlap_ops = expr.get("overlap_ops")
        if not (isinstance(overlap_ops, (list, tuple)) and len(overlap_ops) == 2):
            overlap_ops = ("<=", ">=")
        start_op = str(overlap_ops[0] or "<=").strip()
        end_op = str(overlap_ops[1] or ">=").strip()
        if start_op not in {"<", "<="} or end_op not in {">", ">="}:
            raise _BackendExprUnsupported("overlap_comparison_ops_invalid")

        dynamic = expr.get("dynamic_bounds")
        is_reference = lo == "reference_interval" or hi == "reference_interval"
        if dynamic is not None or is_reference or expr.get("reference_expr") is not None:
            if not isinstance(dynamic, dict) or lo != "reference_interval" or hi != "reference_interval":
                raise _BackendExprUnsupported("overlap_reference_bounds_invalid")
            if not (dynamic.get("anchor_id") or dynamic.get("reference_set")):
                raise _BackendExprUnsupported("overlap_reference_source_missing")
            reference_start = self._rel_term(self._backend_clean_attr(dynamic.get("start_attr")))
            reference_end = self._rel_term(self._backend_clean_attr(dynamic.get("end_attr")))
            reference_expr = expr.get("reference_expr")
            if not isinstance(reference_expr, dict):
                raise _BackendExprUnsupported("overlap_reference_expr_missing")
            if reference_expr.get("op") == "ids" and reference_expr.get("members_limited"):
                raise _BackendExprUnsupported("overlap_reference_candidates_incomplete")
            if reference_expr.get("op") == "ids" and reference_expr.get("ids") == []:
                return "FILTER(1 = 0)"
        else:
            reference_expr = None

        start_var, end_var = ctx.var("start"), ctx.var("end")

        def binding(subject: str, relation: str, target: str) -> str:
            triple = f"{subject} {relation} {target} ."
            return f"OPTIONAL {{ {triple} }}" if include_missing else triple

        parts = [binding(var, start_rel, start_var), binding(var, end_rel, end_var)]
        if reference_expr is not None:
            reference_var = ctx.var("reference")
            reference_start_var, reference_end_var = ctx.var("reference_start"), ctx.var("reference_end")
            reference_where = self._backend_expr_where(reference_expr, reference_var, ctx)
            reference_parts = [
                f"{{ {reference_where} }}",
                binding(reference_var, reference_start, reference_start_var),
                binding(reference_var, reference_end, reference_end_var),
            ]
            upper, lower = f"STR({reference_end_var})", f"STR({reference_start_var})"
        else:
            upper, lower = self._sparql_lit(hi), self._sparql_lit(lo)

        start_comparison = f"STR({start_var}) {start_op} {upper}"
        end_comparison = f"STR({end_var}) {end_op} {lower}"
        if include_missing:
            start_missing = f"!BOUND({start_var}) || "
            end_missing = f"!BOUND({end_var}) || "
            if reference_expr is not None:
                start_missing += f"!BOUND({reference_end_var}) || "
                end_missing += f"!BOUND({reference_start_var}) || "
            start_comparison = f"({start_missing}{start_comparison})"
            end_comparison = f"({end_missing}{end_comparison})"
        predicate = f"FILTER({start_comparison} && {end_comparison})"
        if reference_expr is not None:
            reference_parts.append(predicate)
            parts.append("FILTER EXISTS { " + " ".join(reference_parts) + " }")
        else:
            parts.append(predicate)
        return " ".join(parts)

    def _backend_expr_where(
        self,
        expr: Dict[str, Any],
        var: str = "?x",
        ctx: Optional[_BackendExprCompileContext] = None,
    ) -> str:
        if ctx is None:
            ctx = _BackendExprCompileContext()
        if not isinstance(expr, dict):
            raise ValueError("backend_expr must be a dict")
        for binding in expr.get("_capture_bindings", ()):
            ctx.binding_variables[binding] = var
            ctx.retained_variables.append(var)
        op = str(expr.get("op") or "").strip().lower()
        if op == "retrieval_ref":
            ctx.retrieval_scope_count += 1
            return self._retrieval_membership().pattern(
                expr, var, ctx.var("retrieval_member"), metadata_only=ctx.metadata_only,
            )
        if "_field_cast_members" in expr:
            # This resolution is local to a query, never published as a child
            # set or substituted for the source binding tree.
            source = self._backend_expr_where(expr["input"], var, ctx)
            selected = self._backend_expr_where({"op": "ids", "ids": expr["_field_cast_members"]}, var, ctx)
            return f"{{ {source} }} {selected}"
        if op == "filter" and expr.get("field_cast"):
            self._validate_field_cast(expr)
            if not ctx.validate_only:
                raise _BackendExprUnsupported("field_cast_requires_bounded_execution")
            return self._backend_expr_where(expr["input"], var, ctx)
        if op in {"binding_compare", "binding_project"}:
            marked = dict(expr["input"])
            tokens = []
            retained_offset = len(ctx.retained_variables)
            for key in (("left_path", "right_path") if op == "binding_compare" else ("binding_path",)):
                target = marked
                for component in expr[key]:
                    # Copy the selected occurrence, not just the graph: a
                    # shared Python subtree can represent two distinct query
                    # variables (e.g. the same ClassSet used on both sides).
                    child = target[component]
                    target[component] = (dict(child) if isinstance(child, dict)
                                         else list(child) if isinstance(child, (list, tuple))
                                         else copy.deepcopy(child))
                    target = target[component]
                token = ctx.var("binding_key")
                tokens.append(token)
                target["_capture_bindings"] = [*target.get("_capture_bindings", ()), token]
            source_var = var if op == "binding_compare" else ctx.var("projection_source")
            ctx.binding_capture_active += 1
            try:
                where = self._backend_expr_where(marked, source_var, ctx)
            finally:
                ctx.binding_capture_active -= 1
            if op == "binding_project":
                selected = ctx.binding_variables[tokens[0]]
                columns = " ".join(dict.fromkeys(ctx.retained_variables[retained_offset:]))
                return f"{{ SELECT ({selected} AS {var}) {columns} WHERE {{ {where} }} }}"
            left, right = (ctx.binding_variables[token] for token in tokens)
            operator = expr["comparison"]
            if operator not in {"=", "!="}:
                raise _BackendExprUnsupported("binding_comparison_operator_invalid")
            return f"{{ {where} }} FILTER({left} {operator} {right})"
        if op in {"ids", "retrieve"}:
            if expr.get("members_limited"):
                raise _BackendExprUnsupported("backend_ids_candidates_incomplete")
            ids = expr.get("ids")
            if ids is None and expr.get("anchor_id"):
                ids = [expr.get("anchor_id")]
            if isinstance(ids, (list, tuple, set)) and not ids:
                # An explicit complete empty collection is a denotation, not
                # missing execution input. Numeric equality is portable to
                # engines whose optimizer mishandles a bare FILTER(false).
                return "FILTER(1 = 0)"
            if not isinstance(ids, (list, tuple, set)):
                ids = [ids]
            terms = [self._fb_term(x) for x in ids if self._is_fb_id(x)]
            if not terms:
                raise ValueError("backend ids expression has no ids")
            return f"VALUES {var} {{ {' '.join(terms)} }} ."

        if op == "class":
            type_id = str(expr.get("type") or "").strip()
            if type_id.startswith("ns:"):
                type_id = type_id[3:]
            if type_id.startswith("fb:"):
                type_id = type_id[3:]
            if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z0-9_.$-]+$", type_id):
                raise _BackendExprUnsupported("class_type_invalid")
            return f"{var} fb:type.object.type {self._rel_term(type_id)} ."

        if op == "hop":
            rel = self._rel_term(expr.get("rel"))
            reverse = bool(expr.get("reverse", False))
            try:
                k = max(1, int(expr.get("k") or 1))
            except Exception:
                k = 1
            src_expr = expr.get("src_expr")
            src_ids = expr.get("src_ids") or expr.get("ids") or []
            private_source = False
            if src_expr:
                src_var = ctx.var("hop")
                retained_offset = len(ctx.retained_variables)
                retrieval_offset = ctx.retrieval_scope_count
                src_where = self._backend_expr_where(src_expr, src_var, ctx)
                private_source = ctx.retrieval_scope_count != retrieval_offset
                # A source expression may itself contain UNION. Keep it as one
                # graph pattern so the following hop constrains every branch.
                if str(src_expr.get("op") or "").strip().lower() == "hop":
                    # Hop consumes a set of source IDs, not the multiplicity
                    # of paths that reached each source. A distinct subquery
                    # prevents shared intermediate nodes from multiplying the
                    # next join. It has no LIMIT: the complete source set and
                    # any nested TopK remain intact, as does outer ordering.
                    # Only explicit same-path comparisons retain witness
                    # columns. Ordinary Hop still projects the identical ID
                    # set; dropping these extra columns would lose correlation.
                    columns = " ".join(dict.fromkeys([src_var, *ctx.retained_variables[retained_offset:]]))
                    parts = [f"{{ SELECT DISTINCT {columns} WHERE {{ {src_where} }} }}"]
                else:
                    parts = [f"{{ {src_where} }}"]
            else:
                if not isinstance(src_ids, (list, tuple, set)):
                    src_ids = [src_ids]
                terms = [self._fb_term(x) for x in src_ids if self._is_fb_id(x)]
                if not terms:
                    raise ValueError("backend hop expression has no sources")
                src_var = ctx.var("hop")
                parts = [f"VALUES {src_var} {{ {' '.join(terms)} }} ."]
            cur_var = src_var
            if private_source:
                # Dynamic public IRIs from the SQL membership map can produce
                # a false-empty RDF object join in Virtuoso. Convert only at
                # this join boundary: source algebra/captured bindings keep
                # public IRIs, and the native ID is never projected or ranked.
                cur_var = ctx.var("hop_id")
                parts.append(f"BIND(bif:iri_to_id(STR({src_var}), 0) AS {cur_var})")
            for i in range(k):
                next_var = var if i == k - 1 else ctx.var("hop")
                relation_id = self._backend_clean_attr(expr.get("rel"))
                inverse_id = (
                    None
                    if bool(expr.get("strict_direction", False))
                    else self._inverse_relation(relation_id)
                )
                if reverse:
                    primary = f"{next_var} {rel} {cur_var} ."
                    alternate = (
                        f"{cur_var} {self._rel_term(inverse_id)} {next_var} ."
                        if inverse_id
                        else ""
                    )
                else:
                    primary = f"{cur_var} {rel} {next_var} ."
                    alternate = (
                        f"{next_var} {self._rel_term(inverse_id)} {cur_var} ."
                        if inverse_id
                        else ""
                    )
                parts.append(
                    # The outer group is required when this hop is embedded in
                    # an intersection or anti-join. Without it, later patterns
                    # bind only to the final UNION branch in SPARQL.
                    f"{{ {{ {primary} }} UNION {{ {alternate} }} }}"
                    if alternate
                    else primary
                )
                cur_var = next_var
            return " ".join(parts)

        if op == "filter":
            input_expr = expr.get("input")
            attr = str(expr.get("attr") or "").strip()
            if not input_expr or not attr:
                raise ValueError("backend filter expression missing input/attr")
            where = [self._backend_expr_where(input_expr, var, ctx)]
            attr_clean = self._backend_clean_attr(attr)
            value = expr.get("value")
            value_type = str(expr.get("value_type") or "").strip().lower()
            missing_policy = str(expr.get("missing_policy") or "").strip().lower()
            if missing_policy not in {"", "exclude", "include"}:
                raise _BackendExprUnsupported("filter_missing_policy_invalid")
            # An unspecified overlap preserves the established open-interval
            # semantics. Scalar filters remain strict unless PlanIR explicitly
            # marks a null-safe OPTIONAL constraint as inclusive.
            include_missing = missing_policy == "include" or (
                attr_clean == "overlap" and not missing_policy
            )
            op_norm = str(expr.get("filter_op") or expr.get("cmp_op") or "==").strip()
            if attr_clean == "overlap":
                where.append(self._backend_overlap_where(expr, var, ctx, include_missing=include_missing))
                return " ".join(where)
            if expr.get("dynamic_bounds") is not None or expr.get("reference_expr") is not None:
                raise _BackendExprUnsupported("filter_dynamic_bounds_requires_overlap")
            value_kind = self._backend_filter_value_kind(
                attr_clean,
                value,
                value_type,
            )
            op_key = op_norm.lower()
            if op_key == "=":
                op_key = "=="
            if op_key == "<>":
                op_key = "!="
            if value_kind == "id":
                resolved = self._canonical_filter_value(attr_clean, value)
                if not self._is_fb_id(resolved):
                    raise _BackendExprUnsupported("id_filter_value_not_mid")
                if op_key == "==":
                    where.append(f"FILTER({var} = {self._fb_term(resolved)})")
                elif op_key == "!=":
                    where.append(f"FILTER({var} != {self._fb_term(resolved)})")
                else:
                    raise _BackendExprUnsupported("id_filter_op_unsupported")
                return " ".join(where)
            rel = self._rel_term(attr_clean)
            if value_kind == "object":
                obj_var = ctx.var("obj")
                obj_name_var = ctx.var("obj_name")
                if value_type == "entity_name":
                    from tot.protocol.identity import normalize_resource_name
                    value_label = normalize_resource_name(value)
                    if not value_label:
                        raise _BackendExprUnsupported("object_filter_value_missing")
                    # Match names of this edge's objects, not a globally chosen
                    # identity. DISTINCT at the set boundary removes aliases'
                    # duplicate witnesses; all homonymous objects still match.
                    name_pred = ctx.var("name_pred")
                    whitespace = self._sparql_lit("[ \\t\\r\\n]+")
                    trim = self._sparql_lit("^ | $")
                    normalized = f"LCASE(REPLACE(REPLACE(STR({obj_name_var}), {whitespace}, ' '), {trim}, ''))"
                    match = (
                        f"{var} {rel} {obj_var} . "
                        f"VALUES {name_pred} {{ fb:type.object.name fb:common.topic.alias }} "
                        f"{obj_var} {name_pred} {obj_name_var} . "
                        f"FILTER((LANG({obj_name_var}) = '' || LANGMATCHES(LANG({obj_name_var}), 'en')) "
                        f"&& {normalized} = {self._sparql_lit(value_label)})"
                    )
                    if op_key == "==":
                        where.append(match)
                    elif op_key == "!=":
                        where.append(f"FILTER NOT EXISTS {{ {match} }}")
                    else:
                        raise _BackendExprUnsupported("object_filter_op_unsupported")
                elif value_type == "entity_reference" or self._is_fb_resource(value):
                    term = self._fb_resource_term(value, declared_reference=value_type == "entity_reference")
                    if op_key == "==":
                        where.append(f"{var} {rel} {term} .")
                    elif op_key == "!=":
                        where.append(
                            f"FILTER NOT EXISTS {{ {var} {rel} "
                            f"{term} . }}"
                        )
                    else:
                        raise _BackendExprUnsupported("object_filter_op_unsupported")
                else:
                    value_label = str(value or "").strip()
                    if not value_label:
                        raise _BackendExprUnsupported("object_filter_value_missing")
                    label_filter = (
                        f"langMatches(lang({obj_name_var}), 'en') && "
                        f"LCASE(STR({obj_name_var})) = LCASE({self._sparql_lit(value_label)})"
                    )
                    if op_key == "==":
                        where.append(f"{var} {rel} {obj_var} .")
                        where.append(f"{obj_var} fb:type.object.name {obj_name_var} .")
                        where.append(f"FILTER({label_filter})")
                    elif op_key == "!=":
                        where.append(
                            f"FILTER NOT EXISTS {{ {var} {rel} {obj_var} . "
                            f"{obj_var} fb:type.object.name {obj_name_var} . "
                            f"FILTER({label_filter}) }}"
                        )
                    else:
                        raise _BackendExprUnsupported("object_filter_op_unsupported")
                return " ".join(where)
            val_var = ctx.var("val")
            val_lit = self._sparql_lit(value)
            temporal_prefix = self._backend_temporal_prefix(value)
            declared_type = value_type or self.property_expected_type(attr_clean) or ""
            declared_family = public_datatype_family(declared_type)
            # Schema types outrank spelling heuristics: an integer attendance
            # field contains "end", and an integer year is still a number.
            # Use the shared exact parser for dispatch as well as comparison,
            # including signed numerics such as +2; never float/regex-dispatch.
            value_num = parse_numeric_decimal(value)
            use_temporal = bool(
                temporal_prefix
                and (declared_family == "temporal" or (
                    not declared_type and (
                        self._backend_is_date_like_attr(attr_clean) or _has_explicit_temporal_syntax(value)
                    )
                ))
            )
            use_numeric = bool(
                declared_family == "numeric" or (
                    not declared_type and value_num is not None and not use_temporal
                )
            )
            def _literal_triple() -> None:
                if include_missing:
                    where.append(
                        f"OPTIONAL {{ {var} {rel} {val_var} . "
                        f"FILTER(isLiteral({val_var})) }}"
                    )
                else:
                    where.append(f"{var} {rel} {val_var} .")
                    where.append(f"FILTER(isLiteral({val_var}))")

            def _literal_filter(condition: str) -> None:
                if include_missing:
                    where.append(f"FILTER(!BOUND({val_var}) || ({condition}))")
                else:
                    where.append(f"FILTER({condition})")

            def _temporal_match_expr(v: str) -> str:
                from tot.protocol.literals import temporal_calendar_equality_expr, temporal_rdf_datatype

                if temporal_rdf_datatype(value_type):
                    return temporal_calendar_equality_expr(
                        v, str(value), datatype=value_type,
                        datatype_expr=self._literal_datatype_expr(v),
                    )
                # Equality is precision-aware lexical matching.  This works
                # across RDF gYear/gYearMonth/date/dateTime datatypes and also
                # preserves legal timezone suffixes such as 1989-08-04-08:00,
                # which Virtuoso cannot reliably cast to xsd:dateTime.
                return (
                    f"isLiteral({v}) && "
                    f"STRSTARTS(STR({v}), {self._sparql_lit(temporal_prefix)})"
                )

            def _temporal_compare_expr(v: str) -> str:
                if not temporal_prefix:
                    raise _BackendExprUnsupported("temporal_comparison_value_unsupported")
                return temporal_calendar_comparison_expr(
                    v,
                    op_key,
                    temporal_prefix,
                )

            def _numeric_match_expr(v: str) -> str:
                if value_num is None:
                    raise _BackendExprUnsupported("numeric_filter_value_unsupported")
                datatype = self._numeric_filter_datatype(attr_clean, value_type)
                if not datatype or str(expr.get("numeric_storage") or "typed") != "typed":
                    raise _BackendExprUnsupported("numeric_filter_requires_bounded_candidates")
                return self._backend_numeric_compare_expr(v, "==", value, datatype)

            def _numeric_compare_expr(v: str) -> str:
                if value_num is None:
                    raise _BackendExprUnsupported("numeric_comparison_value_unsupported")
                datatype = self._numeric_filter_datatype(attr_clean, value_type)
                if not datatype or str(expr.get("numeric_storage") or "typed") != "typed":
                    raise _BackendExprUnsupported("numeric_filter_requires_bounded_candidates")
                return self._backend_numeric_compare_expr(v, op_key, value, datatype)

            if op_key == "==":
                if value_kind == "object_or_literal" and not (
                    use_temporal or use_numeric
                ):
                    obj_var = ctx.var("obj")
                    obj_name_var = ctx.var("obj_name")
                    exact_literal = (
                        f"{var} {rel} {val_var} . "
                        f"FILTER(isLiteral({val_var}) && "
                        f"LCASE(STR({val_var})) = LCASE({val_lit}))"
                    )
                    exact_object = (
                        f"{var} {rel} {obj_var} . "
                        f"{obj_var} fb:type.object.name {obj_name_var} . "
                        f"FILTER(langMatches(lang({obj_name_var}), 'en') && "
                        f"LCASE(STR({obj_name_var})) = LCASE({val_lit}))"
                    )
                    where.append(
                        f"{{ {{ {exact_literal} }} UNION {{ {exact_object} }} }}"
                    )
                    return " ".join(where)
                _literal_triple()
                if use_temporal:
                    _literal_filter(_temporal_match_expr(val_var))
                elif use_numeric:
                    _literal_filter(_numeric_match_expr(val_var))
                elif attr_clean == "type.object.name":
                    _literal_filter(f"LCASE(STR({val_var})) = LCASE({val_lit})")
                else:
                    _literal_filter(f"STR({val_var}) = {val_lit}")
            elif op_key == "!=":
                if value_kind == "object_or_literal" and not (
                    use_temporal or use_numeric
                ):
                    obj_var = ctx.var("obj")
                    obj_name_var = ctx.var("obj_name")
                    where.append(
                        f"FILTER NOT EXISTS {{ {{ {var} {rel} {val_var} . "
                        f"FILTER(isLiteral({val_var}) && "
                        f"LCASE(STR({val_var})) = LCASE({val_lit})) }} UNION "
                        f"{{ {var} {rel} {obj_var} . "
                        f"{obj_var} fb:type.object.name {obj_name_var} . "
                        f"FILTER(langMatches(lang({obj_name_var}), 'en') && "
                        f"LCASE(STR({obj_name_var})) = LCASE({val_lit})) }} }}"
                    )
                    return " ".join(where)
                if use_temporal:
                    where.append(
                        f"FILTER NOT EXISTS {{ {var} {rel} {val_var} . "
                        f"FILTER({_temporal_match_expr(val_var)}) }}"
                    )
                elif use_numeric:
                    where.append(
                        f"FILTER NOT EXISTS {{ {var} {rel} {val_var} . "
                        f"FILTER({_numeric_match_expr(val_var)}) }}"
                    )
                elif attr_clean == "type.object.name":
                    where.append(
                        f"FILTER NOT EXISTS {{ {var} {rel} {val_var} . "
                        f"FILTER(isLiteral({val_var}) && LCASE(STR({val_var})) = LCASE({val_lit})) }}"
                    )
                else:
                    where.append(
                        f"FILTER NOT EXISTS {{ {var} {rel} {val_var} . "
                        f"FILTER(isLiteral({val_var}) && STR({val_var}) = {val_lit}) }}"
                    )
            elif op_key in {">", "<", ">=", "<="}:
                value_dt = _as_datetime(value)
                _literal_triple()
                if use_temporal:
                    _literal_filter(_temporal_compare_expr(val_var))
                elif use_numeric:
                    _literal_filter(_numeric_compare_expr(val_var))
                elif value_dt is not None:
                    _literal_filter(f"STR({val_var}) {op_key} {val_lit}")
                else:
                    raise _BackendExprUnsupported("literal_comparison_value_unsupported")
            elif op_key in {"contains", "icontains"}:
                where.append(f"{var} {rel} {val_var} .")
                where.append(f"FILTER(isLiteral({val_var}))")
                where.append(f"FILTER(CONTAINS(LCASE(STR({val_var})), LCASE({val_lit})))")
            elif op_key == "not_contains":
                where.append(
                    f"FILTER NOT EXISTS {{ {var} {rel} {val_var} . "
                    f"FILTER(isLiteral({val_var}) && CONTAINS(LCASE(STR({val_var})), LCASE({val_lit}))) }}"
                )
            else:
                raise _BackendExprUnsupported("literal_filter_op_unsupported")
            return " ".join(where)

        if op == "helper_relation_filter":
            owner_expr = expr.get("owner_input") or expr.get("input")
            if not isinstance(owner_expr, dict):
                output_expr = expr.get("output_expr")
                if isinstance(output_expr, dict):
                    return self._backend_expr_where(output_expr, var, ctx)
                raise ValueError("backend helper_relation_filter missing owner_input")
            relation = self._rel_term(expr.get("relation"))
            target = expr.get("value")
            if not self._is_fb_id(target):
                raise _BackendExprUnsupported("helper_relation_filter_value_not_mid")
            direction = str(expr.get("direction") or "fwd").strip().lower()
            where = [self._backend_expr_where(owner_expr, var, ctx)]
            if direction in {"", "fwd", "forward"}:
                where.append(f"{var} {relation} {self._fb_term(target)} .")
            elif direction in {"rev", "reverse", "backward"}:
                where.append(f"{self._fb_term(target)} {relation} {var} .")
            else:
                raise _BackendExprUnsupported("helper_relation_filter_direction_unsupported")
            return " ".join(where)

        if op in {"orderby", "sort"}:
            if expr.get("field_cast"):
                self._validate_field_cast(expr)
            input_expr = expr.get("input")
            if not input_expr:
                raise ValueError(f"backend {op} expression missing input")
            return self._backend_expr_where(input_expr, var, ctx)

        if op == "topk":
            def strip_captures(value):
                if isinstance(value, dict):
                    return {key: strip_captures(child) for key, child in value.items() if key != "_capture_bindings"}
                if isinstance(value, list):
                    return [strip_captures(child) for child in value]
                return value

            # TopK still selects exactly the old ranked IDs. When a later
            # action explicitly refers to a pre-ranking binding, join those
            # selected IDs back to their constrained witnesses. Never add
            # witness columns to GROUP BY or refill the TopK after filtering.
            clean = strip_captures(expr) if ctx.binding_capture_active else None
            if clean is not None and clean.get("input") != expr.get("input"):
                selected = self._backend_expr_where(clean, var, ctx)
                witnesses = self._backend_expr_where(expr["input"], var, ctx)
                return f"{{ {selected} }} {{ {witnesses} }}"
            retained_offset = len(ctx.retained_variables)
            try:
                return self._backend_ranked_ids_where(expr, var, ctx)
            finally:
                # This subquery exports only var. Internal comparison or
                # projection columns must not leak into a surrounding Hop.
                del ctx.retained_variables[retained_offset:]

        if op in {"union", "intersect", "diff"}:
            inputs = expr.get("inputs") or []
            if not isinstance(inputs, (list, tuple)) or not inputs:
                raise ValueError(f"backend {op} expression missing inputs")
            if op == "union":
                retrieval_offset = ctx.retrieval_scope_count
                branches = []
                for sub in inputs:
                    retained_offset = len(ctx.retained_variables)
                    where = self._backend_expr_where(sub, var, ctx)
                    columns = " ".join(dict.fromkeys([var, *ctx.retained_variables[retained_offset:]]))
                    branches.append((where, columns))
                if ctx.retrieval_scope_count != retrieval_offset:
                    # Isolate branch-local VALUES constants. Virtuoso can
                    # otherwise propagate a singleton across the SQL-backed
                    # membership branch and silently discard its other IDs.
                    return " UNION ".join(
                        f"{{ SELECT DISTINCT {columns} WHERE {{ {where} }} }}"
                        for where, columns in branches
                    )
                return " UNION ".join(f"{{ {where} }}" for where, _ in branches)
            first = self._backend_expr_where(inputs[0], var, ctx)
            if op == "intersect":
                rest = " ".join(f"{{ {self._backend_expr_where(sub, var, ctx)} }}" for sub in inputs[1:])
                return f"{first} {rest}"
            # Materialize each operand in an isolated one-column subquery and
            # tag its members before grouping.  This implements A - (B ∪ C)
            # without correlated NOT EXISTS/MINUS, both of which Virtuoso
            # mis-scopes for some combinations of VALUES and nested UNIONs.
            side_var = ctx.var("diff_side")
            branches = []
            for index, sub in enumerate(inputs):
                sub_where = first if index == 0 else self._backend_expr_where(sub, var, ctx)
                side = 1 if index == 0 else 2
                branches.append(
                    f"{{ {{ SELECT DISTINCT {var} WHERE {{ {sub_where} }} }} "
                    f"BIND({side} AS {side_var}) }}"
                )
            tagged_union = " UNION ".join(branches)
            return (
                f"{{ SELECT {var} WHERE {{ {tagged_union} }} "
                f"GROUP BY {var} "
                f"HAVING (MIN({side_var}) = 1 && MAX({side_var}) = 1) }}"
            )

        raise _BackendExprUnsupported(f"unsupported_backend_expr_op:{op}")

    def _backend_ranked_ids_where(self, expr, var, ctx):
        """The unchanged one-column TopK compiler, isolated from witness scope."""
        input_expr = expr.get("input")
        if not isinstance(input_expr, dict):
            raise ValueError("backend topk expression missing input")
        try:
            k = int(expr.get("k") or 0)
        except Exception as exc:
            raise _BackendExprUnsupported("topk_invalid_k") from exc
        if k < 0:
            raise _BackendExprUnsupported("topk_invalid_k")
        if k == 0:
            return "FILTER(false)"
        include_ties = bool(expr.get("include_ties", False))
        order_expr = self._backend_find_order_expr(input_expr if include_ties else expr)
        if order_expr and order_expr.get("field_cast"):
            self._validate_field_cast(order_expr)
            if not ctx.validate_only:
                raise _BackendExprUnsupported("field_cast_requires_bounded_execution")
            return self._backend_expr_where(order_expr["input"], var, ctx)
        if include_ties:
            if k != 1:
                raise _BackendExprUnsupported("topk_include_ties_requires_k_1")
            if not order_expr:
                raise _BackendExprUnsupported("topk_include_ties_requires_orderby")
            ordered_input = order_expr.get("input")
            if not isinstance(ordered_input, dict):
                raise _BackendExprUnsupported("orderby_missing_input")
            return self._backend_tied_extreme_where(ordered_input, order_expr, var, ctx)
        if order_expr:
            ordered_input = order_expr.get("input")
            if not isinstance(ordered_input, dict):
                raise _BackendExprUnsupported("orderby_missing_input")
            where = self._backend_expr_where(ordered_input, var, ctx)
            order_extra, encoded_order = self._backend_order_query_parts(order_expr, ctx, var=var, input_where=where)
            select_aggs, order_clause = encoded_order.split("|", 1)
            return (f"{{ SELECT {var} {select_aggs} WHERE {{ {order_extra} }} "
                    f"GROUP BY {var} {order_clause} ASC(STR({var})) LIMIT {k} }}")
        where = self._backend_expr_where(input_expr, var, ctx)
        return (f"{{ SELECT DISTINCT {var} WHERE {{ {where} }} "
                f"ORDER BY ASC(STR({var})) LIMIT {k} }}")

    @staticmethod
    def _backend_find_order_expr(expr: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not isinstance(expr, dict):
            return None
        op = str(expr.get("op") or "").strip().lower()
        if op in {"orderby", "sort"}:
            return expr
        if op == "topk":
            if bool(expr.get("include_ties", False)):
                return None
            return FBGraphFuncs._backend_find_order_expr(expr.get("input") or {})
        return None

    @staticmethod
    def _backend_top_limit(expr: Dict[str, Any]) -> Optional[int]:
        if not isinstance(expr, dict):
            return None
        op = str(expr.get("op") or "").strip().lower()
        if op == "topk":
            if bool(expr.get("include_ties", False)):
                return None
            try:
                return max(0, int(expr.get("k") or 0))
            except Exception:
                return None
        return None

    _backend_expr_type_id = staticmethod(freebase_type_id)

    def _backend_expr_output_type(self, expr: Dict[str, Any]) -> Optional[str]:
        """Infer a sound schema type for a backend expression's output.

        This is intentionally structural: it uses only the executable expression
        and the frozen Freebase role ontology. Unknown or heterogeneous outputs
        return ``None`` so callers can fall back to exact member inspection.
        """
        if not isinstance(expr, dict):
            return None
        op = str(expr.get("op") or "").strip().lower()
        if op == "class":
            return self._backend_expr_type_id(expr.get("type")) or None
        if op == "hop":
            rel = self._backend_clean_attr(expr.get("rel"))
            if not rel:
                return None
            type_map = self.property_domain_map if bool(expr.get("reverse", False)) else self.property_range_map
            return self._backend_expr_type_id(type_map.get(rel)) or None
        if op in {"filter", "orderby", "sort", "topk", "binding_compare"}:
            return self._backend_expr_output_type(expr.get("input") or {})
        if op == "binding_project":
            source = expr.get("input") or {}
            for key in expr.get("binding_path") or []:
                source = source[key]
            return self._backend_expr_output_type(source)
        if op == "helper_relation_filter":
            source = expr.get("owner_input") or expr.get("input") or expr.get("output_expr")
            return self._backend_expr_output_type(source or {})
        if op in {"union", "intersect", "diff"}:
            inputs = expr.get("inputs") or []
            if not isinstance(inputs, (list, tuple)) or not inputs:
                return None
            inferred = [self._backend_expr_output_type(item) for item in inputs]
            if op == "diff":
                return inferred[0]
            if op == "union" and any(type_id is None for type_id in inferred):
                return None
            known = list(dict.fromkeys(type_id for type_id in inferred if type_id))
            if len(known) == 1:
                return known[0]
            if op == "intersect":
                # An intersection between a subtype and one of its supertypes
                # retains the subtype. This is common in GrailQA, where the
                # answer ClassSet constrains a relation range such as
                # computer.computer_emulator intersect computer.software.
                for candidate in known:
                    lineage = set(self._schema_type_lineage(candidate))
                    if all(other in lineage for other in known):
                        return candidate
            return None
        return None

    def _schema_type_lineage(self, output_type: str) -> List[str]:
        """Return explicit parents and the declared Freebase object root.

        The public subclass extract omits the implicit type.object ancestry.
        Non-literal Freebase objects nevertheless share that root's schema.
        Add the root only when the loaded ontology declares its properties;
        this is candidate schema applicability, not proof of stored values.
        """

        root = self._backend_expr_type_id(output_type)
        if not root:
            return []
        parents_by_type = getattr(self, "type_parents", {}) or {}
        lineage: List[str] = []
        queue: List[str] = [root]
        seen: Set[str] = set()
        while queue:
            type_id = self._backend_expr_type_id(queue.pop(0))
            if not type_id or type_id in seen:
                continue
            seen.add(type_id)
            lineage.append(type_id)
            for parent in parents_by_type.get(type_id, ()) or ():
                parent_id = self._backend_expr_type_id(parent)
                if parent_id and parent_id not in seen:
                    queue.append(parent_id)
        object_root = "type.object"
        domains = getattr(self, "property_domain_map", {}) or {}
        if (
            not is_literal_datatype(root)
            and object_root not in seen
            and any(self._backend_expr_type_id(domain) == object_root for domain in domains.values())
        ):
            lineage.append(object_root)
        return lineage

    def relation_surface_inventory_for_backend_expr(self, expr: Dict[str, Any]) -> Dict[str, Any]:
        """Return the schema relation inventory for a typed denotation.

        Large derived sets cannot be covered reliably by sampling a prefix of
        their members. Once the output type is implied by the executed relation,
        the ontology provides the complete executable schema surface without
        consulting an oracle action. Expressions with unknown output type are
        reported as such and GraphAgent retains its member-sampling fallback.
        """
        output_type = self._backend_expr_output_type(expr)
        if not output_type:
            return {
                "relations": [],
                "source": "freebase_ontology_backend_expr",
                "reason": "output_type_unknown",
            }

        type_lineage = self._schema_type_lineage(output_type)
        forward: List[str] = []
        reverse: List[str] = []
        seen_forward: Set[str] = set()
        seen_reverse: Set[str] = set()
        for type_id in type_lineage:
            for rel in self.properties_by_domain.get(type_id) or ():
                if rel not in seen_forward:
                    seen_forward.add(rel)
                    forward.append(rel)
            for rel in self.properties_by_range.get(type_id) or ():
                if rel not in seen_reverse:
                    seen_reverse.add(rel)
                    reverse.append(rel)
        relations: List[str] = []
        seen: Set[str] = set()
        for rel in forward + reverse:
            rel_id = self._backend_clean_attr(rel)
            if rel_id and rel_id not in seen:
                seen.add(rel_id)
                relations.append(rel_id)
        expression_op = str((expr or {}).get("op") or "").strip().lower()
        return {
            "relations": relations,
            "source": "freebase_ontology_backend_expr",
            "output_type": output_type,
            "schema_type_lineage": type_lineage,
            "inherited_type_count": max(0, len(type_lineage) - 1),
            "forward_relation_count": len(forward),
            "reverse_relation_count": len(reverse),
            # A Freebase node may have several types. For derived denotations,
            # the declared Hop range is therefore a supplement to member
            # inspection, not an exact replacement. ClassSet is the exception:
            # its type is the explicit schema contract.
            "augment_member_inventory": expression_op != "class",
        }

    @staticmethod
    def _literal_datatype_expr(variable: str) -> str:
        """RDF datatype for a known literal, including SPARQL 1.0 lang terms.

        Older Virtuoso returns an unbound DATATYPE for language-tagged text.
        An explicit LANG proves rdf:langString; unknown non-language datatypes
        remain unbound so callers cannot silently turn malformed rows to text.
        """

        return (
            f'IF(LANG({variable}) != "", '
            '"http://www.w3.org/1999/02/22-rdf-syntax-ns#langString", '
            f'STR(DATATYPE({variable})))'
        )

    @observe_backend_expression("schema_inventory")
    def catalog_inventory_for_backend_expr(self, expr: Dict[str, Any]) -> Dict[str, Any]:
        """Read directional predicate/type metadata, never projected values.

        Known output types use ontology candidates, not a denotation scan.
        Explicit members use bounded VALUES batches; an unknown output type
        can use its complete executable expression in the same metadata query.
        Atomic retrieval references use complete, disjoint membership ranges;
        only the store's final EOF/count proof permits a complete inventory.
        The expression compiler preserves membership-defining TopK ordering;
        inventory itself adds no value casts, sorting or ID materialization.
        Row limits bound each metadata query, not the merged inventory or
        backend work; the existing
        transport deadlines also apply and any incomplete read is not cached.
        Predicates follow the public Freebase namespace accepted by actions,
        without restricting them to entries in the frozen taxonomy.
        """

        import hashlib
        import json

        op = str(expr.get("op") or "").strip().lower() if isinstance(expr, dict) else ""
        explicit_ids = op == "ids"
        source = "freebase_explicit_members_schema" if explicit_ids else "freebase_backend_expr_schema"
        base = {
            "relations": [], "predicate_kinds": {}, "bindings": [],
            "observed_datatypes": {}, "complete": False, "limited": False,
            "source": source, "query_count": 0, "query_digests": [],
            "predicate_scope": "public_freebase_native_predicates", "predicate_namespace": NS,
        }
        if not isinstance(expr, dict):
            return dict(base, status="unsupported", reason="schema_inventory_expression_invalid")
        try:
            batch_size = int(getattr(self, "_schema_inventory_batch_size", DEFAULT_SCHEMA_INVENTORY_BATCH_SIZE))
            row_limit = int(getattr(self, "_schema_inventory_row_limit", DEFAULT_SCHEMA_INVENTORY_ROW_LIMIT))
            if min(batch_size, row_limit) <= 0:
                raise ValueError("schema_inventory_budget_invalid")
            if explicit_ids:
                raw_ids = expr.get("ids")
                if not isinstance(raw_ids, (list, tuple, set)):
                    raise ValueError("schema_inventory_ids_invalid")
                terms = {self._fb_id(value): self._fb_resource_term(value) for value in raw_ids}
                ids = sorted(terms)
                canonical_expr = {"op": "ids", "ids": ids}
            else:
                if self._backend_expr_output_type(expr):
                    raise ValueError("schema_inventory_known_type_uses_ontology")
                canonical_expr = copy.deepcopy(expr)
            # A preview nested anywhere in the expression is not a complete
            # denotation, even when its surrounding Hop/Filter is executable.
            pending = [expr]
            while pending:
                node = pending.pop()
                if isinstance(node, dict):
                    if node.get("members_limited"):
                        return dict(base, status="incomplete", reason="schema_inventory_input_incomplete")
                    pending.extend(node.values())
                elif isinstance(node, (list, tuple)):
                    pending.extend(node)
        except (TypeError, ValueError) as exc:
            return dict(base, status="unsupported", reason=str(exc))
        expr_digest = hashlib.sha256(
            json.dumps(canonical_expr, sort_keys=True, separators=(",", ":"), default=str).encode()
        ).hexdigest()
        base["backend_expression_digest"] = expr_digest
        base["row_limit"] = row_limit
        base["timeout_policy"] = "backend_transport_deadline"
        if explicit_ids and not ids:
            return dict(base, status="empty", complete=True)
        cache = getattr(self, "_catalog_inventory_expr_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._catalog_inventory_expr_cache = cache
        marker = hashlib.sha256(
            json.dumps(
                {"protocol": "directional_schema_v6", "expr_digest": expr_digest, "batch_size": batch_size, "row_limit": row_limit},
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ).encode("utf-8")
        ).hexdigest()
        if marker in cache:
            return copy.deepcopy(cache[marker])

        retrieval_ref = op == "retrieval_ref"
        physical_map = None
        if explicit_ids:
            scopes = (
                "VALUES ?x { " + " ".join(terms[key] for key in ids[offset:offset + batch_size]) + " }"
                for offset in range(0, len(ids), batch_size)
            )
        else:
            if retrieval_ref:
                try:
                    from tot.agent.virtuoso_retrieval_membership import DEFAULT_MAP_IRI

                    store = self._retrieval_membership()
                    # Consume the small boundary descriptions before reading
                    # metadata. The iterator validates the final EOF and total
                    # count; a prefix of ranges is never a complete scope.
                    member_ranges = tuple(store.iter_member_ranges(expr))
                    literal_var = _BackendExprCompileContext(metadata_only=True).var("retrieval_member")
                    scopes = tuple(
                        "{ SELECT DISTINCT ?x WHERE { "
                        + store.pattern(expr, "?x", literal_var, metadata_only=True, member_range=member_range)
                        + " } }"
                        for member_range in member_ranges
                    )
                    physical_map = DEFAULT_MAP_IRI
                except (TypeError, ValueError) as exc:
                    return dict(base, status="unsupported", reason=str(exc))
                except (TimeoutError, _HTTPTimeout) as exc:
                    return dict(base, status="incomplete", reason="schema_inventory_timeout: " + str(exc))
                except Exception as exc:
                    return dict(base, status="failed", reason="schema_inventory_partition_failed: " + str(exc))
            else:
                try:
                    # Mixed algebra retains the public RDF IRI representation
                    # for membership equality, grouping and ranking.
                    where = self._backend_expr_where(expr, "?x", _BackendExprCompileContext())
                except (TypeError, ValueError) as exc:
                    return dict(base, status="unsupported", reason=str(exc))
                # This is an in-query relation, not a preliminary candidate
                # read. Its boundary isolates UNION and TopK variables.
                scopes = ("{ SELECT DISTINCT ?x WHERE { " + where + " } }",)

        bindings: Dict[Tuple[str, str], Dict[str, Any]] = {}
        kinds: Dict[str, Set[str]] = defaultdict(set)
        datatypes: Dict[str, Set[str]] = defaultdict(set)
        query_digests: List[str] = []
        status, reason = "ok", ""

        def add(predicate: str, kind: str, direction: str, datatype: str = "") -> None:
            capabilities = freebase_predicate_capabilities(literal=kind == "field", direction=direction)
            binding = bindings.setdefault((predicate, direction), {
                "entry_id": predicate, "direction": direction,
                "capabilities": set(), "value_types": set(),
            })
            binding["capabilities"].update(capabilities)
            if datatype:
                binding["value_types"].add(datatype)
                datatypes[predicate].add(datatype)
            kinds[predicate].add(kind)

        # Apply the public predicate scope before the metadata LIMIT in both
        # directions. External RDF/key predicates are not executable action
        # references and must not consume that budget or enter the tree.
        predicate_filter = f"FILTER(STRSTARTS(STR(?p), {self._sparql_lit(NS)})) "
        forward_edge = "?x ?p ?__catalog_value . "
        reverse_edge = "?__catalog_source ?p ?x . "
        if physical_map is not None:
            # Keep ordinary KG edges on the physical RDF map. The private
            # member map supplies the scope, never an observable KG edge.
            forward_edge = f"QUAD MAP <{physical_map}> {{ {forward_edge}}} "
            reverse_edge = f"QUAD MAP <{physical_map}> {{ {reverse_edge}}} "
        for scope in scopes:
            query = (
                # Range predicates otherwise let Virtuoso reorder the reverse
                # branch into a full RDF scan. Both branches must be driven
                # by their bounded, complete membership relation.
                ('DEFINE sql:select-option "order, loop"\n' if retrieval_ref else "")
                + PREFIX
                + "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\n"
                + "SELECT DISTINCT ?p ?__catalog_kind ?__catalog_direction ?__catalog_datatype WHERE { "
                # Project branch constants inside subqueries. BIND constants
                # shared across UNION branches trigger Virtuoso's SP031
                # sparp_gp_deprecate compiler failure, even for a single ID.
                + '{ SELECT ?p (IF(isIRI(?__catalog_value), "relation", "field") AS ?__catalog_kind) '
                + '("forward" AS ?__catalog_direction) '
                + '(IF(isLiteral(?__catalog_value), '
                + self._literal_datatype_expr("?__catalog_value")
                + ', "") AS ?__catalog_datatype) '
                + "WHERE { " + scope + " " + forward_edge
                + predicate_filter
                + "FILTER(isIRI(?__catalog_value) || isLiteral(?__catalog_value)) "
                + "} } UNION { SELECT ?p "
                + '("relation" AS ?__catalog_kind) ("reverse" AS ?__catalog_direction) '
                + '("" AS ?__catalog_datatype) WHERE { '
                + scope + " " + reverse_edge + predicate_filter
                + "FILTER(isIRI(?__catalog_source)) } } "
                + f"}} LIMIT {row_limit}"
            )
            query_digests.append(hashlib.sha256(query.encode()).hexdigest())
            try:
                rows = self._sparql_rows(query) or []
            except (TimeoutError, _HTTPTimeout) as exc:
                status, reason = "incomplete", "schema_inventory_timeout: " + str(exc)
                break
            except Exception as exc:
                status, reason = "failed", str(exc)
                break
            for row in rows:
                if not row or len(row) < 4:
                    status, reason = "incomplete", "schema_inventory_row_invalid"
                    continue
                predicate = self._backend_clean_attr(_strip_ns(str(row[0] or "")))
                try:
                    self._rel_term(predicate)
                except ValueError:
                    status, reason = "incomplete", "schema_inventory_predicate_invalid"
                    continue
                kind = str(row[1] or "").split("^^", 1)[0].strip().strip('"').lower()
                direction = str(row[2] or "").split("^^", 1)[0].strip().strip('"').lower()
                datatype = str(row[3] or "").strip().strip('"')
                if not predicate or kind not in {"relation", "field"} or direction not in {"forward", "reverse"} or (kind == "field" and direction == "reverse"):
                    status, reason = "incomplete", "schema_inventory_row_invalid"
                    continue
                if (kind == "field" and not datatype) or (kind == "relation" and datatype):
                    status, reason = "incomplete", "schema_inventory_datatype_invalid"
                    continue
                add(predicate, kind, direction, datatype)
                if kind == "relation":
                    inverse = self._inverse_relation(predicate)
                    if inverse:
                        add(inverse, kind, "forward" if direction == "reverse" else "reverse")
            if len(rows) >= row_limit:
                status, reason = "limited", "schema_inventory_row_limit"
                break
            if status == "incomplete":
                break
        if status == "ok" and not bindings:
            status = "empty"
        result = dict(base, **{
            "status": status,
            "complete": status in {"ok", "empty"},
            "limited": status == "limited",
            "relations": sorted(kinds),
            "predicate_kinds": {key: sorted(value) for key, value in sorted(kinds.items())},
            "bindings": [
                dict(binding, capabilities=sorted(binding["capabilities"]), value_types=sorted(binding["value_types"]))
                for _, binding in sorted(bindings.items())
            ],
            "observed_datatypes": {key: sorted(value) for key, value in sorted(datatypes.items())},
            "query_count": len(query_digests), "query_digests": query_digests,
        })
        if reason:
            result["reason"] = reason
        if result["complete"]:
            cache[marker] = copy.deepcopy(result)
        return result

    def _backend_order_query_parts(
        self,
        order_expr: Dict[str, Any],
        ctx: _BackendExprCompileContext,
        var: str = "?x",
        *,
        input_where: str,
    ) -> Tuple[str, str]:
        attr = self._backend_clean_attr(order_expr.get("attr"))
        if not attr:
            raise _BackendExprUnsupported("orderby_missing_attr")
        direction = "DESC" if str(order_expr.get("dir") or "ASC").upper() == "DESC" else "ASC"
        kind = self._backend_order_kind(attr, order_expr.get("value_type"))
        raw_var = ctx.var("ord_raw")
        miss_var = ctx.var("ord_missing")
        ord_var = ctx.var("ord")
        rel = self._rel_term(attr)
        agg = "MAX" if direction == "DESC" else "MIN"
        numeric_guard = ""
        if kind == "numeric":
            key_expr, numeric_guard = self._backend_order_value_expr(
                kind, raw_var, order_expr=order_expr,
            )
        elif kind == "date":
            sentinel = (
                '"0001-01-01T00:00:00Z"^^xsd:dateTime'
                if direction == "DESC"
                else '"9999-12-31T23:59:59Z"^^xsd:dateTime'
            )
            key_expr = f"IF(BOUND({raw_var}), xsd:dateTime({raw_var}), {sentinel})"
        else:
            sentinel = "\"\"" if direction == "DESC" else "\"~~~~~~~~\""
            key_expr = f"IF(BOUND({raw_var}), LCASE(STR({raw_var})), {sentinel})"
        missing_expr = f"IF(BOUND({raw_var}), 0, 1)"
        # Numeric aggregates operate on RDF numeric terms, not STR/casts or
        # finite sentinels that could outrank a legitimate large integer.
        # An invalid or absent numeric term leaves the OPTIONAL unbound and
        # therefore sorts after all valid keys in either direction.
        optional = f"OPTIONAL {{ {var} {rel} {raw_var} . {numeric_guard}}}"
        select = f"(MIN({missing_expr}) AS {miss_var}) ({agg}({key_expr}) AS {ord_var})"
        order_clause = f"ORDER BY ASC({miss_var}) {direction}({ord_var})"
        # Isolate the candidate relation before OPTIONAL/aggregation. Without
        # this scope boundary Virtuoso can treat missing values from nested
        # joins as bound and rank them ahead of real sort keys.
        candidates = f"{{ SELECT DISTINCT {var} WHERE {{ {input_where} }} }}"
        return f"{candidates} {optional}", f"{select}|{order_clause}"

    def _backend_tied_extreme_where(
        self,
        input_expr: Dict[str, Any],
        order_expr: Dict[str, Any],
        var: str,
        ctx: _BackendExprCompileContext,
    ) -> str:
        attr = self._backend_clean_attr(order_expr.get("attr"))
        if not attr:
            raise _BackendExprUnsupported("orderby_missing_attr")
        direction = "DESC" if str(order_expr.get("dir") or "ASC").upper() == "DESC" else "ASC"
        kind = self._backend_order_kind(attr, order_expr.get("value_type"))
        aggregate = "MAX" if direction == "DESC" else "MIN"
        rel = self._rel_term(attr)

        candidate_raw = ctx.var("tie_raw")
        other = ctx.var("tie_item")
        other_raw = ctx.var("tie_raw")
        best_key = ctx.var("tie_best")

        candidate_expr, candidate_guard = self._backend_order_value_expr(kind, candidate_raw, order_expr=order_expr)
        other_expr, other_guard = self._backend_order_value_expr(kind, other_raw, order_expr=order_expr)
        candidate_where = self._backend_expr_where(input_expr, var, ctx)
        other_where = self._backend_expr_where(input_expr, other, ctx)
        candidate_guard = f" {candidate_guard}" if candidate_guard else ""
        other_guard = f" {other_guard}" if other_guard else ""

        # For k=1 with ties, the global extreme over all raw values is
        # equivalent to comparing per-entity extrema, without the expensive
        # nested GROUP BY over two copies of the full input expression.
        return (
            f"{{ SELECT DISTINCT {var} WHERE {{ "
            f"{candidate_where} {var} {rel} {candidate_raw} .{candidate_guard} "
            f"{{ SELECT ({aggregate}({other_expr}) AS {best_key}) WHERE {{ "
            f"{other_where} {other} {rel} {other_raw} .{other_guard} "
            f"}} }} "
            f"FILTER({candidate_expr} = {best_key}) "
            f"}} }}"
        )

    def _numeric_order_is_typed(self, order_expr: Dict[str, Any]) -> bool:
        if order_expr.get("field_cast"):
            return False
        storage = str(order_expr.get("numeric_storage") or "typed")
        if storage not in {"typed", "lexical"}:
            raise _BackendExprUnsupported("numeric_order_storage_invalid")
        return storage == "typed" and bool(self._numeric_filter_datatype(
            order_expr.get("attr"), order_expr.get("value_type"),
        ))

    def _backend_order_value_expr(
        self, kind: str, raw_var: str, *, order_expr: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, str]:
        if kind == "numeric":
            if not order_expr or not self._numeric_order_is_typed(order_expr):
                raise _BackendExprUnsupported("numeric_order_requires_bounded_candidates")
            return (
                raw_var,
                f"FILTER(isNumeric({raw_var})) FILTER({raw_var} = {raw_var})",
            )
        if kind == "date":
            return f"xsd:dateTime({raw_var})", self._backend_date_cast_guard(raw_var)
        return f"LCASE(STR({raw_var}))", ""

    @staticmethod
    def _backend_date_cast_guard(raw_var: str) -> str:
        """Restrict Virtuoso date casts to valid Freebase temporal literals.

        Freebase contains a small number of typed year-zero literals such as
        ``-0000``.  Virtuoso aborts the entire query when those values reach
        ``xsd:dateTime``.  Datatype and lexical guards keep the cast total over
        the selected rows without changing the source expression's scope.
        """
        return (
            f"FILTER(isLiteral({raw_var})) "
            f"FILTER(DATATYPE({raw_var}) IN "
            "(xsd:dateTime, xsd:date, xsd:gYearMonth, xsd:gYear)) "
            f'FILTER(!REGEX(STR({raw_var}), "^-?0+($|-)") )'
        )

    def _backend_extreme_key_term(self, kind: str, value: Any) -> str:
        text = str(value).strip()
        if "^^" in text:
            text = text.split("^^", 1)[0].strip()
        if len(text) >= 2 and text[0] == text[-1] == '"':
            text = text[1:-1]
        if kind == "numeric":
            numeric = text.replace(",", "")
            if not _NUM_RE.fullmatch(numeric):
                raise _BackendExprUnsupported("topk_extreme_numeric_value_invalid")
            return numeric
        if kind == "date":
            # Virtuoso may normalize gYear/gYearMonth values with a timezone
            # when casting to dateTime. Preserve that timezone in the typed
            # literal so value equality remains exact and index-friendly.
            return f"{self._sparql_lit(text)}^^xsd:dateTime"
        return self._sparql_lit(text.lower())

    @staticmethod
    def _backend_date_local_prefix(value: Any) -> str:
        """Return the timezone-free local datetime emitted by Virtuoso aggregates."""
        text = str(value).strip()
        if "^^" in text:
            text = text.split("^^", 1)[0].strip()
        if len(text) >= 2 and text[0] == text[-1] == '"':
            text = text[1:-1]
        text = text.replace(" ", "T", 1)
        if _DATE_RE.fullmatch(text):
            return f"{text}T00:00:00"
        match = re.fullmatch(
            r"(-?\d+-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?)"
            r"(?:Z|[+-]\d{2}:\d{2})?",
            text,
        )
        if not match:
            raise _BackendExprUnsupported("topk_extreme_date_value_invalid")
        return match.group(1)

    @classmethod
    def _backend_date_lexical_year_prefix(cls, value: Any) -> str:
        """Return a safe lexical prefilter for raw date literals.

        Virtuoso accepts ``xsd:dateTime`` casts in SELECT expressions but can
        return HTTP 500 when the same cast is nested under STRSTARTS in a
        FILTER.  The aggregate result also drops the source literal's timezone
        and precision.  Restrict raw candidates by their lexical year first,
        then compare their normalized values client-side.
        """
        text = str(value).strip()
        if "^^" in text:
            text = text.split("^^", 1)[0].strip()
        if len(text) >= 2 and text[0] == text[-1] == '"':
            text = text[1:-1]
        match = re.match(r"(-?\d+)(?:-|$)", text)
        if not match:
            raise _BackendExprUnsupported("topk_extreme_date_year_invalid")
        # Include the year delimiter so, for example, year 1 does not also
        # match years 10, 100, and 1000. Virtuoso's STR form appends a timezone
        # to gYear values, so the delimiter is present for every supported
        # Freebase temporal datatype.
        return match.group(1) + "-"

    def _materialize_tied_topk(self, expr: Dict[str, Any], limit: int) -> Dict[str, Any]:
        try:
            k = int(expr.get("k") or 0)
        except Exception as exc:
            raise _BackendExprUnsupported("topk_invalid_k") from exc
        if k != 1:
            raise _BackendExprUnsupported("topk_include_ties_requires_k_1")
        order_expr = self._backend_find_order_expr(expr.get("input") or {})
        if not isinstance(order_expr, dict):
            raise _BackendExprUnsupported("topk_include_ties_requires_orderby")
        input_expr = order_expr.get("input")
        if not isinstance(input_expr, dict):
            raise _BackendExprUnsupported("orderby_missing_input")
        input_expr = self._prepare_bounded_field_casts(input_expr)
        attr = self._backend_clean_attr(order_expr.get("attr"))
        if not attr:
            raise _BackendExprUnsupported("orderby_missing_attr")
        direction = "DESC" if str(order_expr.get("dir") or "ASC").upper() == "DESC" else "ASC"
        aggregate = "MAX" if direction == "DESC" else "MIN"
        kind = self._backend_order_kind(attr, order_expr.get("value_type"))
        rel = self._rel_term(attr)

        extreme_ctx = _BackendExprCompileContext()
        extreme_raw = extreme_ctx.var("extreme_raw")
        extreme_where = self._backend_expr_where(input_expr, "?x", extreme_ctx)
        extreme_value, extreme_guard = self._backend_order_value_expr(kind, extreme_raw, order_expr=order_expr)
        extreme_guard = f" {extreme_guard}" if extreme_guard else ""
        if kind == "date":
            # Virtuoso's MIN/MAX date aggregate orders BCE values incorrectly
            # (for example, it can put year 0001 before -2499). Ordering the
            # guarded cast directly preserves chronological order and also
            # retains the original lexical form needed for exact indexed
            # member recovery.
            extreme_query = (
                PREFIX
                + "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\n"
                + f"SELECT (STR({extreme_raw}) AS ?lex) "
                + f"(STR(DATATYPE({extreme_raw})) AS ?dtype) "
                + f"(STR({extreme_value}) AS ?normalized) WHERE {{ "
                + f"{extreme_where} ?x {rel} {extreme_raw} .{extreme_guard} }} "
                + f"ORDER BY {direction}({extreme_value}) LIMIT 1"
            )
        else:
            aggregate_extreme = f"{aggregate}({extreme_value})"
            extreme_query = (
                PREFIX
                + "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\n"
                + f"SELECT ({aggregate_extreme} AS ?best) WHERE {{ "
                + f"{extreme_where} ?x {rel} {extreme_raw} .{extreme_guard} }}"
            )
        stage_started = time.perf_counter()
        self._profile_emit("graph.backend_expr.topk_stage.start", stage="extreme")
        extreme_rows = self._sparql_rows(extreme_query) or []
        self._profile_emit(
            "graph.backend_expr.topk_stage.end",
            stage="extreme",
            duration_ms=(time.perf_counter() - stage_started) * 1000.0,
            row_count=len(extreme_rows),
        )
        if not extreme_rows or not extreme_rows[0] or extreme_rows[0][0] is None:
            return self._backend_expr_status_result(
                "empty",
                expr=expr,
                members=[],
                debug={"backend_expr_op": "topk", "strategy": "two_phase_tied_extreme", "extreme_query": extreme_query},
            )
        best_term = ""
        raw_values_query = ""
        indexed_raw_selectors: List[str] = []
        if kind == "date":
            if len(extreme_rows[0]) < 3 or extreme_rows[0][2] is None:
                raise _BackendExprUnsupported("topk_extreme_date_value_invalid")
            local_prefix = self._backend_date_local_prefix(extreme_rows[0][2])
            lexical_year_prefix = self._backend_date_lexical_year_prefix(extreme_rows[0][0])
            raw_ctx = _BackendExprCompileContext()
            raw_owner = "?raw_owner"
            raw_owner_where = self._backend_expr_where(input_expr, raw_owner, raw_ctx)
            raw_guard = self._backend_date_cast_guard("?indexed_raw")
            raw_values_query = (
                PREFIX
                + "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\n"
                + "SELECT DISTINCT (STR(?indexed_raw) AS ?lex) "
                + "(STR(DATATYPE(?indexed_raw)) AS ?dtype) "
                + "(STR(xsd:dateTime(?indexed_raw)) AS ?normalized) WHERE { "
                + f"{raw_owner_where} {raw_owner} {rel} ?indexed_raw . "
                + f"{raw_guard} "
                + f"FILTER(STRSTARTS(STR(?indexed_raw), {self._sparql_lit(lexical_year_prefix)})) }} "
            )
            stage_started = time.perf_counter()
            self._profile_emit("graph.backend_expr.topk_stage.start", stage="raw_literal")
            raw_rows = self._sparql_rows(raw_values_query) or []
            self._profile_emit(
                "graph.backend_expr.topk_stage.end",
                stage="raw_literal",
                duration_ms=(time.perf_counter() - stage_started) * 1000.0,
                row_count=len(raw_rows),
            )
            seen_raw_selectors: Set[Tuple[str, str]] = set()
            best_normalized = str(extreme_rows[0][2])
            for row in raw_rows:
                if not row or len(row) < 3 or str(row[2]) != best_normalized:
                    continue
                lexical = str(row[0])
                datatype = str(row[1] or "").strip()
                if datatype not in {
                    "http://www.w3.org/2001/XMLSchema#dateTime",
                    "http://www.w3.org/2001/XMLSchema#date",
                    "http://www.w3.org/2001/XMLSchema#gYearMonth",
                    "http://www.w3.org/2001/XMLSchema#gYear",
                }:
                    continue
                selector = (lexical, datatype)
                if selector not in seen_raw_selectors:
                    seen_raw_selectors.add(selector)
                    indexed_raw_selectors.append(
                        f"({self._sparql_lit(lexical)} <{datatype}>)"
                    )
            if not indexed_raw_selectors:
                raise _BackendExprUnsupported("topk_extreme_date_raw_literal_missing")
        else:
            best_term = self._backend_extreme_key_term(kind, extreme_rows[0][0])

        member_ctx = _BackendExprCompileContext()
        member_raw = member_ctx.var("member_raw")
        member_where = self._backend_expr_where(input_expr, "?x", member_ctx)
        member_value, member_guard = self._backend_order_value_expr(kind, member_raw, order_expr=order_expr)
        member_guard = f" {member_guard}" if member_guard else ""
        comparable_member_value = member_value
        if kind == "date":
            member_lex = member_ctx.var("member_lex")
            member_dtype = member_ctx.var("member_dtype")
            member_match = (
                f"VALUES ({member_lex} {member_dtype}) "
                f"{{ {' '.join(indexed_raw_selectors)} }} "
                f"?x {rel} {member_raw} . "
                f"FILTER(STR({member_raw}) = {member_lex} && "
                f"DATATYPE({member_raw}) = {member_dtype})"
            )
        else:
            member_match = (
                f"?x {rel} {member_raw} .{member_guard} "
                f"FILTER({comparable_member_value} = {best_term})"
            )
        members_query = (
            PREFIX
            + "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\n"
            + "SELECT DISTINCT ?x WHERE { "
            + f"{member_where} {member_match} }} "
            + f"ORDER BY ASC(STR(?x)) LIMIT {limit + 1}"
        )
        stage_started = time.perf_counter()
        self._profile_emit("graph.backend_expr.topk_stage.start", stage="members")
        rows = self._sparql_rows(members_query) or []
        self._profile_emit(
            "graph.backend_expr.topk_stage.end",
            stage="members",
            duration_ms=(time.perf_counter() - stage_started) * 1000.0,
            row_count=len(rows),
        )
        members = sorted(_strip_ns(row[0]) for row in rows if row and row[0])
        limited = len(members) > limit
        if limited:
            members = members[:limit]
        self._profile_emit(
            "graph.backend_expr.materialize",
            op="topk",
            output_size=len(members),
            limited=bool(limited),
            sample_limit=limit,
            strategy=("three_phase_indexed_date_ties" if kind == "date" else "two_phase_tied_extreme"),
        )
        return self._backend_expr_status_result(
            "ok" if members else "empty",
            expr=expr,
            members=members,
            members_limited=limited,
            debug={
                "backend_expr_op": "topk",
                "strategy": ("three_phase_indexed_date_ties" if kind == "date" else "two_phase_tied_extreme"),
                "extreme_query": extreme_query,
                "raw_values_query": raw_values_query,
                "extreme_local_prefix": local_prefix if kind == "date" else "",
                "raw_lexical_year_prefix": lexical_year_prefix if kind == "date" else "",
                "raw_value_term_count": len(indexed_raw_selectors),
                "members_query": members_query,
            },
        )

    @staticmethod
    def _contains_field_cast(expr: Any) -> bool:
        if isinstance(expr, dict):
            return bool(expr.get("field_cast")) or any(FBGraphFuncs._contains_field_cast(value) for value in expr.values())
        if isinstance(expr, (list, tuple)):
            return any(FBGraphFuncs._contains_field_cast(value) for value in expr)
        return False

    def _validate_field_cast(self, expr: Dict[str, Any]) -> None:
        if expr.get("field_cast") not in NUMERIC_FIELD_CASTS:
            raise _BackendExprUnsupported("numeric_field_cast_unsupported")
        self._rel_term(self._backend_clean_attr(expr.get("attr")))
        if not isinstance(expr.get("input"), dict):
            raise _BackendExprUnsupported("field_cast_missing_input")
        if expr.get("op") == "filter":
            if expr.get("filter_op") not in {"=", "==", "!=", "<", ">", "<=", ">="}:
                raise _BackendExprUnsupported("field_cast_comparison_invalid")
            self._field_cast_bound(expr.get("value"), expr.get("value_type"))

    @staticmethod
    def _field_cast_bound(value, value_type):
        datatype = value_type or numeric_token_datatype(value)
        if not datatype or public_datatype_family(datatype) != "numeric":
            raise _BackendExprUnsupported("numeric_field_cast_constant_type_invalid")
        # Normalize public aliases without relabeling the field's storage.
        kind = numeric_datatype_kind(datatype)
        target = "xsd:" + kind
        numeric = cast_numeric_literal(value, datatype, target)
        if numeric is None:
            raise _BackendExprUnsupported("numeric_field_cast_constant_invalid")
        return numeric, target

    def _prepare_bounded_field_casts(self, expr: Dict[str, Any], restrictions=()) -> Dict[str, Any]:
        """Resolve casts at an execution boundary, retaining the original AST.

        Only cast-free same-variable Intersect siblings restrict candidate
        reads. Restrictions never cross Hop, TopK or correlated projection.
        The private member resolutions live only in this query's copy.
        """
        if not self._contains_field_cast(expr):
            return expr
        node = dict(expr)
        op = str(node.get("op") or "").lower()
        if "_field_cast_members" in node:
            return node
        if op == "intersect":
            children = node.get("inputs") or []
            node["inputs"] = [self._prepare_bounded_field_casts(child, (*restrictions, *(
                other for index, other in enumerate(children) if index != selected and not self._contains_field_cast(other)
            ))) for selected, child in enumerate(children)]
            return node
        for key in ("input", "src_expr", "reference_expr", "owner_input", "output_expr"):
            if isinstance(node.get(key), dict):
                node[key] = self._prepare_bounded_field_casts(node[key], restrictions if op == "filter" and key == "input" else ())
        if isinstance(node.get("inputs"), list):
            node["inputs"] = [self._prepare_bounded_field_casts(child) for child in node["inputs"]]
        if op == "filter" and node.get("field_cast"):
            self._validate_field_cast(node)
            source = node["input"]
            if restrictions:
                source = {"op": "intersect", "inputs": [source, *restrictions]}
            candidates = self.materialize_bounded_candidates(source)
            if candidates.get("complete") is not True:
                raise _BoundedFieldReadError(candidates)
            result = self.filter_numeric_candidates(
                candidates["members"], member_ids_complete=True, attr=node["attr"],
                op=node["filter_op"], value=node.get("value"), value_type=node.get("value_type") or "",
                missing_policy=node.get("missing_policy") or "exclude", field_cast=node["field_cast"],
            )
            if result.get("complete") is not True:
                raise _BoundedFieldReadError(result)
            node["_field_cast_members"] = result["members"]
        if op == "topk":
            order = self._backend_find_order_expr(node.get("input") if node.get("include_ties") else node)
            if order and order.get("field_cast"):
                result = self._materialize_bounded_numeric_order(node, order, getattr(
                    self, "_feature_read_candidate_limit", DEFAULT_FEATURE_READ_CANDIDATE_LIMIT,
                ))
                if result.get("complete") is not True:
                    raise _BoundedFieldReadError(result)
                node["_field_cast_members"] = result["members"]
        return node

    def _backend_execution_where(self, expr, var="?x", ctx=None):
        return self._backend_expr_where(self._prepare_bounded_field_casts(expr), var, ctx)

    def _materialize_bounded_numeric_order(
        self, expr: Dict[str, Any], order_expr: Dict[str, Any], limit: int,
    ) -> Dict[str, Any]:
        """Sort lexical numerics only after complete bounded ID/value reads.

        This is the terminal fallback for unknown/lexical numeric storage.
        It never puts a cast or a global value sort into a candidate query.
        Per-entity MIN/MAX, missing-last, exact ties and ID tie-breaking match
        the typed ordering contract; an overflow publishes no partial result.
        """
        source = order_expr.get("input")
        if not isinstance(source, dict):
            raise _BackendExprUnsupported("orderby_missing_input")
        is_topk = str(expr.get("op") or "").lower() == "topk"
        include_ties = is_topk and bool(expr.get("include_ties"))
        k = int(expr.get("k") or 0) if is_topk else None
        if include_ties and k != 1:
            raise _BackendExprUnsupported("topk_include_ties_requires_k_1")
        debug: Dict[str, Any] = {"strategy": "bounded_numeric_order", "query_count": 0}

        def rejected(receipt: Dict[str, Any]) -> Dict[str, Any]:
            result = self._backend_expr_status_result(
                str(receipt.get("status") or "failed"), expr=expr,
                members_limited=True, reason=str(receipt.get("reason") or "numeric_order_read_incomplete"),
                debug=dict(debug, read_debug=copy.deepcopy(receipt.get("debug") or {})),
            )
            result["complete"] = False
            return result

        if source.get("op") == "ids":
            ids = source.get("ids")
            if not isinstance(ids, (list, tuple, set)):
                return rejected({"status": "unsupported", "reason": "numeric_order_input_ids_invalid"})
            ids_complete = not bool(source.get("members_limited"))
            if is_topk and ids_complete and len(ids) > int(getattr(
                    self, "_feature_read_candidate_limit", DEFAULT_FEATURE_READ_CANDIDATE_LIMIT)):
                return self._materialize_paged_numeric_topk(expr, order_expr, limit)
        else:
            candidates = self.materialize_bounded_candidates(source)
            debug["candidate_read"] = copy.deepcopy(candidates.get("debug") or {})
            debug["query_count"] += int((candidates.get("debug") or {}).get("query_count") or 0)
            if candidates.get("complete") is not True:
                if is_topk and candidates.get("reason") == "candidate_materialization_budget_exceeded":
                    return self._materialize_paged_numeric_topk(expr, order_expr, limit)
                return rejected(candidates)
            ids, ids_complete = candidates["members"], True
        receipt = self.read_feature_values(
            {"op": "ids", "ids": ids}, self._backend_clean_attr(order_expr.get("attr")),
            member_ids_complete=ids_complete,
            **({"preserve_rdf_terms": True} if order_expr.get("field_cast") else {}),
        )
        debug["value_read"] = copy.deepcopy(receipt.get("debug") or {})
        debug["query_count"] += int((receipt.get("debug") or {}).get("query_count") or 0)
        if receipt.get("complete") is not True:
            return rejected(receipt)
        ordered = self._rank_numeric_records(receipt, order_expr, include_ties=include_ties)
        debug["constant_order"] = ordered["debug"]
        debug["query_count"] += ordered["debug"]["query_count"]
        if ordered.get("complete") is not True:
            return rejected(ordered)
        selected = ordered["members"]
        if k is not None and not include_ties:
            selected = selected[:k]
        if len(selected) > limit:
            return rejected({"status": "incomplete", "reason": "numeric_order_result_budget_exceeded"})
        result = self._backend_expr_status_result(
            "ok" if selected else "empty", expr=expr, members=selected, debug=debug)
        result["complete"] = True
        return result

    def _rank_numeric_records(self, receipt, order_expr, *, include_ties):
        """One numeric ordering owner for complete reads and page merges."""
        if receipt.get("complete") is not True:
            return receipt
        descending = str(order_expr.get("dir") or "ASC").upper() == "DESC"
        if order_expr.get("field_cast"):
            return self._order_engine_numeric_cast(receipt, field_cast=order_expr["field_cast"],
                descending=descending, include_ties=include_ties)
        keys: Dict[str, Decimal] = {}
        for record in receipt["records"]:
            value = parse_numeric_decimal(record["value"]) if record["present"] else None
            if value is None:
                continue
            identifier = record["id"]
            previous = keys.get(identifier)
            if previous is None or (value > previous if descending else value < previous):
                keys[identifier] = value
        ranked = sorted(sorted(keys), key=keys.__getitem__, reverse=descending)
        if include_ties:
            selected = [identifier for identifier in ranked if keys[identifier] == keys[ranked[0]]] if ranked else []
        else:
            missing = sorted({record["id"] for record in receipt["records"]} - set(keys))
            selected = ranked + missing
        return {"status": "ok" if selected else "empty", "complete": True,
                "members": selected, "debug": {"query_count": 0}}

    def _materialize_paged_numeric_topk(self, expr, order_expr, limit):
        """Visit every candidate page, then publish a globally ranked result.

        Values and engine comparisons remain bounded. Merges retain original
        RDF scalar payloads, not rendered float keys. An incomplete page or
        comparison invalidates the entire result, including earlier winners.
        """
        budget = int(getattr(self, "_feature_read_candidate_limit", DEFAULT_FEATURE_READ_CANDIDATE_LIMIT))
        row_budget = int(getattr(self, "_feature_read_value_row_limit", DEFAULT_FEATURE_READ_VALUE_ROW_LIMIT))
        debug = {"strategy": "complete_paged_numeric_topk", "query_count": 0,
                 "candidate_pages": 0, "candidate_count": 0}
        source, k = order_expr["input"], int(expr.get("k") or 0)
        ties = bool(expr.get("include_ties"))
        retained, records_by_id, cursor = [], {}, ""

        def rank(identifiers, *, tied=ties):
            rows = [row for identifier in identifiers for row in records_by_id[identifier]]
            result = self._rank_numeric_records({"complete": True, "records": rows}, order_expr, include_ties=tied)
            debug["query_count"] += int((result.get("debug") or {}).get("query_count") or 0)
            if result.get("complete") is not True:
                raise _BoundedFieldReadError(result)
            return result["members"]

        try:
            if budget < 2 or row_budget < 1:
                raise _BoundedFieldReadError({"status": "incomplete", "reason": "numeric_order_merge_budget_invalid"})
            while True:
                page = self.materialize_bounded_candidates(source, candidate_limit=budget - 1, page_after=cursor)
                debug["query_count"] += int((page.get("debug") or {}).get("query_count") or 0)
                if page.get("page_complete") is not True:
                    raise _BoundedFieldReadError(page)
                identifiers = page["members"]
                debug["candidate_pages"] += 1
                debug["candidate_count"] += len(identifiers)
                read = self.read_feature_values({"op": "ids", "ids": identifiers},
                    self._backend_clean_attr(order_expr.get("attr")), member_ids_complete=True,
                    **({"preserve_rdf_terms": True} if order_expr.get("field_cast") else {}))
                debug["query_count"] += int((read.get("debug") or {}).get("query_count") or 0)
                if read.get("complete") is not True:
                    raise _BoundedFieldReadError(read)
                for identifier in identifiers:
                    records_by_id[identifier] = []
                for row in read["records"]:
                    records_by_id[row["id"]].append(row)
                combined = retained + identifiers
                if len(combined) <= budget and sum(len(records_by_id[i]) for i in combined) <= row_budget:
                    retained = rank(combined)
                    if not ties:
                        retained = retained[:k]
                else:
                    # Two already sorted lists can be merged using bounded
                    # head comparisons even when k or the tie set fills a page.
                    incoming = rank(identifiers)
                    if ties:
                        if retained and incoming:
                            heads = rank([retained[0], incoming[0]])
                            retained = (sorted(retained + incoming) if len(heads) == 2 else
                                        retained if heads == [retained[0]] else incoming)
                        elif incoming:
                            retained = incoming
                    else:
                        left, right, merged = list(retained), list(incoming), []
                        while left and right and len(merged) < k:
                            winner = rank([left[0], right[0]], tied=False)[0]
                            merged.append((left if winner == left[0] else right).pop(0))
                        retained = (merged + left + right)[:k]
                records_by_id = {identifier: records_by_id[identifier] for identifier in retained}
                if page["exhausted"]:
                    break
                next_cursor = page.get("next_cursor")
                if not next_cursor or next_cursor == cursor:
                    raise _BoundedFieldReadError({"status": "incomplete", "reason": "candidate_page_cursor_stalled"})
                cursor = next_cursor
            if len(retained) > limit:
                raise _BoundedFieldReadError({"status": "incomplete", "reason": "numeric_order_result_budget_exceeded"})
        except _BoundedFieldReadError as exc:
            result = self._backend_expr_status_result(str(exc.receipt.get("status") or "failed"),
                expr=expr, members_limited=True, reason=str(exc), debug=dict(debug, read_debug=exc.receipt.get("debug") or {}))
            result["complete"] = False
            return result
        result = self._backend_expr_status_result("ok" if retained else "empty", expr=expr,
            members=retained, debug=dict(debug, candidates_complete=True))
        result["complete"] = True
        return result

    @staticmethod
    def _numeric_cast_literal_term(record):
        """Serialize a public constant, not the rendering of a stored number."""
        import json

        datatype = str(record.get("datatype") or "")
        language = str(record.get("language") or "")
        lexical = json.dumps(str(record["value"]), ensure_ascii=True)
        if datatype == "http://www.w3.org/1999/02/22-rdf-syntax-ns#langString":
            if not re.fullmatch(r"[A-Za-z]+(?:-[A-Za-z0-9]+)*", language):
                raise _BackendExprUnsupported("numeric_cast_language_missing_or_invalid")
            return lexical + "@" + language
        if language or not re.fullmatch(r"[A-Za-z][A-Za-z0-9+.-]*:[^<>\"{}|^`\\\s]+", datatype):
            raise _BackendExprUnsupported("numeric_cast_datatype_invalid")
        return lexical + "^^<" + datatype + ">"

    @staticmethod
    def _numeric_cast_serialize_expr(variable):
        """Detach a complete scalar from RDF_OBJ before serializing it.

        Virtuoso may otherwise serialize an outlined RDF_BOX as only its ID.
        Complete it during the bounded read, then copy data/type/lang into a
        new complete box with ro_id=0. The later constant query needs no lookup.
        Numeric SQL scalars retain their native binary/decimal representation.
        """
        if not re.fullmatch(r"\?[A-Za-z_][A-Za-z_0-9]*", variable):
            raise _BackendExprUnsupported("numeric_cast_variable_invalid")
        # An outlined RDF ID need not report is_rdf_box until completed.
        # Complete first, then detach; otherwise serialization can preserve
        # only a storage pointer instead of the original scalar.
        complete = f"bif:__rdf_long_of_obj({variable})"
        detached = (
            f"IF(bif:is_rdf_box({complete}), "
            f"bif:rdf_box(bif:rdf_box_data({complete}, 1), "
            f"bif:rdf_box_type({complete}), bif:rdf_box_lang({complete}), 0, 1), {complete})"
        )
        return f"bif:bin2hex(bif:serialize({detached}))"

    @staticmethod
    def _numeric_cast_deserialize_expr(variable):
        if not re.fullmatch(r"\?[A-Za-z_][A-Za-z_0-9]*", variable):
            raise _BackendExprUnsupported("numeric_cast_variable_invalid")
        # Preserve unbound missing values without calling hex2bin on DB_NULL.
        return f"IF(BOUND({variable}), bif:deserialize(bif:hex2bin({variable})), {variable})"

    @staticmethod
    def _numeric_cast_payload(record):
        """Only accept the engine's lossless scalar payload from bounded reads.

        STR is a display rendering and can round stored decimals/doubles.
        The payload is internal, read and consumed in the same backend session;
        never a public action argument or a cross-version cache entry.
        """
        if not record["present"]:
            return None
        encoded = record.get("engine_literal_hex")
        if not isinstance(encoded, str) or not re.fullmatch(r"(?:[0-9a-fA-F]{2})+", encoded):
            raise _BackendExprUnsupported("numeric_cast_lossless_payload_missing_or_invalid")
        return '"' + encoded.lower() + '"'

    def _order_engine_numeric_cast(self, receipt, *, field_cast, descending, include_ties):
        """Order bounded literal constants in the engine, not formatted floats.

        All entities must be returned once by the full ranking before any TopK
        is sliced. Ties are engine equality against the engine extreme, never
        Python equality on a rounded textual rendering. No graph data is read.
        """
        import hashlib

        debug = {"strategy": "bounded_engine_numeric_order", "query_count": 0}
        def rejected(status, reason, **details):
            return {"status": status, "complete": False, "members": [],
                    "reason": reason, "debug": dict(debug, **details)}
        if receipt.get("complete") is not True:
            return rejected("incomplete", "numeric_cast_read_incomplete")
        try:
            if field_cast not in NUMERIC_FIELD_CASTS:
                raise _BackendExprUnsupported("numeric_field_cast_unsupported")
            records = receipt["records"]
            row_limit = int(getattr(self, "_feature_read_value_row_limit", DEFAULT_FEATURE_READ_VALUE_ROW_LIMIT))
            candidate_limit = int(getattr(self, "_feature_read_candidate_limit", DEFAULT_FEATURE_READ_CANDIDATE_LIMIT))
            byte_limit = int(getattr(self, "_numeric_cast_query_bytes", DEFAULT_NUMERIC_CAST_QUERY_BYTES))
            if min(row_limit, candidate_limit, byte_limit) <= 0:
                raise ValueError("numeric_cast_budget_invalid")
            if len(records) > row_limit:
                return rejected("incomplete", "numeric_cast_value_budget_exceeded")
            all_ids = {self._fb_id(row["id"]) for row in records}
            ids = sorted({self._fb_id(row["id"]) for row in records if row["present"]})
            missing_ids = sorted(all_ids - set(ids))
            if len(all_ids) > candidate_limit:
                return rejected("incomplete", "numeric_cast_candidate_budget_exceeded")
            if not ids:
                selected = [] if include_ties else missing_ids
                return {"status": "ok" if selected else "empty", "complete": True, "members": selected, "debug": debug}
            indexes = {identifier: index for index, identifier in enumerate(ids)}
            pairs = sorted({(indexes[self._fb_id(row["id"])], self._numeric_cast_payload(row) or "UNDEF")
                            for row in records if row["present"]})
            values = "VALUES (?__cast_entity ?__cast_encoded) { " + " ".join(
                f"({index} {term})" for index, term in pairs) + " } "
            values += "BIND(" + self._numeric_cast_deserialize_expr("?__cast_encoded") + " AS ?__cast_raw) "
            aggregate = "MAX" if descending else "MIN"
            prefix = "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#> PREFIX bif: <bif:> "
            grouped = ("{ SELECT ?__cast_entity "
                f"({aggregate}({field_cast}(?__cast_raw)) AS ?__cast_key) WHERE {{ {values} }} "
                "GROUP BY ?__cast_entity }")
            ordered = (prefix + "SELECT ?__cast_entity (IF(BOUND(?__cast_key), 1, 0) AS ?__cast_present) WHERE { " + grouped + " } "
                "ORDER BY DESC(BOUND(?__cast_key)) "
                + ("DESC" if descending else "ASC") + "(?__cast_key) ASC(?__cast_entity)")
            queries = [ordered]
            if include_ties:
                extreme_values = "VALUES (?__cast_extreme_entity ?__cast_extreme_encoded) { " + " ".join(
                    f"({index} {term})" for index, term in pairs) + " } "
                extreme_values += "BIND(" + self._numeric_cast_deserialize_expr("?__cast_extreme_encoded") + " AS ?__cast_extreme_raw) "
                queries.append(prefix + "SELECT ?__cast_entity WHERE { " + grouped
                    + f" {{ SELECT ({aggregate}({field_cast}(?__cast_extreme_raw)) AS ?__cast_extreme) "
                    f"WHERE {{ {extreme_values} }} }} FILTER(?__cast_key = ?__cast_extreme) }} "
                    "ORDER BY ASC(?__cast_entity)")
            if any(len(query.encode("utf-8")) > byte_limit for query in queries):
                return rejected("incomplete", "numeric_cast_query_budget_exceeded")
        except (KeyError, TypeError, ValueError) as exc:
            return rejected("unsupported", str(exc))
        digest = hashlib.sha256()
        selected = []
        unranked = set(missing_ids)
        for query_index, query in enumerate(queries):
            digest.update(query.encode("utf-8"))
            debug.update(query_count=debug["query_count"] + 1, query_digest=digest.hexdigest())
            try:
                rows = self._sparql_rows(query)
            except Exception as exc:
                return rejected("failed", "numeric_cast_backend_failed", backend_error=str(exc))
            if rows is None or len(rows) > len(ids):
                return rejected("incomplete", "numeric_cast_result_invalid")
            selected, seen = [], set()
            for row in rows:
                if not row or len(row) != (2 if query_index == 0 else 1):
                    return rejected("incomplete", "numeric_cast_result_invalid")
                value = str(row[0])
                if not value.isascii() or not value.isdecimal():
                    return rejected("incomplete", "numeric_cast_result_invalid")
                index = int(value)
                if index >= len(ids) or index in seen:
                    return rejected("incomplete", "numeric_cast_result_invalid")
                if query_index == 0:
                    presence = str(row[1])
                    if presence not in {"0", "1"}:
                        return rejected("incomplete", "numeric_cast_presence_invalid")
                    if presence == "0":
                        unranked.add(ids[index])
                selected.append(ids[index])
                seen.add(index)
            if query_index == 0 and len(seen) != len(ids):
                return rejected("incomplete", "numeric_cast_coverage_incomplete")
        if not include_ties:
            selected = [identifier for identifier in selected if identifier not in unranked] + sorted(unranked)
        return {"status": "ok" if selected else "empty", "complete": True,
                "members": selected, "debug": debug}

    def _filter_engine_numeric_cast(self, receipt, *, field_cast, op, value, value_type):
        """Evaluate original FILTER syntax on complete bounded constants only.

        Casting to text and comparing in Python loses engine numeric promotion.
        Even IF/BIND comparison rewrites differ for invalid Virtuoso casts.
        Keep the direct FILTER; coverage rows independently attest every input.
        No per-value retries, graph patterns, or reuse of incomplete batches.
        """
        import hashlib

        debug = {"strategy": "bounded_engine_numeric_cast", "query_count": 0}
        def rejected(status, reason, **details):
            return {"status": status, "complete": False, "matched_records": [],
                    "reason": reason, "debug": dict(debug, **details)}
        if receipt.get("complete") is not True:
            return rejected("incomplete", "numeric_cast_read_incomplete")
        try:
            if field_cast not in NUMERIC_FIELD_CASTS or op not in {"=", "==", "!=", "<", "<=", ">", ">="}:
                raise _BackendExprUnsupported("numeric_field_cast_comparison_invalid")
            _, bound_type = self._field_cast_bound(value, value_type)
            bound = self._numeric_cast_literal_term({"value": value,
                "datatype": "http://www.w3.org/2001/XMLSchema#" + bound_type[4:]})
            records = receipt["records"]
            row_limit = int(getattr(self, "_feature_read_value_row_limit", DEFAULT_FEATURE_READ_VALUE_ROW_LIMIT))
            batch_size = int(getattr(self, "_numeric_cast_batch_size", DEFAULT_NUMERIC_CAST_BATCH_SIZE))
            byte_limit = int(getattr(self, "_numeric_cast_query_bytes", DEFAULT_NUMERIC_CAST_QUERY_BYTES))
            if min(row_limit, batch_size, byte_limit) <= 0:
                raise ValueError("numeric_cast_budget_invalid")
            if len(records) > row_limit:
                return rejected("incomplete", "numeric_cast_value_budget_exceeded")
            terms = [self._numeric_cast_payload(row) for row in records]
            unique = sorted({term for term in terms if term is not None})
            queries = []
            for start in range(0, len(unique), batch_size):
                batch = unique[start:start + batch_size]
                indexes = list(range(start, start + len(batch)))
                values = " ".join(f"({index} {term})" for index, term in zip(indexes, batch))
                query = (
                    "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#> PREFIX bif: <bif:> "
                    "SELECT ?__cast_index ?__cast_kind WHERE { "
                    "{ VALUES ?__cast_index { " + " ".join(map(str, indexes))
                    + " } BIND(0 AS ?__cast_kind) } UNION { "
                    "VALUES (?__cast_index ?__cast_encoded) { " + values + " } "
                    + "BIND(" + self._numeric_cast_deserialize_expr("?__cast_encoded") + " AS ?__cast_raw) "
                    + f"FILTER({field_cast}(?__cast_raw) {'=' if op == '==' else op} {bound}) "
                    "BIND(1 AS ?__cast_kind) } }"
                )
                if len(query.encode("utf-8")) > byte_limit:
                    return rejected("incomplete", "numeric_cast_query_budget_exceeded")
                queries.append((query, set(indexes)))
        except (KeyError, TypeError, ValueError) as exc:
            return rejected("unsupported", str(exc))
        matches = set()
        digest = hashlib.sha256()
        for query, expected in queries:
            digest.update(query.encode("utf-8"))
            debug.update(query_count=debug["query_count"] + 1, query_digest=digest.hexdigest())
            try:
                rows = self._sparql_rows(query)
            except Exception as exc:
                return rejected("failed", "numeric_cast_backend_failed", backend_error=str(exc))
            coverage, batch_matches = set(), set()
            if rows is None or len(rows) > 2 * len(expected):
                return rejected("incomplete", "numeric_cast_result_invalid")
            for row in rows:
                if not row or len(row) != 2:
                    return rejected("incomplete", "numeric_cast_result_invalid")
                index_text, kind = str(row[0]), str(row[1])
                if not index_text.isascii() or not index_text.isdecimal() or kind not in {"0", "1"}:
                    return rejected("incomplete", "numeric_cast_result_invalid")
                index = int(index_text)
                target = coverage if kind == "0" else batch_matches
                if index not in expected or index in target:
                    return rejected("incomplete", "numeric_cast_result_invalid")
                target.add(index)
            if coverage != expected:
                return rejected("incomplete", "numeric_cast_coverage_incomplete")
            matches.update(batch_matches)
        matched_terms = {unique[index] for index in matches}
        return {"status": "ok", "complete": True,
                "matched_records": [index for index, term in enumerate(terms) if term in matched_terms],
                "debug": dict(debug, value_count=len(terms), distinct_value_count=len(unique))}

    def read_feature_values(
        self, backend_expr: Dict[str, Any], attr: str, *,
        member_ids_complete: bool,
        candidate_limit: Optional[int] = None,
        value_row_limit: Optional[int] = None,
        preserve_rdf_terms: bool = False,
    ) -> Dict[str, Any]:
        """Read one field on a complete bounded scope, with an explicit receipt.

        No caller may treat a row-limited read as a complete value collection.
        Missing values, an empty scope, and a failed/incomplete read are distinct.
        This reader is shared by NodeFeature and lexical numeric filtering.
        """

        import hashlib

        def failure(status: str, reason: str, **debug: Any) -> Dict[str, Any]:
            return {"status": status, "complete": False, "reason": reason,
                    "values": [], "records": [], "debug": debug}

        if not member_ids_complete:
            return failure("incomplete", "feature_read_candidates_incomplete")
        if not isinstance(backend_expr, dict) or backend_expr.get("op") != "ids":
            return failure("unsupported", "feature_read_requires_bounded_ids")
        try:
            candidates = int(candidate_limit if candidate_limit is not None else getattr(
                self, "_feature_read_candidate_limit", DEFAULT_FEATURE_READ_CANDIDATE_LIMIT,
            ))
            rows_budget = int(value_row_limit if value_row_limit is not None else getattr(
                self, "_feature_read_value_row_limit", DEFAULT_FEATURE_READ_VALUE_ROW_LIMIT,
            ))
            if min(candidates, rows_budget) <= 0:
                raise ValueError("feature_read_budget_invalid")
            raw_ids = backend_expr.get("ids") or []
            if not isinstance(raw_ids, (list, tuple, set)):
                raise ValueError("feature_read_ids_invalid")
            terms = {self._fb_id(value): self._fb_resource_term(value) for value in raw_ids}
            canonical_attr = self._backend_clean_attr(attr)
            relation = self._rel_term(canonical_attr)
        except (TypeError, ValueError) as exc:
            return failure("unsupported", str(exc))
        ids = sorted(terms)
        if len(ids) > candidates:
            return failure("incomplete", "feature_read_candidate_budget_exceeded", candidate_count=len(ids), candidate_limit=candidates)
        if not ids:
            return {"status": "empty", "complete": True, "values": [], "records": [], "debug": {"candidate_count": 0, "query_count": 0}}
        name_guard = (
            "FILTER(LANG(?__feature_raw) = '' || LANGMATCHES(LANG(?__feature_raw), 'en')) "
            # A provider-declared alias denotes the same projection, including
            # language policy; spelling must not change its returned values.
            if canonical_attr == "type.object.name" else ""
        )
        query = (
            PREFIX + ("PREFIX bif: <bif:> " if preserve_rdf_terms else "")
            + "SELECT ?x ?__feature_value ?__feature_datatype ?__feature_present "
            + ('(IF(BOUND(?__feature_raw), LANG(?__feature_raw), "") AS ?__feature_language) '
               + '(IF(BOUND(?__feature_raw), ' + self._numeric_cast_serialize_expr("?__feature_raw")
               + ', "") AS ?__feature_encoded) '
               if preserve_rdf_terms else "") + "WHERE { "
            # Give the OPTIONAL an explicit complete left relation. Some
            # SPARQL engines otherwise push the inline VALUES into its right
            # side and drop requested members whose field is absent.
            + "{ SELECT ?x WHERE { VALUES ?x { " + " ".join(terms[key] for key in ids) + " } } } "
            + f"OPTIONAL {{ ?x {relation} ?__feature_raw . FILTER(isLiteral(?__feature_raw)) {name_guard}}} "
            + 'BIND(IF(BOUND(?__feature_raw), STR(?__feature_raw), "") AS ?__feature_value) '
            + 'BIND(IF(BOUND(?__feature_raw), '
            + self._literal_datatype_expr("?__feature_raw")
            + ', "") AS ?__feature_datatype) '
            + "BIND(IF(BOUND(?__feature_raw), 1, 0) AS ?__feature_present) "
            + f"}} LIMIT {rows_budget + 1}"
        )
        query_digest = hashlib.sha256(query.encode()).hexdigest()
        debug = {"candidate_count": len(ids), "query_count": 1, "query_digest": query_digest}
        try:
            rows = self._sparql_rows(query) or []
        except Exception as exc:
            return failure("failed", "feature_read_backend_failed", **debug, backend_error=str(exc))
        if len(rows) > rows_budget:
            return failure("incomplete", "feature_read_value_budget_exceeded", **debug, value_row_limit=rows_budget)
        records = []
        values = {}
        seen_ids: Set[str] = set()
        for row in rows:
            if not row or len(row) < 4:
                return failure("incomplete", "feature_read_row_invalid", **debug)
            identifier = self._fb_id(row[0])
            if identifier not in terms:
                return failure("incomplete", "feature_read_scope_mismatch", **debug)
            present = str(row[3]).split("^^", 1)[0].strip().strip('"')
            if present not in {"0", "1"}:
                return failure("incomplete", "feature_read_presence_invalid", **debug)
            record = {"id": identifier, "present": present == "1", "value": "" if row[1] is None else str(row[1]), "datatype": str(row[2] or "")}
            if preserve_rdf_terms:
                if len(row) != 6 or row[4] is None:
                    return failure("incomplete", "feature_read_language_missing", **debug)
                record["language"] = str(row[4])
                record["engine_literal_hex"] = str(row[5] or "")
                try:
                    self._numeric_cast_payload(record)
                except _BackendExprUnsupported as exc:
                    return failure("incomplete", str(exc), **debug)
            if record["present"] and not record["datatype"]:
                return failure("incomplete", "feature_read_datatype_missing", **debug)
            seen_ids.add(identifier)
            records.append(record)
            if record["present"]:
                values[(record["datatype"], record["value"])] = {"value": record["value"], "datatype": record["datatype"]}
        if seen_ids != set(ids):
            return failure("incomplete", "feature_read_member_coverage_incomplete", **debug)
        return {
            "status": "ok" if values else "empty", "complete": True,
            "values": [values[key] for key in sorted(values)],
            "records": sorted(records, key=lambda record: (record["id"], record["datatype"], record["value"])),
            "debug": debug,
        }

    def filter_numeric_candidates(
        self, member_ids: Iterable[str], *, member_ids_complete: bool,
        attr: str, op: str, value: Any, value_type: str = "",
        missing_policy: str = "exclude", candidate_limit: Optional[int] = None,
        value_row_limit: Optional[int] = None,
        field_cast: str = "",
    ) -> Dict[str, Any]:
        """Normalize lexical numeric data only after a complete bounded read."""

        op = str(op or "").strip()
        op = {"=": "==", "<>": "!="}.get(op, op)
        if missing_policy not in {"", "include", "exclude"}:
            return self._backend_expr_status_result("unsupported", reason="filter_missing_policy_invalid")
        datatype = field_cast or self._numeric_filter_datatype(attr, value_type) or "type.float"
        try:
            if field_cast:
                if field_cast not in NUMERIC_FIELD_CASTS or op not in {"==", "!=", "<", "<=", ">", ">="}:
                    raise _BackendExprUnsupported("numeric_field_cast_comparison_invalid")
                self._field_cast_bound(value, value_type)
            else:
                bounds = self._numeric_comparison_bounds("==" if op == "!=" else op, value, datatype)
        except _BackendExprUnsupported as exc:
            return self._backend_expr_status_result("unsupported", reason=str(exc))
        ids = list(member_ids)
        receipt = self.read_feature_values(
            {"op": "ids", "ids": ids}, attr,
            member_ids_complete=member_ids_complete, candidate_limit=candidate_limit,
            value_row_limit=value_row_limit,
            **({"preserve_rdf_terms": True} if field_cast else {}),
        )
        if not receipt.get("complete"):
            reason = str(receipt.get("reason") or "feature_read_backend_failed").replace("feature_read_", "numeric_filter_", 1)
            result = self._backend_expr_status_result(
                str(receipt.get("status") or "failed"), members=[], members_limited=True,
                reason=reason, debug=receipt.get("debug"),
            )
            result["complete"] = False
            return result
        if field_cast:
            evaluation = self._filter_engine_numeric_cast(receipt, field_cast=field_cast,
                op=op, value=value, value_type=value_type)
            if evaluation.get("complete") is not True:
                result = self._backend_expr_status_result(evaluation["status"], members=[],
                    members_limited=True, reason=evaluation["reason"], debug=evaluation["debug"])
                result["complete"] = False
                return result
            matched = {receipt["records"][index]["id"] for index in evaluation["matched_records"]}
            present = {row["id"] for row in receipt["records"] if row["present"]}
            if missing_policy == "include":
                matched.update({self._fb_id(identifier) for identifier in ids} - present)
            kept = sorted(matched)
            result = self._backend_expr_status_result("ok" if kept else "empty",
                expr={"op": "ids", "ids": kept}, members=kept,
                debug=dict(evaluation["debug"], value_read=receipt["debug"], datatype=datatype))
            result["complete"] = True
            return result
        comparators = {"=": operator.eq, "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}
        values_by_id: Dict[str, List[str]] = defaultdict(list)
        all_ids = {self._fb_id(identifier) for identifier in ids}
        for record in receipt["records"]:
            if record["present"]:
                values_by_id[record["id"]].append(record["value"])
        kept = []
        for identifier in sorted(all_ids):
            literals = values_by_id.get(identifier, [])
            matches = any(
                numeric is not None and all(comparators[comparison](numeric, bound) for comparison, bound in bounds)
                for numeric in (parse_numeric_decimal(literal) for literal in literals)
            )
            # != is an anti-match, including a missing field, just like the
            # existing NOT EXISTS compilation. It is not existential inequality.
            if (not matches if op == "!=" else matches or (not literals and missing_policy == "include")):
                kept.append(identifier)
        result = self._backend_expr_status_result(
            "ok" if kept else "empty", expr={"op": "ids", "ids": kept}, members=kept,
            debug=dict(receipt["debug"], strategy="bounded_numeric_normalization", datatype=datatype),
        )
        result["complete"] = True
        return result

    @observe_backend_expression("bounded_candidates", "backend_expr")
    def materialize_bounded_candidates(
        self, backend_expr: Dict[str, Any], *, candidate_limit: Optional[int] = None,
        page_after: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Read complete terminal candidate IDs, or disclose none of them.

        ``backend_expr`` must describe the full denotation, never a preview
        converted to VALUES. The budget bounds returned IDs, not backend work:
        a timeout still fails closed. No incidental ORDER BY, field-value read,
        or count query is added. Ordering required *inside* an explicit TopK is
        retained by the existing expression compiler to preserve its members.
        """
        import hashlib
        import json

        expression_digest = hashlib.sha256(
            json.dumps(backend_expr, sort_keys=True, separators=(",", ":"), default=str).encode()
        ).hexdigest()
        debug: Dict[str, Any] = {
            "backend_expression_digest": expression_digest,
            "query_count": 0,
            "strategy": "complete_bounded_candidates",
        }

        def receipt(status: str, *, members=None, reason: str = "") -> Dict[str, Any]:
            complete = status in {"ok", "empty"}
            output = list(members or ()) if complete else []
            return {
                "status": status, "complete": complete, "members": output,
                "members_limited": not complete,
                "exact_size": len(output) if complete else None,
                "reason": reason, "backend_expression_digest": expression_digest,
                "backend_expr": copy.deepcopy(backend_expr), "debug": dict(debug),
            }

        try:
            limit = int(candidate_limit if candidate_limit is not None else getattr(
                self, "_feature_read_candidate_limit", DEFAULT_FEATURE_READ_CANDIDATE_LIMIT,
            ))
            if limit <= 0:
                raise _BackendExprUnsupported("candidate_materialization_budget_invalid")
            debug["candidate_limit"] = limit
            if not isinstance(backend_expr, dict):
                raise _BackendExprUnsupported("candidate_materialization_expression_invalid")
            op = str(backend_expr.get("op") or "").strip().lower()
            pending = [backend_expr]
            while pending:
                node = pending.pop()
                if isinstance(node, dict):
                    if node.get("op") == "ids" and node.get("members_limited"):
                        return receipt("incomplete", reason="candidate_materialization_input_incomplete")
                    pending.extend(node.values())
                elif isinstance(node, (list, tuple)):
                    pending.extend(node)
            if (op == "ids" and backend_expr.get("ids") == []) or self._backend_top_limit(backend_expr) == 0:
                empty = receipt("empty")
                if page_after is not None:
                    empty.update(page_complete=True, exhausted=True, next_cursor="")
                return empty
            where = self._backend_execution_where(backend_expr, "?x", _BackendExprCompileContext())
            cursor_filter = ""
            if page_after is not None:
                if page_after:
                    cursor_filter = f" FILTER(STR(?x) > STR({self._fb_resource_term(page_after)}))"
                debug["strategy"] = "candidate_id_page"
            query = (
                PREFIX + "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\n"
                + f"SELECT DISTINCT ?x WHERE {{ {where}{cursor_filter} }}"
                + (" ORDER BY STR(?x)" if page_after is not None else "")
                + f" LIMIT {limit + 1}"
            )
        except _BoundedFieldReadError as exc:
            debug["read_debug"] = exc.receipt.get("debug") or {}
            return receipt(str(exc.receipt.get("status") or "failed"), reason=str(exc))
        except (ValueError, TypeError, _BackendExprUnsupported) as exc:
            return receipt("unsupported", reason=str(exc))
        debug["query_digest"] = hashlib.sha256(query.encode()).hexdigest()
        debug["query_count"] = 1
        try:
            rows = self._sparql_rows(query) or []
        except Exception as exc:
            debug["backend_error"] = str(exc)
            return receipt("failed", reason="candidate_materialization_backend_failed")
        if len(rows) > limit and page_after is None:
            # This is an overflow detector, not a preview to be intersected or
            # passed to NodeFeature. No partial identifiers enter the receipt.
            return receipt("incomplete", reason="candidate_materialization_budget_exceeded")
        members = set()
        ordered_members = []
        for row in rows:
            if not isinstance(row, (tuple, list)) or len(row) != 1 or not row[0]:
                return receipt("incomplete", reason="candidate_materialization_row_invalid")
            raw = str(row[0]).strip()
            identifier = self._fb_id(raw)
            if self._is_fb_id(identifier):
                members.add(identifier)
                ordered_members.append(identifier)
            elif self._is_fb_resource(raw):
                # Schema resources need an explicit namespace for the shared
                # bounded feature reader; bare dotted labels are not IDs.
                members.add("ns:" + identifier)
                ordered_members.append("ns:" + identifier)
            else:
                return receipt("incomplete", reason="candidate_materialization_id_invalid")
        if page_after is not None:
            keys = [self._fb_resource_term(identifier, full_iri=True) for identifier in ordered_members]
            if (len(rows) > limit + 1 or len(members) != len(rows) or keys != sorted(keys)
                    or (page_after and keys and keys[0] <= self._fb_resource_term(page_after, full_iri=True))):
                return receipt("incomplete", reason="candidate_page_order_or_cursor_invalid")
            exhausted = len(rows) <= limit
            output = ordered_members[:limit]
            result = receipt("ok" if output else "empty", members=output)
            result.update(page_complete=True, exhausted=exhausted,
                          next_cursor=output[-1] if output and not exhausted else "",
                          complete=exhausted and not page_after,
                          members_limited=not (exhausted and not page_after), exact_size=None)
            return result
        return receipt("ok" if members else "empty", members=sorted(members))

    @observe_backend_expression("materialize")
    def materialize_backend_expr(self, expr: Dict[str, Any], sample_limit: int = 2000) -> Dict[str, Any]:
        limit = max(1, int(sample_limit or 2000))
        op = str((expr or {}).get("op") or "").strip().lower()
        top_limit = self._backend_top_limit(expr)
        if top_limit == 0:
            return self._backend_expr_status_result(
                "empty",
                expr=expr,
                members=[],
                debug={"backend_expr_op": op, "sample_limit": limit, "top_limit": top_limit},
            )
        try:
            order_source = (expr.get("input") or {}) if op == "topk" and expr.get("include_ties") else expr
            order_expr = self._backend_find_order_expr(order_source)
            if order_expr and (order_expr.get("field_cast") or (
                    self._backend_order_kind(order_expr.get("attr"), order_expr.get("value_type")) == "numeric"
                    and not self._numeric_order_is_typed(order_expr))):
                return self._materialize_bounded_numeric_order(expr, order_expr, limit)
            # Keep numeric extrema as native RDF bindings in the existing
            # tied-extreme compiler. Serializing MIN/MAX and interpolating it
            # into a second query loses numeric identity/precision; Virtuoso
            # can also mis-optimize even a retyped float constant comparison.
            # Date/text retain their specialized materialization paths.
            numeric_ties = bool(
                order_expr
                and self._backend_order_kind(order_expr.get("attr"), order_expr.get("value_type")) == "numeric"
            )
            if op == "topk" and bool(expr.get("include_ties", False)) and not numeric_ties:
                return self._materialize_tied_topk(expr, limit)
            ctx = _BackendExprCompileContext()
            order_expr = self._backend_find_order_expr(expr)
            if order_expr:
                input_expr = order_expr.get("input")
                if not isinstance(input_expr, dict):
                    raise _BackendExprUnsupported("orderby_missing_input")
                where = self._backend_execution_where(input_expr, "?x", ctx)
                order_extra, encoded_order = self._backend_order_query_parts(order_expr, ctx, var="?x", input_where=where)
                select_aggs, order_clause = encoded_order.split("|", 1)
                query_limit = min(limit + 1, top_limit) if top_limit is not None and top_limit > 0 else limit + 1
                q = (
                    PREFIX
                    + "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\n"
                    + "SELECT DISTINCT ?x WHERE { "
                    + f"{{ SELECT ?x {select_aggs} WHERE {{ {order_extra} }} GROUP BY ?x }} "
                    + f"}} {order_clause} ASC(STR(?x)) LIMIT {query_limit}"
                )
            else:
                where = self._backend_execution_where(expr, "?x", ctx)
                query_limit = min(limit + 1, top_limit) if top_limit is not None and top_limit > 0 else limit + 1
                q = (
                    PREFIX
                    + "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\n"
                    + f"SELECT DISTINCT ?x WHERE {{ {where} }} "
                    + "ORDER BY ASC(STR(?x)) "
                    + f"LIMIT {query_limit}"
                )
            rows = self._sparql_rows(q) or []
            members = [_strip_ns(r[0]) for r in rows if r and r[0]]
            if not order_expr:
                members.sort()
            limited = len(members) > limit
            if limited:
                members = members[:limit]
            if top_limit is not None and top_limit >= 0:
                members = members[:top_limit]
                limited = limited and top_limit > limit
            self._profile_emit(
                "graph.backend_expr.materialize",
                op=op,
                output_size=len(members),
                limited=bool(limited),
                sample_limit=limit,
            )
            return self._backend_expr_status_result(
                "ok" if members else "empty",
                expr=expr,
                members=members,
                members_limited=bool(limited),
                debug={
                    "backend_expr_op": op,
                    "sample_limit": limit,
                    "query": q,
                },
            )
        except _BoundedFieldReadError as exc:
            result = self._backend_expr_status_result(
                str(exc.receipt.get("status") or "failed"), expr=expr, members_limited=True,
                reason=str(exc), debug={"read_debug": exc.receipt.get("debug") or {}},
            )
            result["complete"] = False
            return result
        except (ValueError, _BackendExprUnsupported) as exc:
            if str(exc) == "numeric_filter_requires_bounded_candidates" and op == "filter":
                source = expr.get("input") or {}
                if source.get("op") == "ids":
                    ids = source.get("ids") or []
                    complete = not bool(source.get("members_limited"))
                else:
                    candidates = self.materialize_bounded_candidates(source)
                    if candidates.get("complete") is not True:
                        result = self._backend_expr_status_result(
                            str(candidates.get("status") or "failed"), expr=expr,
                            members_limited=True, reason=candidates.get("reason"),
                            debug={"candidate_read": candidates.get("debug") or {}},
                        )
                        result["complete"] = False
                        return result
                    ids, complete = candidates["members"], True
                return self.filter_numeric_candidates(
                    ids, member_ids_complete=complete,
                    attr=expr.get("attr"), op=str(expr.get("filter_op") or expr.get("cmp_op") or "=="),
                    value=expr.get("value"), value_type=str(expr.get("value_type") or ""),
                    missing_policy=str(expr.get("missing_policy") or "exclude"),
                )
            return self._backend_expr_status_result(
                "unsupported",
                expr=expr,
                reason=str(exc),
                debug={"backend_expr_op": op, "sample_limit": limit},
            )
        except Exception as exc:
            return self._backend_expr_status_result(
                "failed",
                expr=expr,
                reason=str(exc),
                debug={"backend_expr_op": op, "sample_limit": limit},
            )

    @observe_backend_expression("probe")
    def probe_backend_expr(self, expr: Dict[str, Any]) -> bool:
        """Check existence without computing a deterministic set preview."""
        if not isinstance(expr, dict):
            return False
        if self._backend_top_limit(expr) == 0:
            return False
        where = None
        if str(expr.get("op") or "").strip().lower() not in {"orderby", "sort"}:
            try:
                where = self._backend_execution_where(expr, "?x", _BackendExprCompileContext())
            except _BoundedFieldReadError:
                return False
            except _BackendExprUnsupported:
                # Numeric normalization and specialized ranking retain their
                # existing bounded execution and validation requirements.
                pass
            except Exception:
                return False
        if where is None:
            result = self.materialize_backend_expr(expr, sample_limit=1)
            return str(result.get("status") or "").lower() == "ok" and bool(result.get("members"))
        query = PREFIX + "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\n" + f"SELECT ?x WHERE {{ {where} }} LIMIT 1"
        try:
            return any(row and row[0] for row in (self._sparql_rows(query) or []))
        except Exception:
            return False

    def count_backend_expr(self, expr: Dict[str, Any]) -> Dict[str, Any]:
        op = str((expr or {}).get("op") or "").strip().lower()
        try:
            ctx = _BackendExprCompileContext()
            where = self._backend_execution_where(expr, "?x", ctx)
            q = (
                PREFIX
                + "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\n"
                + f"SELECT (COUNT(DISTINCT ?x) AS ?count) WHERE {{ {where} }}"
            )
            rows = self._sparql_rows(q) or []
            if len(rows) != 1 or len(rows[0]) != 1:
                raise ValueError("backend_count_response_incomplete")
            raw = rows[0][0]
            try:
                value = int(str(raw).split("^^", 1)[0])
            except Exception:
                value = int(float(str(raw)))
            return {
                "status": "ok",
                "value": value,
                "backend_expr": expr,
                "debug": {"backend_expr_op": op, "query": q},
            }
        except _BoundedFieldReadError as exc:
            return {"status": str(exc.receipt.get("status") or "failed"), "value": None,
                    "backend_expr": expr, "reason": str(exc), "complete": False,
                    "debug": {"read_debug": exc.receipt.get("debug") or {}}}
        except (ValueError, _BackendExprUnsupported) as exc:
            return {
                "status": "unsupported",
                "value": None,
                "backend_expr": expr,
                "reason": str(exc),
                "debug": {"backend_expr_op": op, "reason": str(exc)},
            }
        except Exception as exc:
            return {
                "status": "failed",
                "value": None,
                "backend_expr": expr,
                "reason": str(exc),
                "debug": {"backend_expr_op": op, "reason": str(exc)},
            }

    def aggregate_feature_values(
        self,
        input_expr: Dict[str, Any],
        attr: Any,
    ) -> Dict[str, Any]:
        """Return every distinct feature value over the complete input set.

        Explicit IDs are evaluated in deterministic batches. Other supported
        backend expressions are compiled into one exact GROUP BY query, so a
        sampled materialization is never mistaken for the full denotation.
        """
        public_attr = str(attr or "").strip()
        attr_norm = self._backend_clean_attr(attr)
        canonical_name_projection = public_attr == "name"
        language_guard = (
            "FILTER(!isLiteral(?raw_value) || LANG(?raw_value) = '' "
            "|| LANGMATCHES(LANG(?raw_value), 'en')) "
            if canonical_name_projection
            else ""
        )
        if not isinstance(input_expr, dict):
            return {
                "status": "unsupported",
                "attr": attr_norm,
                "values": [],
                "distinct_count": 0,
                "reason": "feature_values_missing_input_expr",
            }
        if not attr_norm or self._backend_is_id_attr(attr_norm) or attr_norm == "overlap":
            return {
                "status": "unsupported",
                "attr": attr_norm,
                "values": [],
                "distinct_count": 0,
                "reason": "feature_values_attr_unsupported",
            }

        op = str(input_expr.get("op") or "").strip().lower()
        if op not in {"ids", "retrieve"}:
            try:
                rel = self._rel_term(attr_norm)
                started = time.perf_counter()
                ctx = _BackendExprCompileContext()
                where = self._backend_execution_where(input_expr, "?x", ctx)
                query = (
                    PREFIX
                    + "SELECT ?value (COUNT(DISTINCT ?x) AS ?frequency) WHERE { "
                    + f"{where} ?x {rel} ?raw_value . "
                    + language_guard
                    + "BIND(IF(isIRI(?raw_value), "
                    + "REPLACE(STR(?raw_value), '^http://rdf.freebase.com/ns/', ''), "
                    + "STR(?raw_value)) AS ?value) } "
                    + "GROUP BY ?value ORDER BY ?value"
                )
                rows = self._sparql_rows(query) or []
                frequencies: Dict[str, int] = defaultdict(int)
                for row in rows:
                    if not row or row[0] is None:
                        continue
                    value = _strip_ns(str(row[0]))
                    try:
                        frequency = int(str(row[1]).split("^^", 1)[0])
                    except Exception:
                        frequency = int(float(str(row[1]))) if len(row) > 1 else 0
                    frequencies[value] += max(0, frequency)
                values = [
                    {"value": value, "frequency": frequencies[value]}
                    for value in sorted(frequencies)
                ]
                self._profile_emit(
                    "graph.backend_expr.feature_values",
                    attr=attr_norm,
                    input_op=op,
                    query_count=1,
                    distinct_count=len(values),
                    duration_ms=(time.perf_counter() - started) * 1000.0,
                )
                return {
                    "status": "ok" if values else "empty",
                    "attr": attr_norm,
                    "values": values,
                    "distinct_count": len(values),
                    "backend_expr": input_expr,
                    "debug": {
                        "backend_expr_op": op,
                        "strategy": "compiled_complete_backend_expr",
                        "query_count": 1,
                        "queries": [query],
                    },
                }
            except _BoundedFieldReadError as exc:
                return {"status": str(exc.receipt.get("status") or "failed"), "attr": attr_norm,
                        "values": [], "distinct_count": 0, "complete": False,
                        "reason": str(exc), "debug": {"read_debug": exc.receipt.get("debug") or {}}}
            except (ValueError, _BackendExprUnsupported) as exc:
                return {
                    "status": "unsupported",
                    "attr": attr_norm,
                    "values": [],
                    "distinct_count": 0,
                    "backend_expr": input_expr,
                    "reason": str(exc),
                    "debug": {"backend_expr_op": op, "reason": str(exc)},
                }
            except Exception as exc:
                return {
                    "status": "failed",
                    "attr": attr_norm,
                    "values": [],
                    "distinct_count": 0,
                    "backend_expr": input_expr,
                    "reason": str(exc),
                    "debug": {"backend_expr_op": op, "reason": str(exc)},
                }

        raw_ids = input_expr.get("ids")
        if raw_ids is None and input_expr.get("anchor_id"):
            raw_ids = [input_expr.get("anchor_id")]
        if not isinstance(raw_ids, (list, tuple, set)):
            raw_ids = [raw_ids]
        ids: List[str] = []
        seen_ids: Set[str] = set()
        for raw_id in raw_ids:
            mid = str(raw_id or "").strip()
            if mid.startswith(("ns:", "fb:")):
                mid = mid[3:]
            if not self._is_fb_id(mid) or mid in seen_ids:
                continue
            seen_ids.add(mid)
            ids.append(mid)
        if not ids:
            return {
                "status": "unsupported",
                "attr": attr_norm,
                "values": [],
                "distinct_count": 0,
                "backend_expr": input_expr,
                "reason": "feature_values_missing_materialized_ids",
                "debug": {"backend_expr_op": op},
            }

        try:
            batch_size = max(
                1,
                int(os.getenv("FB_FEATURE_VALUE_BATCH_SIZE", "64") or "64"),
            )
        except (TypeError, ValueError):
            batch_size = 64
        try:
            rel = self._rel_term(attr_norm)
            started = time.perf_counter()
            frequencies: Dict[str, int] = defaultdict(int)
            queries: List[str] = []
            for offset in range(0, len(ids), batch_size):
                batch_ids = ids[offset : offset + batch_size]
                ctx = _BackendExprCompileContext()
                where = self._backend_expr_where(
                    {"op": "ids", "ids": batch_ids},
                    "?x",
                    ctx,
                )
                query = (
                    PREFIX
                    + "SELECT ?value (COUNT(DISTINCT ?x) AS ?frequency) WHERE { "
                    + f"{where} ?x {rel} ?raw_value . "
                    + language_guard
                    + "BIND(IF(isIRI(?raw_value), "
                    + "REPLACE(STR(?raw_value), '^http://rdf.freebase.com/ns/', ''), "
                    + "STR(?raw_value)) AS ?value) } "
                    + "GROUP BY ?value ORDER BY ?value"
                )
                queries.append(query)
                rows = self._sparql_rows(query) or []
                for row in rows:
                    if not row or row[0] is None:
                        continue
                    value = _strip_ns(str(row[0]))
                    try:
                        frequency = int(str(row[1]).split("^^", 1)[0])
                    except Exception:
                        frequency = int(float(str(row[1]))) if len(row) > 1 else 0
                    frequencies[value] += max(0, frequency)
            values = [
                {"value": value, "frequency": frequencies[value]}
                for value in sorted(frequencies)
            ]
            self._profile_emit(
                "graph.backend_expr.feature_values",
                attr=attr_norm,
                input_op=op,
                source_count=len(ids),
                query_count=len(queries),
                distinct_count=len(values),
                duration_ms=(time.perf_counter() - started) * 1000.0,
            )
            return {
                "status": "ok" if values else "empty",
                "attr": attr_norm,
                "values": values,
                "distinct_count": len(values),
                "backend_expr": input_expr,
                "debug": {
                    "backend_expr_op": op,
                    "strategy": "chunked_complete_member_values",
                    "source_count": len(ids),
                    "batch_size": batch_size,
                    "query_count": len(queries),
                    "queries": queries,
                },
            }
        except (ValueError, _BackendExprUnsupported) as exc:
            return {
                "status": "unsupported",
                "attr": attr_norm,
                "values": [],
                "distinct_count": 0,
                "backend_expr": input_expr,
                "reason": str(exc),
                "debug": {"backend_expr_op": op, "reason": str(exc)},
            }
        except Exception as exc:
            return {
                "status": "failed",
                "attr": attr_norm,
                "values": [],
                "distinct_count": 0,
                "backend_expr": input_expr,
                "reason": str(exc),
                "debug": {"backend_expr_op": op, "reason": str(exc)},
            }

    @staticmethod
    def supports_typed_action(name: str) -> bool:
        return name in {"Compare", "Project"}

    def _binding_expression_path(
        self, root_expr: Dict[str, Any], path: List[str], handles: Dict[str, Any],
    ) -> List[Any]:
        """Resolve a public dependency path to a precise expression occurrence.

        Set IDs name occurrences through the runtime dependency graph, not
        value equality, a guessed matching subexpression or a gold variable.
        Paths may cross positive joins, scalar filters and ranked selections.
        Ranking rejoins only the selected IDs to their original witnesses;
        subtraction and disjunction remain unsupported scope boundaries.
        """
        node = root_expr
        address: List[Any] = []
        for parent_id, child_id in zip(path, path[1:]):
            parent = handles.get(parent_id) or {}
            dependencies = list(parent.get("requires") or [])
            indexes = [i for i, value in enumerate(dependencies) if str(value) == child_id]
            if len(indexes) != 1:
                raise _BackendExprUnsupported("binding_path_not_unique_dependency")
            index = indexes[0]
            op = str(node.get("op") or "")
            if op == "intersect":
                edge = ["inputs", index]
            elif op == "hop" and index == 0:
                edge = ["src_expr"]
            elif op in {"filter", "binding_compare", "binding_project", "orderby", "sort", "topk"} and index == 0:
                edge = ["input"]
            else:
                raise _BackendExprUnsupported("binding_path_crosses_projection_boundary")
            try:
                for key in edge:
                    node = node[key]
            except (KeyError, IndexError, TypeError):
                raise _BackendExprUnsupported("binding_path_expression_missing") from None
            if not isinstance(node, dict):
                raise _BackendExprUnsupported("binding_path_expression_missing")
            child = handles.get(child_id) or {}
            if node != child.get("backend_expr"):
                # A preview, optimized projected result, or subsequently changed
                # handle must never stand in for the original joint binding.
                raise _BackendExprUnsupported("binding_path_expression_mismatch")
            address.extend(edge)
        return address

    def execute_typed_action(
        self, name: str, args: Dict[str, Any], *, input_handles: Dict[str, Any],
        sample_limit: int = 2000,
    ) -> Dict[str, Any]:
        """Compile same-path comparison/projection through the shared backend."""
        from tot.protocol.actions import action_registry

        if name not in {"Compare", "Project"} or args.get("mode") != "same_path":
            return {"status": "unsupported", "kind": "entity_set",
                    "reason": "freebase_typed_action_mode_unsupported"}
        try:
            action_registry.validate_structure({"name": name, "args": args})
            handles = input_handles.get("by_id") or {}
            root = handles.get(args["from_set"]) or {}
            expr = root.get("backend_expr")
            if not isinstance(expr, dict):
                raise _BackendExprUnsupported("binding_root_expression_missing")
            if root.get("handle_kind", "entity_set") != "entity_set":
                raise _BackendExprUnsupported("binding_comparison_requires_entity_set")
            keys = ("left_path", "right_path") if name == "Compare" else ("binding_path",)
            paths = {key: self._binding_expression_path(expr, args[key], handles) for key in keys}
            compared = {"op": "binding_compare" if name == "Compare" else "binding_project",
                        "input": copy.deepcopy(expr), **paths}
            if name == "Compare":
                compared["comparison"] = "=" if args["op"] in {"=", "=="} else "!="
            execution = compared
            scope = input_handles.get("execution_scope") or {}
            members = scope.get("member_ids") if isinstance(scope, dict) else None
            if (name == "Compare" and isinstance(members, (list, tuple))
                    and len(members) == 1
                    and scope.get("member_ids_complete") is True
                    and scope.get("backend_expr") == expr
                    and all(self._is_fb_id(member) for member in members)):
                # Constrain output IDs without replacing their joint witnesses.
                # Publish the original expression for later path consumers.
                execution = self._build_setop_expr("Intersect", {}, [
                    {"op": "ids", "ids": list(members)}, compared,
                ])["backend_expr"]
            result = self.materialize_backend_expr(execution, sample_limit=sample_limit)
            status = result["status"]
            members = list(result.get("members") or [])
            limited = bool(result.get("members_limited"))
            return {"status": status, "kind": "entity_set", "items": members,
                    "exact_size": len(members), "size_exact": not limited, "limited": limited,
                    "backend_expr": compared, "reason": result.get("reason", ""),
                    "provenance": {"contract": "path_binding_compare_v1",
                                   "comparison": compared.get("comparison"),
                                   "semantics": "exists_joint_witness_then_project"},
                    "debug": result.get("debug") or {}}
        except (ValueError, KeyError, TypeError) as exc:
            return {"status": "unsupported", "kind": "entity_set", "reason": str(exc)}

    def _build_setop_expr(
        self,
        name: str,
        args: Dict[str, Any],
        input_exprs: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        name_norm = str(name or "").strip()
        input_exprs = [expr for expr in (input_exprs or []) if isinstance(expr, dict)]
        if name_norm in {"Filter", "OrderBy", "TopK"} and len(input_exprs) != 1:
            return self._backend_expr_status_result(
                "unsupported",
                reason=f"{name_norm} requires exactly one input backend_expr",
            )
        if name_norm in {"Union", "Intersect", "Diff"} and len(input_exprs) < 2:
            return self._backend_expr_status_result(
                "unsupported",
                reason=f"{name_norm} requires at least two input backend_exprs",
            )
        if name_norm == "Filter":
            expr = {
                "op": "filter",
                "input": input_exprs[0],
                "attr": args.get("attr"),
                "filter_op": args.get("op"),
                "value": args.get("value"),
                "value_type": args.get("value_type"),
                "overlap_ops": args.get("overlap_ops"),
                "missing_policy": args.get("missing_policy"),
                "numeric_storage": args.get("numeric_storage"),
            }
            if args.get("dynamic_bounds") is not None:
                expr["dynamic_bounds"] = copy.deepcopy(args["dynamic_bounds"])
            if args.get("reference_expr") is not None:
                expr["reference_expr"] = copy.deepcopy(args["reference_expr"])
        elif name_norm == "ClassSet":
            if input_exprs:
                return self._backend_expr_status_result("unsupported", reason="classset_unexpected_inputs")
            expr = {"op": "class", "type": args.get("class_id") or args.get("type")}
        elif name_norm == "OrderBy":
            direction = str(args.get("dir") or "ASC").upper()
            if direction not in {"ASC", "DESC"}:
                return self._backend_expr_status_result("unsupported", reason="orderby_dir_invalid")
            value_type, datatype_source = self._backend_order_datatype(
                args.get("attr"),
                args.get("value_type"),
            )
            expr = {
                "op": "orderby",
                "input": input_exprs[0],
                "attr": args.get("attr"),
                "dir": direction,
                "value_type": value_type,
                "datatype_source": datatype_source,
            }
            if args.get("numeric_storage") is not None:
                expr["numeric_storage"] = args["numeric_storage"]
        elif name_norm == "TopK":
            try:
                k = int(args.get("k", 1))
            except Exception:
                return self._backend_expr_status_result("unsupported", reason="topk_invalid_k")
            if k < 0:
                return self._backend_expr_status_result("unsupported", reason="topk_invalid_k")
            expr = {
                "op": "topk",
                "input": input_exprs[0],
                "k": k,
                "include_ties": bool(args.get("include_ties", False)),
            }
        elif name_norm in {"Union", "Intersect", "Diff"}:
            expr = {"op": name_norm.lower(), "inputs": input_exprs}
        else:
            return self._backend_expr_status_result("unsupported", reason=f"unsupported setop: {name_norm}")
        if name_norm in {"Filter", "OrderBy"} and args.get("field_cast") is not None:
            expr["field_cast"] = args["field_cast"]
        return self._backend_expr_status_result("deferred", expr=expr)

    def compose_setop_expr(
        self, name: str, args: Dict[str, Any], input_exprs: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Validate and retain an expression without issuing a preview query."""

        result = self._build_setop_expr(name, args, input_exprs)
        if result["status"] != "deferred":
            return result
        expr = result["backend_expr"]
        try:
            ctx = _BackendExprCompileContext()
            ctx.validate_only = True
            self._backend_expr_where(expr, ctx=ctx)
            if name == "OrderBy":
                self._rel_term(self._backend_clean_attr(expr.get("attr")))
                if not expr.get("field_cast"):
                    self._backend_order_kind(expr.get("attr"), expr.get("value_type"))
        except (ValueError, _BackendExprUnsupported) as exc:
            return self._backend_expr_status_result("unsupported", expr=expr, reason=str(exc))
        result["debug"].update({
            "backend_expr_op": expr["op"], "strategy": "deferred_until_topk" if name == "OrderBy" else "backend_expression_only",
            "query_count": 0,
        })
        if name == "OrderBy":
            result["debug"].update(value_type=expr["value_type"], datatype_source=expr["datatype_source"])
        return result

    def execute_setop_expr(
        self, name: str, args: Dict[str, Any], input_exprs: List[Dict[str, Any]],
        sample_limit: int = 2000,
    ) -> Dict[str, Any]:
        result = self._build_setop_expr(name, args, input_exprs)
        if result["status"] != "deferred":
            return result
        return self.materialize_backend_expr(result["backend_expr"], sample_limit=sample_limit)

    def compose_orderby_expr(
        self,
        input_expr: Dict[str, Any],
        *,
        attr: Any,
        direction: Any = "ASC",
        value_type: Any = None,
    ) -> Dict[str, Any]:
        return self.compose_setop_expr(
            "OrderBy", {"attr": self._backend_clean_attr(attr), "dir": direction, "value_type": value_type}, [input_expr],
        )

    # 4) 通用 FILTER（含 overlap）
    def filter(
        self,
        items: Union[Iterable[str], List[Dict[str, Any]]],
        attr: str,
        op: str,
        value: Any,
    ) -> Union[Set[str], List[Dict[str, Any]]]:
        if attr == "overlap" and isinstance(value, (tuple, list)) and len(value) == 4:
            a, b, l, r = value
            return self.filter_interval_overlap(items, a, b, l, r)
        return self.filter_value(items, attr, op, value)

    def filter_value(
        self,
        items: Union[Iterable[str], List[Dict[str, Any]]],
        predicate: str,
        op: str,
        value: str,
    ) -> Union[Set[str], List[Dict[str, Any]]]:
        t0 = time.perf_counter()
        pred = str(predicate)
        op_norm = str(op or "").strip()
        raw_value = value
        value = self._canonical_filter_value(pred, raw_value)

        def _should_fallback_contains() -> bool:
            if not getattr(self, "enable_filter_icontains_fallback", False):
                return False
            if op_norm != "==":
                return False
            if pred in {"id", "mid", "node_id"}:
                return False
            s = "" if raw_value is None else str(raw_value).strip()
            if not s:
                return False
            if s.startswith(("m.", "g.", "ns:m.", "ns:g.")):
                return False
            if _as_number(s) is not None:
                return False
            if _as_datetime(s) is not None:
                return False
            # Avoid extremely broad matches on tiny tokens.
            alnum = re.sub(r"[^0-9A-Za-z]+", "", s)
            return len(alnum) >= 3

        def _keep(lhs) -> bool:
            return _op_compare(lhs, op_norm, value)

        def _keep_fallback(lhs) -> bool:
            return _op_compare(lhs, "icontains", "" if raw_value is None else str(raw_value))

        if isinstance(items, list) and items and isinstance(items[0], dict):
            kept: List[Dict[str, Any]] = []
            for rec in items:
                lhs = _get_from_record_or_node(self, rec, pred)
                if _keep(lhs):
                    kept.append(rec)
            if kept or not _should_fallback_contains():
                self._profile_emit(
                    "graph.filter_value",
                    attr=pred,
                    op=op_norm,
                    input_size=len(items),
                    output_size=len(kept),
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                    record_mode=True,
                )
                return kept
            kept2: List[Dict[str, Any]] = []
            for rec in items:
                lhs = _get_from_record_or_node(self, rec, pred)
                if _keep_fallback(lhs):
                    kept2.append(rec)
            self._profile_emit(
                "graph.filter_value",
                attr=pred,
                op=op_norm,
                input_size=len(items),
                output_size=len(kept2),
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                record_mode=True,
                fallback_icontains=True,
            )
            return kept2

        out: Set[str] = set()
        id_like_keys = {"id", "mid", "node_id"}
        for nid in set(map(str, items)):
            if pred in id_like_keys:
                lhs = nid.replace("ns:", "") if nid.startswith("ns:") else nid
            else:
                nid_norm = nid.replace("ns:", "") if nid.startswith("ns:") else nid
                lhs = _get_from_record_or_node(self, nid_norm, pred)
            if _keep(lhs):
                out.add(nid)
        if out or not _should_fallback_contains():
            self._profile_emit(
                "graph.filter_value",
                attr=pred,
                op=op_norm,
                input_size=len(set(map(str, items))),
                output_size=len(out),
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                record_mode=False,
            )
            return out
        out2: Set[str] = set()
        for nid in set(map(str, items)):
            if pred in id_like_keys:
                lhs = nid.replace("ns:", "") if nid.startswith("ns:") else nid
            else:
                nid_norm = nid.replace("ns:", "") if nid.startswith("ns:") else nid
                lhs = _get_from_record_or_node(self, nid_norm, pred)
            if _keep_fallback(lhs):
                out2.add(nid)
        self._profile_emit(
            "graph.filter_value",
            attr=pred,
            op=op_norm,
            input_size=len(set(map(str, items))),
            output_size=len(out2),
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            record_mode=False,
            fallback_icontains=True,
        )
        return out2

    def filter_interval_overlap(
        self,
        items: Union[Iterable[str], List[Dict[str, Any]]],
        start_pred: str,
        end_pred: str,
        q_start: str,
        q_end: str,
        start_op: str = "<=",
        end_op: str = ">=",
    ) -> Union[Set[str], List[Dict[str, Any]]]:
        t0 = time.perf_counter()
        start_op = str(start_op or "<=").strip()
        end_op = str(end_op or ">=").strip()
        if start_op not in {"<", "<="} or end_op not in {">", ">="}:
            raise ValueError("invalid interval overlap comparison operators")
        ql = _as_datetime(q_start) or _as_datetime(q_start + "-01-01") or _as_datetime(q_start + "-01")
        qr = _as_datetime(q_end) or _as_datetime(q_end + "-12-31") or _as_datetime(q_end + "-12")

        def _scalar(x: Any) -> Optional[str]:
            if x is None:
                return None
            if isinstance(x, (list, tuple, set)):
                for it in x:
                    if it is None:
                        continue
                    s = str(it).strip()
                    if s:
                        return s
                return None
            s = str(x).strip()
            return s or None

        def _ok(lhs_start: Any, lhs_end: Any) -> bool:
            ls = _as_datetime(_scalar(lhs_start))
            le = _as_datetime(_scalar(lhs_end))
            cond1 = True if ls is None or qr is None else (ls < qr if start_op == "<" else ls <= qr)
            cond2 = True if le is None or ql is None else (le > ql if end_op == ">" else le >= ql)
            return cond1 and cond2

        if isinstance(items, list) and items and isinstance(items[0], dict):
            kept: List[Dict[str, Any]] = []
            for rec in items:
                s = _get_from_record_or_node(self, rec, start_pred)
                e = _get_from_record_or_node(self, rec, end_pred)
                if _ok(s, e):
                    kept.append(rec)
            self._profile_emit(
                "graph.filter_interval_overlap",
                start_attr=str(start_pred),
                end_attr=str(end_pred),
                input_size=len(items),
                output_size=len(kept),
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                record_mode=True,
            )
            return kept

        out: Set[str] = set()
        for nid in set(map(str, items)):
            nid_norm = nid.replace("ns:", "") if nid.startswith("ns:") else nid
            s = _get_from_record_or_node(self, nid_norm, start_pred)
            e = _get_from_record_or_node(self, nid_norm, end_pred)
            if _ok(s, e):
                out.add(nid)
        self._profile_emit(
            "graph.filter_interval_overlap",
            start_attr=str(start_pred),
            end_attr=str(end_pred),
            input_size=len(set(map(str, items))),
            output_size=len(out),
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            record_mode=False,
        )
        return out

    # 5) 排序 + TopK
    def order_by(self, items: Union[Iterable[str], List[Dict[str, Any]]], attr: str, direction: str = "ASC"):
        reverse = str(direction).upper().startswith("D")

        def _key(it):
            v = _get_from_record_or_node(self, it, attr)
            # 多值：ASC 取最小，DESC 取最大
            if isinstance(v, (list, tuple, set)):
                keys = [_cmp_key_for_value(x) for x in v]
                return (max(keys) if reverse else min(keys)) if keys else (3, None)
            return _cmp_key_for_value(v)

        arr = list(items)
        arr.sort(key=_key, reverse=reverse)
        return arr

    def topk(self, items: Union[Iterable[str], List[Dict[str, Any]]], k: int):
        return list(items)[: max(0, int(k))]

    # 向后兼容：等价于 order_by + topk
    def sort_topk(self, items, attr: str, k: int, direction: str = "DESC"):
        return self.topk(self.order_by(items, attr, direction=direction), k)

    # 6) 集合运算
    def union(self, a: Union[Iterable[str], List[Dict[str, Any]]], b: Union[Iterable[str], List[Dict[str, Any]]]):
        return self.set_union(a, b)

    def intersect(self, a: Union[Iterable[str], List[Dict[str, Any]]], b: Union[Iterable[str], List[Dict[str, Any]]]):
        return self.set_intersect(a, b)

    def diff(self, a: Union[Iterable[str], List[Dict[str, Any]]], b: Union[Iterable[str], List[Dict[str, Any]]]):
        return self.set_diff(a, b)

    def set_union(
        self, a: Union[Iterable[str], List[Dict[str, Any]]], b: Union[Iterable[str], List[Dict[str, Any]]]
    ) -> Union[Set[str], List[Dict[str, Any]]]:
        if isinstance(a, list) and a and isinstance(a[0], dict):
            idx: Dict[str, Dict[str, Any]] = {}
            def _add(lst: List[Dict[str, Any]]):
                for rec in lst:
                    key = str(rec.get("to") or rec.get("mid") or rec.get("src") or "")
                    if key and key not in idx:
                        idx[key] = rec
            _add(a)
            if isinstance(b, list):
                _add(b)
            return list(idx.values())
        return set(set(map(str, a)) | set(map(str, b)))

    def set_intersect(
        self, a: Union[Iterable[str], List[Dict[str, Any]]], b: Union[Iterable[str], List[Dict[str, Any]]]
    ) -> Union[Set[str], List[Dict[str, Any]]]:
        if isinstance(a, list) and a and isinstance(a[0], dict):
            bs: Set[str] = set()
            if isinstance(b, list):
                for rec in b:
                    key = str(rec.get("to") or rec.get("mid") or rec.get("src") or "")
                    if key:
                        bs.add(key)
            kept: List[Dict[str, Any]] = []
            for rec in a:
                key = str(rec.get("to") or rec.get("mid") or rec.get("src") or "")
                if key and key in bs:
                    kept.append(rec)
            return kept
        if isinstance(a, list):
            bs: Set[str] = set()
            if isinstance(b, list) and b:
                if isinstance(b[0], dict):
                    for rec in b:
                        key = str(rec.get("to") or rec.get("mid") or rec.get("src") or "")
                        if key:
                            bs.add(key)
                else:
                    bs = set(map(str, b))
            else:
                bs = set(map(str, b))
            return [x for x in a if str(x) in bs]
        return set(set(map(str, a)) & set(map(str, b)))

    def set_diff(
        self, a: Union[Iterable[str], List[Dict[str, Any]]], b: Union[Iterable[str], List[Dict[str, Any]]]
    ) -> Union[Set[str], List[Dict[str, Any]]]:
        if isinstance(a, list) and a and isinstance(a[0], dict):
            remove: Set[str] = set()
            if isinstance(b, list):
                for rec in b:
                    key = str(rec.get("to") or rec.get("mid") or rec.get("src") or "")
                    if key:
                        remove.add(key)
            kept: List[Dict[str, Any]] = []
            for rec in a:
                key = str(rec.get("to") or rec.get("mid") or rec.get("src") or "")
                if key and key not in remove:
                    kept.append(rec)
            return kept
        if isinstance(a, list):
            remove: Set[str] = set()
            if isinstance(b, list) and b:
                if isinstance(b[0], dict):
                    for rec in b:
                        key = str(rec.get("to") or rec.get("mid") or rec.get("src") or "")
                        if key:
                            remove.add(key)
                else:
                    remove = set(map(str, b))
            else:
                remove = set(map(str, b))
            return [x for x in a if str(x) not in remove]
        return set(set(map(str, a)) - set(map(str, b)))

    # 7) Node Feature（与最小原语同名）
    def node_feature(self, items: Union[Iterable[str], List[Dict[str, Any]]], attr: str, scope: str = "to") -> List[str]:
        out: List[str] = []
        items = list(items)
        if not items:
            return out
        if isinstance(items[0], dict):
            for rec in items:
                if scope == "mid":
                    v = (rec.get("mid_features") or {}).get(attr)
                    if v is None and rec.get("mid"):
                        self._ensure_feature(str(rec["mid"]), attr)
                        mf = (self._get_node_data(str(rec["mid"])) or {}).get("features", {}) or {}
                        v = mf.get(attr)
                    out.append(v)
                elif scope == "src":
                    data = self._get_node_data(str(rec.get("src",""))) or {}
                    feats = (data.get("features") or {})
                    v = feats.get(attr)
                    if v is None and rec.get("src"):
                        self._ensure_feature(str(rec["src"]), attr)
                        feats = (self._get_node_data(str(rec["src"])) or {}).get("features", {}) or {}
                        v = feats.get(attr)
                    out.append(v)
                else:
                    tf = rec.get("to_features")
                    if tf is None and rec.get("to"):
                        data = self._get_node_data(str(rec["to"])) or {}
                        tf = data.get("features") or {}
                        rec["to_features"] = tf
                    v = (tf or {}).get(attr)
                    if v is None and rec.get("to"):
                        self._ensure_feature(str(rec["to"]), attr)
                        data2 = self._get_node_data(str(rec["to"])) or {}
                        v = (data2.get("features") or {}).get(attr)
                    out.append(v)
            # 展示用途：若值为列表，取第一项，剔除空
            norm = []
            for x in out:
                if isinstance(x, (list, tuple)):
                    if x: norm.append(x[0])
                elif x is not None:
                    norm.append(x)
            return norm
        else:
            for nid in items:
                data = self._get_node_data(str(nid)) or {}
                feats = (data.get("features") or {})
                val = feats.get(attr)
                if val is None:
                    self._ensure_feature(str(nid), attr)
                    feats = (self._get_node_data(str(nid)) or {}).get("features", {}) or {}
                    val = feats.get(attr)
                if isinstance(val, (list, tuple)):
                    if val:
                        out.append(val[0])
                elif val is not None:
                    out.append(val)
            return out

    # 8) 额外保留（可用于答案输出）
    def project_node(self, items: Union[Iterable[str], List[Dict[str, Any]]], which: str = "auto") -> List[str]:
        out: List[str] = []
        if isinstance(items, list) and items and isinstance(items[0], dict):
            for rec in items:
                pick = which if which in ("to","mid","src") else "to"
                node_id = rec.get(pick)
                if not node_id:
                    continue
                data = self._get_node_data(str(node_id)) or {}
                name = (data.get("features") or {}).get("name") or str(node_id)
                if isinstance(name, list):
                    name = (name[0] if name else "")
                out.append(name or str(node_id))
            return out
        for nid in set(map(str, items)):
            data = self._get_node_data(nid) or {}
            name = (data.get("features") or {}).get("name")
            if isinstance(name, list):
                name = (name[0] if name else "")
            out.append(name or nid)
        return out

    def project_property(self, items: Union[Iterable[str], List[Dict[str, Any]]], predicate: str, prefer: str = "auto") -> List[str]:
        pred = str(predicate)
        out: List[str] = []
        if isinstance(items, list) and items and isinstance(items[0], dict):
            for rec in items:
                if prefer in ("auto","mid"):
                    v = (rec.get("mid_features") or {}).get(pred)
                    if isinstance(v, list): v = (v[0] if v else None)
                    if v is not None:
                        out.append(v); continue
                if prefer in ("auto","to"):
                    tf = rec.get("to_features")
                    if tf is None and "to" in rec:
                        data = self._get_node_data(str(rec["to"])) or {}
                        tf = data.get("features") or {}
                        rec["to_features"] = tf
                    v = (tf or {}).get(pred)
                    if isinstance(v, list): v = (v[0] if v else None)
                    if v is not None:
                        out.append(v); continue
                if "src" in rec:
                    df = self._get_node_data(str(rec["src"])) or {}
                    v = (df.get("features") or {}).get(pred)
                    if isinstance(v, list): v = (v[0] if v else None)
                    if v is not None:
                        out.append(v)
            return out
        for nid in set(map(str, items)):
            data = self._get_node_data(nid) or {}
            v = (data.get("features") or {}).get(pred)
            if isinstance(v, list): v = (v[0] if v else None)
            if v is not None:
                out.append(v)
        return out


    # ---- 首字母大写的别名（供上层动态分发）----
    Retrieve  = retrieve
    Follow    = follow

    # 关键：Filter 绑定到“含 overlap 的通用 filter()”
    Filter    = filter
    FilterValue = filter_value
    FilterIntervalOverlap = filter_interval_overlap

    OrderBy   = order_by
    TopK      = topk
    Union     = union
    Intersect = intersect
    Diff      = diff
    NodeFeature = node_feature


__all__ = ["FBGraphFuncs"]
