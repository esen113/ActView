from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

try:
    import requests
    from requests import Timeout as _HTTPTimeout
except Exception:  # pragma: no cover - optional dependency in some test envs
    requests = None  # type: ignore
    _HTTPTimeout = Exception  # type: ignore


PREFIX = """PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX p: <http://www.wikidata.org/prop/>
PREFIX ps: <http://www.wikidata.org/prop/statement/>
PREFIX pq: <http://www.wikidata.org/prop/qualifier/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX schema: <http://schema.org/>
PREFIX wikibase: <http://wikiba.se/ontology#>
PREFIX bd: <http://www.bigdata.com/rdf#>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
"""


class _BackendExprUnsupported(Exception):
    pass


class _BackendExprCompileContext:
    def __init__(self) -> None:
        self._idx = 0

    def var(self, prefix: str = "v") -> str:
        self._idx += 1
        return f"?{prefix}{self._idx}"


class _NodeIndexProxy:
    def __init__(self, parent: "WikidataGraphFuncs") -> None:
        self.parent = parent

    def get(self, key: str, default=None):
        data = self.parent._get_node_data(key)
        return data if data is not None else default

    def __contains__(self, key: str) -> bool:
        return self.get(key) is not None


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _dedupe(seq: Iterable[Any]) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for x in seq:
        s = str(x or "").strip()
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def _as_number(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        s = str(x).strip()
        if not s:
            return None
        return float(s)
    except Exception:
        return None


class WikidataGraphFuncs:
    """HTTP SPARQL graph funcs for Wikidata.

    This mirrors the small runtime surface GraphAgent needs from FBGraphFuncs,
    but keeps Wikidata-specific ID, statement-node, and property semantics
    isolated behind kg_backend=wikidata_sparql.
    """

    def __init__(
        self,
        *,
        sparql_url: Optional[str] = None,
        cache_dir: Optional[str] = None,
        http_timeout: Optional[int] = None,
        http_max_retry: Optional[int] = None,
    ) -> None:
        self.sparql_url = (
            sparql_url
            or os.getenv("WIKIDATA_SPARQL_URL")
            or "https://query.wikidata.org/sparql"
        )
        self._http_timeout = int(http_timeout or os.getenv("WIKIDATA_HTTP_TIMEOUT", "20"))
        self._http_max_retry = int(http_max_retry or os.getenv("WIKIDATA_HTTP_MAX_RETRY", "1"))
        self._node_triple_limit = int(os.getenv("WIKIDATA_MAX_TRIPLES_PER_NODE", "500"))
        self._hop_limit = int(os.getenv("WIKIDATA_HOP_PER_STEP_LIMIT", "500"))
        self._cache_enabled = _env_flag("WIKIDATA_CACHE", True)
        root = cache_dir or os.getenv("WIKIDATA_CACHE_DIR") or os.path.join(".cache", "wikidata")
        self.cache_dir = Path(root)
        self.query_cache_dir = self.cache_dir / "sparql"
        self.property_cache_dir = self.cache_dir / "properties"
        if self._cache_enabled:
            self.query_cache_dir.mkdir(parents=True, exist_ok=True)
            self.property_cache_dir.mkdir(parents=True, exist_ok=True)

        self._http = None
        if requests is not None:
            sess = requests.Session()
            sess.headers.update(
                {
                    "Accept": "application/sparql-results+json",
                    "User-Agent": os.getenv(
                        "WIKIDATA_USER_AGENT",
                        "ToT-WikidataGraphFuncs/0.1 (KGQA research; local cache)",
                    ),
                }
            )
            self._http = sess

        self.graph_index = _NodeIndexProxy(self)
        self._node_cache: Dict[str, Dict[str, Any]] = {}
        self._label_cache: Dict[str, str] = {}
        self._property_info_cache: Dict[str, Dict[str, Any]] = {}
        self.rel_types: List[str] = []
        self.reverse_map: Dict[str, str] = {}

    # ---------- Canonicalization ----------
    @classmethod
    def canonical_id(cls, value: Any) -> str:
        s = str(value or "").strip()
        if not s:
            return ""
        s = s.strip("<>")
        if s.startswith("http://www.wikidata.org/entity/statement/"):
            return "wds:" + s.rsplit("/", 1)[-1]
        if s.startswith("http://www.wikidata.org/entity/"):
            return "wd:" + s.rsplit("/", 1)[-1]
        if s.startswith("http://www.wikidata.org/prop/direct/"):
            return "wdt:" + s.rsplit("/", 1)[-1]
        if s.startswith("http://www.wikidata.org/prop/statement/"):
            return "ps:" + s.rsplit("/", 1)[-1]
        if s.startswith("http://www.wikidata.org/prop/qualifier/"):
            return "pq:" + s.rsplit("/", 1)[-1]
        if s.startswith("http://www.wikidata.org/prop/"):
            return "p:" + s.rsplit("/", 1)[-1]
        if re.match(r"^Q\d+$", s):
            return f"wd:{s}"
        if re.match(r"^P\d+$", s):
            return f"wdt:{s}"
        return s

    @staticmethod
    def _is_entity_id(value: Any) -> bool:
        s = WikidataGraphFuncs.canonical_id(value)
        return bool(re.match(r"^wd:Q\d+$", s))

    @staticmethod
    def _is_statement_id(value: Any) -> bool:
        s = WikidataGraphFuncs.canonical_id(value)
        return s.startswith("wds:") or s.startswith("http://www.wikidata.org/entity/statement/")

    @staticmethod
    def _is_node_id(value: Any) -> bool:
        s = WikidataGraphFuncs.canonical_id(value)
        return WikidataGraphFuncs._is_entity_id(s) or WikidataGraphFuncs._is_statement_id(s)

    @classmethod
    def _term(cls, value: Any) -> str:
        s = cls.canonical_id(value)
        if re.match(r"^wd:Q\d+$", s):
            return s
        if s.startswith("wds:"):
            return s
        if s.startswith("http://"):
            return f"<{s}>"
        raise ValueError(f"not a Wikidata node id: {value}")

    @classmethod
    def _rel_term(cls, rel: Any) -> str:
        s = cls.canonical_id(rel)
        if re.match(r"^(wdt|p|ps|pq):P\d+$", s):
            return s
        if s in {"rdfs:label", "schema:description"}:
            return s
        if s.startswith("http://"):
            return f"<{s}>"
        raise _BackendExprUnsupported(f"wikidata_relation_invalid:{rel}")

    @classmethod
    def _path_term(cls, path: Any) -> str:
        if isinstance(path, str):
            return cls._rel_term(path)
        if not isinstance(path, dict):
            raise _BackendExprUnsupported("wikidata_path_invalid")
        op = str(path.get("op") or "rel").strip().lower()
        if op == "rel":
            return cls._rel_term(path.get("rel") or path.get("relation"))
        if op in {"seq", "alt"}:
            items = path.get("items") or []
            if not isinstance(items, (list, tuple)) or not items:
                raise _BackendExprUnsupported(f"wikidata_path_{op}_empty")
            joiner = "/" if op == "seq" else "|"
            return "(" + joiner.join(cls._path_term(item) for item in items) + ")"
        if op == "inv":
            return "^(" + cls._path_term(path.get("item")) + ")"
        if op == "mod":
            modifier = str(path.get("mod") or "").strip()
            if modifier not in {"*", "+", "?"}:
                raise _BackendExprUnsupported("wikidata_path_modifier_invalid")
            return "(" + cls._path_term(path.get("item")) + ")" + modifier
        raise _BackendExprUnsupported(f"wikidata_path_op_unsupported:{op}")

    @staticmethod
    def _sparql_lit(value: Any) -> str:
        s = "" if value is None else str(value)
        return json.dumps(s, ensure_ascii=False)

    @staticmethod
    def _value_from_binding(binding: Dict[str, Any]) -> str:
        raw = binding.get("value")
        if raw is None:
            return ""
        if binding.get("type") == "uri":
            return WikidataGraphFuncs.canonical_id(raw)
        return str(raw)

    # ---------- SPARQL ----------
    def _cache_path_for_query(self, query: str) -> Path:
        key = hashlib.sha1(query.encode("utf-8")).hexdigest()
        return self.query_cache_dir / f"{key}.json"

    def _sparql_json(self, query: str) -> Dict[str, Any]:
        query = str(query or "").strip()
        if not query:
            return {}
        cache_path = self._cache_path_for_query(query)
        if self._cache_enabled and cache_path.is_file():
            try:
                return json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        if self._http is None:
            raise RuntimeError("requests is required for wikidata_sparql backend")
        attempts = max(1, int(self._http_max_retry or 0) + 1)
        last_exc: Optional[BaseException] = None
        for attempt in range(attempts):
            try:
                resp = self._http.get(
                    self.sparql_url,
                    params={"query": query, "format": "json"},
                    timeout=self._http_timeout,
                )
                resp.raise_for_status()
                data = resp.json()
                if self._cache_enabled:
                    tmp = cache_path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                    os.replace(tmp, cache_path)
                return data
            except (_HTTPTimeout, Exception) as exc:
                last_exc = exc
                if attempt + 1 >= attempts:
                    raise
                time.sleep(0.5 * (attempt + 1))
        if last_exc:
            raise last_exc
        return {}

    def _sparql_rows(self, query: str) -> List[Tuple[str, ...]]:
        data = self._sparql_json(query)
        vars_ = list((data.get("head") or {}).get("vars") or [])
        rows: List[Tuple[str, ...]] = []
        for binding in ((data.get("results") or {}).get("bindings") or []):
            row = []
            for var in vars_:
                cell = binding.get(var) or {}
                row.append(self._value_from_binding(cell))
            rows.append(tuple(row))
        return rows

    def _sparql_binding_items(self, query: str, variable: str) -> List[Any]:
        data = self._sparql_json(query)
        key = str(variable or "").lstrip("?")
        items: List[Any] = []
        for binding in ((data.get("results") or {}).get("bindings") or []):
            cell = binding.get(key) or {}
            raw = cell.get("value")
            if raw is None:
                continue
            if cell.get("type") == "uri":
                items.append(self.canonical_id(raw))
                continue
            item: Dict[str, Any] = {"type": str(cell.get("type") or "literal"), "value": str(raw)}
            datatype = cell.get("datatype")
            language = cell.get("xml:lang") or cell.get("lang")
            if datatype:
                item["datatype"] = self.canonical_id(datatype)
            if language:
                item["language"] = str(language)
            items.append(item)
        return items

    def ask(self, query: str) -> bool:
        data = self._sparql_json(query)
        return bool(data.get("boolean"))

    # ---------- Labels and property catalog ----------
    def label_for(self, node_id: Any) -> str:
        nid = self.canonical_id(node_id)
        if not nid:
            return ""
        if nid in self._label_cache:
            return self._label_cache[nid]
        if not self._is_entity_id(nid):
            self._label_cache[nid] = nid
            return nid
        q = PREFIX + f"""
SELECT ?label WHERE {{
  {self._term(nid)} rdfs:label ?label .
  FILTER(lang(?label) = "en")
}} LIMIT 1
"""
        label = ""
        try:
            rows = self._sparql_rows(q)
            if rows and rows[0]:
                label = str(rows[0][0])
        except Exception:
            label = ""
        self._label_cache[nid] = label or nid
        return label or nid

    def property_info(self, rel_or_pid: Any) -> Dict[str, Any]:
        rel = self.canonical_id(rel_or_pid)
        m = re.search(r"P\d+", rel)
        if not m:
            return {"id": rel, "label": rel, "datatype": "", "description": ""}
        pid = m.group(0)
        if pid in self._property_info_cache:
            return dict(self._property_info_cache[pid])
        path = self.property_cache_dir / f"{pid}.json"
        if self._cache_enabled and path.is_file():
            try:
                info = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(info, dict):
                    self._property_info_cache[pid] = info
                    return dict(info)
            except Exception:
                pass
        q = PREFIX + f"""
SELECT ?label ?description ?datatype WHERE {{
  wd:{pid} rdfs:label ?label .
  FILTER(lang(?label) = "en")
  OPTIONAL {{ wd:{pid} schema:description ?description . FILTER(lang(?description) = "en") }}
  OPTIONAL {{ wd:{pid} wikibase:propertyType ?datatype . }}
}} LIMIT 1
"""
        info = {"id": pid, "label": pid, "datatype": "", "description": ""}
        try:
            rows = self._sparql_rows(q)
            if rows:
                row = list(rows[0])
                info["label"] = row[0] if len(row) > 0 and row[0] else pid
                info["description"] = row[1] if len(row) > 1 and row[1] else ""
                info["datatype"] = row[2].rsplit("#", 1)[-1] if len(row) > 2 and row[2] else ""
        except Exception:
            pass
        if self._cache_enabled:
            try:
                path.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass
        self._property_info_cache[pid] = dict(info)
        return info

    # ---------- Node surface ----------
    def _canonical_relation(self, uri_or_rel: Any) -> str:
        return self.canonical_id(uri_or_rel)

    def _get_node_data(self, node_id: str) -> Optional[Dict[str, Any]]:
        nid = self.canonical_id(node_id)
        if not nid:
            return None
        if nid in self._node_cache:
            return self._node_cache[nid]
        term = self._term(nid)
        rel_filter = (
            "STRSTARTS(STR(?p), 'http://www.wikidata.org/prop/direct/') || "
            "STRSTARTS(STR(?p), 'http://www.wikidata.org/prop/') || "
            "STRSTARTS(STR(?p), 'http://www.wikidata.org/prop/statement/') || "
            "STRSTARTS(STR(?p), 'http://www.wikidata.org/prop/qualifier/')"
        )
        q = PREFIX + f"""
SELECT ?p ?o WHERE {{
  {{
    {term} ?p ?o .
    FILTER({rel_filter})
  }}
  UNION
  {{
    {term} rdfs:label ?o .
    FILTER(lang(?o) = "en")
    BIND(rdfs:label AS ?p)
  }}
}} LIMIT {max(1, self._node_triple_limit)}
"""
        neighbors: Dict[str, List[str]] = defaultdict(list)
        features: Dict[str, List[str]] = defaultdict(list)
        try:
            rows = self._sparql_rows(q)
        except Exception:
            rows = []
        for p_raw, o_raw in rows:
            rel = self._canonical_relation(p_raw)
            obj = self.canonical_id(o_raw)
            if rel == "rdfs:label":
                if obj:
                    features["name"].append(obj)
                    features["rdfs:label"].append(obj)
                continue
            if self._is_node_id(obj):
                neighbors[rel].append(obj)
            else:
                features[rel].append(obj)
        label = features.get("name", [])
        if not label and self._is_entity_id(nid):
            label_s = self.label_for(nid)
            if label_s:
                features["name"].append(label_s)
                features["rdfs:label"].append(label_s)
        types = neighbors.get("wdt:P31", [])
        if types:
            features["node_type"].append(types[0])
        data = {
            "neighbors": {k: _dedupe(v) for k, v in neighbors.items()},
            "features": {k: _dedupe(v) for k, v in features.items()},
        }
        self._node_cache[nid] = data
        return data

    def list_relations(self, node_id: str) -> List[str]:
        return list((self._get_node_data(node_id) or {}).get("neighbors", {}).keys())

    def list_features(self, node_id: str) -> List[str]:
        return list((self._get_node_data(node_id) or {}).get("features", {}).keys())

    def list_relations_with_counts(self, node_id: str) -> Dict[str, int]:
        nid = self.canonical_id(node_id)
        if not nid:
            return {}
        term = self._term(nid)
        rel_filter = (
            "STRSTARTS(STR(?p), 'http://www.wikidata.org/prop/direct/') || "
            "STRSTARTS(STR(?p), 'http://www.wikidata.org/prop/') || "
            "STRSTARTS(STR(?p), 'http://www.wikidata.org/prop/statement/') || "
            "STRSTARTS(STR(?p), 'http://www.wikidata.org/prop/qualifier/')"
        )
        q = PREFIX + f"""
SELECT ?p (COUNT(?o) AS ?count) WHERE {{
  {{
    {term} ?p ?o .
    FILTER({rel_filter})
  }}
  UNION
  {{
    ?o ?p {term} .
    FILTER(STRSTARTS(STR(?p), 'http://www.wikidata.org/prop/direct/'))
  }}
}} GROUP BY ?p LIMIT 500
"""
        out: Dict[str, int] = {}
        try:
            for rel_raw, cnt_raw in self._sparql_rows(q):
                rel = self._canonical_relation(rel_raw)
                try:
                    cnt = int(float(str(cnt_raw)))
                except Exception:
                    cnt = 1
                out[rel] = max(out.get(rel, 0), cnt)
        except Exception:
            data = self._get_node_data(nid) or {}
            for rel, vals in (data.get("neighbors") or {}).items():
                out[str(rel)] = len(vals or [])
        return out

    def get_feature(self, node_id: str, attr: str):
        nid = self.canonical_id(node_id)
        attr_norm = str(attr or "").strip()
        if attr_norm in {"name", "label", "rdfs:label", "type.object.name", "fb:type.object.name"}:
            return self.label_for(nid)
        data = self._get_node_data(nid) or {}
        feats = data.get("features") or {}
        vals = list(feats.get(attr_norm) or [])
        if not vals:
            try:
                rel = self._rel_term(attr_norm)
                rows = self._sparql_rows(PREFIX + f"SELECT ?v WHERE {{ {self._term(nid)} {rel} ?v . }} LIMIT 20")
                vals = [str(r[0]) for r in rows if r]
            except Exception:
                vals = []
        if not vals:
            return ""
        return vals[0] if len(vals) == 1 else vals

    def get_type(self, node_id: str):
        data = self._get_node_data(node_id) or {}
        vals = list((data.get("neighbors") or {}).get("wdt:P31") or [])
        return vals

    # ---------- Primitive graph ops ----------
    def hop_k(self, ids: List[str], rel: str, k: int = 1, reverse: bool = False) -> Set[str]:
        ids_norm = [self.canonical_id(x) for x in ids or [] if self._is_node_id(x)]
        if not ids_norm:
            return set()
        rel_term = self._rel_term(rel)
        try:
            kval = max(1, int(k or 1))
        except Exception:
            kval = 1
        terms = " ".join(self._term(x) for x in ids_norm)
        src_var = "?src"
        cur = src_var
        parts = [f"VALUES {src_var} {{ {terms} }} ."]
        for i in range(kval):
            nxt = "?x" if i == kval - 1 else f"?h{i}"
            if reverse:
                parts.append(f"{nxt} {rel_term} {cur} .")
            else:
                parts.append(f"{cur} {rel_term} {nxt} .")
            cur = nxt
        q = PREFIX + f"SELECT DISTINCT ?x WHERE {{ {' '.join(parts)} }} LIMIT {max(1, self._hop_limit)}"
        try:
            return {self.canonical_id(r[0]) for r in self._sparql_rows(q) if r and self._is_node_id(r[0])}
        except Exception:
            return set()

    # ---------- Backend expr ----------
    def _backend_expr_status_result(
        self,
        status: str,
        *,
        expr: Optional[Dict[str, Any]] = None,
        members: Optional[List[str]] = None,
        reason: Optional[str] = None,
        members_limited: bool = False,
        debug: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return {
            "status": status,
            "members": list(members or []),
            "reason": reason,
            "members_limited": bool(members_limited),
            "backend_expr": expr,
            "debug": debug or {},
        }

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
        op = str(expr.get("op") or "").strip().lower()
        if op in {"ids", "retrieve"}:
            ids = expr.get("ids")
            if ids is None and expr.get("anchor_id"):
                ids = [expr.get("anchor_id")]
            if not isinstance(ids, (list, tuple, set)):
                ids = [ids]
            terms = [self._term(x) for x in ids if self._is_node_id(x)]
            if not terms:
                raise ValueError("wikidata ids expression has no node ids")
            return f"VALUES {var} {{ {' '.join(terms)} }} ."

        if op == "class":
            type_id = self.canonical_id(expr.get("type"))
            if not self._is_entity_id(type_id):
                raise _BackendExprUnsupported("class_type_invalid")
            return f"{var} wdt:P31 {self._term(type_id)} ."

        if op == "hop":
            rel = self._rel_term(expr.get("rel"))
            reverse = bool(expr.get("reverse", False))
            try:
                k = max(1, int(expr.get("k") or 1))
            except Exception:
                k = 1
            src_expr = expr.get("src_expr")
            src_ids = expr.get("src_ids") or expr.get("ids") or []
            src_var = ctx.var("hop")
            if isinstance(src_expr, dict):
                parts = [self._backend_expr_where(src_expr, src_var, ctx)]
            else:
                if not isinstance(src_ids, (list, tuple, set)):
                    src_ids = [src_ids]
                terms = [self._term(x) for x in src_ids if self._is_node_id(x)]
                if not terms:
                    raise ValueError("wikidata hop expression has no sources")
                parts = [f"VALUES {src_var} {{ {' '.join(terms)} }} ."]
            cur = src_var
            for i in range(k):
                nxt = var if i == k - 1 else ctx.var("hop")
                if reverse:
                    parts.append(f"{nxt} {rel} {cur} .")
                else:
                    parts.append(f"{cur} {rel} {nxt} .")
                cur = nxt
            return " ".join(parts)

        if op == "path":
            input_expr = expr.get("input")
            if not isinstance(input_expr, dict):
                raise ValueError("wikidata path expression missing input")
            src_var = ctx.var("path")
            where = self._backend_expr_where(input_expr, src_var, ctx)
            path_term = self._path_term(expr.get("path"))
            return f"{where} {src_var} {path_term} {var} ."

        if op == "relation_match":
            head_expr = expr.get("head")
            tail_expr = expr.get("tail")
            if not isinstance(head_expr, dict) or not isinstance(tail_expr, dict):
                raise ValueError("wikidata relation_match missing head/tail")
            output = str(expr.get("output") or "head").lower()
            head_var = var if output == "head" else ctx.var("head")
            tail_var = var if output == "tail" else ctx.var("tail")
            head_where = self._backend_expr_where(head_expr, head_var, ctx)
            tail_where = self._backend_expr_where(tail_expr, tail_var, ctx)
            rel = self._rel_term(expr.get("rel"))
            return f"{head_where} {tail_where} {head_var} {rel} {tail_var} ."

        if op == "value_match":
            head_expr = expr.get("head")
            value_expr = expr.get("values")
            if not isinstance(head_expr, dict) or not isinstance(value_expr, dict):
                raise ValueError("wikidata value_match missing head/values")
            head_where = self._backend_expr_where(head_expr, var, ctx)
            match_var = ctx.var("match_value")
            value_where = self._backend_value_where(value_expr, match_var, ctx)
            rel = self._rel_term(expr.get("rel"))
            return f"{head_where} {value_where} {var} {rel} {match_var} ."

        if op == "filter":
            input_expr = expr.get("input")
            attr = str(expr.get("attr") or "").strip()
            if not isinstance(input_expr, dict) or not attr:
                raise ValueError("wikidata filter expression missing input/attr")
            where = [self._backend_expr_where(input_expr, var, ctx)]
            op_key = str(expr.get("filter_op") or expr.get("cmp_op") or "==").strip().lower()
            if op_key == "=":
                op_key = "=="
            value = expr.get("value")
            if attr in {"id", "mid", "node_id"}:
                target = self.canonical_id(value)
                if not self._is_node_id(target):
                    raise _BackendExprUnsupported("id_filter_value_not_wikidata_id")
                if op_key == "==":
                    where.append(f"FILTER({var} = {self._term(target)})")
                elif op_key == "!=":
                    where.append(f"FILTER({var} != {self._term(target)})")
                else:
                    raise _BackendExprUnsupported("id_filter_op_unsupported")
                return " ".join(where)

            if attr in {"name", "label"}:
                attr = "rdfs:label"
            if attr == "rdfs:label":
                val = self._sparql_lit(value)
                lab = ctx.var("label")
                where.append(f"{var} rdfs:label {lab} . FILTER(lang({lab}) = \"en\")")
                if op_key in {"contains", "icontains"}:
                    where.append(f"FILTER(CONTAINS(LCASE(STR({lab})), LCASE({val})))")
                elif op_key == "icontains_any":
                    values = value if isinstance(value, (list, tuple)) else [value]
                    clauses = [
                        f"CONTAINS(LCASE(STR({lab})), LCASE({self._sparql_lit(item)}))"
                        for item in values
                    ]
                    if not clauses:
                        raise _BackendExprUnsupported("contains_any_empty")
                    where.append(f"FILTER({' || '.join(clauses)})")
                elif op_key == "==":
                    where.append(f"FILTER(LCASE(STR({lab})) = LCASE({val}))")
                elif op_key == "regex":
                    where.append(f"FILTER(REGEX(STR({lab}), {val}))")
                elif op_key in {"lang", "exists"}:
                    pass
                else:
                    raise _BackendExprUnsupported("label_filter_op_unsupported")
                return " ".join(where)

            rel = self._rel_term(attr)
            if self._is_node_id(value):
                target = self._term(value)
                if op_key == "==":
                    where.append(f"{var} {rel} {target} .")
                elif op_key == "!=":
                    where.append(f"FILTER NOT EXISTS {{ {var} {rel} {target} . }}")
                else:
                    raise _BackendExprUnsupported("object_filter_op_unsupported")
                return " ".join(where)

            val_var = ctx.var("val")
            val_lit = self._sparql_lit(value)
            if op_key == "exists":
                where.append(f"{var} {rel} {val_var} .")
            elif op_key == "year" or op_key.startswith("year"):
                where.append(f"{var} {rel} {val_var} .")
                year_op = op_key[4:] if op_key.startswith("year") else "=="
                year_sparql_op = "=" if year_op in {"", "=", "=="} else year_op
                if year_sparql_op not in {"=", "!=", "<", ">", "<=", ">="}:
                    raise _BackendExprUnsupported("year_filter_op_unsupported")
                where.append(f"FILTER(YEAR({val_var}) {year_sparql_op} {int(str(value)[:4])})")
            elif op_key in {"==", "!="}:
                where.append(f"{var} {rel} {val_var} .")
                num = _as_number(value)
                if num is not None:
                    sparql_op = "=" if op_key == "==" else "!="
                    where.append(f"FILTER(xsd:decimal({val_var}) {sparql_op} {float(num)})")
                elif re.match(r"^[0-9]{4}(?:-[0-9]{2})?(?:-[0-9]{2})?", str(value or "")):
                    starts = f"STRSTARTS(STR({val_var}), {val_lit})"
                    where.append(f"FILTER({starts if op_key == '==' else f'!({starts})'})")
                else:
                    sparql_op = "=" if op_key == "==" else "!="
                    where.append(f"FILTER(STR({val_var}) {sparql_op} {val_lit})")
            elif op_key in {">", "<", ">=", "<="}:
                where.append(f"{var} {rel} {val_var} .")
                num = _as_number(value)
                if num is not None:
                    where.append(f"FILTER(xsd:decimal({val_var}) {op_key} {float(num)})")
                else:
                    where.append(f"FILTER(STR({val_var}) {op_key} {val_lit})")
            elif op_key in {"contains", "icontains"}:
                where.append(f"{var} {rel} {val_var} .")
                where.append(f"FILTER(CONTAINS(LCASE(STR({val_var})), LCASE({val_lit})))")
            elif op_key == "icontains_any":
                values = value if isinstance(value, (list, tuple)) else [value]
                clauses = [
                    f"CONTAINS(LCASE(STR({val_var})), LCASE({self._sparql_lit(item)}))"
                    for item in values
                ]
                if not clauses:
                    raise _BackendExprUnsupported("contains_any_empty")
                where.append(f"{var} {rel} {val_var} .")
                where.append(f"FILTER({' || '.join(clauses)})")
            elif op_key == "regex":
                where.append(f"{var} {rel} {val_var} .")
                where.append(f"FILTER(REGEX(STR({val_var}), {val_lit}))")
            elif op_key == "lang":
                where.append(f"{var} {rel} {val_var} .")
                where.append(f"FILTER(LANGMATCHES(LANG({val_var}), {val_lit}))")
            else:
                raise _BackendExprUnsupported("literal_filter_op_unsupported")
            return " ".join(where)

        if op == "topk":
            input_expr = expr.get("input")
            if not isinstance(input_expr, dict):
                raise ValueError("wikidata backend topk missing input")
            try:
                limit = max(0, int(expr.get("k") or 0))
            except Exception as exc:
                raise ValueError("wikidata backend topk invalid k") from exc
            if limit == 0:
                return f"VALUES {var} {{ }}"
            order_expr = self._backend_find_order_expr(input_expr)
            if order_expr:
                ordered_input = order_expr.get("input")
                if not isinstance(ordered_input, dict):
                    raise _BackendExprUnsupported("orderby_missing_input")
                where = self._backend_expr_where(ordered_input, var, ctx)
                attr = self._rel_term(order_expr.get("attr"))
                direction = str(order_expr.get("dir") or "ASC").upper()
                if direction not in {"ASC", "DESC"}:
                    direction = "ASC"
                ord_var = ctx.var("ord")
                return (
                    "{ SELECT DISTINCT "
                    + var
                    + " WHERE { "
                    + where
                    + f" {var} {attr} {ord_var} . "
                    + f"}} ORDER BY {direction}({ord_var}) LIMIT {limit} }}"
                )
            where = self._backend_expr_where(input_expr, var, ctx)
            return f"{{ SELECT DISTINCT {var} WHERE {{ {where} }} LIMIT {limit} }}"

        if op in {"orderby", "sort"}:
            input_expr = expr.get("input")
            if not isinstance(input_expr, dict):
                raise ValueError(f"wikidata backend {op} missing input")
            return self._backend_expr_where(input_expr, var, ctx)

        if op in {"union", "intersect", "diff"}:
            inputs = expr.get("inputs") or []
            if not isinstance(inputs, (list, tuple)) or not inputs:
                raise ValueError(f"wikidata backend {op} missing inputs")
            if op == "union":
                return " UNION ".join(f"{{ {self._backend_expr_where(sub, var, ctx)} }}" for sub in inputs)
            first = self._backend_expr_where(inputs[0], var, ctx)
            if op == "intersect":
                rest = " ".join(f"{{ {self._backend_expr_where(sub, var, ctx)} }}" for sub in inputs[1:])
                return f"{first} {rest}"
            rest = " ".join(f"FILTER NOT EXISTS {{ {self._backend_expr_where(sub, var, ctx)} }}" for sub in inputs[1:])
            return f"{first} {rest}"

        if op == "require_nonempty":
            input_expr = expr.get("input")
            conditions = expr.get("conditions") or []
            if not isinstance(input_expr, dict) or not isinstance(conditions, (list, tuple)):
                raise ValueError("wikidata require_nonempty missing input/conditions")
            parts = [self._backend_expr_where(input_expr, var, ctx)]
            for condition in conditions:
                if not isinstance(condition, dict):
                    raise ValueError("wikidata require_nonempty condition invalid")
                condition_var = ctx.var("required")
                parts.append(self._backend_expr_where(condition, condition_var, ctx))
            return " ".join(parts)

        raise _BackendExprUnsupported(f"unsupported_backend_expr_op:{op}")

    def _backend_value_where(
        self,
        expr: Dict[str, Any],
        var: str,
        ctx: Optional[_BackendExprCompileContext] = None,
    ) -> str:
        if ctx is None:
            ctx = _BackendExprCompileContext()
        if not isinstance(expr, dict):
            raise ValueError("value backend_expr must be a dict")
        op = str(expr.get("op") or "").strip().lower()
        if op == "project_values":
            input_expr = expr.get("input")
            if not isinstance(input_expr, dict):
                raise ValueError("project_values expression missing input")
            owner = ctx.var("owner")
            where = self._backend_expr_where(input_expr, owner, ctx)
            relation = self._rel_term(expr.get("relation"))
            return f"{where} {owner} {relation} {var} ."
        raise _BackendExprUnsupported(f"unsupported_value_backend_expr_op:{op}")

    @staticmethod
    def _backend_find_order_expr(expr: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not isinstance(expr, dict):
            return None
        op = str(expr.get("op") or "").strip().lower()
        if op in {"orderby", "sort"}:
            return expr
        if op == "topk":
            return WikidataGraphFuncs._backend_find_order_expr(expr.get("input") or {})
        return None

    @staticmethod
    def _backend_top_limit(expr: Dict[str, Any]) -> Optional[int]:
        if not isinstance(expr, dict):
            return None
        op = str(expr.get("op") or "").strip().lower()
        if op == "topk":
            try:
                return max(0, int(expr.get("k") or 0))
            except Exception:
                return None
        if op in {"orderby", "sort"}:
            return None
        return None

    def materialize_backend_expr(self, expr: Dict[str, Any], sample_limit: int = 2000) -> Dict[str, Any]:
        limit = max(1, int(sample_limit or 2000))
        op = str((expr or {}).get("op") or "").strip().lower()
        top_limit = self._backend_top_limit(expr)
        if top_limit == 0:
            return self._backend_expr_status_result("empty", expr=expr, members=[])
        try:
            ctx = _BackendExprCompileContext()
            order_expr = self._backend_find_order_expr(expr)
            if order_expr:
                input_expr = order_expr.get("input")
                if not isinstance(input_expr, dict):
                    raise _BackendExprUnsupported("orderby_missing_input")
                where = self._backend_expr_where(input_expr, "?x", ctx)
                attr = self._rel_term(order_expr.get("attr"))
                direction = str(order_expr.get("dir") or "ASC").upper()
                if direction not in {"ASC", "DESC"}:
                    direction = "ASC"
                ord_var = ctx.var("ord")
                query_limit = min(limit + 1, top_limit) if top_limit is not None and top_limit > 0 else limit + 1
                q = (
                    PREFIX
                    + f"SELECT DISTINCT ?x WHERE {{ {where} ?x {attr} {ord_var} . }} "
                    + f"ORDER BY {direction}({ord_var}) LIMIT {query_limit}"
                )
            else:
                where = self._backend_expr_where(expr, "?x", ctx)
                query_limit = min(limit + 1, top_limit) if top_limit is not None and top_limit > 0 else limit + 1
                q = PREFIX + f"SELECT DISTINCT ?x WHERE {{ {where} }} LIMIT {query_limit}"
            members = [self.canonical_id(r[0]) for r in self._sparql_rows(q) if r and self._is_node_id(r[0])]
            limited = len(members) > limit
            if limited:
                members = members[:limit]
            if top_limit is not None and top_limit >= 0:
                members = members[:top_limit]
                limited = False
            return self._backend_expr_status_result(
                "ok" if members else "empty",
                expr=expr,
                members=members,
                members_limited=limited,
                debug={"backend_expr_op": op, "query": q, "sample_limit": limit},
            )
        except (ValueError, _BackendExprUnsupported) as exc:
            return self._backend_expr_status_result("unsupported", expr=expr, reason=str(exc), debug={"backend_expr_op": op})
        except Exception as exc:
            return self._backend_expr_status_result("failed", expr=expr, reason=str(exc), debug={"backend_expr_op": op})

    def probe_backend_expr(self, expr: Dict[str, Any]) -> bool:
        result = self.materialize_backend_expr(expr, sample_limit=1)
        return str(result.get("status") or "").lower() == "ok" and bool(result.get("members"))

    def count_backend_expr(self, expr: Dict[str, Any]) -> Dict[str, Any]:
        op = str((expr or {}).get("op") or "").strip().lower()
        try:
            ctx = _BackendExprCompileContext()
            where = self._backend_expr_where(expr, "?x", ctx)
            q = PREFIX + f"SELECT (COUNT(DISTINCT ?x) AS ?count) WHERE {{ {where} }}"
            rows = self._sparql_rows(q)
            raw = rows[0][0] if rows and rows[0] else "0"
            value = int(float(str(raw)))
            return {"status": "ok", "value": value, "backend_expr": expr, "debug": {"backend_expr_op": op, "query": q}}
        except (ValueError, _BackendExprUnsupported) as exc:
            return {"status": "unsupported", "value": None, "backend_expr": expr, "reason": str(exc), "debug": {"backend_expr_op": op}}
        except Exception as exc:
            return {"status": "failed", "value": None, "backend_expr": expr, "reason": str(exc), "debug": {"backend_expr_op": op}}

    def count_backend_values(self, expr: Dict[str, Any]) -> Dict[str, Any]:
        op = str((expr or {}).get("op") or "").strip().lower()
        try:
            ctx = _BackendExprCompileContext()
            where = self._backend_value_where(expr, "?value", ctx)
            q = PREFIX + f"SELECT (COUNT(DISTINCT ?value) AS ?count) WHERE {{ {where} }}"
            rows = self._sparql_rows(q)
            raw = rows[0][0] if rows and rows[0] else "0"
            value = int(float(str(raw)))
            return {"status": "ok", "value": value, "backend_expr": expr, "debug": {"backend_expr_op": op, "query": q}}
        except (ValueError, _BackendExprUnsupported) as exc:
            return {"status": "unsupported", "value": None, "backend_expr": expr, "reason": str(exc), "debug": {"backend_expr_op": op}}
        except Exception as exc:
            return {"status": "failed", "value": None, "backend_expr": expr, "reason": str(exc), "debug": {"backend_expr_op": op}}

    def _typed_entity_size(
        self,
        expr: Dict[str, Any],
        materialized: Dict[str, Any],
    ) -> Tuple[int, bool]:
        members = list(materialized.get("members") or [])
        if not materialized.get("members_limited"):
            return len(members), True
        counted = self.count_backend_expr(expr)
        if str(counted.get("status") or "") == "ok" and counted.get("value") is not None:
            return int(counted["value"]), True
        return len(members), False

    def execute_setop_expr(
        self,
        name: str,
        args: Dict[str, Any],
        input_exprs: List[Dict[str, Any]],
        sample_limit: int = 2000,
    ) -> Dict[str, Any]:
        name_norm = str(name or "").strip()
        input_exprs = [expr for expr in (input_exprs or []) if isinstance(expr, dict)]
        if name_norm in {"Filter", "OrderBy", "TopK"} and len(input_exprs) != 1:
            return self._backend_expr_status_result("unsupported", reason=f"{name_norm} requires one input")
        if name_norm in {"Union", "Intersect", "Diff"} and len(input_exprs) < 2:
            return self._backend_expr_status_result("unsupported", reason=f"{name_norm} requires two inputs")
        if name_norm == "Filter":
            expr = {
                "op": "filter",
                "input": input_exprs[0],
                "attr": args.get("attr"),
                "filter_op": args.get("op"),
                "value": args.get("value"),
            }
        elif name_norm == "OrderBy":
            expr = {
                "op": "orderby",
                "input": input_exprs[0],
                "attr": args.get("attr"),
                "dir": str(args.get("dir") or "ASC").upper(),
            }
        elif name_norm == "TopK":
            expr = {"op": "topk", "input": input_exprs[0], "k": int(args.get("k") or 1)}
        elif name_norm in {"Union", "Intersect", "Diff"}:
            expr = {"op": name_norm.lower(), "inputs": input_exprs}
        else:
            return self._backend_expr_status_result("unsupported", reason=f"unsupported setop: {name_norm}")
        return self.materialize_backend_expr(expr, sample_limit=sample_limit)

    # ---------- KG-neutral typed actions ----------
    @staticmethod
    def _typed_handle_expr(
        input_handles: Dict[str, Any],
        arg_name: str,
    ) -> Dict[str, Any]:
        meta = ((input_handles.get("by_arg") or {}).get(arg_name))
        if isinstance(meta, list):
            meta = meta[0] if meta else None
        if not isinstance(meta, dict) or not isinstance(meta.get("backend_expr"), dict):
            raise ValueError(f"missing_handle:{arg_name}")
        return copy.deepcopy(meta["backend_expr"])

    @staticmethod
    def _typed_handle_exprs(
        input_handles: Dict[str, Any],
        arg_name: str,
    ) -> List[Dict[str, Any]]:
        metas = ((input_handles.get("by_arg") or {}).get(arg_name))
        if not isinstance(metas, list):
            metas = [metas] if metas is not None else []
        expressions = [
            copy.deepcopy(meta.get("backend_expr"))
            for meta in metas
            if isinstance(meta, dict) and isinstance(meta.get("backend_expr"), dict)
        ]
        if not expressions:
            raise ValueError(f"missing_handle:{arg_name}")
        return expressions

    def supports_typed_action(self, name: str) -> bool:
        return str(name or "") in {"PathHop", "Project", "MatchFact", "Compare", "Join", "Aggregate"}

    def execute_typed_action(
        self,
        name: str,
        args: Dict[str, Any],
        *,
        input_handles: Dict[str, Any],
        sample_limit: int = 64,
    ) -> Dict[str, Any]:
        if name == "PathHop":
            source = self._typed_handle_expr(input_handles, "from_set")
            expr = {
                "op": "path",
                "input": source,
                "path": copy.deepcopy(args.get("path")),
            }
            materialized = self.materialize_backend_expr(expr, sample_limit=sample_limit)
            exact_size, size_exact = self._typed_entity_size(expr, materialized)
            return {
                "status": materialized.get("status"),
                "kind": "entity_set",
                "items": list(materialized.get("members") or []),
                "exact_size": exact_size,
                "size_exact": size_exact,
                "limited": bool(materialized.get("members_limited")),
                "backend_expr": expr,
                "provenance": {"path": copy.deepcopy(args.get("path"))},
                "reason": materialized.get("reason"),
                "debug": copy.deepcopy(materialized.get("debug") or {}),
            }
        if name == "Project":
            source = self._typed_handle_expr(input_handles, "from_set")
            relation = args.get("relation") or args.get("rel") or args.get("key")
            try:
                ctx = _BackendExprCompileContext()
                where = self._backend_expr_where(source, "?x", ctx)
                rel = self._rel_term(relation)
                value_limit = max(
                    int(sample_limit or 1),
                    int(os.getenv("WIKIDATA_PROJECT_VALUE_LIMIT", "5000")),
                )
                query = (
                    PREFIX
                    + f"SELECT DISTINCT ?value WHERE {{ {where} ?x {rel} ?value . }} "
                    + f"LIMIT {value_limit + 1}"
                )
                values = self._sparql_binding_items(query, "value")
                limited = len(values) > value_limit
                if limited:
                    values = values[:value_limit]
                expr = {
                    "op": "project_values",
                    "input": source,
                    "relation": relation,
                }
                exact_size = len(values)
                size_exact = True
                if limited:
                    counted = self.count_backend_values(expr)
                    if str(counted.get("status") or "") == "ok" and counted.get("value") is not None:
                        exact_size = int(counted["value"])
                    else:
                        size_exact = False
                return {
                    "status": "ok" if values else "empty",
                    "kind": "value_set",
                    "items": values,
                    "exact_size": exact_size,
                    "size_exact": size_exact,
                    "limited": limited,
                    "backend_expr": expr,
                    "provenance": {
                        "source_handle": args.get("from_set"),
                        "relation": relation,
                    },
                    "debug": {"query": query},
                }
            except (ValueError, _BackendExprUnsupported) as exc:
                return {
                    "status": "unsupported",
                    "kind": "value_set",
                    "reason": str(exc),
                }
            except Exception as exc:
                return {
                    "status": "failed",
                    "kind": "value_set",
                    "reason": str(exc),
                }
        if name == "MatchFact":
            scope = str(args.get("scope") or "relation").lower()
            if scope not in {"relation", "value"}:
                return {
                    "status": "unsupported",
                    "kind": "entity_set",
                    "reason": f"wikidata_match_scope_unsupported:{scope}",
                }
            head = self._typed_handle_expr(input_handles, "head_set")
            tail = self._typed_handle_expr(input_handles, "tail_set")
            output = str(args.get("output") or "head").lower()
            if output not in ({"head"} if scope == "value" else {"head", "tail"}):
                return {
                    "status": "unsupported",
                    "kind": "entity_set",
                    "reason": f"wikidata_match_output_unsupported:{output}",
                }
            if scope == "value":
                expr = {
                    "op": "value_match",
                    "head": head,
                    "values": tail,
                    "rel": args.get("key") or args.get("rel") or args.get("relation"),
                    "output": "head",
                }
            else:
                expr = {
                    "op": "relation_match",
                    "head": head,
                    "tail": tail,
                    "rel": args.get("key") or args.get("rel") or args.get("relation"),
                    "output": output,
                }
            materialized = self.materialize_backend_expr(expr, sample_limit=sample_limit)
            exact_size, size_exact = self._typed_entity_size(expr, materialized)
            return {
                "status": materialized.get("status"),
                "kind": "entity_set",
                "items": list(materialized.get("members") or []),
                "exact_size": exact_size,
                "size_exact": size_exact,
                "limited": bool(materialized.get("members_limited")),
                "backend_expr": expr,
                "provenance": {
                    "head_handle": args.get("head_set"),
                    "tail_handle": args.get("tail_set"),
                    "relation": expr["rel"],
                },
                "reason": materialized.get("reason"),
                "debug": copy.deepcopy(materialized.get("debug") or {}),
            }
        if name == "Compare":
            left = self._typed_handle_expr(input_handles, "left_set")
            right = self._typed_handle_expr(input_handles, "right_set")
            op = str(args.get("op") or "==").strip()
            sparql_op = "=" if op in {"=", "=="} else op
            if sparql_op not in {"=", "!=", "<", ">", "<=", ">="}:
                return {
                    "status": "unsupported",
                    "kind": "boolean",
                    "reason": f"wikidata_compare_op_unsupported:{op}",
                }
            try:
                ctx = _BackendExprCompileContext()
                if args.get("left_relation") and args.get("right_relation"):
                    left_where = self._backend_expr_where(left, "?left_owner", ctx)
                    right_where = self._backend_expr_where(right, "?right_owner", ctx)
                    left_rel = self._rel_term(args.get("left_relation"))
                    right_rel = self._rel_term(args.get("right_relation"))
                    left_where += f" ?left_owner {left_rel} ?left_value ."
                    right_where += f" ?right_owner {right_rel} ?right_value ."
                else:
                    left_where = self._backend_value_where(left, "?left_value", ctx)
                    right_where = self._backend_value_where(right, "?right_value", ctx)
                query = (
                    PREFIX
                    + "ASK WHERE { "
                    + f"{left_where} {right_where} "
                    + f"FILTER(?left_value {sparql_op} ?right_value) "
                    + "}"
                )
                value = self.ask(query)
                return {
                    "status": "ok",
                    "kind": "boolean",
                    "value": bool(value),
                    "exact_size": 1,
                    "backend_expr": {
                        "op": "compare",
                        "left": left,
                        "right": right,
                        "left_relation": args.get("left_relation"),
                        "right_relation": args.get("right_relation"),
                        "compare_op": op,
                    },
                    "provenance": {
                        "left_handle": args.get("left_set"),
                        "right_handle": args.get("right_set"),
                    },
                    "debug": {"query": query},
                }
            except (ValueError, _BackendExprUnsupported) as exc:
                return {
                    "status": "unsupported",
                    "kind": "boolean",
                    "reason": str(exc),
                }
            except Exception as exc:
                return {
                    "status": "failed",
                    "kind": "boolean",
                    "reason": str(exc),
                }
        if name == "Join" and str(args.get("mode") or "").lower() == "require_nonempty":
            source = self._typed_handle_expr(input_handles, "left_set")
            conditions = self._typed_handle_exprs(input_handles, "input_sets")
            expr = {
                "op": "require_nonempty",
                "input": source,
                "conditions": conditions,
            }
            materialized = self.materialize_backend_expr(expr, sample_limit=sample_limit)
            exact_size, size_exact = self._typed_entity_size(expr, materialized)
            return {
                "status": materialized.get("status"),
                "kind": "entity_set",
                "items": list(materialized.get("members") or []),
                "exact_size": exact_size,
                "size_exact": size_exact,
                "limited": bool(materialized.get("members_limited")),
                "backend_expr": expr,
                "provenance": {
                    "left_handle": args.get("left_set"),
                    "required_handles": list(args.get("input_sets") or []),
                },
                "reason": materialized.get("reason"),
                "debug": copy.deepcopy(materialized.get("debug") or {}),
            }
        if name == "Aggregate" and str(args.get("op") or "").lower() == "all_nonempty":
            sources = self._typed_handle_exprs(input_handles, "input_sets")
            counts = [self.count_backend_expr(source) for source in sources]
            failed = next(
                (item for item in counts if str(item.get("status") or "") != "ok"),
                None,
            )
            if failed is not None:
                return {
                    "status": failed.get("status") or "failed",
                    "kind": "boolean",
                    "reason": failed.get("reason") or "aggregate_input_count_failed",
                }
            value = all(int(item.get("value") or 0) > 0 for item in counts)
            return {
                "status": "ok",
                "kind": "boolean",
                "value": value,
                "exact_size": 1,
                "backend_expr": {
                    "op": "aggregate_all_nonempty",
                    "inputs": sources,
                },
                "provenance": {"source_handles": list(args.get("input_sets") or [])},
                "debug": {"counts": [item.get("value") for item in counts]},
            }
        if name == "Aggregate" and str(args.get("op") or "count").lower() in {
            "count",
            "count_distinct",
        }:
            source = self._typed_handle_expr(input_handles, "from_set")
            counted = self.count_backend_expr(source)
            return {
                "status": counted.get("status"),
                "kind": "scalar",
                "value": counted.get("value"),
                "exact_size": 1 if counted.get("value") is not None else 0,
                "backend_expr": {
                    "op": "aggregate",
                    "input": source,
                    "aggregate": str(args.get("op") or "count").lower(),
                },
                "provenance": {"source_handle": args.get("from_set")},
                "reason": counted.get("reason"),
                "debug": copy.deepcopy(counted.get("debug") or {}),
            }
        return {
            "status": "unsupported",
            "kind": "entity_set",
            "reason": f"unsupported_typed_action:{name}",
        }

    # In-memory fallbacks for non-backend small sets.
    def filter(self, items: Iterable[str], attr: str, op: str, value: Any) -> Set[str]:
        expr = {"op": "filter", "input": {"op": "ids", "ids": list(items)}, "attr": attr, "filter_op": op, "value": value}
        return set(self.materialize_backend_expr(expr, sample_limit=5000).get("members") or [])

    def Filter(self, items: Iterable[str], attr: str, op: str, value: Any) -> Set[str]:
        return self.filter(items, attr, op, value)

    def order_by(self, items: Iterable[str], attr: str, direction: str = "ASC"):
        expr = {"op": "orderby", "input": {"op": "ids", "ids": list(items)}, "attr": attr, "dir": direction}
        return list(self.materialize_backend_expr(expr, sample_limit=5000).get("members") or [])

    def OrderBy(self, items: Iterable[str], attr: str, direction: str = "ASC"):
        return self.order_by(items, attr, direction)

    def topk(self, items: Iterable[str], k: int):
        return list(items)[: max(0, int(k))]

    def TopK(self, items: Iterable[str], k: int):
        return self.topk(items, k)

    def union(self, a: Iterable[str], b: Iterable[str]) -> Set[str]:
        return set(a).union(set(b))

    def Union(self, a: Iterable[str], b: Iterable[str]) -> Set[str]:
        return self.union(a, b)

    def intersect(self, a: Iterable[str], b: Iterable[str]) -> Set[str]:
        return set(a).intersection(set(b))

    def Intersect(self, a: Iterable[str], b: Iterable[str]) -> Set[str]:
        return self.intersect(a, b)

    def diff(self, a: Iterable[str], b: Iterable[str]) -> Set[str]:
        return set(a).difference(set(b))

    def Diff(self, a: Iterable[str], b: Iterable[str]) -> Set[str]:
        return self.diff(a, b)


class WikidataRetriever:
    """Small retriever for Wikidata IDs and best-effort label search."""

    def __init__(self, gfunc: WikidataGraphFuncs) -> None:
        self.gfunc = gfunc

    def search_and_filter(self, keyword: str, k: int = 3, min_score: float = 0.0, question: str = ""):
        kw = str(keyword or "").strip()
        if not kw:
            return []
        cid = WikidataGraphFuncs.canonical_id(kw)
        if WikidataGraphFuncs._is_node_id(cid):
            return [(1.0, {"id": cid, "name": self.gfunc.label_for(cid)})]
        if requests is None or self.gfunc._http is None:
            return []
        try:
            resp = self.gfunc._http.get(
                "https://www.wikidata.org/w/api.php",
                params={
                    "action": "wbsearchentities",
                    "format": "json",
                    "language": "en",
                    "type": "item",
                    "limit": max(1, int(k)),
                    "search": kw,
                },
                timeout=self.gfunc._http_timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            out = []
            for rank, rec in enumerate(data.get("search") or []):
                qid = rec.get("id")
                if not qid:
                    continue
                score = 1.0 - (rank * 0.05)
                out.append((score, {"id": f"wd:{qid}", "name": rec.get("label") or qid}))
            return out
        except Exception:
            return []


__all__ = ["WikidataGraphFuncs", "WikidataRetriever"]
