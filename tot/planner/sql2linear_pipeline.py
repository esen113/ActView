# -*- coding: utf-8 -*-
"""
sql2linear_pipeline.py — SPARQL 原生线性 plan + “极简 Gate” 可见 plan（8 原语）

你会得到两套 plan：
  • L2_native_plan_text : 原生 SPARQL 线性 plan（无语义改写、保真核对）
  • plan_text           : “可见 8 函数”plan（可执行/可读）

特性/规则：
  - 支持 ns:m.* 与 ns:g.* 常量
  - Property Path 的 ^ 与 / 静态展开；顶层 UNION 保留共享前后缀以便 hoist
  - EXISTS / NOT EXISTS → 半/反连接（不再 gate）
  - 识别 “NOT EXISTS || EXISTS” 时间窗 → FILTER("overlap", (from,to,L,R))
  - ORDER BY … LIMIT 支持跨跳键（BFS 到 owner 再回流）
  - FILTER (?x != ns:CONST) → 合流后全局一次 DIFF（常量池复用）
  - projected var!=var 在可绑定时降为 DIFF；其余形式由 ignore_var_neq 控制 gate
  - 仅对 Path 的 | ? * + gate（^ 与 / 已展开）
  - 末尾带轻量 COUNT 标记（答案阶段渲染用；不引入新原语）

依赖：Python 3.9+（无需第三方包）
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from functools import lru_cache
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Set
import copy
import hashlib
import json
import os
from tot.protocol.intents import FeatureReference
from tot.ontology.freebase_schema import FreebaseSchemaSnapshot, load_freebase_schema

from .linear_plan_generator import convert_minimal_to_stage_steps
import re
import collections

# ==============================
# 0) 目录/渲染辅助
# ==============================
def _default_reverse_map() -> Dict[str, str]:
    return dict(_load_ontology_schema().reverse_map)


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


COLLAPSE_TYPE_FILTERS = _env_flag("TOT_PLAN_COLLAPSE_HELPERS", False)
SQL2LINEAR_CVT_PUSHDOWN = _env_flag("TOT_SQL2LINEAR_CVT_PUSHDOWN", True)
SQL2LINEAR_TYPE_COMPACT = _env_flag("TOT_SQL2LINEAR_TYPE_COMPACT", True)
_TYPE_RELATION_WHITELIST = {
    "common.topic.notable_types",
    "type.object.type",
    "kg.object_profile.prominent_type",
}
_TYPE_RELATION_OVERRIDES = set(_TYPE_RELATION_WHITELIST)
_RELATION_MID_COMPACT_WHITELIST = set(_TYPE_RELATION_WHITELIST) | {
    "government.government_position_held.basic_title",
}
# 可选：跳过 Diff 算子（存在/不等过滤）
SKIP_DIFF = _env_flag("TOT_PLAN_SKIP_DIFF", False)


def _step_uses_alias(step: Step, alias: str) -> bool:
    if not alias:
        return False
    if alias in (step.requires or []):
        return True
    for val in (step.args or {}).values():
        if val == alias:
            return True
        if isinstance(val, list) and alias in val:
            return True
    return False


def _fold_type_filter_steps(steps: List[Step]) -> List[Step]:
    if not COLLAPSE_TYPE_FILTERS:
        return steps

    folded: List[Step] = []
    i = 0
    n = len(steps)
    while i < n:
        step = steps[i]
        if (
            i + 3 < n
            and step.op == "HOP"
            and step.args.get("direction", "fwd").lower() == "fwd"
            and step.args.get("pred") in _TYPE_RELATION_WHITELIST
        ):
            hop_step = step
            filter_step = steps[i + 1]
            back_step = steps[i + 2]
            intersect_step = steps[i + 3]

            if not (
                filter_step.op == "FILTER"
                and back_step.op == "HOP"
                and back_step.args.get("direction", "fwd").lower() == "rev"
                and back_step.args.get("pred") == hop_step.args.get("pred")
                and intersect_step.op == "INTERSECT"
            ):
                folded.append(copy.deepcopy(step))
                i += 1
                continue

            base_alias = hop_step.requires[-1] if hop_step.requires else None
            if not base_alias:
                folded.append(copy.deepcopy(step))
                i += 1
                continue

            intersect_sets = intersect_step.args.get("sets") or []
            if base_alias not in intersect_sets or back_step.produces not in intersect_sets:
                folded.append(copy.deepcopy(step))
                i += 1
                continue

            filter_value = filter_step.args.get("value")
            if not isinstance(filter_value, str):
                folded.append(copy.deepcopy(step))
                i += 1
                continue

            # 确保后续步骤不再依赖中间集合，否则跳过折叠
            consumed_aliases = {
                hop_step.produces,
                filter_step.produces,
                back_step.produces,
            }
            future_steps = steps[i + 4 :]
            if any(
                alias
                and any(_step_uses_alias(s, alias) for s in future_steps)
                for alias in consumed_aliases
            ):
                folded.append(copy.deepcopy(step))
                i += 1
                continue

            hop_direction = hop_step.args.get("direction", "fwd").lower()
            helper = {
                "op": "relation_filter",
                "relation": hop_step.args.get("pred"),
                "direction": "rev" if hop_direction == "rev" else "fwd",
                "value": filter_value if filter_value.startswith("ns:") else f"ns:{filter_value}",
            }

            folded.append(copy.deepcopy(hop_step))

            new_filter = Step(
                op="FILTER",
                args={
                    "from_set": base_alias,
                    "attr": filter_step.args.get("attr"),
                    "op": filter_step.args.get("op"),
                    "value": filter_value,
                },
                produces=intersect_step.produces,
                requires=[base_alias],
                helpers=[helper],
            )
            folded.append(new_filter)
            i += 4
            continue

        folded.append(copy.deepcopy(step))
        i += 1

    for idx, step in enumerate(folded):
        step.uid = f"s{idx}"
    return folded


@dataclass
class GraphCatalog:
    reverse_map: Dict[str, str] = field(default_factory=_default_reverse_map)  # 渲染 ReverseHop → ForwardHop
    type_predicate: str = "common.topic.notable_types"
    name_predicate: str = "type.object.name"
    label_resolver: Optional[Callable[[str], Optional[str]]] = None
    property_range_resolver: Optional[Callable[[str], Optional[str]]] = None

# ==============================
# 1) 轻量 SPARQL AST（覆盖 WebQSP 常见结构 + 顶层 UNION）
# ==============================
SPARQL_VAR_RE = re.compile(r"\?[A-Za-z0-9_]+")
# 支持 ns:m.* 与 ns:g.*
TRIPLE_RE = re.compile(
    r"(?P<s>(?:\?[A-Za-z0-9_]+|ns:(?:m|g)\.[A-Za-z0-9_]+))\s+"
    r"(?P<p>ns:[A-Za-z0-9_.]+)\s+"
    r"(?P<o>(?:\?[A-Za-z0-9_]+|ns:[A-Za-z0-9_.]+|\".*?\"(?:@[A-Za-z\-]+|\^\^xsd:[A-Za-z:]+)?))"
    r"\s*(?:\.(?=\s|\}|$)|(?=\s*$))"
)

_SPARQL_SUBJECT_TOKEN = r"(?:\?[A-Za-z0-9_]+|ns:(?:m|g)\.[A-Za-z0-9_]+)"
_SPARQL_PREDICATE_TOKEN = r"ns:[A-Za-z0-9_.]+"
_SPARQL_OBJECT_TOKEN = (
    r'(?:\?[A-Za-z0-9_]+|ns:[A-Za-z0-9_.]+|'
    r'"(?:\\.|[^"\\])*"(?:@[A-Za-z\-]+|\^\^xsd:[A-Za-z:]+)?)'
)
_SPARQL_SEMICOLON_CHAIN_RE = re.compile(
    rf"(?P<s>{_SPARQL_SUBJECT_TOKEN})\s+"
    rf"(?P<body>{_SPARQL_PREDICATE_TOKEN}\s+{_SPARQL_OBJECT_TOKEN}"
    rf"(?:\s*;\s*{_SPARQL_PREDICATE_TOKEN}\s+{_SPARQL_OBJECT_TOKEN})+)"
    rf"\s*(?:\.(?=\s|\}}|$)|(?=\s*\}}))",
    re.S,
)
_SPARQL_PREDICATE_OBJECT_RE = re.compile(
    rf"(?P<p>{_SPARQL_PREDICATE_TOKEN})\s+(?P<o>{_SPARQL_OBJECT_TOKEN})",
    re.S,
)
_SPARQL_SOURCE_PREDICATE_RE = re.compile(
    rf"(?:{_SPARQL_SUBJECT_TOKEN}\s+(?P<head>{_SPARQL_PREDICATE_TOKEN})(?=\s)"
    rf"|;\s*(?P<continued>{_SPARQL_PREDICATE_TOKEN})(?=\s))",
    re.S,
)


def _strip_sparql_line_comments(text: str) -> str:
    out: List[str] = []
    quote = ""
    escaped = False
    in_iri = False
    i = 0
    while i < len(text):
        ch = text[i]
        if quote:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = ""
            i += 1
            continue
        if in_iri:
            out.append(ch)
            if ch == ">":
                in_iri = False
            i += 1
            continue
        if ch in {'"', "'"}:
            quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "<":
            in_iri = True
            out.append(ch)
            i += 1
            continue
        if ch == "#":
            while i < len(text) and text[i] not in "\r\n":
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _expand_sparql_semicolon_chains(text: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        subject = match.group("s")
        pairs = _SPARQL_PREDICATE_OBJECT_RE.finditer(match.group("body"))
        return " ".join(
            f"{subject} {pair.group('p')} {pair.group('o')} ."
            for pair in pairs
        )

    return _SPARQL_SEMICOLON_CHAIN_RE.sub(_replace, text)


def _normalize_sparql_surface(text: str) -> str:
    stripped = _strip_sparql_line_comments(str(text or ""))
    # ``[]`` is an anonymous existential node in a SPARQL basic graph
    # pattern.  The lightweight parser only understands named variables, so
    # lower anonymous nodes to deterministic internal variables before triple
    # extraction.  They remain private PlanIR terms and never reach a wire
    # action or prompt.
    anonymous_counter = {"index": 0}

    def _anonymous_variable(_match: re.Match[str]) -> str:
        value = f"?__anonymous_{anonymous_counter['index']}"
        anonymous_counter["index"] += 1
        return value

    stripped = re.sub(r"\[\s*\]", _anonymous_variable, stripped)
    # Public CWQ/WebQSP exports occasionally concatenate the triple terminator
    # and the next subject (``.?x``).  The parser requires a token boundary.
    stripped = re.sub(
        r"\.(?=(?:\?[A-Za-z_]|ns:(?:m|g)\.))",
        ". ",
        stripped,
    )
    return _expand_sparql_semicolon_chains(stripped)


def _source_predicate_occurrences(text: str) -> List[str]:
    """Read predicate occurrences directly from the public SPARQL surface.

    This deliberately does not consume the normalized AST.  It is the
    independent side of the source-to-AST coverage check and therefore catches
    a semicolon-chain normalizer that silently drops a predicate.
    """

    stripped = _strip_sparql_line_comments(str(text or ""))
    where = _extract_where_body(stripped)
    return [
        _strip_ns_prefix(match.group("head") or match.group("continued") or "")
        for match in _SPARQL_SOURCE_PREDICATE_RE.finditer(where)
    ]


def _read_balanced_expression(text: str, open_index: int) -> Tuple[str, int]:
    """Return the contents and end offset of one balanced parenthesized term."""

    if open_index >= len(text) or text[open_index] != "(":
        return "", open_index
    depth = 1
    quote = ""
    escaped = False
    index = open_index + 1
    out: List[str] = []
    while index < len(text) and depth:
        char = text[index]
        if quote:
            out.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
            index += 1
            continue
        if char in {'"', "'"}:
            quote = char
            out.append(char)
        elif char == "(":
            depth += 1
            out.append(char)
        elif char == ")":
            depth -= 1
            if depth:
                out.append(char)
        else:
            out.append(char)
        index += 1
    if depth:
        return "", open_index
    return "".join(out).strip(), index


def _read_order_atom(text: str, start: int) -> Tuple[str, int]:
    index = start
    depth = 0
    quote = ""
    escaped = False
    while index < len(text):
        char = text[index]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
            index += 1
            continue
        if char in {'"', "'"}:
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            if depth == 0:
                break
            depth -= 1
        elif depth == 0 and (char.isspace() or char == ","):
            break
        index += 1
    return text[start:index].strip(), index


def _parse_order_by(text: str) -> List[Tuple[str, str]]:
    """Parse top-level ORDER BY terms without truncating nested casts."""

    match = re.search(
        r"ORDER\s+BY\s+(.*?)(?:\bLIMIT\b|\bOFFSET\b|$)",
        str(text or ""),
        re.I | re.S,
    )
    if not match:
        return []
    tail = match.group(1)
    index = 0
    order: List[Tuple[str, str]] = []
    while index < len(tail):
        while index < len(tail) and (tail[index].isspace() or tail[index] == ","):
            index += 1
        if index >= len(tail):
            break

        direction = "ASC"
        direction_match = re.match(r"(ASC|DESC)\b", tail[index:], re.I)
        if direction_match:
            direction = direction_match.group(1).upper()
            index += direction_match.end()
            while index < len(tail) and tail[index].isspace():
                index += 1

        if index < len(tail) and tail[index] == "(":
            expression, next_index = _read_balanced_expression(tail, index)
        else:
            expression, next_index = _read_order_atom(tail, index)
        if not expression or next_index <= index:
            break
        order.append((expression, direction))
        index = next_index
    return order

@dataclass
class FilterAST:
    kind: str     # "exists" | "not_exists" | "raw"
    payload: Any  # SparqlAST | str
    # Exact expression inside FILTER(...).  ``payload`` is intentionally
    # structured for EXISTS clauses and therefore cannot serve as a lossless
    # coverage record (the NOT EXISTS || EXISTS time-window form is the main
    # example).  Keep the public source expression alongside it.
    source_text: str = ""

@dataclass
class SparqlAST:
    triples: List[Tuple[str,str,str]]
    optionals: List["SparqlAST"]
    minus: List["SparqlAST"]
    binds: List[Tuple[str,str]]
    values: Dict[str, List[str]]
    filters: List[FilterAST]
    order: List[Tuple[str,str]]        # [(expr_text, "ASC|DESC")]
    limit: Optional[int]
    select_vars: List[str]
    distinct: bool
    unions: List["SparqlAST"]          # 顶层 UNION 的各分支（若非 union，则为空）
    union_prefix: Optional["SparqlAST"] = None
    union_tail: Optional["SparqlAST"] = None

def _extract_block(body: str, start_idx: int) -> Tuple[str, int]:
    assert body[start_idx] == "{"
    depth, i, n = 1, start_idx + 1, len(body)
    out = []
    while i < n and depth > 0:
        c = body[i]
        if c == "{": depth += 1
        elif c == "}": depth -= 1
        if depth > 0: out.append(c)
        i += 1
    return "".join(out), i

def _extract_where_body(sparql: str) -> str:
    m = re.search(r"\bWHERE\b", sparql, re.I)
    if not m: return ""
    j = sparql.find("{", m.end())
    if j < 0: return ""
    inside, _ = _extract_block(sparql, j)
    return inside

# ----- 顶层 UNION 切分（保留共享前后缀，后续 lowering 再 hoist） -----
def _split_union_sections(where_body: str) -> Tuple[List[str], str, str]:
    """
    检测顶层 {…} UNION {…} 模式，返回 (blocks, prefix, tail)。
    若无顶层 UNION，则返回 ([], "", where_body)。
    prefix / tail 表示位于 union 块前后的共享语句（lowering 时只算一次）。
    """

    def _skip_ws_and_comments(pos: int) -> int:
        n_inner = len(where_body)
        i_inner = pos
        while i_inner < n_inner:
            ch = where_body[i_inner]
            if ch.isspace():
                i_inner += 1
                continue
            if ch == "#":
                while i_inner < n_inner and where_body[i_inner] not in {"\n", "\r"}:
                    i_inner += 1
                continue
            break
        return i_inner

    n = len(where_body)
    _UNION_GUARD_TOKENS = {"OPTIONAL", "FILTER", "GRAPH", "SERVICE", "BIND", "VALUES", "MINUS", "NOT", "EXISTS"}

    def _prev_token(idx: int) -> str:
        j = idx - 1
        while j >= 0:
            ch = where_body[j]
            if ch.isspace():
                j -= 1
                continue
            if ch == "#":
                j = where_body.rfind("\n", 0, j)
                if j < 0:
                    return ""
                continue
            if ch in "{}.;":
                return ch
            if ch.isalnum() or ch in {":", "_", "."}:
                end = j + 1
                start = j
                while start > 0 and (where_body[start - 1].isalnum() or where_body[start - 1] in {":", "_", "."}):
                    start -= 1
                return where_body[start:end].upper()
            return ""
        return ""

    def _find_union_seed(start_idx: int) -> Optional[Tuple[int, int, str, int]]:
        """返回 (block_start, block_end, block_text, pos_after_union)"""
        i = start_idx
        while i < n:
            i = _skip_ws_and_comments(i)
            if i >= n:
                break
            if where_body[i] != "{":
                i += 1
                continue
            brace_idx = i
            prev_tok = _prev_token(brace_idx)
            if prev_tok in _UNION_GUARD_TOKENS:
                blk, blk_end = _extract_block(where_body, brace_idx)
                i = blk_end
                continue
            blk, blk_end = _extract_block(where_body, brace_idx)
            k = _skip_ws_and_comments(blk_end)
            if k < n and where_body[k:k+5].upper() == "UNION":
                return brace_idx, blk_end, blk, k + 5
            i = blk_end
        return None

    seed = _find_union_seed(0)
    if not seed:
        # Some official WebQSP queries wrap the UNION expression in one
        # transparent group so that shared clauses can appear before and after
        # it:
        #
        #   shared-prefix . { { left } UNION { right } } shared-tail .
        #
        # The direct scan above deliberately skips over complete groups, so it
        # cannot see that nested UNION.  Descend only into unguarded top-level
        # groups and lift the shared inner/outer clauses into the same
        # prefix/tail representation used by the ordinary lowering path.
        i = 0
        while i < n:
            i = _skip_ws_and_comments(i)
            if i >= n:
                break
            if where_body[i] != "{":
                i += 1
                continue
            brace_idx = i
            prev_tok = _prev_token(brace_idx)
            block, block_end = _extract_block(where_body, brace_idx)
            if prev_tok not in _UNION_GUARD_TOKENS:
                nested_blocks, nested_prefix, nested_tail = _split_union_sections(block)
                if len(nested_blocks) >= 2:
                    prefix = "\n".join(
                        part.strip()
                        for part in (where_body[:brace_idx], nested_prefix)
                        if part.strip()
                    )
                    tail = "\n".join(
                        part.strip()
                        for part in (nested_tail, where_body[block_end:])
                        if part.strip()
                    )
                    return nested_blocks, prefix, tail
            i = block_end
        return [], "", where_body

    blocks: List[str] = []
    prefix = where_body[:seed[0]].strip()
    blocks.append(seed[2])
    i = seed[3]
    tail = ""

    while True:
        i = _skip_ws_and_comments(i)
        if i >= n:
            break
        if where_body[i] != "{":
            tail = where_body[i:].strip()
            break
        blk, j = _extract_block(where_body, i)
        blocks.append(blk)
        i = _skip_ws_and_comments(j)
        if i >= n:
            break
        if where_body[i:i+5].upper() == "UNION":
            i += 5
            continue
        tail = where_body[i:].strip()
        break

    if len(blocks) < 2:
        return [], "", where_body

    return blocks, prefix, tail

# ----- Property Path（/^ 与 /）的最小静态展开 -----
_TP_WITH_PATH = re.compile(
    r"(?P<s>(?:\?[A-Za-z0-9_]+|ns:(?:m|g)\.[A-Za-z0-9_]+))\s+"
    r"(?P<p>(?:\^?ns:[A-Za-z0-9_.]+)(?:/(?:\^?ns:[A-Za-z0-9_.]+))*)\s+"
    r"(?P<o>(?:\?[A-Za-z0-9_]+|ns:[A-Za-z0-9_.]+|\".*?\"(?:@[A-Za-z\-]+|\^\^xsd:[A-Za-z:]+)?))\s*\."
)

def _expand_paths_basic(where_body: str) -> str:
    counter = 0
    out_lines = []
    i = 0
    n = len(where_body)
    while i < n:
        m = _TP_WITH_PATH.search(where_body, i)
        if not m:
            out_lines.append(where_body[i:])
            break
        out_lines.append(where_body[i:m.start()])
        s = m.group("s").strip()
        o = m.group("o").strip()
        p = m.group("p").strip()
        toks = p.split("/")
        has_hat = any(t.startswith("^") for t in toks)
        if len(toks) == 1 and not has_hat:
            out_lines.append(m.group(0))
            i = m.end()
            continue
        prev = s
        for j, t in enumerate(toks):
            is_last = (j == len(toks) - 1)
            if t.startswith("^"):
                pred = t[1:]
                obj = o if is_last else f"?_pp{counter}"; counter += (0 if is_last else 1)
                out_lines.append(f"{obj} {pred} {prev} . ")
                prev = obj
            else:
                pred = t
                obj = o if is_last else f"?_pp{counter}"; counter += (0 if is_last else 1)
                out_lines.append(f"{prev} {pred} {obj} . ")
                prev = obj
        i = m.end()
    return "".join(out_lines)

def parse_synthetic_where(inner: str) -> "SparqlAST":
    return parse_sparql(f"SELECT ?x WHERE {{{inner}}}")


def _force_select_vars(sa: Optional["SparqlAST"], select_vars: List[str]) -> None:
    if sa is None:
        return
    sa.select_vars = list(select_vars or ["?x"])
    for sub in getattr(sa, "optionals", []) or []:
        _force_select_vars(sub, sa.select_vars)
    for sub in getattr(sa, "minus", []) or []:
        _force_select_vars(sub, sa.select_vars)
    for sub in getattr(sa, "unions", []) or []:
        _force_select_vars(sub, sa.select_vars)
    _force_select_vars(getattr(sa, "union_prefix", None), sa.select_vars)
    _force_select_vars(getattr(sa, "union_tail", None), sa.select_vars)

def parse_sparql(s: str) -> SparqlAST:
    s = _normalize_sparql_surface(s)
    where = _extract_where_body(s)
    # 先把 /^ 与 / 做静态展开
    where = _expand_paths_basic(where)
    union_blocks, union_prefix, union_tail = _split_union_sections(where)

    if len(union_blocks) >= 2:
        order = _parse_order_by(s)
        ml = re.search(r"LIMIT\s+(\d+)", s, re.I)
        limit = int(ml.group(1)) if ml else None
        msel = re.search(r"SELECT\s+(DISTINCT\s+)?(?P<vs>.+?)\s+WHERE", s, re.I | re.S)
        sel_vars = SPARQL_VAR_RE.findall(msel.group("vs") or "") if msel else []
        distinct = bool(msel and msel.group(1))
        target_vars = sel_vars or ["?x"]
        branches = []
        for blk in union_blocks:
            branch_ast = parse_synthetic_where(blk)
            _force_select_vars(branch_ast, target_vars)
            branches.append(branch_ast)
        prefix_ast = None
        if union_prefix:
            prefix_ast = parse_synthetic_where(union_prefix)
            _force_select_vars(prefix_ast, target_vars)
        tail_ast = None
        if union_tail:
            tail_ast = parse_synthetic_where(union_tail)
            _force_select_vars(tail_ast, target_vars)
        return SparqlAST(
            triples=[], optionals=[], minus=[], binds=[], values={}, filters=[],
            order=order, limit=limit, select_vars=target_vars, distinct=distinct,
            unions=branches, union_prefix=prefix_ast, union_tail=tail_ast,
        )

    triples: List[Tuple[str,str,str]] = []
    for m in TRIPLE_RE.finditer(where):
        triples.append((m.group("s"), m.group("p").replace("ns:",""), m.group("o")))

    optionals: List[SparqlAST] = []
    minus: List[SparqlAST] = []
    binds: List[Tuple[str,str]] = []
    values: Dict[str, List[str]] = {}
    filters: List[FilterAST] = []

    i, n = 0, len(where)
    while i < n:
        rest = where[i:]
        leading_ws = len(rest) - len(rest.lstrip())
        clause_pos = i + leading_ws
        clause_rest = where[clause_pos:]

        def _starts_clause(keyword: str) -> bool:
            if not re.match(rf"{re.escape(keyword)}\b", clause_rest, re.I):
                return False
            if clause_pos <= 0:
                return True
            prev = where[clause_pos - 1]
            # The scanner advances one character at a time.  Without this
            # boundary check, the suffix of predicates such as
            # ``transport_terminus`` is misread as a MINUS clause.
            return not (prev.isalnum() or prev in {"_", ".", ":", "?"})

        if _starts_clause("OPTIONAL"):
            j = where.find("{", clause_pos + len("OPTIONAL"))
            if j < 0:
                i = clause_pos + len("OPTIONAL")
                continue
            blk, k = _extract_block(where, j)
            optionals.append(parse_sparql(f"SELECT ?x WHERE {{{blk}}}"))
            i = k; continue

        if _starts_clause("MINUS"):
            j = where.find("{", clause_pos + len("MINUS"))
            if j < 0:
                i = clause_pos + len("MINUS")
                continue
            blk, k = _extract_block(where, j)
            minus.append(parse_sparql(f"SELECT ?x WHERE {{{blk}}}"))
            i = k; continue

        if _starts_clause("FILTER"):
            open_p = where.find("(", clause_pos + len("FILTER"))
            if open_p < 0:
                i = clause_pos + len("FILTER")
                continue
            depth, k = 1, open_p+1; expr=[]
            while k < n and depth > 0:
                c = where[k]
                if c == "(": depth += 1
                elif c == ")": depth -= 1
                if depth > 0: expr.append(c)
                k += 1
            expr_txt = "".join(expr).strip()
            if re.match(r"NOT\s+EXISTS\s*\{", expr_txt, re.I):
                j2 = expr_txt.upper().find("{")
                sub, _ = _extract_block(expr_txt, j2)
                filters.append(
                    FilterAST(
                        "not_exists",
                        parse_sparql(f"SELECT ?x WHERE {{{sub}}}"),
                        source_text=expr_txt,
                    )
                )
            elif re.match(r"EXISTS\s*\{", expr_txt, re.I):
                j2 = expr_txt.upper().find("{")
                sub, _ = _extract_block(expr_txt, j2)
                filters.append(
                    FilterAST(
                        "exists",
                        parse_sparql(f"SELECT ?x WHERE {{{sub}}}"),
                        source_text=expr_txt,
                    )
                )
            else:
                filters.append(FilterAST("raw", expr_txt, source_text=expr_txt))
            i = k; continue

        m_bind = re.search(r"BIND\s*\(\s*(.*?)\s+AS\s+(\?[A-Za-z0-9_]+)\s*\)", rest, re.I)
        if m_bind:
            binds.append((m_bind.group(1).strip(), m_bind.group(2)))
            i += rest.find(m_bind.group(0)) + len(m_bind.group(0)); continue

        m_vals = re.search(r"VALUES\s+(\?[A-Za-z0-9_]+)\s*\{(.*?)\}", rest, re.I | re.S)
        if m_vals:
            var = m_vals.group(1)
            vals = re.findall(r"\"(.*?)\"", m_vals.group(2))
            vals.extend(re.findall(r"\bns:((?:m|g)\.[A-Za-z0-9_\-]+)\b", m_vals.group(2)))
            if vals: values[var] = vals
            i += rest.find(m_vals.group(0)) + len(m_vals.group(0)); continue

        i += 1

    order = _parse_order_by(s)
    ml = re.search(r"LIMIT\s+(\d+)", s, re.I)
    limit = int(ml.group(1)) if ml else None
    msel = re.search(r"SELECT\s+(DISTINCT\s+)?(?P<vs>.+?)\s+WHERE", s, re.I | re.S)
    sel_vars = SPARQL_VAR_RE.findall(msel.group("vs") or "") if msel else []
    distinct = bool(msel and msel.group(1))

    return SparqlAST(
        triples=triples, optionals=optionals, minus=minus, binds=binds, values=values, filters=filters,
        order=order, limit=limit, select_vars=sel_vars or ["?x"], distinct=distinct, unions=[],
        union_prefix=None, union_tail=None,
    )

# ==============================
# 2) L2：原生线性 plan（保真）
# ==============================
@dataclass
class NativeStep:
    op: str
    args: Dict[str, Any]
    children: List["NativeStep"] = field(default_factory=list)

def _build_sparql_native_fragment(sa: SparqlAST) -> List[NativeStep]:
    steps: List[NativeStep] = []
    if sa.unions:
        if sa.union_prefix:
            steps.extend(_build_sparql_native_fragment(sa.union_prefix))
        ch = [build_sparql_native_linear(x) for x in sa.unions]
        steps.append(NativeStep("UNION", {}, children=[NativeStep("BLOCK", {}, children=c) for c in ch]))
        if sa.union_tail:
            steps.extend(_build_sparql_native_fragment(sa.union_tail))
    else:
        for (s, p, o) in sa.triples:
            steps.append(NativeStep("TRIPLE", {"s": s, "p": p, "o": o}))
        for sub in sa.optionals:
            steps.append(NativeStep("OPTIONAL", {}, children=build_sparql_native_linear(sub)))
        for sub in sa.minus:
            steps.append(NativeStep("MINUS", {}, children=build_sparql_native_linear(sub)))
        for f in sa.filters:
            if f.kind == "exists":
                steps.append(NativeStep("EXISTS", {}, children=build_sparql_native_linear(f.payload)))
            elif f.kind == "not_exists":
                steps.append(NativeStep("NOT_EXISTS", {}, children=build_sparql_native_linear(f.payload)))
            else:
                steps.append(NativeStep("FILTER", {"expr": f.payload}))
        for (expr, var) in sa.binds:
            steps.append(NativeStep("BIND", {"expr": expr, "var": var}))
        if sa.values:
            steps.append(NativeStep("VALUES", {"values": sa.values}))
    return steps


def build_sparql_native_linear(sa: SparqlAST) -> List[NativeStep]:
    steps: List[NativeStep] = _build_sparql_native_fragment(sa)
    if sa.distinct:
        steps.append(NativeStep("DISTINCT", {}))
    for (expr, dir_) in sa.order:
        steps.append(NativeStep("ORDER", {"key": expr, "dir": dir_}))
    if sa.limit is not None:
        steps.append(NativeStep("LIMIT", {"k": sa.limit}))
    steps.append(NativeStep("PROJECT", {"vars": sa.select_vars or ["?x"]}))
    return steps

def render_native_plan_text(steps: List[NativeStep], indent: int = 0) -> str:
    pad = "  " * indent
    out = []
    for st in steps:
        if st.op == "TRIPLE":
            out.append(f"{pad}- TRIPLE  {st.args['s']}  {st.args['p']}  {st.args['o']}")
        elif st.op in ("OPTIONAL","MINUS","EXISTS","NOT_EXISTS"):
            out.append(f"{pad}- {st.op}")
            out.append(render_native_plan_text(st.children, indent+1))
        elif st.op == "FILTER":
            out.append(f"{pad}- FILTER  ({st.args.get('expr')})")
        elif st.op == "BIND":
            out.append(f"{pad}- BIND    ({st.args.get('expr')}) AS {st.args.get('var')}")
        elif st.op == "VALUES":
            def _fmt_vals(d): return " ".join([f"{k} {{ {', '.join(v)} }}" for k,v in (d or {}).items()])
            out.append(f"{pad}- VALUES  { _fmt_vals(st.args.get('values')) }")
        elif st.op == "UNION":
            out.append(f"{pad}- UNION")
            for ch in st.children:
                out.append(render_native_plan_text(ch.children, indent+1))
        elif st.op == "DISTINCT":
            out.append(f"{pad}- DISTINCT")
        elif st.op == "ORDER":
            out.append(f"{pad}- ORDER   BY {st.args.get('key')} {st.args.get('dir')}")
        elif st.op == "LIMIT":
            out.append(f"{pad}- LIMIT   {st.args.get('k')}")
        elif st.op == "PROJECT":
            out.append(f"{pad}- PROJECT {', '.join(st.args.get('vars') or [])}")
        else:
            out.append(f"{pad}- {st.op} {st.args}")
    return "\n".join(out)

# ==============================
# 3) Gate 判定
# ==============================
@dataclass
class GateDecision:
    ok: bool
    reasons: List[str]


class UnsupportedPlanError(ValueError):
    """Raised when SPARQL tuple semantics cannot be represented by unary sets."""

def _has_property_path(raw: str) -> bool:
    # 仅对 | ? * + 的 Path 形式 Gate；^ 与 / 已静态展开
    return bool(re.search(r"\sns:[^\s\)\}]+[\|\?\*\+]", raw))

def decide_gate(sparql_text: str, sa: SparqlAST, *, check_property_path: bool = True, ignore_var_neq: bool = True) -> GateDecision:
    reasons: List[str] = []
    # 不再因 EXISTS/NOT_EXISTS gate —— 可见层已支持
    if not ignore_var_neq:
        raw_filters = [f.payload for f in sa.filters if f.kind == "raw"]
        if any(re.search(r"\?[A-Za-z0-9_]+\s*!=\s*\?[A-Za-z0-9_]+", str(x)) for x in raw_filters):
            reasons.append("var!=var")
    if check_property_path and _has_property_path(sparql_text):
        reasons.append("property_path")
    raw_filters = [
        str(f.payload or "")
        for f in sa.filters
        if f.kind == "raw"
    ]
    if any(
        re.search(
            r"xsd:[A-Za-z_]+\s*\(\s*\?\w+\s*\)\s*[-+*/]",
            expr,
            re.I,
        )
        and (
            _parse_zero_difference_comparison(expr) is None
            or not _extract_dynamic_scalar_joins(sa)
        )
        for expr in raw_filters
    ):
        reasons.append("unsupported_filter_arithmetic")
    if any(
        re.search(r"\?\w+\s*=\s*\?\w+", expr)
        for expr in raw_filters
    ):
        reasons.append("unsupported_filter_var_equality")
    return GateDecision(ok=(len(reasons)==0), reasons=reasons)


def _replace_ast_variable(sa: SparqlAST, old: str, new: str) -> None:
    """Apply one FILTER equality alias inside one parsed query scope."""

    if old == new:
        return

    def replace(value: Any) -> Any:
        if not isinstance(value, str):
            return value
        return re.sub(rf"(?<![A-Za-z0-9_]){re.escape(old)}(?![A-Za-z0-9_])", new, value)

    sa.triples = [(replace(s), replace(p), replace(o)) for s, p, o in sa.triples]
    sa.binds = [(replace(expr), replace(var)) for expr, var in sa.binds]
    sa.values = {replace(var): [replace(value) for value in values] for var, values in sa.values.items()}
    sa.order = [(replace(expr), direction) for expr, direction in sa.order]
    sa.select_vars = [replace(var) for var in sa.select_vars]
    for filter_ast in sa.filters:
        if filter_ast.kind == "raw":
            filter_ast.payload = replace(filter_ast.payload)
            filter_ast.source_text = replace(filter_ast.source_text)
    for nested in list(sa.optionals or []) + list(sa.minus or []) + list(sa.unions or []):
        _replace_ast_variable(nested, old, new)
    if sa.union_prefix is not None:
        _replace_ast_variable(sa.union_prefix, old, new)
    if sa.union_tail is not None:
        _replace_ast_variable(sa.union_tail, old, new)


def _lower_filter_variable_equalities(sa: SparqlAST) -> List[str]:
    """Lower pure variable identity filters by unifying their AST variables.

    This preserves tuple identity in the graph IR instead of approximating
    ``?left = ?right`` as an intersection of independently projected values.
    Arbitrary expressions and inequalities remain unsupported.
    """

    lowered_sources: List[str] = []
    kept: List[FilterAST] = []
    selected = set(sa.select_vars or [])
    for filter_ast in sa.filters or []:
        if filter_ast.kind != "raw":
            kept.append(filter_ast)
            continue
        source = str(filter_ast.source_text or filter_ast.payload or "").strip()
        expression = _strip_balanced_outer_parentheses(str(filter_ast.payload or ""))
        match = re.fullmatch(r"(\?[A-Za-z0-9_]+)\s*=\s*(\?[A-Za-z0-9_]+)", expression)
        if not match:
            kept.append(filter_ast)
            continue
        left, right = match.groups()
        if left == right:
            lowered_sources.append(source)
            continue
        if left in selected and right not in selected:
            old, new = right, left
        else:
            old, new = left, right
        _replace_ast_variable(sa, old, new)
        lowered_sources.append(source)
    sa.filters = kept
    for nested in list(sa.optionals or []) + list(sa.minus or []) + list(sa.unions or []):
        lowered_sources.extend(_lower_filter_variable_equalities(nested))
    if sa.union_prefix is not None:
        lowered_sources.extend(_lower_filter_variable_equalities(sa.union_prefix))
    if sa.union_tail is not None:
        lowered_sources.extend(_lower_filter_variable_equalities(sa.union_tail))
    return lowered_sources

# ==============================
# 4) L3b：可见 8 原语 plan（常量池 + 全局 DIFF & 字面量半连接 & FILTER 解析）
# ==============================
@dataclass
class Step:
    op: str
    args: Dict[str, Any]
    produces: Optional[str]
    requires: List[str]
    uid: Optional[str] = None
    produces_type: Optional[str] = None
    type_chain: List[str] = field(default_factory=list)
    helpers: List[Dict[str, Any]] = field(default_factory=list)
    # SPARQL variable represented by the produced set.  This is a compiler
    # invariant, not an execution hint: owner-scoped constraints may only be
    # attached to a set with the same bound variable.
    bound_var: Optional[str] = None
    constraint_ids: List[str] = field(default_factory=list)
    # Compiler-only provenance: a constant answer guard can become a
    # correlated comparison when a singleton root is widened by retrieval.
    # Keep this out of serialized PlanIR so source-plan identities stay stable.
    answer_anchor_ids: List[str] = field(default_factory=list)

    def to_minimal(self) -> Dict[str, Any]:
        payload = {
            "uid": self.uid,
            "op": self.op,
            "args": dict(self.args or {}),
            "produces": self.produces,
            "requires": list(self.requires or []),
            "produces_type": self.produces_type,
            "bound_var": self.bound_var,
        }
        if self.constraint_ids:
            payload["constraint_ids"] = list(self.constraint_ids)
        if self.helpers:
            payload["helpers"] = copy.deepcopy(self.helpers)
        return payload

def _new_sid(counter: Dict[str,int]) -> str:
    i = counter.get("i", 0); counter["i"] = i+1; return f"S{i}"

def _is_mid(x: str) -> bool: return isinstance(x,str) and (x.startswith("ns:m.") or x.startswith("ns:g."))
def _is_ns_resource(x: str) -> bool:
    return bool(
        isinstance(x, str)
        and re.fullmatch(r"ns:[A-Za-z0-9_.$-]+", x.strip())
    )
def _mid_val(x: str) -> str: return x.replace("ns:","") if x.startswith("ns:") else x
def _strip_ns_prefix(x: str) -> str: return x[3:] if x.startswith("ns:") else x
def _is_var(x: str) -> bool: return isinstance(x,str) and x.startswith("?")
def _first_var_in_expr(expr: str) -> Optional[str]:
    m = re.search(r"\?[A-Za-z0-9_]+", expr or ""); return m.group(0) if m else None

def _label_for_mid(catalog: GraphCatalog, value: Any) -> Optional[str]:
    """Resolve a Freebase MID to a display label when the caller supplied a resolver."""
    if not isinstance(value, str):
        return None
    mid = _mid_val(value)
    if not mid.startswith(("m.", "g.")):
        return None
    resolver = getattr(catalog, "label_resolver", None)
    if not callable(resolver):
        return None
    try:
        label = resolver(mid)
    except Exception:
        return None
    label = str(label or "").strip()
    if not label or label == mid:
        return None
    return label

def _mid_filter_args(catalog: GraphCatalog, pred: str, value: str) -> Dict[str, Any]:
    """Preserve resource equality; a name is display metadata, not a literal."""
    from tot.protocol.intents import IdentityReference

    helper_value = value if str(value or "").startswith("ns:") else f"ns:{value}"
    label = _label_for_mid(catalog, helper_value)
    public_id = _mid_val(helper_value)
    args: Dict[str, Any] = {"attr": pred, "op": "==", "value": public_id,
                            "value_type": "entity_reference",
                            "value_source": IdentityReference(public_id).to_dict()}
    if label:
        args["value_label"] = label
        args["value_mid"] = helper_value
        args["resolved_value"] = helper_value
    return args

_LIT_RE = re.compile(r'^"(.*?)"(?:@[A-Za-z\-]+|\^\^xsd:[A-Za-z:]+)?$')
def _strip_literal(o: str) -> Optional[str]:
    m = _LIT_RE.match(o or ""); return m.group(1) if m else None


def _date_only(value: str) -> str:
    from tot.protocol.literals import canonical_temporal

    parsed = canonical_temporal(value)
    if parsed is not None:
        return parsed.lexical.split("T", 1)[0]
    return str(value or "").strip().strip('"')


def _extract_question_time_mentions(question: str) -> List[Dict[str, str]]:
    """Compatibility wrapper for the shared public-literal parser."""

    from tot.protocol.literals import extract_question_time_mentions

    return extract_question_time_mentions(question)


def _normalize_time_windows_for_question(
    windows: List[Tuple[str, str, str, str, str, str]],
    question: str = "",
    *,
    dataset_snapshot_date: Optional[str] = None,
) -> List[Dict[str, Any]]:
    if not windows:
        return []
    q = str(question or "")
    mentions = _extract_question_time_mentions(q)
    from tot.protocol.literals import question_has_current_intent

    from tot.protocol.profiles import FREEBASE_DATASET_SNAPSHOT_DATE

    snapshot_date = FREEBASE_DATASET_SNAPSHOT_DATE if dataset_snapshot_date is None else str(dataset_snapshot_date)
    current_intent = question_has_current_intent(q)
    out: List[Dict[str, Any]] = []
    for owner, base, start_pred, end_pred, left_bound, right_bound in windows:
        left = _date_only(left_bound)
        right = _date_only(right_bound)
        visible_left = left
        visible_right = right
        value_source = "sparql"
        pushdown_allowed = True

        matched = next(
            (
                item
                for item in mentions
                if item.get("start") == left and item.get("end") == right
            ),
            None,
        )
        if matched:
            value_source = str(matched.get("source") or "question_time")
        elif current_intent and left == right == snapshot_date:
            visible_left = "as_of_dataset"
            visible_right = "as_of_dataset"
            value_source = "as_of_dataset"
        else:
            value_source = "unavailable"
            pushdown_allowed = False

        out.append(
            {
                "owner": owner,
                "base": base,
                "start_pred": start_pred,
                "end_pred": end_pred,
                "left_bound": left,
                "right_bound": right,
                "value": (start_pred, end_pred, visible_left, visible_right),
                "value_source": value_source,
                "pushdown": pushdown_allowed,
                "key": ("time", owner, start_pred, end_pred, left, right),
            }
        )
    return out

# —— 从 FILTER 中抽取 “变量 vs 字面量” 比较（含 xsd:*()）——
_VAR = r"\?[A-Za-z0-9_]+"
_LIT = r'"[^"]*"(?:\^\^xsd:[A-Za-z:]+|@[A-Za-z\-]+)?'
_NUM = r'-?\d+(?:\.\d+)?'
_CAST = r"xsd:[A-Za-z_]+\s*\(\s*(?P<var>%s)\s*\)" % _VAR

def _numeric_field_cast_args(wrappers: List[str]) -> Dict[str, Any]:
    from tot.protocol.literals import NUMERIC_FIELD_CASTS
    normalized = [str(wrapper).lower() for wrapper in wrappers]
    if not any(wrapper in NUMERIC_FIELD_CASTS for wrapper in normalized):
        return {}
    if len(normalized) != 1:
        raise UnsupportedPlanError("numeric_field_cast_chain_unsupported")
    return {"field_cast": normalized[0]}


def _numeric_cast_filter_operands(field_wrappers, literal, literal_wrappers):
    """Keep both operand types of an explicit numeric field comparison."""
    from tot.protocol.literals import cast_numeric_literal, numeric_token_datatype, public_datatype_family
    args = _numeric_field_cast_args(field_wrappers)
    if not args:
        return literal, args
    token = str(literal).strip()
    typed = re.fullmatch(r'"([^"\\]*)"\^\^(xsd:[A-Za-z]+)', token)
    if typed:
        lexical, datatype = typed.groups()
    elif token.startswith('"') and token.endswith('"'):
        lexical, datatype = token[1:-1], "xsd:string"
    else:
        lexical, datatype = token, numeric_token_datatype(token)
    if literal_wrappers:
        conversion = _numeric_field_cast_args(literal_wrappers)
        if not conversion:
            raise UnsupportedPlanError("numeric_comparison_constant_wrapper_unsupported")
        numeric = cast_numeric_literal(lexical, datatype, conversion["field_cast"])
        if numeric is None:
            raise UnsupportedPlanError("numeric_comparison_constant_cast_invalid")
        lexical, datatype = str(numeric), conversion["field_cast"]
        literal = lexical
    if public_datatype_family(datatype) != "numeric":
        raise UnsupportedPlanError("numeric_comparison_constant_type_unsupported")
    args["value_type"] = datatype
    return literal, args


def _extract_var_lit_filters(filters: List[FilterAST]) -> List[Tuple[str,str,str,Dict[str,Any]]]:
    out: List[Tuple[str,str,str,Dict[str,Any]]] = []
    for f in filters:
        if getattr(f, "kind", "") != "raw":
            continue
        comparison = _split_top_level_filter_comparison(str(f.payload or ""))
        if not comparison:
            continue
        left, operator, right = comparison
        left_kind, left_value, left_wrappers = _unwrap_filter_operand(left)
        right_kind, right_value, right_wrappers = _unwrap_filter_operand(right)
        if left_kind == "var" and right_kind == "literal":
            literal, args = _numeric_cast_filter_operands(left_wrappers, right_value, right_wrappers)
            out.append((left_value, operator, literal, args))
        elif right_kind == "var" and left_kind == "literal":
            literal, args = _numeric_cast_filter_operands(right_wrappers, left_value, left_wrappers)
            out.append((right_value, _invert_comparison(operator), literal, args))
    return out


def _scalar_optional_constraints(
    records: List[ConstraintRecord],
    time_windows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Return null-safe scalar bounds not already represented as overlap."""
    overlap_fields: Set[Tuple[str, str]] = set()
    for window in time_windows or []:
        if not isinstance(window, dict):
            continue
        owner = str(window.get("owner") or "")
        for predicate in (window.get("start_pred"), window.get("end_pred")):
            if owner and predicate:
                overlap_fields.add((owner, str(predicate)))

    out: List[Dict[str, Any]] = []
    for record in records or []:
        if record.lowering_kind != "nullsafe_scalar":
            continue
        if (str(record.owner_var or ""), str(record.predicate or "")) in overlap_fields:
            continue
        literal = _strip_literal(str(record.value or ""))
        if literal is None:
            literal = str(record.value or "").strip('"')
        out.append(
            {
                "owner": record.owner_var,
                "pred": record.predicate,
                "op": record.operator,
                "value": literal,
                "missing_policy": "include",
                "key": ("nullsafe_scalar", record.source_filter_id),
                "source_filter_id": record.source_filter_id,
            }
        )
    return out


def _extract_var_var_filters(filters: List[FilterAST]) -> List[Tuple[str, str, str]]:
    """Extract binary comparisons whose two operands are SPARQL variables."""
    out: List[Tuple[str, str, str]] = []
    pattern = re.compile(rf"({_VAR})\s*(=|!=|<=|>=|<|>)\s*({_VAR})", re.I)
    cast_pattern = re.compile(r"xsd:[A-Za-z_]+\s*\(\s*(\?[A-Za-z0-9_]+)\s*\)", re.I)
    for flt in filters or []:
        if getattr(flt, "kind", "") != "raw":
            continue
        expr = cast_pattern.sub(r"\1", str(flt.payload or ""))
        out.extend((lhs, op, rhs) for lhs, op, rhs in pattern.findall(expr))
    return out


_ZERO_DIFFERENCE_RE = re.compile(
    r"^\s*xsd:[A-Za-z_]+\s*\(\s*(?P<left>\?[A-Za-z0-9_]+)\s*\)\s*"
    r"-\s*xsd:[A-Za-z_]+\s*\(\s*(?P<right>\?[A-Za-z0-9_]+)\s*\)\s*"
    r"(?P<op><=|>=|<|>)\s*0(?:\.0+)?\s*$",
    re.I,
)


def _parse_zero_difference_comparison(expr: str) -> Optional[Tuple[str, str, str]]:
    """Return the equivalent variable comparison for a safe zero difference."""

    text = _strip_balanced_outer_parentheses(str(expr or ""))
    match = _ZERO_DIFFERENCE_RE.fullmatch(text)
    if not match:
        return None
    return match.group("left"), match.group("op"), match.group("right")


def _extract_dynamic_scalar_joins(sa: SparqlAST) -> List[Dict[str, Any]]:
    """Lower public field-to-field comparisons with one fixed reference owner."""

    target = sa.select_vars[0] if sa.select_vars else "?x"
    value_sources: Dict[str, List[Tuple[str, str, Tuple[str, str, str]]]] = collections.defaultdict(list)
    for triple in list(sa.triples or []):
        subject, predicate, obj = triple
        if _is_var(obj) and (_is_var(subject) or _is_mid(subject)):
            value_sources[obj].append((subject, predicate, triple))

    out: List[Dict[str, Any]] = []
    for filter_ast in sa.filters or []:
        if filter_ast.kind != "raw":
            continue
        parsed = _parse_zero_difference_comparison(str(filter_ast.payload or ""))
        if parsed is None:
            continue
        lhs, operator, rhs = parsed
        for lhs_owner, lhs_pred, lhs_triple in value_sources.get(lhs, []):
            for rhs_owner, rhs_pred, rhs_triple in value_sources.get(rhs, []):
                if lhs_owner == rhs_owner:
                    continue
                if _is_var(lhs_owner) and _is_mid(rhs_owner):
                    candidate_owner, candidate_pred = lhs_owner, lhs_pred
                    reference_mid, reference_pred = _mid_val(rhs_owner), rhs_pred
                    normalized_op = operator
                elif _is_mid(lhs_owner) and _is_var(rhs_owner):
                    candidate_owner, candidate_pred = rhs_owner, rhs_pred
                    reference_mid, reference_pred = _mid_val(lhs_owner), lhs_pred
                    normalized_op = _invert_comparison(operator)
                else:
                    continue
                out.append(
                    {
                        "owner": candidate_owner,
                        "predicate": candidate_pred,
                        "operator": normalized_op,
                        "reference_mid": reference_mid,
                        "reference_predicate": reference_pred,
                        "source_text": str(filter_ast.source_text or filter_ast.payload or "").strip(),
                        "skip_triples": {lhs_triple, rhs_triple},
                        "key": (
                            "dynamic_scalar",
                            candidate_owner,
                            candidate_pred,
                            normalized_op,
                            reference_mid,
                            reference_pred,
                        ),
                    }
                )
    return out


def _invert_comparison(op: str) -> str:
    return {"<": ">", ">": "<", "<=": ">=", ">=": "<=", "=": "=", "!=": "!="}.get(op, op)


@dataclass
class ConstraintRecord:
    """Lossless accounting record for one semantic FILTER constraint.

    A record starts as ``pending`` and is changed only by the lowering audit.
    Keeping this ledger separate from the generated action list prevents a
    syntactically accepted FILTER from disappearing without making the whole
    query unsupported.
    """

    source_filter_id: str
    owner_var: Optional[str]
    predicate: Optional[str]
    operator: Optional[str]
    value: Any
    wrapper: Optional[str]
    lowered_plan_step: Optional[str] = None
    status: str = "pending"
    source_text: str = ""
    lowering_kind: str = ""
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_filter_id": self.source_filter_id,
            "owner_var": self.owner_var,
            "predicate": self.predicate,
            "operator": self.operator,
            "value": copy.deepcopy(self.value),
            "wrapper": self.wrapper,
            "lowered_plan_step": self.lowered_plan_step,
            "status": self.status,
            "source_text": self.source_text,
            "lowering_kind": self.lowering_kind,
            "reason": self.reason,
        }


def _strip_balanced_outer_parentheses(text: str) -> str:
    value = str(text or "").strip()
    while value.startswith("(") and value.endswith(")"):
        depth = 0
        quote = ""
        escaped = False
        closes_at_end = False
        for index, char in enumerate(value):
            if quote:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == quote:
                    quote = ""
                continue
            if char in {'"', "'"}:
                quote = char
                continue
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    closes_at_end = index == len(value) - 1
                    break
        if not closes_at_end:
            break
        value = value[1:-1].strip()
    return value


def _split_top_level_filter_comparison(expr: str) -> Optional[Tuple[str, str, str]]:
    text = _strip_balanced_outer_parentheses(expr)
    depth = 0
    quote = ""
    escaped = False
    operators = ("!=", "<=", ">=", "=", "<", ">")
    index = 0
    while index < len(text):
        char = text[index]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
            index += 1
            continue
        if char in {'"', "'"}:
            quote = char
            index += 1
            continue
        if char == "(":
            depth += 1
            index += 1
            continue
        if char == ")":
            depth = max(0, depth - 1)
            index += 1
            continue
        if depth == 0:
            matched = next((op for op in operators if text.startswith(op, index)), None)
            if matched:
                left = text[:index].strip()
                right = text[index + len(matched) :].strip()
                if left and right:
                    return left, matched, right
                return None
        index += 1
    return None


def _unwrap_filter_operand(value: str) -> Tuple[str, str, List[str]]:
    """Return ``(kind, value, wrappers)`` for a safe scalar operand."""
    text = _strip_balanced_outer_parentheses(value)
    wrappers: List[str] = []
    while True:
        match = re.fullmatch(r"(?P<fn>str|xsd:[A-Za-z_]+)\s*\((?P<body>.*)\)", text, re.I | re.S)
        if not match:
            break
        body = _strip_balanced_outer_parentheses(match.group("body"))
        # Only unary wrappers are safe.  A comma at top level would mean an
        # arbitrary function signature rather than a cast/string view.
        if _split_top_level_arguments(body) is None:
            return "unsupported", text, wrappers
        wrappers.append(match.group("fn"))
        text = body
    if re.fullmatch(_VAR, text):
        return "var", text, wrappers
    if re.fullmatch(r"ns:(?:m|g)\.[A-Za-z0-9_\-]+", text):
        return "mid", text, wrappers
    if re.fullmatch(_LIT, text, re.I | re.S) or re.fullmatch(_NUM, text):
        return "literal", text, wrappers
    return "unsupported", text, wrappers


def _split_top_level_arguments(body: str) -> Optional[List[str]]:
    """Return unary argument list, or ``None`` when a top-level comma exists."""
    depth = 0
    quote = ""
    escaped = False
    for char in str(body or ""):
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
            continue
        if char in {'"', "'"}:
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
        elif char == "," and depth == 0:
            return None
    return [str(body or "").strip()]


_NULLSAFE_SCALAR_RE = re.compile(
    r"NOT\s+EXISTS\s*\{\s*(?P<owner>\?\w+)\s+ns:(?P<pred>[A-Za-z0-9_.]+)\s+\?\w+\s*\.?\s*\}"
    r"\s*\|\|\s*EXISTS\s*\{\s*(?P=owner)\s+ns:(?P=pred)\s+(?P<value_var>\?\w+)\s*\."
    r"\s*FILTER\s*\((?P<comparison>.*?)\)\s*\.?\s*\}",
    re.I | re.S,
)


def _parse_nullsafe_scalar_filter(expr: str) -> Optional[Dict[str, Any]]:
    match = _NULLSAFE_SCALAR_RE.search(str(expr or ""))
    if not match:
        return None
    comparison = _split_top_level_filter_comparison(match.group("comparison"))
    if not comparison:
        return None
    left, operator, right = comparison
    left_kind, left_value, left_wrappers = _unwrap_filter_operand(left)
    right_kind, right_value, right_wrappers = _unwrap_filter_operand(right)
    value_var = match.group("value_var")
    if left_kind == "var" and left_value == value_var and right_kind in {"literal", "mid"}:
        literal = right_value
        wrappers = left_wrappers
    elif right_kind == "var" and right_value == value_var and left_kind in {"literal", "mid"}:
        literal = left_value
        wrappers = right_wrappers
        operator = _invert_comparison(operator)
    else:
        return None
    return {
        "owner_var": match.group("owner"),
        "predicate": match.group("pred"),
        "operator": operator,
        "value": literal,
        "wrapper": "|".join(wrappers) if wrappers else None,
    }


def _iter_source_filters(sa: Optional[SparqlAST]) -> List[FilterAST]:
    ordered: List[FilterAST] = []

    def visit(ast: Optional[SparqlAST]) -> None:
        if ast is None:
            return
        visit(ast.union_prefix)
        for branch in ast.unions or []:
            visit(branch)
        visit(ast.union_tail)
        ordered.extend(list(ast.filters or []))
        for nested in ast.optionals or []:
            visit(nested)
        for nested in ast.minus or []:
            visit(nested)

    visit(sa)
    return ordered


def build_constraint_records(sa: SparqlAST) -> List[ConstraintRecord]:
    """Build a complete FILTER ledger before any visible-plan lowering."""
    target = sa.select_vars[0] if sa.select_vars else "?x"
    _var_from_pred, value_to_owner, _var_edges, _mids = _collect_graph_hints(sa, target)
    records: List[ConstraintRecord] = []
    for index, filter_ast in enumerate(_iter_source_filters(sa)):
        source_id = f"F{index:04d}"
        expr = str(filter_ast.source_text or filter_ast.payload or "").strip()
        compact = re.sub(r"\s+", " ", expr).strip()

        if re.search(r"\blang(?:Matches)?\s*\(", expr, re.I) or re.search(r"!\s*isLiteral\s*\(", expr, re.I):
            records.append(
                ConstraintRecord(
                    source_filter_id=source_id,
                    owner_var=target,
                    predicate=None,
                    operator=None,
                    value=None,
                    wrapper="lang",
                    status="intentionally_ignored",
                    source_text=expr,
                    lowering_kind="language_guard",
                    reason="answer_language_guard",
                )
            )
            continue

        dynamic_scalar = _parse_zero_difference_comparison(compact)
        if dynamic_scalar:
            left_var, operator, right_var = dynamic_scalar
            dynamic_join = next(
                (
                    join
                    for join in _extract_dynamic_scalar_joins(sa)
                    if str(join.get("source_text") or "").strip() == compact
                ),
                None,
            )
            records.append(
                ConstraintRecord(
                    source_filter_id=source_id,
                    owner_var=(dynamic_join or {}).get("owner"),
                    predicate=(dynamic_join or {}).get("predicate"),
                    operator=(dynamic_join or {}).get("operator") or operator,
                    value={"left": left_var, "right": right_var},
                    wrapper="zero_difference",
                    source_text=expr,
                    lowering_kind="dynamic_scalar_comparison",
                    status="pending" if dynamic_join else "unsupported",
                    reason="" if dynamic_join else "comparison_variable_has_no_property_owner",
                )
            )
            continue

        if (
            len(_extract_var_var_filters([filter_ast])) >= 2
            and _extract_dynamic_interval_joins(sa)
        ):
            records.append(
                ConstraintRecord(
                    source_filter_id=source_id,
                    owner_var=target,
                    predicate="dynamic_comparison",
                    operator="overlap",
                    value=None,
                    wrapper="conjunction",
                    source_text=expr,
                    lowering_kind="dynamic_comparison",
                )
            )
            continue

        optional_scalar = _parse_nullsafe_scalar_filter(expr)
        if optional_scalar:
            records.append(
                ConstraintRecord(
                    source_filter_id=source_id,
                    owner_var=optional_scalar["owner_var"],
                    predicate=optional_scalar["predicate"],
                    operator=optional_scalar["operator"],
                    value=optional_scalar["value"],
                    wrapper=optional_scalar["wrapper"],
                    source_text=expr,
                    lowering_kind="nullsafe_scalar",
                )
            )
            continue

        comparison = _split_top_level_filter_comparison(compact)
        if comparison:
            left, operator, right = comparison
            left_kind, left_value, left_wrappers = _unwrap_filter_operand(left)
            right_kind, right_value, right_wrappers = _unwrap_filter_operand(right)

            target_neq = operator == "!=" and (
                (left_kind == "var" and left_value == target and right_kind in {"var", "mid"})
                or (right_kind == "var" and right_value == target and left_kind in {"var", "mid"})
            )
            if target_neq:
                variable_pair = left_kind == right_kind == "var"
                records.append(
                    ConstraintRecord(
                        source_filter_id=source_id,
                        owner_var=target,
                        predicate="id",
                        operator="!=",
                        value=right_value if left_value == target else left_value,
                        wrapper=None,
                        status="pending" if variable_pair else "intentionally_ignored",
                        source_text=expr,
                        lowering_kind="node_binding_comparison" if variable_pair else "answer_anchor_inequality",
                        reason="" if variable_pair else "dataset_answer_anchor_guard",
                    )
                )
                continue

            variable = ""
            literal: Any = None
            wrappers: List[str] = []
            normalized_operator = operator
            if left_kind == "var" and right_kind in {"literal", "mid"}:
                variable, literal, wrappers = left_value, right_value, left_wrappers
            elif right_kind == "var" and left_kind in {"literal", "mid"}:
                variable, literal, wrappers = right_value, left_value, right_wrappers
                normalized_operator = _invert_comparison(operator)
            if variable:
                owner_pred = value_to_owner.get(variable)
                records.append(
                    ConstraintRecord(
                        source_filter_id=source_id,
                        owner_var=owner_pred[0] if owner_pred else None,
                        predicate=owner_pred[1] if owner_pred else None,
                        operator=normalized_operator,
                        value=literal,
                        wrapper="|".join(wrappers) if wrappers else None,
                        source_text=expr,
                        lowering_kind="scalar_comparison",
                        status="pending" if owner_pred else "unsupported",
                        reason="" if owner_pred else "comparison_variable_has_no_property_owner",
                    )
                )
                continue

            if left_kind == right_kind == "var":
                records.append(
                    ConstraintRecord(
                        source_filter_id=source_id,
                        owner_var=value_to_owner.get(left_value, (None, None))[0],
                        predicate="dynamic_comparison",
                        operator=operator,
                        value={"left": left_value, "right": right_value},
                        wrapper=None,
                        source_text=expr,
                        lowering_kind="dynamic_comparison",
                    )
                )
                continue

        records.append(
            ConstraintRecord(
                source_filter_id=source_id,
                owner_var=None,
                predicate=None,
                operator=None,
                value=None,
                wrapper=None,
                status="unsupported",
                source_text=expr,
                lowering_kind="unsupported_filter",
                reason="filter_expression_not_lowerable",
            )
        )
    return records


def _extract_dynamic_interval_joins(sa: SparqlAST) -> List[Dict[str, Any]]:
    """Recognize interval overlap against dates owned by a public reference.

    A common WebQSP form compares a candidate interval to an interval whose
    endpoints are graph values rather than question literals, for example
    ``?candidate_from < ?event_end`` and ``?candidate_to > ?event_start``.
    The ordinary unary Filter lowering cannot intersect entity and literal
    sets.  Represent the pair as one overlap filter whose bounds are resolved
    from the fixed entity by the executor.
    """
    target = sa.select_vars[0] if sa.select_vars else "?x"
    value_sources: Dict[str, List[Tuple[str, str, Tuple[str, str, str]]]] = collections.defaultdict(list)
    for triple in list(getattr(sa, "triples", []) or []):
        subject, pred, obj = triple
        if _is_var(obj) and (_is_var(subject) or _is_mid(subject)):
            value_sources[obj].append((subject, pred, triple))

    comparisons = _extract_var_var_filters(list(getattr(sa, "filters", []) or []))
    if len(comparisons) < 2:
        return []

    candidates: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for lhs, op, rhs in comparisons:
        for lhs_owner, lhs_pred, lhs_triple in value_sources.get(lhs, []):
            for rhs_owner, rhs_pred, rhs_triple in value_sources.get(rhs, []):
                if lhs_owner == rhs_owner:
                    continue
                if _is_var(lhs_owner) and _is_mid(rhs_owner):
                    candidate_owner, reference_owner = lhs_owner, rhs_owner
                    candidate_var, candidate_pred, candidate_triple = lhs, lhs_pred, lhs_triple
                    reference_var, reference_pred, reference_triple = rhs, rhs_pred, rhs_triple
                    normalized_op = op
                elif _is_mid(lhs_owner) and _is_var(rhs_owner):
                    candidate_owner, reference_owner = rhs_owner, lhs_owner
                    candidate_var, candidate_pred, candidate_triple = rhs, rhs_pred, rhs_triple
                    reference_var, reference_pred, reference_triple = lhs, lhs_pred, lhs_triple
                    normalized_op = _invert_comparison(op)
                elif _is_var(lhs_owner) and _is_var(rhs_owner):
                    if lhs_owner == target and rhs_owner != target:
                        candidate_owner, reference_owner = lhs_owner, rhs_owner
                        candidate_var, candidate_pred, candidate_triple = lhs, lhs_pred, lhs_triple
                        reference_var, reference_pred, reference_triple = rhs, rhs_pred, rhs_triple
                        normalized_op = op
                    elif rhs_owner == target and lhs_owner != target:
                        candidate_owner, reference_owner = rhs_owner, lhs_owner
                        candidate_var, candidate_pred, candidate_triple = rhs, rhs_pred, rhs_triple
                        reference_var, reference_pred, reference_triple = lhs, lhs_pred, lhs_triple
                        normalized_op = _invert_comparison(op)
                    else:
                        continue
                else:
                    continue

                reference_key = (
                    f"mid:{_mid_val(reference_owner)}"
                    if _is_mid(reference_owner)
                    else f"var:{reference_owner}"
                )
                key = (candidate_owner, reference_key)
                spec = candidates.setdefault(
                    key,
                    {
                        "owner": candidate_owner,
                        "reference_mid": _mid_val(reference_owner) if _is_mid(reference_owner) else "",
                        "reference_owner": reference_owner if _is_var(reference_owner) else "",
                        "skip_triples": set(),
                    },
                )
                spec["skip_triples"].update({candidate_triple, reference_triple})
                if normalized_op in {"<", "<="}:
                    spec["candidate_start_pred"] = candidate_pred
                    spec["reference_end_pred"] = reference_pred
                    spec["start_op"] = normalized_op
                    spec["candidate_start_var"] = candidate_var
                    spec["reference_end_var"] = reference_var
                elif normalized_op in {">", ">="}:
                    spec["candidate_end_pred"] = candidate_pred
                    spec["reference_start_pred"] = reference_pred
                    spec["end_op"] = normalized_op
                    spec["candidate_end_var"] = candidate_var
                    spec["reference_start_var"] = reference_var

    out: List[Dict[str, Any]] = []
    required = {
        "candidate_start_pred",
        "candidate_end_pred",
        "reference_start_pred",
        "reference_end_pred",
        "start_op",
        "end_op",
    }
    for (_owner, _reference_key), spec in sorted(candidates.items()):
        if not required.issubset(spec):
            continue
        dynamic_bounds = {
            "start_attr": spec["reference_start_pred"],
            "end_attr": spec["reference_end_pred"],
            "start_op": spec["start_op"],
            "end_op": spec["end_op"],
        }
        if spec.get("reference_mid"):
            dynamic_bounds["anchor_id"] = spec["reference_mid"]
        else:
            dynamic_bounds["reference_owner"] = spec["reference_owner"]
        out.append(
            {
                "owner": spec["owner"],
                "value": (
                    spec["candidate_start_pred"],
                    spec["candidate_end_pred"],
                    "reference_interval",
                    "reference_interval",
                ),
                "dynamic_bounds": dynamic_bounds,
                "overlap_ops": (spec["start_op"], spec["end_op"]),
                "missing_policy": "exclude",
                "skip_triples": set(spec["skip_triples"]),
                "key": (
                    "dynamic_interval",
                    spec["owner"],
                    spec.get("reference_mid") or spec.get("reference_owner"),
                    spec["candidate_start_pred"],
                    spec["candidate_end_pred"],
                    spec["reference_start_pred"],
                    spec["reference_end_pred"],
                    spec["start_op"],
                    spec["end_op"],
                ),
            }
        )
    return out


def _collect_target_neq_mid_filters(filters: List[FilterAST], target_var: str) -> Set[str]:
    if not target_var:
        return set()
    out: Set[str] = set()
    for f in filters:
        if getattr(f, "kind", "") != "raw":
            continue
        comparison = _split_top_level_filter_comparison(str(f.payload or ""))
        if comparison and comparison[1] == "!=":
            left_kind, left, _ = _unwrap_filter_operand(comparison[0])
            right_kind, right, _ = _unwrap_filter_operand(comparison[2])
            if left_kind == "var" and left == target_var and right_kind == "mid":
                out.add(_mid_val(right))
            elif right_kind == "var" and right == target_var and left_kind == "mid":
                out.add(_mid_val(left))
    return out


def _collect_target_neq_var_filters(filters: List[FilterAST], target_var: str) -> List[str]:
    """Return variables excluded from the projected variable by ``!=``.

    The visible action algebra can express this common CWQ pattern as a set
    difference once both variables have materialized aliases.  Inequalities
    between two non-projected variables remain outside this unary-set
    lowering and are intentionally not returned here.
    """
    if not target_var:
        return []
    pattern = re.compile(r"(\?[A-Za-z0-9_]+)\s*!=\s*(\?[A-Za-z0-9_]+)", re.I)
    out: List[str] = []
    seen: Set[str] = set()
    for f in filters:
        if getattr(f, "kind", "") != "raw":
            continue
        for lhs, rhs in pattern.findall(str(f.payload or "")):
            other = rhs if lhs == target_var else lhs if rhs == target_var else None
            if other and other != target_var and other not in seen:
                out.append(other)
                seen.add(other)
    return out

# ----- Freebase ontology 辅助：识别“类型谓词” -----
_ONTOLOGY_DIR = (Path(__file__).resolve().parent.parent / "ontology")
_TYPE_KEYWORDS = ("type", "category", "classification", "degree", "kind", "genre", "status")
_TYPE_META_ROOTS = {"common.topic", "type.type"}

@lru_cache(maxsize=1)
def _load_ontology_schema() -> FreebaseSchemaSnapshot:
    """Share schema parsing and declaration precedence with the graph backend."""
    return load_freebase_schema(_ONTOLOGY_DIR)


@lru_cache(maxsize=1)
def _load_property_range_map() -> Dict[str, str]:
    return dict(_load_ontology_schema().property_range_map)


@lru_cache(maxsize=1)
def _load_property_domain_range_map() -> Dict[str, Tuple[str, str]]:
    schema = _load_ontology_schema()
    return {
        prop: (domain, schema.property_range_map[prop])
        for prop, domain in schema.property_domain_map.items()
        if prop in schema.property_range_map
    }

@lru_cache(maxsize=1)
def _load_type_parent_map() -> Dict[str, Set[str]]:
    return collections.defaultdict(
        set, {child: set(parents) for child, parents in _load_ontology_schema().type_parents.items()},
    )

@lru_cache(maxsize=None)
def _type_ancestors(type_id: str) -> Set[str]:
    parents = _load_type_parent_map()
    if not parents:
        return {type_id}
    res: Set[str] = set()
    stack: List[str] = [type_id]
    while stack:
        cur = stack.pop()
        if cur in res:
            continue
        res.add(cur)
        stack.extend(parents.get(cur, ()))
    return res

def _is_probable_type_predicate(predicate: str) -> bool:
    pred_clean = _strip_ns_prefix(predicate)
    range_map = _load_property_range_map()
    range_type = range_map.get(pred_clean)
    if not range_type:
        return False

    ancestors = _type_ancestors(range_type)
    non_meta = {a for a in ancestors if a not in _TYPE_META_ROOTS and a != range_type}
    if non_meta:
        return False

    last_token = pred_clean.split(".")[-1]
    # A type-like range describes the values returned by a property; it does
    # not make the property itself a type-membership relation.  For example,
    # ``engineering.mains_power.compatible_plugs`` targets
    # ``engineering.power_plug_type`` but must remain an ordinary entity edge
    # so a fixed plug MID can act as a public graph anchor.
    has_keyword = any(kw in last_token for kw in _TYPE_KEYWORDS)
    if not has_keyword and range_type not in {"type.type"}:
        return False

    return True

def _looks_like_type_relation(predicate: str) -> bool:
    pred_clean = _strip_ns_prefix(predicate)
    if pred_clean in _RELATION_MID_COMPACT_WHITELIST:
        return True
    return _is_probable_type_predicate(pred_clean)


def _is_compact_type_filter_relation(predicate: str) -> bool:
    return _strip_ns_prefix(predicate or "") in _TYPE_RELATION_WHITELIST

def _is_compact_mid_filter_relation(predicate: str) -> bool:
    return _strip_ns_prefix(predicate or "") in _RELATION_MID_COMPACT_WHITELIST

@dataclass
class BuildCtx:
    counter: Dict[str,int]
    steps: List[Step]
    const_pool: Dict[str,str] = field(default_factory=dict)   # mid -> alias
    post_diff_set: Set[str] = field(default_factory=set)      # mids（不带 ns:）
    used_var_edges: Set[Tuple[str,str,str]] = field(default_factory=set)  # 已使用的变量边（subject,predicate,object）
    alias_var: Dict[str, str] = field(default_factory=dict)   # internal: set alias -> SPARQL variable

    def get_const_alias(self, mid: str) -> str:
        m = _mid_val(mid)
        if m not in self.const_pool:
            a = _new_sid(self.counter)
            self.steps.append(Step("RETRIEVE", {"mid": m}, a, []))
            self.const_pool[m] = a
        return self.const_pool[m]

    def bind_alias(self, alias: Optional[str], var: Optional[str]) -> Optional[str]:
        if alias and var and _is_var(var):
            self.alias_var[str(alias)] = str(var)
            for step in reversed(self.steps):
                if step.produces == str(alias):
                    step.bound_var = str(var)
                    break
        return alias

    def var_for_alias(self, alias: Optional[str]) -> Optional[str]:
        if not alias:
            return None
        return self.alias_var.get(str(alias))

    def binding_path(self, root_alias: str, variable: str) -> List[str]:
        """Find one unambiguous positive-plan occurrence of a source variable."""
        by_alias = {step.produces: step for step in self.steps if step.produces}
        found: List[List[str]] = []
        pending = [[root_alias]]
        while pending:
            path = pending.pop()
            alias = path[-1]
            if self.var_for_alias(alias) == variable:
                found.append(path)
                continue
            step = by_alias.get(alias)
            if step is None:
                continue
            if step.op == "INTERSECT":
                children = step.requires
            elif step.op in {"HOP", "FILTER", "COMPARE", "PROJECT", "ORDER_BY", "TOPK"}:
                children = step.requires[:1]
            else:
                continue  # A projected/ranked set is not a joint binding.
            pending.extend(path + [child] for child in children if child not in path)
        if len(found) != 1:
            raise UnsupportedPlanError("correlated_node_binding_unavailable_or_ambiguous")
        return found[0]


def _bfs_var_path(
    var_edges: List[Tuple[str, str, str]],
    src: str,
    dst: str,
    *,
    used_edges: Optional[Set[Tuple[str, str, str]]] = None,
) -> Optional[List[Tuple[str, str, Tuple[str, str, str]]]]:
    adj = collections.defaultdict(list)
    for u, pp, v in var_edges:
        edge_key = (u, pp, v)
        adj[u].append((v, pp, "fwd", edge_key))
        adj[v].append((u, pp, "rev", edge_key))
    q = collections.deque([src])
    prev = {src: None}
    pe: Dict[Tuple[str, str], Tuple[str, str, Tuple[str, str, str]]] = {}
    used = used_edges or set()
    while q:
        u = q.popleft()
        if u == dst:
            break
        neighbors = sorted(adj.get(u, []), key=lambda item: (item[3] in used))
        for (w, pp, dd, edge_key) in neighbors:
            if w in prev:
                continue
            prev[w] = u
            pe[(u, w)] = (pp, dd, edge_key)
            q.append(w)
    if dst not in prev:
        return None
    seq = []
    cur = dst
    while prev[cur] is not None:
        u = prev[cur]
        pp, dd, edge_key = pe[(u, cur)]
        seq.append((pp, dd, edge_key))
        cur = u
    seq.reverse()
    return seq


def _reverse_var_path(
    path: List[Tuple[str, str, Tuple[str, str, str]]]
) -> List[Tuple[str, str, Tuple[str, str, str]]]:
    out: List[Tuple[str, str, Tuple[str, str, str]]] = []
    for pp, dd, edge_key in reversed(path or []):
        out.append((pp, "rev" if dd == "fwd" else "fwd", edge_key))
    return out


def _walk_alias_path(
    ctx: BuildCtx,
    src_alias: str,
    path: List[Tuple[str, str, Tuple[str, str, str]]],
    *,
    start_var: Optional[str] = None,
    mark_used: bool = True,
) -> Tuple[str, Optional[str]]:
    cur = src_alias
    cur_var = start_var or ctx.var_for_alias(src_alias)
    for (pp, dd, edge_key) in path or []:
        nb = _new_sid(ctx.counter)
        ctx.steps.append(Step("HOP", {"pred": pp, "direction": dd}, nb, [cur]))
        if mark_used and edge_key:
            ctx.used_var_edges.add(edge_key)
        if edge_key:
            u, _, v = edge_key
            cur_var = v if dd == "fwd" else u
        else:
            cur_var = None
        ctx.bind_alias(nb, cur_var)
        cur = nb
    return cur, cur_var


def _ensure_alias_var(
    ctx: BuildCtx,
    alias: Optional[str],
    desired_var: Optional[str],
    var_edges: List[Tuple[str, str, str]],
) -> Optional[str]:
    if not alias or not desired_var or not _is_var(desired_var):
        return alias
    cur_var = ctx.var_for_alias(alias)
    if cur_var == desired_var:
        return alias
    if not cur_var:
        return None
    path = _bfs_var_path(var_edges, cur_var, desired_var, used_edges=ctx.used_var_edges)
    if not path:
        return None
    projected, final_var = _walk_alias_path(ctx, alias, path, start_var=cur_var)
    if final_var != desired_var:
        return None
    return projected


def _dedupe_aliases(aliases: List[str]) -> List[str]:
    uniq: List[str] = []
    seen: Set[str] = set()
    for alias in aliases or []:
        if not alias or alias in seen:
            continue
        uniq.append(alias)
        seen.add(alias)
    return uniq


def _collect_graph_hints(
    sa: Optional[SparqlAST],
    target: str,
) -> Tuple[Dict[str, str], Dict[str, Tuple[str, str]], List[Tuple[str, str, str]], List[str]]:
    var_from_pred: Dict[str, str] = {}
    value_to_owner: Dict[str, Tuple[str, str]] = {}
    var_edges: List[Tuple[str, str, str]] = []
    anchor_mids: List[str] = []

    def visit(ast: Optional[SparqlAST]) -> None:
        if ast is None:
            return
        dynamic_skip: Set[Tuple[str, str, str]] = set()
        for join in _extract_dynamic_interval_joins(ast):
            dynamic_skip.update(join.get("skip_triples") or set())
        visit(ast.union_prefix)
        for br in ast.unions:
            visit(br)
        visit(ast.union_tail)
        for sub in ast.optionals:
            visit(sub)
        for sub in ast.minus:
            visit(sub)
        for (s, p, o) in ast.triples:
            if (s, p, o) in dynamic_skip:
                continue
            pred_is_type = _looks_like_type_relation(p)
            if _is_mid(s) and _is_var(o):
                # A fixed RDF subject is always an executable forward anchor,
                # even when the predicate name looks type-like (for example
                # music.artist.genre or common.topic.notable_types).  Type
                # constraint lowering only applies to ``?var p fixed_mid``.
                anchor_mids.append(_mid_val(s))
                if s == target:
                    var_from_pred[o] = p
            elif _is_var(s) and _is_ns_resource(o):
                if _is_mid(o) and not pred_is_type:
                    anchor_mids.append(_mid_val(o))
            elif _is_var(s) and _is_var(o):
                var_edges.append((s, p, o))
                if s == target:
                    var_from_pred[o] = p
                value_to_owner[o] = (s, p)

    visit(sa)
    return var_from_pred, value_to_owner, var_edges, anchor_mids


def _fragment_can_reach_target(sa: Optional[SparqlAST], target: str) -> bool:
    if sa is None:
        return False
    var_from_pred, value_to_owner, var_edges, _ = _collect_graph_hints(sa, target)
    var_nodes: Set[str] = set()
    for (u, _, v) in var_edges:
        var_nodes.add(u)
        var_nodes.add(v)
    for var in var_from_pred.keys():
        var_nodes.add(var)
    for owner, _pred in value_to_owner.values():
        var_nodes.add(owner)
    for (s, _, o) in sa.triples:
        if _is_var(s):
            var_nodes.add(s)
        if _is_var(o):
            var_nodes.add(o)
    has_executable_anchor = any(
        (_is_mid(s) and _is_var(o))
        or (_is_var(s) and _is_mid(o) and not _looks_like_type_relation(p))
        for s, p, o in sa.triples
    )
    if target in var_nodes and has_executable_anchor:
        for (s, _p, o) in sa.triples:
            if _is_mid(s) and _is_var(o) and o != target:
                if not _bfs_var_path(var_edges, o, target):
                    return False
            elif _is_var(s) and _is_mid(o) and s != target:
                if not _bfs_var_path(var_edges, s, target):
                    return False
        return True
    if sa.triples or sa.optionals or sa.minus or sa.binds or sa.values:
        return False
    raw_filters = [f for f in sa.filters if getattr(f, "kind", "") == "raw"]
    if not raw_filters:
        return False
    for f in raw_filters:
        vars_in_expr = set(SPARQL_VAR_RE.findall(str(f.payload or "")))
        if vars_in_expr - {target}:
            return False
    return True


def _merge_conjunct_asts(*asts: Optional[SparqlAST], select_vars: Optional[List[str]] = None) -> SparqlAST:
    triples: List[Tuple[str, str, str]] = []
    optionals: List[SparqlAST] = []
    minus: List[SparqlAST] = []
    binds: List[Tuple[str, str]] = []
    values: Dict[str, List[str]] = {}
    filters: List[FilterAST] = []
    target_vars = list(select_vars or ["?x"])

    for ast in asts:
        if ast is None:
            continue
        triples.extend(copy.deepcopy(ast.triples or []))
        optionals.extend(copy.deepcopy(ast.optionals or []))
        minus.extend(copy.deepcopy(ast.minus or []))
        binds.extend(copy.deepcopy(ast.binds or []))
        filters.extend(copy.deepcopy(ast.filters or []))
        for key, vals in (ast.values or {}).items():
            cur = values.setdefault(key, [])
            for val in vals:
                if val not in cur:
                    cur.append(val)

    merged = SparqlAST(
        triples=triples,
        optionals=optionals,
        minus=minus,
        binds=binds,
        values=values,
        filters=filters,
        order=[],
        limit=None,
        select_vars=target_vars,
        distinct=False,
        unions=[],
        union_prefix=None,
        union_tail=None,
    )
    _force_select_vars(merged, target_vars)
    return merged


def _ordered_union_branches(branches: List[SparqlAST], target: str) -> List[SparqlAST]:
    def _sig(br: SparqlAST) -> Tuple[Tuple[str, ...], int]:
        _, _, _, mids = _collect_graph_hints(br, target)
        mids_sig = tuple(sorted(set(mids)))
        return mids_sig, len(mids_sig)

    return sorted(branches, key=_sig)


def _combine_aliases_on_var(
    ctx: BuildCtx,
    aliases: List[str],
    *,
    var_edges: Optional[List[Tuple[str, str, str]]] = None,
    desired_var: Optional[str] = None,
    op: str = "INTERSECT",
) -> Optional[str]:
    op = (op or "INTERSECT").upper()
    uniq = list(aliases or []) if op == "DIFF" else _dedupe_aliases(aliases)
    uniq = [alias for alias in uniq if alias]
    if not uniq:
        return None
    if len(uniq) == 1:
        return uniq[0]

    target_var = desired_var
    if not target_var:
        target_var = next((ctx.var_for_alias(a) for a in uniq if ctx.var_for_alias(a)), None)

    normalized: List[str] = []
    if target_var and var_edges is not None:
        for alias in uniq:
            projected = _ensure_alias_var(ctx, alias, target_var, var_edges)
            if not projected:
                raise UnsupportedPlanError(
                    f"cannot_bind_{ctx.var_for_alias(alias) or 'unknown'}_to_{target_var}"
                )
            normalized.append(projected)
    else:
        normalized = list(uniq)
    if op != "DIFF":
        normalized = _dedupe_aliases(normalized)
    if not normalized:
        return None
    if len(normalized) == 1:
        return normalized[0]

    out = _new_sid(ctx.counter)
    ctx.steps.append(Step(op, {"sets": normalized}, out, normalized))
    if target_var and all(ctx.var_for_alias(alias) == target_var for alias in normalized):
        ctx.bind_alias(out, target_var)
    return out


def _combine_conjunct_aliases(
    ctx: BuildCtx,
    aliases: List[str],
    *,
    var_edges: Optional[List[Tuple[str, str, str]]] = None,
    target_var: Optional[str] = None,
) -> Optional[str]:
    return _combine_aliases_on_var(
        ctx,
        aliases,
        var_edges=var_edges,
        desired_var=target_var,
        op="INTERSECT",
    )


def _enforce_residual_entity_edges(
    out_alias: Optional[str],
    *,
    target: str,
    var_edges: List[Tuple[str, str, str]],
    catalog: GraphCatalog,
    ctx: BuildCtx,
    deferred_edges: Optional[Set[Tuple[str, str, str]]] = None,
) -> Optional[str]:
    """Close unused entity edges against the same public path witnesses.

    Independent set membership is insufficient for a cycle: the endpoint
    must equal the variable bound in this particular answer witness. Reuse
    Compare/Project, which already preserve those bindings. An unbound leaf
    adjacent to the answer only requires the existing existence semijoin.
    """
    if not out_alias:
        return out_alias
    deferred = set(deferred_edges or ())
    current = out_alias
    for edge in var_edges:
        if edge in ctx.used_var_edges or edge in deferred:
            continue
        subject, predicate, obj = edge
        target_type = _catalog_property_target_type(catalog, predicate)
        bound_variables = set(ctx.alias_var.values())
        if target_type in _FREEBASE_LITERAL_RANGE_TYPES:
            continue
        if not target_type and not {subject, obj}.issubset(bound_variables):
            continue
        # Prefer starting at the answer when possible; otherwise recover the
        # already bound subject from the joint witness, never a fresh set.
        origin, endpoint, direction = (
            (obj, subject, "rev") if obj == target else (subject, obj, "fwd")
        )
        if origin not in bound_variables:
            continue
        origin_path = ctx.binding_path(current, origin)
        endpoint_path = (
            ctx.binding_path(current, endpoint) if endpoint in bound_variables else None
        )
        if not endpoint_path and origin != target:
            continue  # Non-target unbound branches remain coverage-gated.
        origin_alias = current
        prefix = []
        if origin != target:
            origin_alias = _new_sid(ctx.counter)
            ctx.steps.append(Step(
                "PROJECT", {"from_set": current, "mode": "same_path", "binding_path": origin_path},
                origin_alias, list(dict.fromkeys(origin_path)),
            ))
            ctx.bind_alias(origin_alias, origin)
            prefix = [origin_alias]
        reached = _new_sid(ctx.counter)
        ctx.steps.append(Step("HOP", {"pred": predicate, "direction": direction}, reached, [origin_alias]))
        ctx.bind_alias(reached, endpoint)
        if endpoint_path:
            right_path = [reached] + prefix + endpoint_path
            matched = _new_sid(ctx.counter)
            ctx.steps.append(Step(
                "COMPARE", {"from_set": reached, "mode": "same_path", "op": "==",
                            "left_path": [reached], "right_path": right_path},
                matched, list(dict.fromkeys(right_path)),
            ))
            ctx.bind_alias(matched, endpoint)
            answer_path = [matched, reached] + prefix + [current]
            returned = _new_sid(ctx.counter)
            ctx.steps.append(Step(
                "PROJECT", {"from_set": matched, "mode": "same_path", "binding_path": answer_path},
                returned, list(dict.fromkeys(answer_path)),
            ))
            ctx.bind_alias(returned, target)
            current = returned
        else:
            returned = _new_sid(ctx.counter)
            ctx.steps.append(Step("HOP", {
                "pred": predicate, "direction": "rev" if direction == "fwd" else "fwd",
            }, returned, [reached]))
            ctx.bind_alias(returned, target)
            constrained = _new_sid(ctx.counter)
            ctx.steps.append(Step("INTERSECT", {"sets": [current, returned]}, constrained, [current, returned]))
            ctx.bind_alias(constrained, target)
            current = constrained
        ctx.used_var_edges.add(edge)
    return current


def _apply_order_limit_to_alias(
    out_alias: Optional[str],
    sa: SparqlAST,
    *,
    ctx: BuildCtx,
    var_from_pred: Dict[str, str],
    value_to_owner: Dict[str, Tuple[str, str]],
    var_edges: List[Tuple[str, str, str]],
    owner_constraint_aliases: Sequence[str] = (),
) -> Optional[str]:
    if not out_alias or not sa.order or not sa.limit:
        return out_alias
    target = sa.select_vars[0] if sa.select_vars else "?x"
    expr, dir_ = sa.order[0]
    cast_args = _numeric_field_cast_args(_unwrap_filter_operand(expr or "")[2])
    var = _first_var_in_expr(expr or "")
    attr = var_from_pred.get(var or "", None)
    steps = ctx.steps
    counter = ctx.counter

    if attr:
        s_ord = _new_sid(counter)
        steps.append(Step("ORDER_BY", {"attr": attr, "dir": dir_, **cast_args}, s_ord, [out_alias]))
        ctx.bind_alias(s_ord, ctx.var_for_alias(out_alias) or target)
        s_top = _new_sid(counter)
        steps.append(Step("TOPK", {"k": int(sa.limit)}, s_top, [s_ord]))
        ctx.bind_alias(s_top, ctx.var_for_alias(s_ord) or target)
        return s_top

    if var and var in value_to_owner:
        owner, owner_pred = value_to_owner[var]
        # Re-traversing an already used target/owner edge is intentional here:
        # the target alias now contains the merged WHERE constraints.
        path = _bfs_var_path(var_edges, target, owner)
        if path:
            cur, _ = _walk_alias_path(
                ctx,
                out_alias,
                path,
                start_var=target,
                mark_used=False,
            )
            constrained_owner_aliases = [cur]
            constrained_owner_aliases.extend(
                alias
                for alias in owner_constraint_aliases
                if alias and alias != cur and ctx.var_for_alias(alias) == owner
            )
            if len(constrained_owner_aliases) > 1:
                cur = _combine_aliases_on_var(
                    ctx,
                    constrained_owner_aliases,
                    var_edges=var_edges,
                    desired_var=owner,
                    op="INTERSECT",
                ) or cur
            so = _new_sid(counter)
            steps.append(Step("ORDER_BY", {"attr": owner_pred, "dir": dir_, **cast_args}, so, [cur]))
            ctx.bind_alias(so, owner)
            # LIMIT belongs to rows at the variable that owns the sort key.
            # Applying TopK after projecting back loses order provenance.
            st = _new_sid(counter)
            steps.append(Step("TOPK", {"k": int(sa.limit)}, st, [so]))
            ctx.bind_alias(st, owner)
            back, _ = _walk_alias_path(ctx, st, _reverse_var_path(path), start_var=owner, mark_used=False)
            si = _new_sid(counter)
            steps.append(Step("INTERSECT", {"sets": [out_alias, back]}, si, [out_alias, back]))
            ctx.bind_alias(si, target)
            return si
    return out_alias


def _ontology_property_target_type(pred: Optional[str]) -> Optional[str]:
    if not pred:
        return None
    return _load_property_range_map().get(pred)


_FREEBASE_LITERAL_RANGE_TYPES = {
    "type.boolean",
    "type.datetime",
    "type.float",
    "type.id",
    "type.int",
    "type.key",
    "type.lang",
    "type.rawstring",
    "type.text",
    "type.uri",
}


def _catalog_property_target_type(catalog: GraphCatalog, pred: Optional[str]) -> Optional[str]:
    if not pred:
        return None
    resolver = getattr(catalog, "property_range_resolver", None)
    if resolver is not None:
        try:
            resolved = resolver(str(pred))
        except Exception:
            resolved = None
        if resolved:
            return _strip_ns_prefix(str(resolved))
    return _ontology_property_target_type(pred)


def _iter_sparql_triples(sa: Optional[SparqlAST]) -> Iterable[Tuple[str, str, str]]:
    if sa is None:
        return
    for triple in sa.triples:
        yield triple
    for child in sa.optionals:
        yield from _iter_sparql_triples(child)
    for child in sa.minus:
        yield from _iter_sparql_triples(child)
    for child in sa.unions:
        yield from _iter_sparql_triples(child)
    yield from _iter_sparql_triples(sa.union_prefix)
    yield from _iter_sparql_triples(sa.union_tail)


def _selected_scalar_projection(
    sa: SparqlAST,
    catalog: GraphCatalog,
) -> Optional[Tuple[str, str, str]]:
    """Return ``(selected_var, owner_term, predicate)`` for literal answers.

    The graph action algebra represents sets of Freebase nodes. A selected
    datetime/string/number is projected from its owner set with a public
    NodeFeature action rather than materialized through a graph Hop.
    """
    selected_var = sa.select_vars[0] if sa.select_vars else "?x"
    candidates: Set[Tuple[str, str]] = set()
    for subject, predicate, obj in _iter_sparql_triples(sa):
        if obj != selected_var or not (_is_var(subject) or _is_mid(subject)):
            continue
        target_type = _catalog_property_target_type(catalog, predicate)
        if target_type in _FREEBASE_LITERAL_RANGE_TYPES:
            candidates.add((subject, predicate))
    if not candidates:
        return None
    if len(candidates) != 1:
        rendered = ",".join(f"{owner}:{pred}" for owner, pred in sorted(candidates))
        raise UnsupportedPlanError(f"ambiguous_scalar_answer_projection:{rendered}")
    owner_term, predicate = next(iter(candidates))
    return selected_var, owner_term, predicate


def _standalone_constant_scalar_projection(
    sa: SparqlAST,
    projection: Tuple[str, str, str],
) -> bool:
    """Whether a fixed-owner scalar can be projected without losing joins."""

    selected_var, owner_term, predicate = projection
    if not _is_mid(owner_term):
        return False
    if sa.unions or sa.union_prefix or sa.union_tail or sa.optionals or sa.minus:
        return False
    if sa.order or sa.limit is not None:
        return False
    triples = list(sa.triples or [])
    return bool(triples) and all(
        triple == (owner_term, predicate, selected_var) for triple in triples
    )


def _has_answer_language_guard(sa: SparqlAST, selected_var: str) -> bool:
    """Whether the source publicly constrains a scalar answer to a language.

    Freebase ``type.object.name`` is multilingual.  The existing public
    ``name`` feature is its canonical English projection, so language-guarded
    name queries should use that feature instead of emitting every alias.
    """

    for filter_ast in _iter_source_filters(sa):
        text = str(filter_ast.source_text or filter_ast.payload or "")
        if selected_var not in text:
            continue
        if re.search(r"\blang(?:Matches)?\s*\(", text, re.I):
            return True
    return False


def _public_scalar_answer_attr(
    sa: SparqlAST,
    scalar_projection: Optional[Tuple[str, str, str]],
) -> str:
    if scalar_projection is None:
        return "name"
    selected_var, _owner, predicate = scalar_projection
    if predicate in {"type.object.name", "fb:type.object.name"} and _has_answer_language_guard(
        sa, selected_var
    ):
        return "name"
    return predicate


def _property_domain_type(pred: Optional[str]) -> Optional[str]:
    if not pred:
        return None
    pair = _load_property_domain_range_map().get(pred)
    return pair[0] if pair else None


_GENERIC_TYPE_ROOTS = {
    "common.topic",
    "type.type",
    "base.type_ontology.agent",
    "base.type_ontology.abstract",
    "base.type_ontology.animate",
    "base.type_ontology.inanimate",
    "base.type_ontology.physically_instantiable",
}


def _type_compat_score(candidate_type: Optional[str], target_type: Optional[str]) -> int:
    if not candidate_type or not target_type:
        return 0
    if candidate_type == target_type:
        return 5
    cand_anc = _type_ancestors(candidate_type)
    targ_anc = _type_ancestors(target_type)
    if target_type in cand_anc or candidate_type in targ_anc:
        return 4
    shared = (cand_anc & targ_anc) - _GENERIC_TYPE_ROOTS
    return 2 if shared else 0


def _types_compatible(left: Optional[str], right: Optional[str]) -> bool:
    return _type_compat_score(left, right) > 0


def _is_likely_mediator_type(type_id: Optional[str]) -> bool:
    """Return whether an ontology range behaves like a Freebase CVT.

    Topic/entity types are represented in ``fb_types.tsv`` with an explicit
    subtype hierarchy.  CVT/mediator record types generally have no such
    hierarchy and instead expose multiple role fields in ``fb_roles.tsv``.
    Ontology projection is sound only for the latter: projecting an ordinary
    entity through an arbitrary relation changes the RDF term being joined.
    """
    if not type_id:
        return False
    parents = _load_type_parent_map()
    if type_id in parents:
        return False
    outgoing_roles = [
        prop
        for prop, (domain, _rng) in _load_property_domain_range_map().items()
        if domain == type_id
    ]
    return len(outgoing_roles) >= 2


def _projection_relation_for_type(src_type: Optional[str], target_type: Optional[str]) -> Optional[str]:
    if not src_type or not target_type:
        return None
    if _types_compatible(src_type, target_type):
        return None
    if target_type in _GENERIC_TYPE_ROOTS:
        return None
    if not _is_likely_mediator_type(src_type):
        return None
    candidates: List[Tuple[int, str]] = []
    for prop, (domain, rng) in _load_property_domain_range_map().items():
        if domain != src_type:
            continue
        score = _type_compat_score(rng, target_type)
        if score <= 0:
            continue
        last = prop.rsplit(".", 1)[-1].lower()
        if last in {"id", "guid", "name", "type", "date", "start", "end", "from", "to"}:
            continue
        candidates.append((score, prop))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (-item[0], item[1]))
    best_score = candidates[0][0]
    best = [prop for score, prop in candidates if score == best_score]
    return best[0] if len(best) == 1 else None


def _hop_output_type_for_step(step: Step, catalog: GraphCatalog) -> Optional[str]:
    pred = (step.args or {}).get("pred")
    direction = str((step.args or {}).get("direction") or "fwd").lower()
    lookup_key = pred
    if direction == "rev" and pred in catalog.reverse_map:
        lookup_key = catalog.reverse_map[pred]
        direction = "fwd"
    if direction == "rev":
        return _property_domain_type(lookup_key)
    return _ontology_property_target_type(lookup_key)


def _choose_projection_target_type(op: str, input_types: List[Optional[str]]) -> Optional[str]:
    concrete = [t for t in input_types if t and t not in _GENERIC_TYPE_ROOTS]
    if not concrete:
        return None
    if op in {"UNION", "DIFF"}:
        # UNION and DIFF compare or retain the original RDF terms.  Projecting
        # either input through an ontology relation changes their set
        # semantics.  Type reconciliation is only valid for conjunctive joins.
        return None
    scored: List[Tuple[int, str]] = []
    for target in sorted(set(concrete)):
        score = 0
        ok = True
        for src in concrete:
            if src == target or _types_compatible(src, target):
                score += 2
                continue
            rel = _projection_relation_for_type(src, target)
            if rel:
                score += 1
                continue
            ok = False
            break
        if ok:
            scored.append((score, target))
    if not scored:
        return None
    scored.sort(key=lambda item: (-item[0], item[1]))
    best_score = scored[0][0]
    best = [target for score, target in scored if score == best_score]
    return best[0] if len(best) == 1 else None


def _rewrite_alias_refs_with_map(step: Step, alias_map: Dict[str, str]) -> Step:
    return _rewrite_step_alias_refs(step, alias_map)


def _renumber_visible_steps(steps: List[Step], tail: Optional[str]) -> Tuple[List[Step], Optional[str], int]:
    alias_map: Dict[str, str] = {}
    counter = {"i": 0}
    out: List[Step] = []
    for raw in steps:
        step = _rewrite_alias_refs_with_map(raw, alias_map)
        if step.produces and step.produces != "Ans":
            old = step.produces
            new = _new_sid(counter)
            alias_map[old] = new
            step.produces = new
        out.append(step)
    return out, alias_map.get(tail, tail), int(counter.get("i", 0) or 0)


def _insert_ontology_projection_steps(
    steps: List[Step],
    catalog: GraphCatalog,
    counter: Dict[str, int],
    tail: Optional[str],
) -> Tuple[List[Step], Optional[str]]:
    alias_type: Dict[str, Optional[str]] = {}
    union_inputs: Dict[str, Set[str]] = {}
    out: List[Step] = []
    inserted = False

    for raw in steps:
        step = copy.deepcopy(raw)
        op = step.op
        if op in {"UNION", "INTERSECT", "DIFF"}:
            sets = list((step.args or {}).get("sets") or step.requires or [])
            input_types = [alias_type.get(alias) for alias in sets]
            absorbed_union = op == "INTERSECT" and any(
                other in union_inputs.get(alias, set())
                for alias in sets
                for other in sets
                if other != alias
            )
            target_type = None if absorbed_union else _choose_projection_target_type(op, input_types)
            if target_type:
                new_sets: List[str] = []
                for alias, src_type in zip(sets, input_types):
                    rel = _projection_relation_for_type(src_type, target_type)
                    if rel:
                        proj_alias = _new_sid(counter)
                        hop = Step("HOP", {"pred": rel, "direction": "fwd"}, proj_alias, [alias])
                        out.append(hop)
                        alias_type[proj_alias] = _ontology_property_target_type(rel) or target_type
                        new_sets.append(proj_alias)
                        inserted = True
                    else:
                        new_sets.append(alias)
                step.args = dict(step.args or {})
                step.args["sets"] = new_sets
                step.requires = list(new_sets)
                if step.produces:
                    alias_type[step.produces] = target_type
            elif step.produces and sets:
                alias_type[step.produces] = alias_type.get(sets[0])
            if op == "UNION" and step.produces:
                union_inputs[step.produces] = set(sets)
        elif op == "HOP" and step.produces:
            alias_type[step.produces] = _hop_output_type_for_step(step, catalog)
        elif op in {"FILTER", "ORDER_BY", "TOPK"} and step.produces:
            base = (step.requires or [None])[0]
            alias_type[step.produces] = alias_type.get(base)
        elif op == "RETRIEVE" and step.produces:
            alias_type.setdefault(step.produces, None)
        out.append(step)

    if not inserted:
        return out, tail
    out, new_tail, next_i = _renumber_visible_steps(out, tail)
    counter["i"] = next_i
    return out, new_tail


def _inherit_chain(base: Optional[List[str]], extra: Optional[str]) -> List[str]:
    chain = list(base or [])
    if extra:
        chain.append(extra)
    return chain


def _rewrite_step_alias_refs(step: Step, alias_remap: Dict[str, str]) -> Step:
    def rewrite(value: Any) -> Any:
        if isinstance(value, str):
            return alias_remap.get(value, value)
        if isinstance(value, list):
            return [rewrite(item) for item in value]
        if isinstance(value, tuple):
            return tuple(rewrite(item) for item in value)
        if isinstance(value, dict):
            return {key: rewrite(item) for key, item in value.items()}
        return value

    st = copy.deepcopy(step)
    st.requires = [alias_remap.get(req, req) for req in (st.requires or [])]
    st.args = rewrite(dict(st.args or {}))
    if st.args.get("mode") == "same_path":
        for key in ("left_path", "right_path", "binding_path"):
            if key in st.args:
                path = st.args[key]
                st.args[key] = [value for index, value in enumerate(path) if index == 0 or value != path[index - 1]]
    st.helpers = rewrite(list(st.helpers or []))
    return st


def _step_cse_signature(step: Step, *, catalog: Optional[GraphCatalog] = None, preserve_bindings: bool = False) -> Optional[str]:
    if step.op == "NODE_FEATURE":
        return None
    args = copy.deepcopy(step.args or {})
    requires = list(step.requires or [])
    if step.op == "HOP" and catalog is not None:
        pred = str(args.get("pred") or "")
        direction = str(args.get("direction") or "fwd").lower()
        if direction == "rev" and pred in catalog.reverse_map:
            args["pred"] = catalog.reverse_map[pred]
            args["direction"] = "fwd"
    if step.op in {"UNION", "INTERSECT"}:
        sets = args.get("sets")
        if isinstance(sets, list):
            uniq = []
            seen: Set[str] = set()
            for alias in sets:
                if alias in seen:
                    continue
                uniq.append(alias)
                seen.add(alias)
            args["sets"] = sorted(uniq)
            requires = sorted(dict.fromkeys(requires))
    payload = {
        "op": step.op,
        "args": args,
        "requires": requires,
        "helpers": copy.deepcopy(step.helpers or []),
    }
    if step.answer_anchor_ids:
        payload["answer_anchor_ids"] = list(step.answer_anchor_ids)
    if preserve_bindings:
        payload["bound_var"] = step.bound_var
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def _resolve_alias_remap(alias: Optional[str], alias_remap: Dict[str, str]) -> Optional[str]:
    seen: Set[str] = set()
    while alias and alias in alias_remap and alias not in seen:
        seen.add(alias)
        alias = alias_remap[alias]
    return alias


def _eliminate_common_subexpressions(
    steps: List[Step],
    *,
    catalog: Optional[GraphCatalog] = None,
    return_alias_remap: bool = False,
) -> Any:
    alias_remap: Dict[str, str] = {}
    seen_expr: Dict[str, str] = {}
    out: List[Step] = []

    preserve_bindings = any(step.op in {"COMPARE", "PROJECT"} and step.args.get("mode") == "same_path" for step in steps)
    for raw_step in steps:
        step = _rewrite_step_alias_refs(raw_step, alias_remap)

        if step.op in {"UNION", "INTERSECT"}:
            uniq_sets = []
            seen_aliases: Set[str] = set()
            for alias in step.args.get("sets") or []:
                if alias in seen_aliases:
                    continue
                uniq_sets.append(alias)
                seen_aliases.add(alias)
            step.args["sets"] = uniq_sets
            step.requires = list(uniq_sets)
            if len(uniq_sets) == 1 and step.produces:
                alias_remap[step.produces] = uniq_sets[0]
                continue

        sig = _step_cse_signature(step, catalog=catalog, preserve_bindings=preserve_bindings)
        if sig and step.produces and sig in seen_expr:
            alias_remap[step.produces] = seen_expr[sig]
            continue

        if sig and step.produces:
            seen_expr[sig] = step.produces
        out.append(step)

    for idx, step in enumerate(out):
        step.uid = f"s{idx}"
    if return_alias_remap:
        return out, {
            alias: _resolve_alias_remap(target, alias_remap) or target
            for alias, target in alias_remap.items()
        }
    return out


def _normalize_visible_steps(steps: List[Step], catalog: GraphCatalog) -> List[Dict[str, Any]]:
    alias_type: Dict[str, Optional[str]] = {}
    alias_chain: Dict[str, List[str]] = {}
    minimal: List[Dict[str, Any]] = []

    for idx, st in enumerate(steps):
        st.uid = f"s{idx}"
        st.requires = list(st.requires or [])
        st.args = dict(st.args or {})
        op = (st.op or "").upper()
        produces = st.produces
        if op in {"FILTER", "ORDER_BY", "TOPK", "NODE_FEATURE", "COMPARE"}:
            base_alias = str(st.args.get("from_set") or "") or (
                st.requires[0] if st.requires else None
            )
        else:
            base_alias = st.requires[-1] if st.requires else None

        if op == "RETRIEVE":
            st.produces_type = None
            st.type_chain = []
        elif op == "HOP":
            # Ontology ranges guide CVT/schema inference, not the query's
            # explicit type constraints carried by visible plan steps.
            st.produces_type = alias_type.get(base_alias)
            st.type_chain = list(alias_chain.get(base_alias, []))
            st.args["type_chain"] = list(st.type_chain)
        elif op == "FILTER":
            st.produces_type = alias_type.get(base_alias)
            st.type_chain = list(alias_chain.get(base_alias, []))
            if st.args.get("attr") == catalog.type_predicate:
                value = st.args.get("value_mid") or st.args.get("resolved_value") or st.args.get("value")
                if isinstance(value, str) and value.startswith("ns:"):
                    st.produces_type = value.replace("ns:", "")
                    st.type_chain = _inherit_chain(alias_chain.get(base_alias, []), st.produces_type)
        elif op in ("INTERSECT", "UNION", "DIFF"):
            types = [alias_type.get(r) for r in st.requires if r in alias_type]
            types = [t for t in types if t is not None]
            st.produces_type = types[0] if types and len(set(types)) == 1 else None
            chains = [tuple(alias_chain.get(r) or []) for r in st.requires if r in alias_chain]
            if chains and all(ch == chains[0] for ch in chains):
                st.type_chain = list(chains[0])
            else:
                st.type_chain = []
        elif op in ("ORDER_BY", "TOPK", "NODE_FEATURE"):
            st.produces_type = alias_type.get(base_alias)
            st.type_chain = list(alias_chain.get(base_alias, []))
        else:
            st.produces_type = alias_type.get(base_alias)
            st.type_chain = list(alias_chain.get(base_alias, []))

        if produces is not None:
            alias_type[produces] = st.produces_type
            alias_chain[produces] = list(st.type_chain or [])

        minimal.append(st.to_minimal())

    return minimal


def _push_diff_steps_conservatively(steps: List[Step]) -> List[Step]:
    if len(steps) < 3:
        return steps

    last_step = steps[-1]
    diff_step = steps[-2]
    if last_step.op != "NODE_FEATURE" or diff_step.op != "DIFF":
        return steps
    if list(last_step.requires or []) != [diff_step.produces]:
        return steps

    diff_sets = list(diff_step.args.get("sets") or [])
    diff_requires = list(diff_step.requires or [])
    if len(diff_sets) != 2 or len(diff_requires) != 2:
        return steps

    alias_to_step_idx = {
        step.produces: idx
        for idx, step in enumerate(steps[:-1])
        if step.produces
    }
    filter_output_aliases = [
        alias
        for alias in diff_requires
        if (idx := alias_to_step_idx.get(alias)) is not None
        and steps[idx].op == "FILTER"
        and not steps[idx].helpers
        and len(steps[idx].requires or []) == 1
    ]
    if len(filter_output_aliases) != 1:
        return steps

    old_tail_alias = filter_output_aliases[0]
    filter_chain: List[Step] = []
    filter_chain_indices: List[int] = []
    current_target_alias = old_tail_alias
    current_idx = alias_to_step_idx[old_tail_alias]
    while current_idx >= 0:
        candidate = steps[current_idx]
        if candidate.op != "FILTER" or candidate.helpers or len(candidate.requires or []) != 1:
            break
        if candidate.produces != current_target_alias:
            break
        filter_chain.append(candidate)
        filter_chain_indices.append(current_idx)
        current_target_alias = candidate.requires[0]
        current_idx -= 1

    if not filter_chain or current_target_alias is None:
        return steps

    filter_chain.reverse()
    filter_chain_indices.reverse()
    filter_chain_start = filter_chain_indices[0]
    filter_chain_end = filter_chain_indices[-1]
    base_alias = current_target_alias
    old_diff_output = diff_step.produces
    secondary_alias = next((alias for alias in diff_requires if alias != old_tail_alias), None)
    if not secondary_alias or old_diff_output is None:
        return steps

    needed_aliases = {secondary_alias}
    const_block_indices: List[int] = []
    idx = len(steps) - 3
    while idx > filter_chain_end and needed_aliases:
        step = steps[idx]
        if step.produces in needed_aliases:
            const_block_indices.append(idx)
            needed_aliases.remove(step.produces)
            for req in step.requires or []:
                req_idx = alias_to_step_idx.get(req)
                if req_idx is not None and req_idx > filter_chain_end:
                    needed_aliases.add(req)
        idx -= 1

    if needed_aliases:
        return steps

    const_block_indices.sort()
    if not const_block_indices:
        return steps
    if const_block_indices[-1] != len(steps) - 3:
        return steps
    if const_block_indices[0] <= filter_chain_end:
        return steps
    if const_block_indices != list(range(const_block_indices[0], const_block_indices[-1] + 1)):
        return steps

    const_block = [steps[idx] for idx in const_block_indices]

    diff_step.requires = [base_alias if alias == old_tail_alias else alias for alias in diff_requires]
    diff_step.args["sets"] = [base_alias if alias == old_tail_alias else alias for alias in diff_sets]
    diff_step.produces = filter_chain[0].produces

    prev_alias = diff_step.produces
    for idx, filter_step in enumerate(filter_chain):
        old_require = filter_step.requires[0]
        filter_step.requires = [prev_alias]
        if filter_step.args.get("from_set") == old_require:
            filter_step.args["from_set"] = prev_alias
        if idx + 1 < len(filter_chain):
            filter_step.produces = filter_chain[idx + 1].produces
        else:
            filter_step.produces = old_diff_output
        prev_alias = filter_step.produces

    prefix = steps[:filter_chain_start]
    suffix = steps[-1:]
    return prefix + const_block + [diff_step] + filter_chain + suffix


def _visible_from_branch(
    sa: SparqlAST,
    catalog: GraphCatalog,
    *,
    ctx: BuildCtx,
    time_windows: Optional[List[Dict[str, Any]]] = None,
    scalar_constraints: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Optional[str], Dict[str,str], List[Tuple[str,str,str]], Dict[str, Tuple[str, str]]]:

    target = (sa.select_vars[0] if sa.select_vars else "?x")
    triples = list(sa.triples)
    steps = ctx.steps; counter = ctx.counter
    dynamic_time_joins = _extract_dynamic_interval_joins(sa)
    dynamic_scalar_joins = _extract_dynamic_scalar_joins(sa)
    dynamic_skip_triples: Set[Tuple[str, str, str]] = set()
    for join in list(dynamic_time_joins) + list(dynamic_scalar_joins):
        dynamic_skip_triples.update(join.get("skip_triples") or set())

    anchors: List[Tuple[str,str,str,str]] = []      # (mid, pred, dir, bind_var)
    var_edges: List[Tuple[str,str,str]] = []        # (u, pred, v)
    var_from_pred: Dict[str,str] = {}               # ?x p ?v  ->  {?v: p}
    literal_triples: List[Tuple[str,str,str]] = []  # (s, pred, lit_str)
    enum_triples: List[Tuple[str,str,str]] = []     # (s, pred, mid)
    value_to_owner: Dict[str, Tuple[str,str]] = {}  # ?valVar -> (ownerVar, ownerPred)

    for (s,p,o) in triples:
        if (s, p, o) in dynamic_skip_triples:
            continue
        pred_is_type = _looks_like_type_relation(p)
        if _is_mid(s) and _is_var(o):
            anchors.append((s,p,"fwd",o))
            if s == target: var_from_pred[o] = p
        elif _is_var(s) and _is_ns_resource(o):
            if pred_is_type or not _is_mid(o):
                enum_triples.append((s, p, o))
                continue
            anchors.append((o,p,"rev",s))
        elif _is_var(s) and _is_var(o):
            var_edges.append((s,p,o))
            if s == target: var_from_pred[o] = p
            value_to_owner[o] = (s,p)
        elif o.startswith('"'):
            literal_triples.append((s,p,o))

    def relation_helper(
        pred: str,
        direction: str = "fwd",
        value: Optional[str] = None,
        *,
        helper_from: Optional[str] = None,
        helper_to: Optional[str] = None,
    ) -> Dict[str, Any]:
        helper: Dict[str, Any] = {
            "op": "relation_filter",
            "relation": pred,
            "direction": "rev" if (direction or "fwd").lower() == "rev" else "fwd",
        }
        if value:
            helper["value"] = value if value.startswith("ns:") else f"ns:{value}"
            label = _label_for_mid(catalog, helper["value"])
            if label:
                helper["value_label"] = label
        if helper_from:
            helper["helper_from"] = helper_from
        if helper_to:
            helper["helper_to"] = helper_to
        return helper

    def _walk_path_forward(src_alias: str, path: List[Tuple[str,str,Tuple[str,str,str]]]) -> str:
        cur, _ = _walk_alias_path(ctx, src_alias, path)
        return cur

    def _walk_path_back(src_alias: str, path: List[Tuple[str,str,Tuple[str,str,str]]]) -> str:
        cur, _ = _walk_alias_path(ctx, src_alias, _reverse_var_path(path), mark_used=False)
        return cur

    def _enforce_mid_constraint(base_alias: Optional[str], owner_var: str, pred: str, mid: str) -> Optional[str]:
        if not pred:
            return base_alias
        if (
            SQL2LINEAR_TYPE_COMPACT
            and base_alias
            and _is_compact_mid_filter_relation(pred)
            and owner_var == target
        ):
            return apply_compact_relation_filter(base_alias, pred, mid)
        if owner_var == target and base_alias:
            return apply_relation_filter(base_alias, pred, mid)
        if base_alias:
            path = _bfs_var_path(var_edges, target, owner_var, used_edges=ctx.used_var_edges)
            if path:
                reached = _walk_path_forward(base_alias, path)
                if SQL2LINEAR_TYPE_COMPACT and _is_compact_mid_filter_relation(pred):
                    filtered = apply_compact_relation_filter(reached, pred, mid)
                else:
                    filtered = apply_relation_filter(reached, pred, mid)
                back = _walk_path_back(filtered, path)
                ni = _new_sid(counter)
                steps.append(Step("INTERSECT", {"sets": [base_alias, back]}, ni, [base_alias, back]))
                ctx.bind_alias(ni, ctx.var_for_alias(base_alias) or target)
                return ni
        return base_alias

    def apply_relation_filter(alias: str, pred: str, value: str) -> str:
        helper_value = value if str(value or "").startswith("ns:") else f"ns:{value}"
        # Keep the result bound to the owner row.  The previous Hop ->
        # Filter(id) helper sequence exposed object nodes while pretending its
        # output still represented the CVT owner, then required an oracle-only
        # helper to repair execution.  The online backend already supports an
        # object-property predicate directly on the owner set.
        return _append_filter(alias, _mid_filter_args(catalog, pred, helper_value))

    def _append_filter(
        alias: str,
        args: Dict[str, Any],
        *,
        helpers: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        filtered_alias = _new_sid(counter)
        steps.append(Step("FILTER", dict(args or {}), filtered_alias, [alias], helpers=list(helpers or [])))
        ctx.bind_alias(filtered_alias, ctx.var_for_alias(alias))
        return filtered_alias

    def apply_compact_relation_filter(alias: str, pred: str, value: str) -> str:
        helper_value = value if str(value or "").startswith("ns:") else f"ns:{value}"
        return _append_filter(alias, _mid_filter_args(catalog, pred, helper_value))

    # A dynamic interval source remains an explicit graph anchor.  This keeps
    # the reference entity in the starting-id pool even though its endpoint
    # literals are consumed by one overlap filter rather than ordinary hops.
    for dynamic_join in dynamic_time_joins:
        reference_mid = str(dynamic_join.get("dynamic_bounds", {}).get("anchor_id") or "").strip()
        if not reference_mid:
            continue
        reference_alias = ctx.get_const_alias(reference_mid)
        dynamic_join["reference_set"] = reference_alias
        dynamic_join.setdefault("dynamic_bounds", {})["reference_set"] = reference_alias

    # Preserve the reference as a semantic dependency. Only the shared
    # grounding planner may disclose its field and read the required value.
    for scalar_join in dynamic_scalar_joins:
        reference_mid = str(scalar_join.get("reference_mid") or "").strip()
        reference_predicate = str(scalar_join.get("reference_predicate") or "").strip()
        if not reference_mid or not reference_predicate:
            continue
        reference_alias = ctx.get_const_alias(reference_mid)
        scalar_join["reference_set"] = reference_alias

    constraints_by_owner: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    consumed_constraint_keys: Set[Tuple[Any, ...]] = set()
    enable_path_pushdown = bool(SQL2LINEAR_CVT_PUSHDOWN)

    def _add_constraint(owner: str, payload: Dict[str, Any]) -> None:
        if not owner or not _is_var(owner):
            return
        constraints_by_owner[owner].append(payload)

    def _mark_property_edge_consumed(owner: str, predicate: str) -> None:
        """Mark graph triples represented by a schema action as lowered.

        Filter and OrderBy operate directly on an owner's property. Emitting a
        second Hop/reverse-Hop semijoin for that same triple changes both the
        public trajectory and, for literal-like properties, its semantics.
        """

        owner_key = str(owner or "")
        predicate_key = str(predicate or "")
        for edge in var_edges:
            if edge[0] == owner_key and edge[1] == predicate_key:
                ctx.used_var_edges.add(edge)

    if enable_path_pushdown:
        for (s, q_pred, mid) in enum_triples:
            _add_constraint(
                s,
                {
                    "kind": "relation_mid",
                    "pred": q_pred,
                    "value": mid,
                    "key": ("enum", s, q_pred, mid),
                },
            )
        for (s, q_pred, lit) in literal_triples:
            lit_val = _strip_literal(lit)
            if lit_val is None:
                continue
            _add_constraint(
                s,
                {
                    "kind": "literal",
                    "pred": q_pred,
                    "op": "==",
                    "value": lit_val,
                    "key": ("literal", s, q_pred, lit_val),
                },
            )
        for (v, op, lit, cast_args) in _extract_var_lit_filters(sa.filters):
            if v not in value_to_owner:
                continue
            owner, q_pred = value_to_owner[v]
            lit_val = _strip_literal(lit) or lit.strip('"')
            is_mid_lit = isinstance(lit_val, str) and _is_mid(lit_val)
            if is_mid_lit and op == "==":
                _add_constraint(
                    owner,
                    {
                        "kind": "relation_mid",
                        "pred": q_pred,
                        "value": _mid_val(lit_val),
                        "key": ("varlit_mid", v, owner, q_pred, _mid_val(lit_val)),
                    },
                )
            else:
                _add_constraint(
                    owner,
                    {
                        "kind": "literal",
                        "pred": q_pred,
                        "op": op,
                        "value": lit_val,
                        **cast_args,
                        "key": ("varlit", v, owner, q_pred, op, lit_val, tuple(sorted(cast_args.items()))),
                    },
                )
        for tw in time_windows or []:
            if not isinstance(tw, dict) or not bool(tw.get("pushdown", True)):
                continue
            owner = str(tw.get("owner") or "")
            _add_constraint(
                owner,
                {
                    "kind": "overlap",
                    "value": tuple(tw.get("value") or ()),
                    "resolved_value": tuple(tw.get("resolved_value") or ()),
                    "value_source": tw.get("value_source"),
                    "key": tuple(tw.get("key") or ()),
                },
            )
        for dynamic_join in dynamic_time_joins:
            dynamic_bounds = copy.deepcopy(dynamic_join.get("dynamic_bounds") or {})
            if not dynamic_bounds.get("reference_set"):
                # A variable-owned reference interval is registered after its
                # independently anchored set has been built below.
                continue
            _add_constraint(
                str(dynamic_join.get("owner") or ""),
                {
                    "kind": "dynamic_overlap",
                    "value": tuple(dynamic_join.get("value") or ()),
                    "dynamic_bounds": dynamic_bounds,
                    "overlap_ops": tuple(dynamic_join.get("overlap_ops") or ()),
                    "missing_policy": dynamic_join.get("missing_policy") or "exclude",
                    "key": tuple(dynamic_join.get("key") or ()),
                },
            )
        for scalar_join in dynamic_scalar_joins:
            owner = str(scalar_join.get("owner") or "")
            predicate = str(scalar_join.get("predicate") or "")
            reference_set = str(scalar_join.get("reference_set") or "")
            reference_predicate = str(scalar_join.get("reference_predicate") or "")
            if not owner or not predicate or not reference_set or not reference_predicate:
                continue
            _add_constraint(
                owner,
                {
                    "kind": "dynamic_scalar",
                    "pred": predicate,
                    "op": scalar_join.get("operator") or "==",
                    "value_from": {
                        "set": reference_set,
                        "attr": reference_predicate,
                    },
                    "key": tuple(scalar_join.get("key") or ()),
                },
            )
        for scalar in scalar_constraints or []:
            owner = str(scalar.get("owner") or "")
            pred = str(scalar.get("pred") or "")
            if not owner or not pred:
                continue
            _add_constraint(
                owner,
                {
                    "kind": "literal",
                    "pred": pred,
                    "op": scalar.get("op") or "==",
                    "value": scalar.get("value"),
                    "missing_policy": scalar.get("missing_policy"),
                    "key": tuple(scalar.get("key") or ()),
                    "source_filter_id": scalar.get("source_filter_id"),
                },
            )

    def _apply_pending_constraints(owner_var: str, alias: str) -> str:
        if not enable_path_pushdown or not alias:
            return alias
        cur = alias
        for item in constraints_by_owner.get(owner_var, []) or []:
            key = tuple(item.get("key") or ())
            if key and key in consumed_constraint_keys:
                continue
            kind = item.get("kind")
            if kind == "relation_mid":
                pred = str(item.get("pred") or "")
                value = str(item.get("value") or "")
                if pred and value:
                    if SQL2LINEAR_TYPE_COMPACT and _is_compact_mid_filter_relation(pred):
                        cur = apply_compact_relation_filter(cur, pred, value)
                    else:
                        cur = apply_relation_filter(cur, pred, value)
                    _mark_property_edge_consumed(owner_var, pred)
            elif kind == "literal":
                pred = str(item.get("pred") or "")
                if pred:
                    filter_args = {
                        "attr": pred,
                        "op": item.get("op") or "==",
                        "value": item.get("value"),
                    }
                    if item.get("missing_policy"):
                        filter_args["missing_policy"] = item.get("missing_policy")
                    if item.get("field_cast"):
                        filter_args["field_cast"] = item["field_cast"]
                        filter_args["value_type"] = item["value_type"]
                    cur = _append_filter(cur, filter_args)
                    _mark_property_edge_consumed(owner_var, pred)
            elif kind == "overlap":
                value = tuple(item.get("value") or ())
                if len(value) == 4:
                    args = {"attr": "overlap", "op": "", "value": value}
                    resolved_value = tuple(item.get("resolved_value") or ())
                    if resolved_value and resolved_value != value:
                        args["resolved_value"] = resolved_value
                    if item.get("value_source"):
                        args["temporal_value_source"] = item.get("value_source")
                    cur = _append_filter(cur, args)
            elif kind == "dynamic_overlap":
                value = tuple(item.get("value") or ())
                dynamic_bounds = copy.deepcopy(item.get("dynamic_bounds") or {})
                if len(value) == 4 and dynamic_bounds:
                    source_alias = cur
                    cur = _append_filter(
                        cur,
                        {
                            # The reference is an extra dependency, not the
                            # set being filtered by this interval comparison.
                            "from_set": source_alias,
                            "attr": "overlap",
                            "op": "",
                            "value": value,
                            "dynamic_bounds": dynamic_bounds,
                            "overlap_ops": tuple(item.get("overlap_ops") or ()),
                            "missing_policy": item.get("missing_policy") or "exclude",
                            "temporal_value_source": "reference_entity",
                        },
                    )
                    reference_set = str(dynamic_bounds.get("reference_set") or "")
                    if reference_set:
                        steps[-1].requires = list(dict.fromkeys((source_alias, reference_set)))
            elif kind == "dynamic_scalar":
                pred = str(item.get("pred") or "")
                value_from = copy.deepcopy(item.get("value_from") or {})
                reference_set = str(value_from.get("set") or "")
                reference_attr = str(value_from.get("attr") or "")
                if pred and reference_set and reference_attr:
                    source_alias = cur
                    cur = _append_filter(
                        cur,
                        {
                            "from_set": cur,
                            "attr": pred,
                            "op": item.get("op") or "==",
                            "value_source": FeatureReference(
                                attr=reference_attr,
                                from_set=reference_set,
                            ).to_dict(),
                        },
                    )
                    # Retain the reference branch through dead-code elimination
                    # without manufacturing a disclosure action in SQL2Plan.
                    steps[-1].requires = [source_alias, reference_set]
                    _mark_property_edge_consumed(owner_var, pred)
            if key:
                consumed_constraint_keys.add(key)
        return cur

    order_applied = False
    # Cycles also need full joint witnesses before ranking; ranking either
    # branch first could discard the only row satisfying the closing edge.
    has_cycle = any(
        _bfs_var_path([other for other in var_edges if other != edge], edge[0], edge[2]) is not None
        for edge in var_edges
    )
    node_comparison_pending = bool(_collect_target_neq_var_filters(sa.filters, target)) or has_cycle
    has_node_comparison = node_comparison_pending
    order_var = ""
    order_owner = ""
    order_pred = ""
    order_direction = "ASC"
    if sa.order and sa.limit:
        order_expr, order_direction = sa.order[0]
        order_var = _first_var_in_expr(order_expr or "") or ""
        if order_var in value_to_owner:
            order_owner, order_pred = value_to_owner[order_var]

    def _apply_owner_order_limit(owner_var: str, alias: str) -> str:
        nonlocal order_applied
        if node_comparison_pending or order_applied or not alias or owner_var != order_owner or not order_pred:
            return alias
        ordered = _new_sid(counter)
        steps.append(
            Step(
                "ORDER_BY",
                {"attr": order_pred, "dir": order_direction,
                 **_numeric_field_cast_args(_unwrap_filter_operand(sa.order[0][0] or "")[2])},
                ordered,
                [alias],
            )
        )
        ctx.bind_alias(ordered, owner_var)
        _mark_property_edge_consumed(owner_var, order_pred)
        limited = _new_sid(counter)
        steps.append(Step("TOPK", {"k": int(sa.limit or 1)}, limited, [ordered]))
        ctx.bind_alias(limited, owner_var)
        order_applied = True
        return limited

    # Seed enum-only branches before deciding which anchors are downstream
    # constraints. They need the same row-binding analysis as ordinary anchors.
    if not anchors:
        for owner_var, pred, mid in enum_triples:
            anchors.append((mid, pred, "rev", owner_var))
            consumed_constraint_keys.add(("enum", owner_var, pred, mid))

    # A fixed object can be both a graph anchor and a constraint on a row
    # reached from another anchor.  When that row lies on another anchor's
    # shortest path to the answer, projecting both branches independently to
    # the answer and intersecting there loses tuple correlation.  Keep the
    # upstream anchor and apply the fixed object as a public property filter at
    # its owner variable instead.
    if enable_path_pushdown and len(anchors) > 1:
        retained_anchors: List[Tuple[str, str, str, str]] = []
        for index, anchor_spec in enumerate(anchors):
            mid, pred, direction, bind_var = anchor_spec
            if direction != "rev" or bind_var == target:
                retained_anchors.append(anchor_spec)
                continue

            suffix = _bfs_var_path(
                var_edges,
                bind_var,
                target,
            )
            if suffix is None:
                retained_anchors.append(anchor_spec)
                continue

            is_downstream_constraint = False
            for other_index, other_spec in enumerate(anchors):
                if other_index == index:
                    continue
                other_bind_var = other_spec[3]
                if other_bind_var == bind_var:
                    continue
                prefix = _bfs_var_path(var_edges, other_bind_var, bind_var)
                complete = _bfs_var_path(var_edges, other_bind_var, target)
                if (
                    prefix
                    and complete is not None
                    and len(complete) == len(prefix) + len(suffix)
                ):
                    is_downstream_constraint = True
                    break

            if not is_downstream_constraint:
                retained_anchors.append(anchor_spec)
                continue

            _add_constraint(
                bind_var,
                {
                    "kind": "relation_mid",
                    "pred": pred,
                    "value": mid,
                    "key": ("downstream_anchor", bind_var, pred, mid),
                },
            )
        anchors = retained_anchors

    # 常量互斥收集（全部放到尾部一次 DIFF）
    ctx.post_diff_set.update(_collect_target_neq_mid_filters(sa.filters, target))

    dynamic_reference_owners = {
        str((join.get("dynamic_bounds") or {}).get("reference_owner") or "")
        for join in dynamic_time_joins
    }
    dynamic_reference_owners.discard("")
    anchors.sort(
        key=lambda item: (
            item[3] not in dynamic_reference_owners,
            _mid_val(item[0]),
            item[2],
            item[1],
            item[3] != target,
            item[3],
        )
    )

    # Build every anchor only to its own bound variable first.  Anchors that
    # bind the same CVT variable must be intersected at that row identity
    # before any projection to the answer variable.
    anchor_aliases_by_var: Dict[str, List[str]] = collections.OrderedDict()
    for (mid, pred, dir_, bind_v) in anchors:
        anchor = ctx.get_const_alias(mid)
        bound = _new_sid(counter)
        steps.append(Step("HOP", {"pred": pred, "direction": dir_}, bound, [anchor]))
        ctx.bind_alias(bound, bind_v)
        anchor_aliases_by_var.setdefault(bind_v, []).append(bound)

    defer_intermediate_order = len(anchor_aliases_by_var) > 1
    deferred_order_owner_aliases: List[str] = []

    # 生成锚分支（常量复用常量池）
    branch_out_aliases: List[str] = []
    for bind_v, bound_aliases in anchor_aliases_by_var.items():
        cur_alias = _combine_aliases_on_var(
            ctx,
            bound_aliases,
            var_edges=var_edges,
            desired_var=bind_v,
            op="INTERSECT",
        )
        if not cur_alias:
            continue
        cur_var = bind_v
        cur_alias = _apply_pending_constraints(cur_var, cur_alias)
        if cur_var in dynamic_reference_owners:
            for dynamic_join in dynamic_time_joins:
                dynamic_bounds = dynamic_join.get("dynamic_bounds") or {}
                if str(dynamic_bounds.get("reference_owner") or "") != cur_var:
                    continue
                public_bounds = copy.deepcopy(dynamic_bounds)
                public_bounds.pop("reference_owner", None)
                public_bounds["reference_set"] = cur_alias
                dynamic_join["dynamic_bounds"] = public_bounds
                _add_constraint(
                    str(dynamic_join.get("owner") or ""),
                    {
                        "kind": "dynamic_overlap",
                        "value": tuple(dynamic_join.get("value") or ()),
                        "dynamic_bounds": public_bounds,
                        "overlap_ops": tuple(dynamic_join.get("overlap_ops") or ()),
                        "missing_policy": dynamic_join.get("missing_policy") or "exclude",
                        "key": tuple(dynamic_join.get("key") or ()),
                    },
                )
            # This branch is a public source of interval bounds, not an
            # independent answer branch. Its set remains live through the
            # dynamic Filter dependency.
            continue
        # ORDER/LIMIT on the answer variable belongs after all answer-bearing
        # anchor branches have been intersected. Row-owner ordering on an
        # intermediate CVT must still happen before projection.
        if cur_var == order_owner and defer_intermediate_order:
            if cur_var != target:
                deferred_order_owner_aliases.append(cur_alias)
        elif cur_var != target:
            cur_alias = _apply_owner_order_limit(cur_var, cur_alias)
        if cur_var != target:
            path = _bfs_var_path(var_edges, cur_var, target, used_edges=ctx.used_var_edges)
            if not path:
                raise UnsupportedPlanError(f"anchor_{cur_var}_cannot_reach_{target}")
            if path:
                for (pp,dd,edge_key) in path:
                    nb = _new_sid(counter)
                    steps.append(Step("HOP", {"pred": pp, "direction": dd}, nb, [cur_alias]))
                    if edge_key:
                        ctx.used_var_edges.add(edge_key)
                        u, _, v = edge_key
                        cur_var = v if dd == "fwd" else u
                    else:
                        cur_var = None
                    ctx.bind_alias(nb, cur_var)
                    cur_alias = nb
                    if cur_var:
                        cur_alias = _apply_pending_constraints(cur_var, cur_alias)
                        if cur_var == order_owner and defer_intermediate_order:
                            if cur_var != target:
                                deferred_order_owner_aliases.append(cur_alias)
                        elif cur_var != target:
                            cur_alias = _apply_owner_order_limit(cur_var, cur_alias)
        branch_out_aliases.append(cur_alias)

    # 若无锚，尝试 (?x p mid) 反向作为足迹
    if not branch_out_aliases:
        for (s,p,o) in triples:
            if s==target and _is_mid(o):
                an = ctx.get_const_alias(o)
                bn = _new_sid(counter)
                steps.append(Step("HOP", {"pred": p, "direction": "rev"}, bn, [an]))
                ctx.bind_alias(bn, target)
                branch_out_aliases.append(bn); break

    # 合流
    out_alias: Optional[str] = None
    if len(branch_out_aliases) >= 2:
        out_alias = _combine_aliases_on_var(
            ctx,
            branch_out_aliases,
            var_edges=var_edges,
            desired_var=target,
            op="INTERSECT",
        )
    elif len(branch_out_aliases) == 1:
        out_alias = branch_out_aliases[0]

    # —— 类型常量约束：Hop → Filter(id) → ReverseHop —— 
    for (s, q_pred, mid) in enum_triples:
        if ("enum", s, q_pred, mid) in consumed_constraint_keys:
            continue
        new_alias = _enforce_mid_constraint(out_alias, s, q_pred, mid)
        if new_alias:
            out_alias = new_alias

    # —— 三元组对象字面量：半连接模板 / 直接 FILTER —— 
    if out_alias:
        for (s,q_pred,lit) in literal_triples:
            lit_val = _strip_literal(lit)
            if lit_val is None: continue
            if ("literal", s, q_pred, lit_val) in consumed_constraint_keys:
                continue
            if s == target:
                nf=_new_sid(counter)
                steps.append(Step("FILTER", {"attr": q_pred, "op":"==", "value": lit_val}, nf, [out_alias]))
                ctx.bind_alias(nf, target)
                out_alias = nf
            elif _is_var(s):
                path = _bfs_var_path(var_edges, target, s, used_edges=ctx.used_var_edges)
                if not path: continue
                cur, _ = _walk_alias_path(ctx, out_alias, path, start_var=target)
                nf=_new_sid(counter)
                steps.append(Step("FILTER", {"attr": q_pred, "op":"==", "value": lit_val}, nf, [cur]))
                ctx.bind_alias(nf, s)
                back, _ = _walk_alias_path(ctx, nf, _reverse_var_path(path), start_var=s, mark_used=False)
                ni=_new_sid(counter); steps.append(Step("INTERSECT", {"sets":[out_alias, back]}, ni, [out_alias, back]))
                ctx.bind_alias(ni, target)
                out_alias = ni

    # —— FILTER 中 “变量 vs 字面量” 比较（含 xsd:*()） → 半连接模板 —— 
    for (v,op,lit,cast_args) in _extract_var_lit_filters(sa.filters):
        if v not in value_to_owner:
            continue
        owner, q_pred = value_to_owner[v]
        lit_val = _strip_literal(lit) or lit.strip('"')
        is_mid_lit = isinstance(lit_val, str) and _is_mid(lit_val)
        mid_core = _mid_val(lit_val) if is_mid_lit else lit_val

        if is_mid_lit and op == "==":
            if ("varlit_mid", v, owner, q_pred, mid_core) in consumed_constraint_keys:
                continue
            new_alias = _enforce_mid_constraint(out_alias, owner, q_pred, mid_core)
            if new_alias:
                out_alias = new_alias
                _mark_property_edge_consumed(owner, q_pred)
            continue

        if ("varlit", v, owner, q_pred, op, lit_val, tuple(sorted(cast_args.items()))) in consumed_constraint_keys:
            continue
        if not out_alias:
            continue

        if owner == target:
            nf=_new_sid(counter)
            steps.append(Step("FILTER", {"attr": q_pred, "op": op, "value": lit_val, **cast_args}, nf, [out_alias]))
            ctx.bind_alias(nf, target)
            out_alias = nf
            _mark_property_edge_consumed(owner, q_pred)
        else:
            path = _bfs_var_path(var_edges, target, owner, used_edges=ctx.used_var_edges)
            if not path:
                continue
            cur, _ = _walk_alias_path(ctx, out_alias, path, start_var=target)
            filtered=_new_sid(counter); steps.append(Step("FILTER", {"attr": q_pred, "op": op, "value": lit_val, **cast_args}, filtered, [cur]))
            ctx.bind_alias(filtered, owner)
            back, _ = _walk_alias_path(ctx, filtered, _reverse_var_path(path), start_var=owner, mark_used=False)
            ni=_new_sid(counter); steps.append(Step("INTERSECT", {"sets":[out_alias, back]}, ni, [out_alias, back]))
            ctx.bind_alias(ni, target)
            out_alias = ni
            _mark_property_edge_consumed(owner, q_pred)

    # Null-safe scalar ranges that cannot be represented as a start/end
    # interval remain independent owner-scoped filters.  This covers repeated
    # bounds on one property such as initial_release_date >= lower and <= upper.
    for scalar in scalar_constraints or []:
        key = tuple(scalar.get("key") or ())
        if key and key in consumed_constraint_keys:
            continue
        owner = str(scalar.get("owner") or "")
        pred = str(scalar.get("pred") or "")
        if not out_alias or not owner or not pred:
            continue
        filter_args = {
            "attr": pred,
            "op": scalar.get("op") or "==",
            "value": scalar.get("value"),
        }
        if scalar.get("missing_policy"):
            filter_args["missing_policy"] = scalar.get("missing_policy")
        if owner == target:
            out_alias = _append_filter(out_alias, filter_args)
            _mark_property_edge_consumed(owner, pred)
        else:
            path = _bfs_var_path(var_edges, target, owner, used_edges=ctx.used_var_edges)
            if not path:
                continue
            cur, _ = _walk_alias_path(ctx, out_alias, path, start_var=target)
            filtered = _append_filter(cur, filter_args)
            back, _ = _walk_alias_path(
                ctx,
                filtered,
                _reverse_var_path(path),
                start_var=owner,
                mark_used=False,
            )
            merged = _new_sid(counter)
            steps.append(Step("INTERSECT", {"sets": [out_alias, back]}, merged, [out_alias, back]))
            ctx.bind_alias(merged, target)
            out_alias = merged
            _mark_property_edge_consumed(owner, pred)
        if key:
            consumed_constraint_keys.add(key)

    # ------- 时间窗（NOT EXISTS || EXISTS）→ overlap 半连接模板 -------
    if out_alias and time_windows:
        for tw in (time_windows or []):
            if isinstance(tw, dict):
                if not bool(tw.get("pushdown", True)):
                    continue
                owner = str(tw.get("owner") or "")
                start_pred = str(tw.get("start_pred") or "")
                end_pred = str(tw.get("end_pred") or "")
                value = tuple(tw.get("value") or ())
                resolved_value = tuple(tw.get("resolved_value") or ())
                key = tuple(tw.get("key") or ())
                if key and key in consumed_constraint_keys:
                    continue
                if len(value) == 4:
                    _, _, L, R = value
                else:
                    L = str(tw.get("left_bound") or "")
                    R = str(tw.get("right_bound") or "")
            else:
                owner, _base, start_pred, end_pred, L, R = tw
                resolved_value = (start_pred, end_pred, L, R)
                key = ("time", owner, start_pred, end_pred, L, R)
                if key in consumed_constraint_keys:
                    continue
            filter_args = {"attr":"overlap", "op":"", "value": (start_pred, end_pred, L, R)}
            if resolved_value and tuple(resolved_value) != tuple(filter_args["value"]):
                filter_args["resolved_value"] = tuple(resolved_value)
            if isinstance(tw, dict) and tw.get("value_source"):
                filter_args["temporal_value_source"] = tw.get("value_source")
            if owner == target:
                nf = _new_sid(counter)
                steps.append(Step("FILTER", filter_args, nf, [out_alias]))
                ctx.bind_alias(nf, target)
                out_alias = nf
            else:
                path = _bfs_var_path(var_edges, target, owner, used_edges=ctx.used_var_edges)
                if not path: continue
                cur, _ = _walk_alias_path(ctx, out_alias, path, start_var=target)
                nf = _new_sid(counter)
                steps.append(Step("FILTER", filter_args, nf, [cur]))
                ctx.bind_alias(nf, owner)
                back, _ = _walk_alias_path(ctx, nf, _reverse_var_path(path), start_var=owner, mark_used=False)
                ni = _new_sid(counter)
                steps.append(Step("INTERSECT", {"sets":[out_alias, back]}, ni, [out_alias, back]))
                ctx.bind_alias(ni, target)
                out_alias = ni

    # The bounds of these windows are graph values owned by a fixed entity,
    # not literals copied from the question.  Keep the reference metadata in
    # the plan and let the executor resolve it immediately before filtering.
    if out_alias and dynamic_time_joins:
        for dynamic_join in dynamic_time_joins:
            key = tuple(dynamic_join.get("key") or ())
            if key and key in consumed_constraint_keys:
                continue
            owner = str(dynamic_join.get("owner") or "")
            value = tuple(dynamic_join.get("value") or ())
            dynamic_bounds = copy.deepcopy(dynamic_join.get("dynamic_bounds") or {})
            if len(value) != 4 or not dynamic_bounds:
                continue
            filter_args = {
                "attr": "overlap",
                "op": "",
                "value": value,
                "dynamic_bounds": dynamic_bounds,
                "overlap_ops": tuple(dynamic_join.get("overlap_ops") or ()),
                "missing_policy": dynamic_join.get("missing_policy") or "exclude",
                "temporal_value_source": "reference_entity",
            }
            if owner == target:
                nf = _new_sid(counter)
                steps.append(Step("FILTER", filter_args, nf, [out_alias]))
                ctx.bind_alias(nf, target)
                out_alias = nf
            else:
                path = _bfs_var_path(var_edges, target, owner, used_edges=ctx.used_var_edges)
                if not path:
                    continue
                cur, _ = _walk_alias_path(ctx, out_alias, path, start_var=target)
                nf = _new_sid(counter)
                steps.append(Step("FILTER", filter_args, nf, [cur]))
                ctx.bind_alias(nf, owner)
                back, _ = _walk_alias_path(ctx, nf, _reverse_var_path(path), start_var=owner, mark_used=False)
                ni = _new_sid(counter)
                steps.append(Step("INTERSECT", {"sets": [out_alias, back]}, ni, [out_alias, back]))
                ctx.bind_alias(ni, target)
                out_alias = ni

    # A target-to-owner path required by a pending ORDER BY is lowered by the
    # order/limit pass below.  Do not also turn those same edges into residual
    # semijoins: doing both duplicates the traversal and can change which row
    # owns the TopK ordering value.
    deferred_order_edges: Set[Tuple[str, str, str]] = set()
    if not order_applied and order_owner and order_pred and order_var:
        # OrderBy reads this exact property on its owner. In particular, a
        # literal-valued ranking key must not also become a residual Hop.
        deferred_order_edges.add((order_owner, order_pred, order_var))
    if not order_applied and order_owner and order_owner != target:
        deferred_order_path = _bfs_var_path(
            var_edges,
            target,
            order_owner,
            used_edges=ctx.used_var_edges,
        )
        deferred_order_edges.update(
            edge_key
            for _predicate, _direction, edge_key in (deferred_order_path or [])
            if edge_key
        )

    out_alias = _enforce_residual_entity_edges(
        out_alias,
        target=target,
        var_edges=var_edges,
        catalog=catalog,
        ctx=ctx,
        deferred_edges=deferred_order_edges,
    )

    # A variable inequality is row-local, never global set subtraction. Keep
    # an explicit public dependency path and fail closed if an earlier
    # projection has already removed the required binding.
    if out_alias:
        for other_var in _collect_target_neq_var_filters(sa.filters, target):
            right_path = ctx.binding_path(out_alias, other_var)
            nd = _new_sid(counter)
            steps.append(Step("COMPARE", {"from_set": out_alias, "mode": "same_path", "op": "!=",
                                          "left_path": [out_alias], "right_path": right_path},
                              nd, list(dict.fromkeys(right_path))))
            ctx.bind_alias(nd, target)
            out_alias = nd

    node_comparison_pending = False
    if out_alias and has_node_comparison and order_owner and order_owner != target and sa.order and sa.limit:
        # Filter full joint witnesses before ranking. Project the ranking
        # owner from those witnesses, then return to the same answer binding;
        # reverse-hopping could introduce other, unqualified rows.
        answer_alias = out_alias
        owner_path = ctx.binding_path(answer_alias, order_owner)
        projected = _new_sid(counter)
        steps.append(Step("PROJECT", {"from_set": answer_alias, "mode": "same_path", "binding_path": owner_path},
                          projected, list(dict.fromkeys(owner_path))))
        ctx.bind_alias(projected, order_owner)
        limited = _apply_owner_order_limit(order_owner, projected)
        answer_path = ctx.binding_path(limited, target)
        returned = _new_sid(counter)
        steps.append(Step("PROJECT", {"from_set": limited, "mode": "same_path", "binding_path": answer_path},
                          returned, list(dict.fromkeys(answer_path))))
        ctx.bind_alias(returned, target)
        out_alias = returned
    if out_alias:
        out_alias = _apply_owner_order_limit(ctx.var_for_alias(out_alias) or target, out_alias)
    if not order_applied:
        out_alias = _apply_order_limit_to_alias(
            out_alias,
            sa,
            ctx=ctx,
            var_from_pred=var_from_pred,
            value_to_owner=value_to_owner,
            var_edges=var_edges,
            owner_constraint_aliases=deferred_order_owner_aliases,
        )
    return out_alias, var_from_pred, var_edges, value_to_owner


def _build_visible_fragment(
    sa: SparqlAST,
    catalog: GraphCatalog,
    *,
    ctx: BuildCtx,
    time_windows: Optional[List[Dict[str, Any]]] = None,
    scalar_constraints: Optional[List[Dict[str, Any]]] = None,
) -> Optional[str]:
    if sa.unions:
        conjunct_aliases: List[str] = []
        target = sa.select_vars[0] if sa.select_vars else "?x"
        _vfp, _vto, union_var_edges, _mids = _collect_graph_hints(sa, target)
        hoist_prefix = bool(sa.union_prefix and _fragment_can_reach_target(sa.union_prefix, target))
        hoist_tail = bool(sa.union_tail and _fragment_can_reach_target(sa.union_tail, target))

        if hoist_prefix and sa.union_prefix is not None:
            prefix_alias = _build_visible_fragment(
                sa.union_prefix,
                catalog,
                ctx=ctx,
                time_windows=time_windows,
                scalar_constraints=scalar_constraints,
            )
            if prefix_alias:
                conjunct_aliases.append(prefix_alias)

        branch_aliases: List[str] = []
        for br in _ordered_union_branches(sa.unions, target):
            branch_ast = br
            if sa.union_prefix is not None and not hoist_prefix:
                branch_ast = _merge_conjunct_asts(sa.union_prefix, branch_ast, select_vars=sa.select_vars)
            if sa.union_tail is not None and not hoist_tail:
                branch_ast = _merge_conjunct_asts(branch_ast, sa.union_tail, select_vars=sa.select_vars)
            tail = _build_visible_fragment(
                branch_ast,
                catalog,
                ctx=ctx,
                time_windows=time_windows,
                scalar_constraints=scalar_constraints,
            )
            if tail:
                branch_aliases.append(tail)
        union_alias: Optional[str] = None
        if len(branch_aliases) >= 2:
            union_alias = _combine_aliases_on_var(
                ctx,
                branch_aliases,
                var_edges=union_var_edges,
                desired_var=target,
                op="UNION",
            )
        elif len(branch_aliases) == 1:
            union_alias = branch_aliases[0]
        if union_alias:
            conjunct_aliases.append(union_alias)

        if hoist_tail and sa.union_tail is not None:
            tail_alias = _build_visible_fragment(
                sa.union_tail,
                catalog,
                ctx=ctx,
                time_windows=time_windows,
                scalar_constraints=scalar_constraints,
            )
            if tail_alias:
                conjunct_aliases.append(tail_alias)

        out_alias = _combine_conjunct_aliases(
            ctx,
            conjunct_aliases,
            var_edges=union_var_edges,
            target_var=target,
        )
        if out_alias:
            for f in getattr(sa, "filters", []):
                if f.kind in ("exists", "not_exists"):
                    sub_tail = _build_visible_fragment(
                        f.payload,
                        catalog,
                        ctx=ctx,
                        time_windows=time_windows,
                        scalar_constraints=scalar_constraints,
                    )
                    if sub_tail:
                        if f.kind == "exists":
                            out_alias = _combine_aliases_on_var(
                                ctx,
                                [out_alias, sub_tail],
                                var_edges=union_var_edges,
                                desired_var=ctx.var_for_alias(out_alias) or target,
                                op="INTERSECT",
                            ) or out_alias
                        elif not SKIP_DIFF:
                            out_alias = _combine_aliases_on_var(
                                ctx,
                                [out_alias, sub_tail],
                                var_edges=union_var_edges,
                                desired_var=ctx.var_for_alias(out_alias) or target,
                                op="DIFF",
                            ) or out_alias

            var_from_pred, value_to_owner, var_edges, _ = _collect_graph_hints(sa, target)
            out_alias = _apply_order_limit_to_alias(
                out_alias,
                sa,
                ctx=ctx,
                var_from_pred=var_from_pred,
                value_to_owner=value_to_owner,
                var_edges=var_edges,
            )
        return out_alias

    out_alias, _, _, _ = _visible_from_branch(
        sa,
        catalog,
        ctx=ctx,
        time_windows=time_windows,
        scalar_constraints=scalar_constraints,
    )
    if out_alias:
        target = sa.select_vars[0] if sa.select_vars else "?x"
        _vfp, _vto, local_var_edges, _mids = _collect_graph_hints(sa, target)
        for f in getattr(sa, "filters", []):
            if f.kind in ("exists", "not_exists"):
                sub_tail = _build_visible_fragment(
                    f.payload,
                    catalog,
                    ctx=ctx,
                    time_windows=time_windows,
                    scalar_constraints=scalar_constraints,
                )
                if sub_tail:
                    if f.kind == "exists":
                        out_alias = _combine_aliases_on_var(
                            ctx,
                            [out_alias, sub_tail],
                            var_edges=local_var_edges,
                            desired_var=ctx.var_for_alias(out_alias) or target,
                            op="INTERSECT",
                        ) or out_alias
                    elif not SKIP_DIFF:
                        out_alias = _combine_aliases_on_var(
                            ctx,
                            [out_alias, sub_tail],
                            var_edges=local_var_edges,
                            desired_var=ctx.var_for_alias(out_alias) or target,
                            op="DIFF",
                        ) or out_alias
    return out_alias

def build_visible_plan(
    sa: SparqlAST,
    catalog: GraphCatalog,
    *,
    time_windows: Optional[List[Dict[str, Any]]] = None,
    scalar_constraints: Optional[List[Dict[str, Any]]] = None,
) -> List[Step]:
    counter={"i":0}; steps: List[Step]=[]
    ctx = BuildCtx(counter=counter, steps=steps)
    scalar_projection = _selected_scalar_projection(sa, catalog)
    if scalar_projection is not None and _is_mid(scalar_projection[1]):
        if not _standalone_constant_scalar_projection(sa, scalar_projection):
            raise UnsupportedPlanError("correlated_constant_scalar_projection")
        _selected_var, owner_term, predicate = scalar_projection
        owner_alias = ctx.get_const_alias(owner_term)
        steps.append(
            Step(
                "NODE_FEATURE",
                {
                    "attr": _public_scalar_answer_attr(sa, scalar_projection),
                    "scope": "to",
                    "from_set": owner_alias,
                },
                "Ans",
                [owner_alias],
            )
        )
        return steps
    build_sa = sa
    if scalar_projection is not None:
        _selected_var, owner_var, _predicate = scalar_projection
        build_sa = copy.deepcopy(sa)
        replacement_select = list(build_sa.select_vars or ["?x"])
        replacement_select[0] = owner_var
        _force_select_vars(build_sa, replacement_select)
    tail = _build_visible_fragment(
        build_sa,
        catalog,
        ctx=ctx,
        time_windows=time_windows,
        scalar_constraints=scalar_constraints,
    )
    target = build_sa.select_vars[0] if build_sa.select_vars else "?x"
    _vfp, _vto, root_var_edges, _mids = _collect_graph_hints(build_sa, target)
    if tail:
        projected_tail = _ensure_alias_var(ctx, tail, target, root_var_edges)
        if projected_tail:
            tail = projected_tail

    # 全局一次化：?x != ns:CONST
    if tail and ctx.post_diff_set and not SKIP_DIFF:
        const_aliases = [ctx.get_const_alias(m) for m in sorted(ctx.post_diff_set)]
        if len(const_aliases) >= 2:
            u=_new_sid(counter); steps.append(Step("UNION", {"sets": const_aliases}, u, const_aliases)); s_const=u
        else:
            s_const = const_aliases[0]
        s_diff=_new_sid(counter)
        steps.append(Step("DIFF", {"sets": [tail, s_const]}, s_diff, [tail, s_const],
                          answer_anchor_ids=sorted(ctx.post_diff_set)))
        tail=s_diff
        ctx.bind_alias(tail, target)

    steps, alias_remap = _eliminate_common_subexpressions(
        steps,
        catalog=catalog,
        return_alias_remap=True,
    )
    tail = _resolve_alias_remap(tail, alias_remap)
    steps, tail = _insert_ontology_projection_steps(steps, catalog, counter, tail)
    answer_set = tail or "S0"
    answer_attr = _public_scalar_answer_attr(sa, scalar_projection)
    steps.append(Step("NODE_FEATURE", {"attr":answer_attr,"scope":"to","from_set":answer_set}, "Ans", [answer_set]))
    return steps

def render_visible_text(steps: List[Step], catalog: GraphCatalog, *,
                        question: str = "", qid: str = "") -> str:
    def _overlap_bound_label(lo: Any, hi: Any) -> Optional[str]:
        lo_s = str(lo or "")
        hi_s = str(hi or "")
        if lo_s == hi_s == "current":
            return "current"
        if lo_s == hi_s == "as_of_dataset":
            return "current/as-of dataset"
        return None

    lines: List[str] = []
    for i, st in enumerate(steps):
        op = st.op
        args = dict(st.args or {})
        produces = st.produces
        display_op = op

        if op == "HOP":
            pred = args.get("pred")
            direction = (args.get("direction") or "fwd").lower()
            if direction == "rev" and pred in catalog.reverse_map:
                pred = catalog.reverse_map[pred]
                direction = "fwd"
            display_op = "ForwardHop" if direction == "fwd" else "ReverseHop"
            arg_str = f"{pred}"
        elif op == "FILTER" and args.get("attr") == "overlap":
            a, b, c, d = args.get("value", ("", "", "", ""))
            bound_label = _overlap_bound_label(c, d)
            if bound_label:
                arg_str = f"overlap(\"{a}\", \"{b}\", {bound_label})"
            else:
                arg_str = f"overlap(\"{a}\", \"{b}\", [\"{c}\", \"{d}\"])"
        elif op == "ORDER_BY":
            arg_str = f"\"{args.get('attr')}\", {args.get('dir', 'ASC')}"
        elif op == "TOPK":
            arg_str = f"{args.get('k')}"
        elif op == "RETRIEVE":
            arg_str = f"\"{args.get('mid')}\""
        elif op in ("UNION", "INTERSECT", "DIFF"):
            sets = args.get("sets") or [args.get("a"), args.get("b")]
            sets = [s for s in sets if s]
            arg_str = ", ".join(sets)
        elif op == "NODE_FEATURE":
            display_op = "NodeFeature"
            from_set = args.get("from_set") or ((st.requires or [None])[-1])
            if from_set:
                arg_str = f"{from_set}, \"{args.get('attr')}\""
            else:
                arg_str = f"\"{args.get('attr')}\", scope={args.get('scope', 'to')}"
        elif op == "FILTER":
            raw_val = args.get("value")
            if isinstance(raw_val, str) and raw_val.startswith("ns:"):
                display_val = args.get("value_label") or _label_for_mid(catalog, raw_val) or _mid_val(raw_val)
            else:
                display_val = raw_val
            v = str(display_val).replace('"', '\\"')
            arg_str = f"\"{args.get('attr')}\", \"{args.get('op')}\", \"{v}\""
        else:
            kv = [f"{k}={v}" for k, v in args.items()]
            arg_str = ", ".join(kv)

        if op in {"FILTER", "ORDER_BY"} and args.get("field_cast"):
            arg_str += f", field_cast={args['field_cast']}"
            if op == "FILTER" and args.get("value_type"):
                arg_str += f", value_type={args['value_type']}"
        line = f"{i}. {display_op}({arg_str})"
        if produces:
            line += f" → {produces}"
        lines.append(line)

    head = [f"{qid}：", f"Q: {(question or '').strip()}", "Plan"]
    return "\n".join(head + lines) + "\n"

# ==============================
# 5) 入口
# ==============================
@dataclass
class PipelineOutput:
    L1_ast: Any
    L2_native_steps: List[NativeStep]
    L2_native_plan_text: str
    L3b_visible_steps: List[Step]
    plan_text: str
    gated_reasons: List[str]
    status: str = "executable"
    validation_issues: List[Dict[str, Any]] = field(default_factory=list)
    constraint_records: List[Dict[str, Any]] = field(default_factory=list)
    constraint_coverage: float = 0.0
    source_clause_records: List[Dict[str, Any]] = field(default_factory=list)
    source_coverage: float = 0.0
    L3b_visible_struct_steps: List[Dict[str, Any]] = field(default_factory=list)
    stage_linear_steps: List[Dict[str, Any]] = field(default_factory=list)
    simplification_records: List[Dict[str, Any]] = field(default_factory=list)
    # 轻量聚合标记（答案阶段处理；不引入新原语）
    answer_agg: Optional[str] = None
    answer_agg_var: Optional[str] = None


def validate_stage_linear_dataflow(
    steps: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Return read-before-produce issues for executable set handles."""
    produced: Set[str] = set()
    issues: List[Dict[str, Any]] = []
    for index, step in enumerate(steps or []):
        if not isinstance(step, dict):
            issues.append(
                {
                    "kind": "invalid_step",
                    "step_index": index,
                    "detail": "stage step is not an object",
                }
            )
            continue
        required = [
            str(alias)
            for alias in (step.get("requires") or [])
            if re.fullmatch(r"(?:S\d+|Ans)", str(alias or ""))
        ]
        missing = [alias for alias in required if alias not in produced]
        if missing:
            issues.append(
                {
                    "kind": "read_before_produce",
                    "step_index": index,
                    "step_uid": step.get("uid"),
                    "step_kind": step.get("kind"),
                    "missing": missing,
                }
            )
        produced_alias = str(step.get("produces") or "").strip()
        if produced_alias:
            produced.add(produced_alias)
    if not steps:
        issues.append(
            {
                "kind": "empty_stage_plan",
                "step_index": None,
                "detail": "compiler produced no executable stage steps",
            }
        )
    return issues


def _visible_plan_relation_keys(
    steps: List[Step],
    catalog: GraphCatalog,
) -> Set[str]:
    keys: Set[str] = set()

    def add(value: Any) -> None:
        text = _strip_ns_prefix(str(value or "").strip())
        if text and text not in {"name", "overlap"}:
            keys.add(text)

    def add_helper(helper: Any) -> None:
        if isinstance(helper, dict):
            for field_name in (
                "pred",
                "relation",
                "attr",
                "start_attr",
                "end_attr",
                "start_pred",
                "end_pred",
                "start_relation",
                "end_relation",
            ):
                add(helper.get(field_name))
            for value in helper.values():
                if isinstance(value, (dict, list, tuple)):
                    add_helper(value)
        elif isinstance(helper, (list, tuple)):
            for value in helper:
                add_helper(value)

    for step in steps or []:
        args = dict(step.args or {})
        if step.op == "HOP":
            add(args.get("pred"))
        elif step.op in {"FILTER", "ORDER_BY", "NODE_FEATURE"}:
            attr = str(args.get("attr") or "").strip()
            if step.op == "NODE_FEATURE" and attr == "name":
                add(catalog.name_predicate)
            else:
                add(attr)
            if attr == "overlap":
                value = args.get("resolved_value") or args.get("value") or ()
                if isinstance(value, (list, tuple)) and len(value) >= 2:
                    add(value[0])
                    add(value[1])
        add_helper(step.helpers)
        add_helper(args.get("dynamic_bounds"))
    return keys


def audit_source_clause_coverage(
    sparql: str,
    sa: SparqlAST,
    steps: List[Step],
    catalog: GraphCatalog,
    *,
    backend_proven_empty_predicates: Optional[Mapping[str, Sequence[str]]] = None,
) -> Tuple[List[Dict[str, Any]], float, List[Dict[str, Any]]]:
    """Account for public source clauses independently of FILTER coverage."""

    records: List[Dict[str, Any]] = []
    issues: List[Dict[str, Any]] = []
    source_predicates = _source_predicate_occurrences(sparql)
    parsed_predicates = [
        _strip_ns_prefix(predicate)
        for _subject, predicate, _obj in _iter_sparql_triples(sa)
    ]
    source_counts = collections.Counter(source_predicates)
    parsed_counts = collections.Counter(parsed_predicates)
    exact_plan_relations = _visible_plan_relation_keys(steps, catalog)
    # CSE canonicalizes ReverseHop(p) to ForwardHop(reverse_map[p]).  Source
    # coverage therefore treats the public inverse pair as one executable
    # relation while retaining the exact source predicate in the audit row.
    plan_relation_evidence: Dict[str, str] = {
        relation: relation for relation in exact_plan_relations
    }
    for reverse_relation, forward_relation in (catalog.reverse_map or {}).items():
        if reverse_relation in exact_plan_relations:
            plan_relation_evidence.setdefault(forward_relation, reverse_relation)
        if forward_relation in exact_plan_relations:
            plan_relation_evidence.setdefault(reverse_relation, forward_relation)
    plan_relations = set(plan_relation_evidence)
    missing_from_ast = source_counts - parsed_counts
    unresolved_missing = collections.Counter(
        {
            predicate: count
            for predicate, count in missing_from_ast.items()
            if predicate not in plan_relations
        }
    )
    extra_in_ast = parsed_counts - source_counts
    if unresolved_missing or extra_in_ast:
        issues.append(
            {
                "kind": "source_triple_parse_mismatch",
                "missing_from_ast": dict(unresolved_missing),
                "extra_in_ast": dict(extra_in_ast),
            }
        )

    empty_proofs = {
        _strip_ns_prefix(str(predicate or "")): [str(item) for item in proof_ids or []]
        for predicate, proof_ids in (backend_proven_empty_predicates or {}).items()
    }
    uncovered_predicates: Set[str] = set()
    parsed_remaining = collections.Counter(parsed_counts)
    for index, predicate in enumerate(source_predicates):
        parsed = parsed_remaining[predicate] > 0
        if parsed:
            parsed_remaining[predicate] -= 1
        lowered = predicate in plan_relations
        proven_empty = predicate in empty_proofs
        status = (
            "lowered"
            if lowered
            else "backend_proven_empty"
            if proven_empty
            else "parse_missing"
            if not parsed
            else "plan_missing"
        )
        record = {
            "source_clause_id": f"triple:{index}",
            "kind": "triple",
            "predicate": predicate,
            "status": status,
        }
        equivalent_relation = plan_relation_evidence.get(predicate)
        if lowered and equivalent_relation and equivalent_relation != predicate:
            record["equivalent_plan_relation"] = equivalent_relation
        if proven_empty and not lowered:
            record["backend_proof_ids"] = list(empty_proofs[predicate])
        records.append(record)
        if not lowered and not proven_empty:
            uncovered_predicates.add(predicate)
    if uncovered_predicates:
        issues.append(
            {
                "kind": "source_triple_not_lowered",
                "predicates": sorted(uncovered_predicates),
            }
        )

    source_has_order = bool(re.search(r"\bORDER\s+BY\b", str(sparql or ""), re.I))
    order_steps = [step for step in steps or [] if step.op == "ORDER_BY"]
    if source_has_order:
        order_ok = bool(sa.order) and len(order_steps) >= len(sa.order)
        records.append(
            {
                "source_clause_id": "order:0",
                "kind": "order",
                "expressions": copy.deepcopy(list(sa.order or [])),
                "status": "lowered" if order_ok else "plan_missing",
            }
        )
        if not order_ok:
            issues.append(
                {
                    "kind": "source_order_not_lowered",
                    "parsed_order": copy.deepcopy(list(sa.order or [])),
                    "order_step_count": len(order_steps),
                }
            )

    source_limit_match = re.search(r"\bLIMIT\s+(\d+)", str(sparql or ""), re.I)
    if source_limit_match:
        source_limit = int(source_limit_match.group(1))
        topk_steps = [step for step in steps or [] if step.op == "TOPK"]
        limit_ok = (
            sa.limit == source_limit
            and any(int(step.args.get("k") or 0) == source_limit for step in topk_steps)
        )
        records.append(
            {
                "source_clause_id": "limit:0",
                "kind": "limit",
                "value": source_limit,
                "status": "lowered" if limit_ok else "plan_missing",
            }
        )
        if not limit_ok:
            issues.append(
                {
                    "kind": "source_limit_not_lowered",
                    "source_limit": source_limit,
                    "parsed_limit": sa.limit,
                    "topk_values": [step.args.get("k") for step in topk_steps],
                }
            )

    covered = sum(
        record.get("status") in {"lowered", "backend_proven_empty"}
        for record in records
    )
    coverage = covered / len(records) if records else 1.0
    return records, float(coverage), issues


def _canonical_constraint_value(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return tuple(_canonical_constraint_value(item) for item in value)
    text = str(value or "").strip()
    literal = _strip_literal(text)
    if literal is not None:
        return literal
    if text.startswith("ns:"):
        return text[3:]
    return text.strip('"')


def _normalized_constraint_operator(operator: Optional[str]) -> str:
    op = str(operator or "").strip()
    return "==" if op == "=" else op


def bind_constraint_records_to_plan(
    records: List[ConstraintRecord],
    steps: List[Step],
) -> None:
    """Attach every pending source constraint to an explicit plan step."""
    for index, step in enumerate(steps or []):
        step.uid = f"s{index}"

    filter_steps = [step for step in steps or [] if step.op == "FILTER"]
    for record in records or []:
        if record.lowering_kind == "answer_anchor_inequality":
            # Bind the source constraint only to the Diff emitted for that
            # guard. An unrelated set difference must never be reinterpreted.
            matches = [step for step in steps if step.op == "DIFF"
                       and _canonical_constraint_value(record.value) in step.answer_anchor_ids]
            if len(matches) == 1:
                record.status = "lowered"
                record.lowered_plan_step = matches[0].uid
                record.reason = ""
            continue
        if record.status != "pending":
            continue
        matched: Optional[Step] = None
        if record.lowering_kind == "node_binding_comparison":
            by_alias = {step.produces: step for step in steps if step.produces}
            for step in steps:
                if step.op != "COMPARE" or step.args.get("mode") != "same_path":
                    continue
                left_path, right_path = step.args.get("left_path") or [], step.args.get("right_path") or []
                left = by_alias.get(left_path[-1]) if left_path else None
                right = by_alias.get(right_path[-1]) if right_path else None
                if (left and right and left.bound_var == record.owner_var
                        and right.bound_var == record.value and step.args.get("op") == record.operator):
                    matched = step
                    break
        elif record.lowering_kind == "dynamic_comparison":
            matched = next(
                (
                    step
                    for step in filter_steps
                    if step.args.get("attr") == "overlap"
                    and isinstance(step.args.get("dynamic_bounds"), dict)
                ),
                None,
            )
        elif record.lowering_kind == "dynamic_scalar_comparison":
            matched = next(
                (
                    step
                    for step in filter_steps
                    if str(step.args.get("attr") or "") == str(record.predicate or "")
                    and isinstance(step.args.get("value_source"), dict)
                    and step.args["value_source"].get("kind") == FeatureReference.kind
                    and _normalized_constraint_operator(step.args.get("op"))
                    == _normalized_constraint_operator(record.operator)
                ),
                None,
            )
        elif record.predicate:
            expected_value = _canonical_constraint_value(record.value)
            expected_op = _normalized_constraint_operator(record.operator)
            for step in filter_steps:
                attr = str(step.args.get("attr") or "")
                if attr == str(record.predicate):
                    actual_op = _normalized_constraint_operator(step.args.get("op"))
                    actual_value = _canonical_constraint_value(step.args.get("value"))
                    if actual_op == expected_op and actual_value == expected_value:
                        matched = step
                        break
                if attr != "overlap":
                    continue
                overlap_value = tuple(
                    _canonical_constraint_value(value)
                    for value in (
                        step.args.get("resolved_value")
                        or step.args.get("value")
                        or ()
                    )
                )
                if len(overlap_value) != 4:
                    continue
                start_pred, end_pred, left_bound, right_bound = overlap_value
                public_snapshot = (
                    str(step.args.get("temporal_value_source") or "").strip()
                    == "as_of_dataset"
                )
                if (
                    str(record.predicate) == str(start_pred)
                    and expected_op == "<="
                    and (public_snapshot or expected_value == right_bound)
                ) or (
                    str(record.predicate) == str(end_pred)
                    and expected_op == ">="
                    and (public_snapshot or expected_value == left_bound)
                ):
                    matched = step
                    break

        if matched is None:
            record.status = "unsupported"
            record.reason = record.reason or "constraint_not_present_in_visible_plan"
            continue
        record.status = "lowered"
        record.lowered_plan_step = matched.uid
        if record.source_filter_id not in matched.constraint_ids:
            matched.constraint_ids.append(record.source_filter_id)


def validate_variable_bindings(
    sa: SparqlAST,
    records: List[ConstraintRecord],
    steps: List[Step],
) -> List[Dict[str, Any]]:
    by_uid = {str(step.uid): step for step in steps or [] if step.uid}
    issues: List[Dict[str, Any]] = []
    for record in records or []:
        if record.status != "lowered" or not record.lowered_plan_step or not record.owner_var:
            continue
        step = by_uid.get(str(record.lowered_plan_step))
        if step is None:
            issues.append(
                {
                    "kind": "constraint_step_missing",
                    "source_filter_id": record.source_filter_id,
                    "step_uid": record.lowered_plan_step,
                }
            )
            continue
        if step.bound_var != record.owner_var:
            issues.append(
                {
                    "kind": "constraint_owner_binding_mismatch",
                    "source_filter_id": record.source_filter_id,
                    "step_uid": step.uid,
                    "owner_var": record.owner_var,
                    "step_bound_var": step.bound_var,
                }
            )

    if sa.order and sa.limit:
        target = sa.select_vars[0] if sa.select_vars else "?x"
        _vfp, value_to_owner, _edges, _mids = _collect_graph_hints(sa, target)
        order_var = _first_var_in_expr(sa.order[0][0] or "") or ""
        owner_pred = value_to_owner.get(order_var)
        if owner_pred:
            owner_var, predicate = owner_pred
            order_step = next(
                (
                    step
                    for step in steps or []
                    if step.op == "ORDER_BY" and str(step.args.get("attr") or "") == str(predicate)
                ),
                None,
            )
            if order_step is None:
                issues.append(
                    {
                        "kind": "order_step_missing",
                        "owner_var": owner_var,
                        "predicate": predicate,
                    }
                )
            elif order_step.bound_var != owner_var:
                issues.append(
                    {
                        "kind": "order_owner_binding_mismatch",
                        "step_uid": order_step.uid,
                        "owner_var": owner_var,
                        "step_bound_var": order_step.bound_var,
                        "predicate": predicate,
                    }
                )
    return issues


def _postcompile_backend_expr_for_step(
    step: Step,
    expressions: Mapping[str, Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Build public backend algebra for proof-only post-compilation checks."""

    op = str(step.op or "").strip().upper()
    args = dict(step.args or {})
    requires = list(step.requires or [])
    if step.helpers:
        return None
    if op == "RETRIEVE":
        mid = _mid_val(str(args.get("mid") or ""))
        return {"op": "ids", "ids": [mid]} if mid.startswith(("m.", "g.")) else None
    if op == "HOP" and len(requires) == 1:
        source = expressions.get(requires[0])
        predicate = str(args.get("pred") or "").strip()
        if not isinstance(source, dict) or not predicate:
            return None
        return {
            "op": "hop",
            "src_expr": copy.deepcopy(source),
            "rel": predicate,
            "reverse": str(args.get("direction") or "fwd").lower() == "rev",
            "strict_direction": True,
            "k": int(args.get("k") or 1),
        }
    if op == "FILTER" and len(requires) == 1:
        source = expressions.get(requires[0])
        value = args.get("value")
        serialized_value = json.dumps(value, ensure_ascii=False, default=str).lower()
        if (
            not isinstance(source, dict)
            or not str(args.get("attr") or "").strip()
            or any(
                marker in serialized_value
                for marker in ("as_of_dataset", "reference_interval", '"current"')
            )
            or args.get("dynamic_bounds")
        ):
            return None
        return {
            "op": "filter",
            "input": copy.deepcopy(source),
            "attr": args.get("attr"),
            "filter_op": args.get("op"),
            "value": copy.deepcopy(value),
            "value_type": args.get("value_type"),
            "overlap_ops": copy.deepcopy(args.get("overlap_ops")),
            "missing_policy": args.get("missing_policy"),
        }
    if op == "ORDER_BY" and len(requires) == 1:
        source = expressions.get(requires[0])
        if not isinstance(source, dict):
            return None
        return {
            "op": "orderby",
            "input": copy.deepcopy(source),
            "attr": args.get("attr"),
            "dir": str(args.get("dir") or "ASC").upper(),
            "value_type": args.get("value_type"),
        }
    if op == "TOPK" and len(requires) == 1:
        source = expressions.get(requires[0])
        if not isinstance(source, dict):
            return None
        return {
            "op": "topk",
            "input": copy.deepcopy(source),
            "k": int(args.get("k") or 1),
            "include_ties": bool(args.get("include_ties", False)),
        }
    if op in {"UNION", "INTERSECT", "DIFF"}:
        aliases = list(args.get("sets") or requires)
        inputs = [expressions.get(alias) for alias in aliases]
        if not aliases or any(not isinstance(item, dict) for item in inputs):
            return None
        return {
            "op": op.lower(),
            "inputs": [copy.deepcopy(item) for item in inputs],
        }
    return None


def _dead_code_eliminate_visible_steps(steps: List[Step]) -> List[Step]:
    if not steps:
        return []
    sink_indices = {len(steps) - 1}
    sink_indices.update(
        index for index, step in enumerate(steps) if str(step.produces or "") == "Ans"
    )
    needed: Set[str] = set()
    kept: List[Step] = []
    for index in range(len(steps) - 1, -1, -1):
        step = steps[index]
        produces = str(step.produces or "")
        if (
            index not in sink_indices
            and (not produces or produces not in needed)
        ):
            continue
        kept.append(step)
        if produces:
            needed.discard(produces)
        needed.update(str(alias) for alias in (step.requires or []) if alias)
    kept.reverse()
    return kept


def simplify_backend_proven_empty_unions(
    output: PipelineOutput,
    *,
    catalog: GraphCatalog,
    question: str,
    sparql: str,
    materialize_backend_expr: Callable[..., Mapping[str, Any]],
    backend_snapshot_hash: str = "",
) -> PipelineOutput:
    """Prune only UNION inputs authoritatively proven empty by the backend."""

    if (
        str(getattr(output, "status", "") or "") != "executable"
        or not callable(materialize_backend_expr)
    ):
        return output
    original_steps = [copy.deepcopy(step) for step in output.L3b_visible_steps or []]
    if not any(str(step.op or "").upper() == "UNION" for step in original_steps):
        return output

    expressions: Dict[str, Dict[str, Any]] = {}
    alias_remap: Dict[str, str] = {}
    probe_cache: Dict[str, Dict[str, Any]] = {}
    proof_records: List[Dict[str, Any]] = []
    rewritten: List[Step] = []
    changed = False

    def probe(alias: str, expr: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if not isinstance(expr, dict):
            return {"status": "unavailable", "alias": alias, "expr_digest": ""}
        serialized = json.dumps(expr, sort_keys=True, ensure_ascii=False, default=str)
        digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
        if digest not in probe_cache:
            try:
                result = materialize_backend_expr(copy.deepcopy(expr), sample_limit=1)
            except Exception as exc:
                result = {"status": "failed", "reason": str(exc)}
            probe_cache[digest] = {
                "status": str((result or {}).get("status") or "failed").strip().lower(),
                "reason": str((result or {}).get("reason") or ""),
                "members_limited": bool((result or {}).get("members_limited")),
            }
        return {
            "alias": alias,
            "expr_digest": digest,
            **probe_cache[digest],
        }

    for raw_step in original_steps:
        resolved_remap = {
            alias: _resolve_alias_remap(target, alias_remap) or target
            for alias, target in alias_remap.items()
        }
        step = _rewrite_step_alias_refs(raw_step, resolved_remap)
        if str(step.op or "").upper() == "UNION":
            aliases = list((step.args or {}).get("sets") or step.requires or [])
            probes = [probe(alias, expressions.get(alias)) for alias in aliases]
            empty_aliases = [item["alias"] for item in probes if item["status"] == "empty"]
            retained_aliases = [alias for alias in aliases if alias not in empty_aliases]
            decision = "unchanged"
            if empty_aliases and retained_aliases:
                changed = True
                if len(retained_aliases) == 1 and step.produces:
                    alias_remap[step.produces] = retained_aliases[0]
                    expressions[step.produces] = copy.deepcopy(expressions[retained_aliases[0]])
                    decision = "collapsed_to_single_input"
                else:
                    step.args = dict(step.args or {})
                    step.args["sets"] = list(retained_aliases)
                    step.requires = list(retained_aliases)
                    decision = "pruned_empty_inputs"
                    rewritten.append(step)
                    if step.produces:
                        expr = _postcompile_backend_expr_for_step(step, expressions)
                        if isinstance(expr, dict):
                            expressions[step.produces] = expr
            else:
                decision = "retained_all_empty" if empty_aliases else "unchanged"
                rewritten.append(step)
                if step.produces:
                    expr = _postcompile_backend_expr_for_step(step, expressions)
                    if isinstance(expr, dict):
                        expressions[step.produces] = expr

            proof_seed = {
                "union_step_uid": str(step.uid or ""),
                "union_output": str(step.produces or ""),
                "decision": decision,
                "probes": probes,
                "backend_snapshot_hash": str(backend_snapshot_hash or ""),
            }
            proof_id = hashlib.sha256(
                json.dumps(proof_seed, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()
            proof_records.append(
                {
                    "proof_id": proof_id,
                    **proof_seed,
                    "empty_input_aliases": list(empty_aliases),
                    "retained_input_aliases": list(retained_aliases),
                }
            )
            continue

        rewritten.append(step)
        if step.produces:
            expr = _postcompile_backend_expr_for_step(step, expressions)
            if isinstance(expr, dict):
                expressions[step.produces] = expr

    simplified = copy.deepcopy(output)
    simplified.simplification_records = list(output.simplification_records or []) + proof_records
    if not changed:
        return simplified

    kept_before_renumber = _dead_code_eliminate_visible_steps(rewritten)
    kept_uids = {str(step.uid or "") for step in kept_before_renumber}
    removed_steps = [
        step for step in original_steps if str(step.uid or "") not in kept_uids
    ]
    removed_uids = {str(step.uid or "") for step in removed_steps}
    original_uid_by_object = [str(step.uid or "") for step in kept_before_renumber]
    tail = kept_before_renumber[-1].produces if kept_before_renumber else None
    kept, _tail, _next_i = _renumber_visible_steps(kept_before_renumber, tail)
    uid_remap: Dict[str, str] = {}
    for index, (step, old_uid) in enumerate(zip(kept, original_uid_by_object)):
        new_uid = f"s{index}"
        if old_uid:
            uid_remap[old_uid] = new_uid
        step.uid = new_uid

    constraint_records = copy.deepcopy(list(output.constraint_records or []))
    proof_ids = [
        str(record.get("proof_id") or "")
        for record in proof_records
        if record.get("empty_input_aliases")
    ]
    for record in constraint_records:
        lowered_uid = str(record.get("lowered_plan_step") or "")
        if lowered_uid in removed_uids:
            record["status"] = "backend_proven_empty"
            record["reason"] = "union_branch_backend_proven_empty"
            record["backend_proof_ids"] = list(proof_ids)
            record["lowered_plan_step"] = None
        elif lowered_uid in uid_remap:
            record["lowered_plan_step"] = uid_remap[lowered_uid]

    constraint_coverage = (
        sum(
            str(record.get("status") or "")
            in {"lowered", "intentionally_ignored", "backend_proven_empty"}
            for record in constraint_records
        )
        / len(constraint_records)
        if constraint_records
        else 1.0
    )
    retained_predicates = _visible_plan_relation_keys(kept, catalog)
    removed_predicates = _visible_plan_relation_keys(removed_steps, catalog) - retained_predicates
    empty_predicate_proofs = {
        predicate: list(proof_ids) for predicate in removed_predicates
    }
    source_records, source_coverage, source_issues = audit_source_clause_coverage(
        sparql,
        output.L1_ast,
        kept,
        catalog,
        backend_proven_empty_predicates=empty_predicate_proofs,
    )
    constraint_objects = [
        ConstraintRecord(
            source_filter_id=str(record.get("source_filter_id") or ""),
            owner_var=record.get("owner_var"),
            predicate=record.get("predicate"),
            operator=record.get("operator"),
            value=copy.deepcopy(record.get("value")),
            wrapper=record.get("wrapper"),
            lowered_plan_step=record.get("lowered_plan_step"),
            status=str(record.get("status") or "pending"),
            source_text=str(record.get("source_text") or ""),
            lowering_kind=str(record.get("lowering_kind") or ""),
            reason=str(record.get("reason") or ""),
        )
        for record in constraint_records
    ]
    visible_struct = _normalize_visible_steps(kept, catalog)
    stage_steps = convert_minimal_to_stage_steps(visible_struct)
    validation_issues = validate_stage_linear_dataflow(stage_steps)
    validation_issues.extend(
        validate_variable_bindings(output.L1_ast, constraint_objects, kept)
    )
    validation_issues.extend(source_issues)

    simplified.L3b_visible_steps = kept
    simplified.L3b_visible_struct_steps = visible_struct
    simplified.stage_linear_steps = stage_steps
    simplified.plan_text = render_visible_text(kept, catalog, question=question)
    simplified.constraint_records = constraint_records
    simplified.constraint_coverage = float(constraint_coverage)
    simplified.source_clause_records = source_records
    simplified.source_coverage = float(source_coverage)
    simplified.validation_issues = validation_issues
    simplified.status = "invalid_plan" if validation_issues else "executable"
    return simplified

def compile_query(*, sparql: str, catalog: Optional[GraphCatalog]=None,
                  question: str = "",
                  label_resolver: Optional[Callable[[str], Optional[str]]] = None,
                  property_range_resolver: Optional[Callable[[str], Optional[str]]] = None,
                  backend_expr_materializer: Optional[Callable[..., Mapping[str, Any]]] = None,
                  backend_snapshot_hash: str = "",
                  dataset_snapshot_date: Optional[str] = None,
                  gate_property_path: bool=True, ignore_var_neq: bool=True) -> PipelineOutput:
    catalog = catalog or GraphCatalog()
    if label_resolver is not None:
        catalog = copy.copy(catalog)
        catalog.label_resolver = label_resolver
    if property_range_resolver is not None:
        catalog = copy.copy(catalog)
        catalog.property_range_resolver = property_range_resolver
    sa = parse_sparql(sparql or "SELECT ?x WHERE {}")
    constraint_records = build_constraint_records(sa)
    lowered_var_equalities = set(_lower_filter_variable_equalities(sa))
    for record in constraint_records:
        if (
            record.lowering_kind == "dynamic_comparison"
            and str(record.operator or "") == "="
            and str(record.source_text or "").strip() in lowered_var_equalities
        ):
            record.status = "intentionally_ignored"
            record.reason = "lowered_by_variable_identity_unification"

    native = build_sparql_native_linear(sa)
    native_text = render_native_plan_text(native)

    gd = decide_gate(sparql, sa, check_property_path=gate_property_path, ignore_var_neq=ignore_var_neq)
    if not gd.ok:
        for record in constraint_records:
            if record.status == "pending":
                record.status = "unsupported"
                record.reason = "query_rejected_by_compiler_gate"
        constraint_coverage = (
            sum(record.status in {"lowered", "intentionally_ignored"} for record in constraint_records)
            / len(constraint_records)
            if constraint_records
            else 1.0
        )
        return PipelineOutput(
            L1_ast=sa,
            L2_native_steps=native,
            L2_native_plan_text=native_text,
            L3b_visible_steps=[],
            plan_text=f"(gated: {', '.join(gd.reasons)})",
            gated_reasons=list(gd.reasons),
            status="unsupported",
            constraint_records=[record.to_dict() for record in constraint_records],
            constraint_coverage=float(constraint_coverage),
            answer_agg=None, answer_agg_var=None,
        )

    # 时间窗提取（NOT EXISTS || EXISTS）
    wins = _normalize_time_windows_for_question(
        _extract_time_windows(sparql), question=question, dataset_snapshot_date=dataset_snapshot_date,
    )
    scalar_constraints = _scalar_optional_constraints(constraint_records, wins)
    try:
        vis = build_visible_plan(
            sa,
            catalog,
            time_windows=wins,
            scalar_constraints=scalar_constraints,
        )
    except UnsupportedPlanError as exc:
        reason = f"unsupported_tuple_join:{exc}"
        for record in constraint_records:
            if record.status == "pending":
                record.status = "unsupported"
                record.reason = reason
        return PipelineOutput(
            L1_ast=sa,
            L2_native_steps=native,
            L2_native_plan_text=native_text,
            L3b_visible_steps=[],
            L3b_visible_struct_steps=[],
            stage_linear_steps=[],
            plan_text=f"(gated: {reason})",
            gated_reasons=[reason],
            status="unsupported",
            validation_issues=[{"kind": "unsupported_tuple_join", "reason": str(exc)}],
            constraint_records=[record.to_dict() for record in constraint_records],
            constraint_coverage=0.0 if constraint_records else 1.0,
            answer_agg=None,
            answer_agg_var=None,
        )
    vis = _eliminate_common_subexpressions(vis, catalog=catalog)
    vis = _fold_type_filter_steps(vis)
    vis = _push_diff_steps_conservatively(vis)
    bind_constraint_records_to_plan(constraint_records, vis)
    unsupported_records = [
        record
        for record in constraint_records
        if record.status not in {"lowered", "intentionally_ignored"}
    ]
    constraint_coverage = (
        sum(record.status in {"lowered", "intentionally_ignored"} for record in constraint_records)
        / len(constraint_records)
        if constraint_records
        else 1.0
    )
    if unsupported_records:
        reasons = [f"unlowered_filter:{record.source_filter_id}" for record in unsupported_records]
        return PipelineOutput(
            L1_ast=sa,
            L2_native_steps=native,
            L2_native_plan_text=native_text,
            L3b_visible_steps=[],
            L3b_visible_struct_steps=[],
            stage_linear_steps=[],
            plan_text=f"(gated: {', '.join(reasons)})",
            gated_reasons=reasons,
            status="unsupported",
            validation_issues=[
                {
                    "kind": "unlowered_filter",
                    "source_filter_id": record.source_filter_id,
                    "source_text": record.source_text,
                    "reason": record.reason,
                }
                for record in unsupported_records
            ],
            constraint_records=[record.to_dict() for record in constraint_records],
            constraint_coverage=float(constraint_coverage),
            answer_agg=None,
            answer_agg_var=None,
        )
    vis_struct = _normalize_visible_steps(vis, catalog)
    stage_steps = convert_minimal_to_stage_steps(vis_struct)
    validation_issues = validate_stage_linear_dataflow(stage_steps)
    validation_issues.extend(validate_variable_bindings(sa, constraint_records, vis))
    source_clause_records, source_coverage, source_issues = audit_source_clause_coverage(
        sparql,
        sa,
        vis,
        catalog,
    )
    validation_issues.extend(source_issues)
    vis_text = render_visible_text(vis, catalog, question=question)

    # 识别 COUNT
    m_cnt = re.search(r"SELECT\s+.*COUNT\s*\(\s*(\?[A-Za-z0-9_]+|\*)\s*\)", sparql, re.I | re.S)
    ans_agg = "count" if m_cnt else None
    ans_var = (m_cnt.group(1) if m_cnt else None)

    output = PipelineOutput(
        L1_ast=sa,
        L2_native_steps=native,
        L2_native_plan_text=native_text,
        L3b_visible_steps=vis,
        L3b_visible_struct_steps=vis_struct,
        stage_linear_steps=stage_steps,
        plan_text=vis_text,
        gated_reasons=[],
        status="invalid_plan" if validation_issues else "executable",
        validation_issues=validation_issues,
        constraint_records=[record.to_dict() for record in constraint_records],
        constraint_coverage=float(constraint_coverage),
        source_clause_records=source_clause_records,
        source_coverage=float(source_coverage),
        answer_agg=ans_agg, answer_agg_var=ans_var,
    )
    if callable(backend_expr_materializer):
        output = simplify_backend_proven_empty_unions(
            output,
            catalog=catalog,
            question=question,
            sparql=sparql,
            materialize_backend_expr=backend_expr_materializer,
            backend_snapshot_hash=backend_snapshot_hash,
        )
    return output

# ----- 识别 “NOT EXISTS … || EXISTS …” 时间窗：更鲁棒的两阶段抽取 -----
_START_PRED_SUFFIX_RE = r"(?:from|start_date|start|from_date)"
_END_PRED_SUFFIX_RE = r"(?:to|end_date|end|to_date)"
_RE_NE_START = re.compile(
    rf"NOT\s+EXISTS\s*\{{\s*(\?\w+)\s+ns:([A-Za-z0-9_.]+)\.({_START_PRED_SUFFIX_RE})\s+\?\w+\s*\}}",
    re.I | re.S,
)
_RE_NE_END = re.compile(
    rf"NOT\s+EXISTS\s*\{{\s*(\?\w+)\s+ns:([A-Za-z0-9_.]+)\.({_END_PRED_SUFFIX_RE})\s+\?\w+\s*\}}",
    re.I | re.S,
)
_RE_EX_START = re.compile(
    rf"EXISTS\s*\{{\s*(\?\w+)\s+ns:([A-Za-z0-9_.]+)\.({_START_PRED_SUFFIX_RE})\s+(\?\w+)\s*\.\s*FILTER\s*\(\s*xsd:(?:dateTime|datetime)\s*\(\s*\4\s*\)\s*<=\s*\"([0-9:T\-]+)\"",
    re.I | re.S,
)
_RE_EX_END = re.compile(
    rf"EXISTS\s*\{{\s*(\?\w+)\s+ns:([A-Za-z0-9_.]+)\.({_END_PRED_SUFFIX_RE})\s+(\?\w+)\s*\.\s*FILTER\s*\(\s*xsd:(?:dateTime|datetime)\s*\(\s*\4\s*\)\s*>=\s*\"([0-9:T\-]+)\"",
    re.I | re.S,
)
def _extract_time_windows(raw: str) -> List[Tuple[str, str, str, str, str, str]]:
    ne_start = {
        (m.group(1), m.group(2)): f"{m.group(2)}.{m.group(3)}"
        for m in _RE_NE_START.finditer(raw)
    }
    ne_end = {
        (m.group(1), m.group(2)): f"{m.group(2)}.{m.group(3)}"
        for m in _RE_NE_END.finditer(raw)
    }
    ex_start = {}
    for m in _RE_EX_START.finditer(raw):
        ex_start[(m.group(1), m.group(2))] = (f"{m.group(2)}.{m.group(3)}", m.group(5))
    ex_end = {}
    for m in _RE_EX_END.finditer(raw):
        ex_end[(m.group(1), m.group(2))] = (f"{m.group(2)}.{m.group(3)}", m.group(5))
    out = []
    for key in (set(ne_start.keys()) & set(ex_start.keys())) | (set(ne_end.keys()) & set(ex_end.keys())):
        start_hit = ex_start.get(key)
        end_hit = ex_end.get(key)
        if not start_hit or not end_hit:
            continue
        owner, base = key
        start_pred = start_hit[0] or ne_start.get(key) or f"{base}.from"
        end_pred = end_hit[0] or ne_end.get(key) or f"{base}.to"
        left_bound = end_hit[1]
        right_bound = start_hit[1]
        if left_bound and right_bound:
            out.append((owner, base, start_pred, end_pred, left_bound, right_bound))
    return out

# ==============================
# 6) 自测（可本地运行）
# ==============================
if __name__ == "__main__":
    s = '''
    PREFIX ns: <http://rdf.freebase.com/ns/>
    SELECT DISTINCT ?x
    WHERE {
      FILTER (?x != ns:m.0f8l9c)
      ns:m.0f8l9c ns:location.location.adjoin_s ?y .
      ?y ns:location.adjoining_relationship.adjoins ?x .
      ?x ns:common.topic.notable_types ns:m.01mp .
      ?x ns:location.country.administrative_divisions ns:m.013v_g .
    }
    ORDER BY DESC(xsd:datetime(?sk0))
    LIMIT 1
    '''
    cat = GraphCatalog(reverse_map={"location.location.adjoin_s":"location.adjoining_relationship.adjoins"})
    po = compile_query(sparql=s, catalog=cat)
    print("# L2 — 原生 SPARQL 线性 plan")
    print(po.L2_native_plan_text)
    print("\n# L3b — 可见 8 函数 plan（若未 gated）")
    print(po.plan_text)
