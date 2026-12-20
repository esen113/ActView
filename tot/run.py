# -*- coding: utf-8 -*-
# tot/run.py —— 只使用预构建索引 (flatip.index + meta.pkl)
import os
import sys
import subprocess
import time  # ← TIMER

# 仅当外部未设置时，给个稳妥默认；别强行覆盖
os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "max_split_size_mb:256,garbage_collection_threshold:0.8",
)

# === 默认开启：题目级自适应清理 ===
# auto：仅当碎片 > 6GB 或 碎片率 > 40% 时清理
os.environ.setdefault("TOT_CUDA_GC", "auto")

# === 32k 滑窗软截断的默认环境参数（可被外部覆盖） ===
os.environ.setdefault("TOT_CLIP_PROMPT_TOKENS", "32768")  # 总上下文预算
os.environ.setdefault("TOT_CLIP_HEAD", "2048")            # 前缀保留
# os.environ.setdefault("TOT_GEN_GUARD_TOKENS", "1024")   # 若需固定可开启

import json
import re
from typing import Tuple, Dict, Any, List, Optional
import random
import argparse
import logging
import jsonlines
import traceback
from collections import Counter
from tqdm import tqdm
from openai import BadRequestError, APIStatusError as HTTPStatusError
import importlib.util

from tot.evaluator import gpt4_semantic_score, is_empty_answer, rouge_l_f1
from tot.prompts.graph_prompts import graph_agent_prompt, graph_agent_prompt_zeroshot
from tot.agent.GraphAgent import GraphAgent
from tot.planner.plan_adapters import (
    PlanSourceError,
    apply_profile_plan_fallback,
    collect_runtime_plan_services,
    compile_plan,
    compile_profile_plan,
)
from tot.utils.cwq_sparql import normalize_cwq_sparql_for_virtuoso
from tot.utils.trace_retention import (
    TRACE_RETENTION_POLICIES,
    configure_trace_retention,
    merge_trace_retention_manifests,
    persist_analysis_artifacts,
    persist_trace_artifact,
    summarize_trace_retention_manifest,
    write_trace_retention_run_summary,
)
from tot.source_outcome import make_terminal_outcome
from tot.utils.webqsp_parse import webqsp_parse_fields as _webqsp_parse_fields
from tot.runtime_starting_points import (
    project_runtime_starting_points as _project_runtime_starting_points,
)
from tot.protocol.profiles import profile_registry
from tot.protocol.trace_contract import OracleAnnotation

_LOG_LEVEL_NAME = str(os.getenv("TOT_LOG_LEVEL", "DEBUG") or "DEBUG").upper()
logging.basicConfig(level=getattr(logging, _LOG_LEVEL_NAME, logging.DEBUG))
logger = logging.getLogger(__name__)


class ListHandler(logging.Handler):
    def __init__(self, target_list):
        super().__init__(level=logging.DEBUG)
        self.target_list = target_list
        self.setFormatter(logging.Formatter("%(asctime)s  [planner]  %(message)s"))

    def emit(self, record):
        try:
            self.target_list.append(self.format(record))
        except Exception:
            self.handleError(record)


def _trace_single_chain(root_node):
    chain = []
    cur = root_node
    while cur:
        chain.append(cur)
        if not cur.children:
            break
        next_ok = None
        for ch in cur.children:
            if not ch.failed:
                next_ok = ch
                break
        if not next_ok:
            break
        cur = next_ok
    return chain


# NEW: 本地简易 dlog（与 planner 里的 _dlog 一致语义）
def _dlog(agent, text: str) -> None:
    try:
        agent.debug_log.append(text)
    except Exception:
        pass


def _dump_context_exceeded_logs(
    *,
    agent,
    log_dir: str,
    qid: str,
    question: str,
    gt_answer,
    exc: BaseException,
) -> str:
    """Persist enough state to diagnose prompt/context overflows."""
    os.makedirs(log_dir, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    safe_qid = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(qid))[:180]
    prefix = os.path.join(log_dir, f"{safe_qid}_context_exceeded_{ts}")

    payload = {
        "qid": qid,
        "question": question,
        "gt_answer": gt_answer,
        "error": type(exc).__name__,
        "error_detail": str(exc),
        "traceback": traceback.format_exc(),
        "max_len": getattr(getattr(agent, "llm", None), "max_len", None),
        "debug_log_segments": len(getattr(agent, "debug_log", []) or []),
        "full_log_segments": len(getattr(agent, "full_log", []) or []),
    }
    try:
        with open(prefix + ".json", "w", encoding="utf-8") as fp:
            json.dump(payload, fp, ensure_ascii=False, indent=2)
    except Exception as write_exc:
        logger.error("Write context overflow json failed for qid=%s: %s", qid, write_exc)

    try:
        with open(prefix + "_debug.txt", "w", encoding="utf-8") as fp:
            for seg in getattr(agent, "debug_log", []) or []:
                fp.write(str(seg) + "\n\n")
    except Exception as write_exc:
        logger.error("Write context overflow debug log failed for qid=%s: %s", qid, write_exc)

    try:
        with open(prefix + "_full.txt", "w", encoding="utf-8") as fp:
            for seg in getattr(agent, "full_log", []) or []:
                fp.write(str(seg) + "\n\n")
    except Exception as write_exc:
        logger.error("Write context overflow full log failed for qid=%s: %s", qid, write_exc)

    try:
        root = getattr(agent, "root", None)
        if root is not None:
            with open(prefix + "_chain.txt", "w", encoding="utf-8") as fp:
                for i, nd in enumerate(_trace_single_chain(root)):
                    fp.write(
                        f"----- Node {i}, depth={getattr(nd, 'depth', None)}, "
                        f"failed={getattr(nd, 'failed', None)}, "
                        f"finished={getattr(nd, 'finished', None)}\n"
                    )
                    fp.write(str(getattr(nd, "scratchpad", "")) + "\n\n")
    except Exception as write_exc:
        logger.error("Write context overflow chain log failed for qid=%s: %s", qid, write_exc)

    return prefix


def _exec_cwq_sparql_for_gold(sparql: str, endpoint_url: str) -> List[str]:
    """把 CWQ 样本里的 SPARQL 发到 Virtuoso SPARQL 端点，拿回文本答案列表。"""
    if not sparql or not endpoint_url:
        return []
    sparql = normalize_cwq_sparql_for_virtuoso(sparql)
    try:
        try:
            import requests

            resp = requests.post(
                endpoint_url,
                headers={"Accept": "application/sparql-results+json"},
                data={"query": sparql},
                timeout=60,
            )
            resp.raise_for_status()
            js = resp.json()
        except Exception:
            import urllib.parse, urllib.request, json as _json

            req = urllib.request.Request(
                endpoint_url,
                data=urllib.parse.urlencode({"query": sparql}).encode("utf-8"),
                headers={"Accept": "application/sparql-results+json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as f:
                js = _json.loads(f.read().decode("utf-8", "ignore"))

        head_vars = (js.get("head") or {}).get("vars") or []
        bindings = (js.get("results") or {}).get("bindings", [])
        prefer = "x" if "x" in head_vars else None

        out = []
        for b in bindings:
            if prefer and prefer in b:
                keys = [prefer]
            else:
                keys = head_vars or list(b.keys())
            for v in keys:
                if not v:
                    continue
                cell = b.get(v)
                if not cell:
                    continue
                val = cell.get("value", "")
                if val:
                    out.append(str(val))
        seen = set()
        uniq = []
        for s in out:
            key = " ".join(str(s).lower().split())
            if key not in seen:
                seen.add(key)
                uniq.append(s)
        return uniq
    except Exception as e:
        logging.warning("CWQ gold from SPARQL failed: %s", e)
        return []


def _build_sql_linear_bundle(
    sparql: str,
    *,
    question: str = "",
    qid: str = "",
    label_resolver: Optional[Any] = None,
    property_info_resolver: Optional[Any] = None,
    property_range_resolver: Optional[Any] = None,
    backend_expr_materializer: Optional[Any] = None,
    backend_snapshot_hash: str = "",
    kg_backend: str = "freebase_sparql",
) -> Tuple[Dict[str, Any], Any]:
    """
    Compile SPARQL into linear plan structures via sql2linear_pipeline.
    Returns (bundle, pipeline_output) so caller can log extra details.
    """
    backend_norm = str(kg_backend or "").strip().lower()
    adapter_key = (
        "wikidata_sql2linear"
        if backend_norm == "wikidata_sparql"
        else "freebase_sql2linear"
    )
    kwargs: Dict[str, Any] = {
        "sparql": sparql,
        "question": question,
        "label_resolver": label_resolver,
    }
    if backend_norm == "wikidata_sparql":
        kwargs["property_info_resolver"] = property_info_resolver
    else:
        kwargs.update(
            {
                "property_range_resolver": property_range_resolver,
                "backend_expr_materializer": backend_expr_materializer,
                "backend_snapshot_hash": backend_snapshot_hash,
            }
        )
    bundle, pipeline_output = compile_plan(
        adapter_key,
        **kwargs,
    )
    return bundle.to_dict(), pipeline_output


def _apply_webqsp_topic_anchor_fallback(
    bundle: Dict[str, Any],
    qa: Dict[str, Any],
) -> Dict[str, Any]:
    """Compatibility wrapper over the profile-owned fallback."""
    if str(bundle.get("compiler_status") or "executable") not in {
        "unsupported",
        "invalid_plan",
    }:
        return bundle
    from tot.protocol.planning import PlanBundle

    known = {
        key: bundle.get(key)
        for key in PlanBundle.__dataclass_fields__
        if key in bundle and key != "extensions"
    }
    for tuple_field in (
        "linear",
        "gated_reasons",
        "plan_validation_issues",
        "constraint_records",
        "source_clause_records",
        "simplification_records",
    ):
        if tuple_field in known:
            known[tuple_field] = tuple(known[tuple_field] or ())
    extensions = {
        key: copy.deepcopy(value)
        for key, value in bundle.items()
        if key not in PlanBundle.__dataclass_fields__
    }
    known["extensions"] = extensions
    typed_bundle = PlanBundle(**known)
    profile = profile_registry.resolve("WebQSP", backend="freebase_sparql")
    return apply_profile_plan_fallback(profile, typed_bundle, qa).to_dict()


def _write_offline_oracle_annotation(
    *,
    log_dir: str,
    qid: Any,
    question: str,
    bundle: Dict[str, Any],
) -> str:
    """Persist gold plan metadata outside the runtime trace namespace."""

    annotation_dir = os.path.join(log_dir, "oracle_annotations")
    os.makedirs(annotation_dir, exist_ok=True)
    safe_qid = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(qid))[:180] or "item"
    path = os.path.join(annotation_dir, f"{safe_qid}.json")
    tmp_path = path + ".tmp"
    payload = OracleAnnotation(
        qid=str(qid),
        question=str(question or ""),
        planner_source=str(
            bundle.get("planner_source") or bundle.get("planner") or ""
        ),
        compiler_status=str(bundle.get("compiler_status") or "executable"),
        runtime_plan_status=str(
            bundle.get("runtime_plan_status")
            or bundle.get("compiler_status")
            or "executable"
        ),
        plan_linear=tuple(bundle.get("linear") or ()),
    ).to_dict()
    with open(tmp_path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)
    return path


def _inject_sql_linear_boot_log(
    *,
    agent,
    qid: str,
    question: str,
    bundle: Dict[str, Any],
    pipeline_output: Any,
) -> None:
    """Append sql2linear plan snapshot into agent.debug_log."""
    summary_lines = [
        "=== [BOOT/INJECT] Planner Snapshot (SQL2Linear) ===",
        f"[INJECT] qid={qid}",
        f"[INJECT] question={question}",
        f"[INJECT] plan_linear.len={len(bundle.get('linear') or [])}",
    ]
    reasons = bundle.get("gated_reasons") or []
    if reasons:
        summary_lines.append(f"[INJECT] gated_reasons={reasons}")
    ans_agg = bundle.get("answer_agg")
    if ans_agg:
        summary_lines.append(
            f"[INJECT] answer_agg={ans_agg} var={bundle.get('answer_agg_var')}"
        )
    for line in summary_lines:
        _dlog(agent, line)

    native_text = (getattr(pipeline_output, "L2_native_plan_text", "") or "").strip()
    if native_text:
        _dlog(agent, "[INJECT] native_plan:\n" + native_text)
    visible_text = (getattr(pipeline_output, "plan_text", "") or "").strip()
    if visible_text:
        _dlog(agent, "[INJECT] visible_plan:\n" + visible_text + ("\n" if not visible_text.endswith("\n") else ""))

# === 增量/恢复：读取已存在的 jsonl 结果 ===
def _load_existing(save_path: str) -> Tuple[set, Dict[str, Any]]:
    done_qids = set()
    records: Dict[str, Any] = {}
    try:
        if os.path.isfile(save_path):
            with jsonlines.open(save_path, "r") as r:
                for obj in r:
                    qid = obj.get("qid")
                    if qid is not None:
                        done_qids.add(qid)
                        records[qid] = obj
    except Exception as e:
        logging.warning("Resume: failed to read existing results from %s: %s", save_path, e)
    return done_qids, records

# === 增量/恢复：原子 upsert（以 qid 去重） ===
def _upsert_jsonl_atomic(save_path: str, new_obj: Dict[str, Any]) -> None:
    existing: Dict[str, Any] = {}
    try:
        if os.path.isfile(save_path):
            with jsonlines.open(save_path, "r") as r:
                for obj in r:
                    qid = obj.get("qid")
                    if qid is not None:
                        existing[qid] = obj
    except Exception as e:
        logging.warning("Upsert: failed to read existing %s: %s (will recreate)", save_path, e)
    existing[new_obj.get("qid")] = new_obj
    tmp_path = save_path + ".tmp"
    with jsonlines.open(tmp_path, "w") as w:
        for obj in existing.values():
            w.write(obj)
    os.replace(tmp_path, save_path)


def _parse_bool_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on", "y"}


def _load_qa_pairs(args) -> List[Dict[str, Any]]:
    qa_file = args.qa_file or os.path.join(args.path, "data.json")
    if not os.path.isfile(qa_file):
        raise FileNotFoundError(f"QA file not found: {qa_file}")

    def _is_graphquestions_list(obj):
        """GraphQuestions format: a JSON list of dicts with keys like qid/question/answer/sparql_query."""
        return (
            isinstance(obj, list)
            and obj
            and isinstance(obj[0], dict)
            and "qid" in obj[0]
            and "question" in obj[0]
            and ("sparql_query" in obj[0] or "s_expression" in obj[0])
            and ("answer" in obj[0] or "answers" in obj[0])
        )

    def _is_grailqa_array(obj):
        return (
            isinstance(obj, list)
            and obj
            and isinstance(obj[0], dict)
            and "qid" in obj[0]
            and "question" in obj[0]
            and isinstance(obj[0].get("graph_query"), dict)
            and "s_expression" in obj[0]
        )

    def _is_cwq_array(obj):
        return (
            isinstance(obj, list)
            and obj
            and isinstance(obj[0], dict)
            and "question" in obj[0]
            and ("ID" in obj[0] or "qid" in obj[0])
        )

    def _is_webqsp_root(obj):
        """WebQSP original format: {"Questions":[{"QuestionId","RawQuestion","Parses":[{"Sparql","Answers":...}, ...]}, ...]}"""
        if not isinstance(obj, dict):
            return False
        qs = obj.get("Questions")
        if not (isinstance(qs, list) and qs and isinstance(qs[0], dict)):
            return False
        return ("QuestionId" in qs[0]) and ("RawQuestion" in qs[0] or "ProcessedQuestion" in qs[0])

    def _is_webqsp_list(obj):
        """Some local dumps store WebQSP as a JSON list of question dicts."""
        if not (isinstance(obj, list) and obj and isinstance(obj[0], dict)):
            return False
        return ("QuestionId" in obj[0]) and ("RawQuestion" in obj[0] or "ProcessedQuestion" in obj[0])

    def _is_lcquad2_array(obj):
        return (
            isinstance(obj, list)
            and obj
            and isinstance(obj[0], dict)
            and "sparql_wikidata" in obj[0]
            and ("question" in obj[0] or "paraphrased_question" in obj[0])
            and ("uid" in obj[0] or "template_id" in obj[0])
        )

    def _is_kqapro_array(obj):
        return (
            isinstance(obj, list)
            and obj
            and isinstance(obj[0], dict)
            and "question" in obj[0]
            and isinstance(obj[0].get("program"), list)
            and "answer" in obj[0]
        )

    def _is_qald_array(obj):
        return (
            isinstance(obj, list)
            and obj
            and isinstance(obj[0], dict)
            and "qid" in obj[0]
            and "question" in obj[0]
            and "sparql" in obj[0]
            and ("answer_ids" in obj[0] or "answers" in obj[0])
        )

    def _normalize_answers(ans):
        if not ans:
            return []
        if isinstance(ans, list):
            if ans and isinstance(ans[0], dict):
                out = []
                seen = set()
                for a in ans:
                    if not isinstance(a, dict):
                        v = str(a).strip()
                    else:
                        # GrailQA contains entity_name="null" for some valid
                        # answer MIDs. Skip placeholder labels and retain the
                        # identifier instead of evaluating against "null".
                        v = ""
                        for field in ("answer", "value", "text", "EntityName", "entity_name"):
                            candidate = str(a.get(field) or "").strip()
                            if candidate and candidate.lower() not in {"null", "none", "n/a", "nan"}:
                                v = candidate
                                break
                        if not v:
                            for field in ("AnswerArgument", "answer_argument"):
                                candidate = str(a.get(field) or "").strip()
                                if candidate:
                                    v = candidate
                                    break
                    if not v:
                        continue
                    key = " ".join(v.lower().split())
                    if key in seen:
                        continue
                    seen.add(key)
                    out.append(v)
                return out
            return [str(x).strip() for x in ans if str(x).strip()]
        return [str(ans).strip()]

    def _preprocess_graphquestions_sparql(sparql: str) -> str:
        """
        GraphQuestions SPARQL often uses:
          - PREFIX : <http://rdf.freebase.com/ns/>
          - VALUES ?xN { :m.xxx } anchors

        Our sql2linear pipeline recognizes ns:m.xxx constants better than VALUES-bound vars.
        So we:
          1) Rewrite ':' FB namespace prefix to 'ns:' (only when preceded by whitespace)
          2) Inline single-MID VALUES bindings by substituting the var with ns:m.xxx and removing the VALUES line
        """
        if not sparql:
            return ""
        s = str(sparql)
        # Normalize Freebase namespace prefix name.
        s = re.sub(
            r"PREFIX\s+:\s*<http://rdf\.freebase\.com/ns/>",
            "PREFIX ns: <http://rdf.freebase.com/ns/>",
            s,
            flags=re.I,
        )
        # Replace occurrences like " :m.abc" / " :type.object.type" with " ns:m.abc" / " ns:type.object.type".
        s = re.sub(r"(\s):([A-Za-z0-9_.\\-]+)", r"\\1ns:\\2", s)

        # Extract single-MID VALUES bindings.
        vals: Dict[str, str] = {}
        for m in re.finditer(
            r"VALUES\s+(\?\w+)\s*\{\s*ns:(m\.[0-9A-Za-z_\\-]+)\s*\}",
            s,
            flags=re.I,
        ):
            vals[m.group(1)] = f"ns:{m.group(2)}"

        if not vals:
            return s

        # Drop VALUES lines (they are now inlined as constants).
        s = re.sub(
            r"^\s*VALUES\s+\?\w+\s*\{\s*ns:m\.[0-9A-Za-z_\\-]+\s*\}\s*$",
            "",
            s,
            flags=re.I | re.M,
        )
        # Substitute vars with constants (token-aware).
        for var, const in vals.items():
            s = re.sub(
                rf"(?<![A-Za-z0-9_]){re.escape(var)}(?![A-Za-z0-9_])",
                const,
                s,
            )
        return s

    qa_pairs: List[Dict[str, Any]] = []
    try:
        with open(qa_file, "r", encoding="utf-8") as f:
            raw = json.load(f)
            if _is_kqapro_array(raw):
                split_hint = os.path.splitext(os.path.basename(qa_file))[0]
                for i, o in enumerate(raw):
                    if not isinstance(o, dict):
                        continue
                    qa_pairs.append(
                        {
                            "qid": o.get("qid") or f"kqapro_{split_hint}_{i}",
                            "question": str(o.get("question") or "").strip(),
                            "answer": _normalize_answers(o.get("answer")),
                            "program": o.get("program") or [],
                            "sparql": o.get("sparql") or "",
                            "choices": o.get("choices") or [],
                        }
                    )
            elif _is_qald_array(raw):
                for i, o in enumerate(raw):
                    if not isinstance(o, dict):
                        continue
                    qa_pairs.append(
                        {
                            "qid": o.get("qid") or f"qald_{i}",
                            "question": str(o.get("question") or "").strip(),
                            "answer": _normalize_answers(o.get("answer_ids") or o.get("answers")),
                            "sparql": o.get("sparql") or "",
                            "answers": o.get("answers") or [],
                            "answer_payload": o.get("answer_payload") or [],
                        }
                    )
            elif _is_grailqa_array(raw):
                for i, o in enumerate(raw):
                    if not isinstance(o, dict):
                        continue
                    qid = o.get("qid") or o.get("ID") or f"grailqa_{i}"
                    question = (o.get("question") or "").strip()
                    ans_raw = o.get("answer") or o.get("answers")
                    sparql_raw = o.get("sparql_query") or o.get("sparql") or o.get("SPARQL") or ""
                    qa_pairs.append(
                        {
                            "qid": qid,
                            "question": question,
                            "answer": _normalize_answers(ans_raw),
                            # Preserve the official typed answer arguments for
                            # offline denotation/parity audits.  The runtime
                            # prompt continues to receive only the normalized
                            # answer list through the existing evaluator path.
                            "answer_payload": ans_raw,
                            "sparql": _preprocess_graphquestions_sparql(sparql_raw),
                            "graph_query": o.get("graph_query"),
                            "s_expression": o.get("s_expression") or "",
                            "function": o.get("function"),
                            "domains": o.get("domains"),
                            "level": o.get("level"),
                            "num_node": o.get("num_node"),
                            "num_edge": o.get("num_edge"),
                        }
                    )
            elif _is_graphquestions_list(raw):
                for i, o in enumerate(raw):
                    if not isinstance(o, dict):
                        continue
                    qid = o.get("qid") or o.get("ID") or f"graphquestions_{i}"
                    question = (o.get("question") or "").strip()
                    ans_raw = o.get("answer") or o.get("answers")
                    sparql_raw = o.get("sparql_query") or o.get("sparql") or o.get("SPARQL") or ""
                    qa_pairs.append(
                        {
                            "qid": qid,
                            "question": question,
                            "answer": _normalize_answers(ans_raw),
                            "sparql": _preprocess_graphquestions_sparql(sparql_raw),
                        }
                    )
            elif _is_cwq_array(raw):
                for i, o in enumerate(raw):
                    qid = o.get("ID") or o.get("qid") or f"cwq_{i}"
                    question = (o.get("question") or "").strip()
                    ans_raw = o.get("answers")
                    if (
                        (not ans_raw)
                        and args.cwq_eval_from_sparql
                        and o.get("sparql")
                        and args.kg_backend == "freebase_sparql"
                    ):
                        if not args.freebase_sparql_url:
                            logging.warning(
                                "No --freebase_sparql_url; skip SPARQL gold for qid=%s",
                                qid,
                            )
                            ans_raw = []
                        else:
                            ans_raw = _exec_cwq_sparql_for_gold(
                                o["sparql"], args.freebase_sparql_url
                            )
                    qa_pairs.append(
                        {
                            "qid": qid,
                            "question": question,
                            "answer": _normalize_answers(ans_raw),
                            "sparql": o.get("sparql"),
                        }
                    )
            elif _is_webqsp_root(raw):
                for i, q in enumerate(raw.get("Questions") or []):
                    if not isinstance(q, dict):
                        continue
                    qid = q.get("QuestionId") or q.get("qid") or f"webqsp_{i}"
                    question = (q.get("RawQuestion") or q.get("ProcessedQuestion") or "").strip()
                    parses = q.get("Parses") or []
                    parse_fields = _webqsp_parse_fields(parses)
                    ans_raw = []
                    for p in parses:
                        if isinstance(p, dict):
                            ans_raw.extend(p.get("Answers") or [])
                    qa_pairs.append(
                        {
                            "qid": qid,
                            "question": question,
                            "answer": _normalize_answers(ans_raw),
                            **parse_fields,
                        }
                    )
            elif _is_webqsp_list(raw):
                for i, q in enumerate(raw):
                    if not isinstance(q, dict):
                        continue
                    qid = q.get("QuestionId") or q.get("qid") or f"webqsp_{i}"
                    question = (q.get("RawQuestion") or q.get("ProcessedQuestion") or "").strip()
                    parses = q.get("Parses") or []
                    parse_fields = _webqsp_parse_fields(parses)
                    ans_raw = []
                    for p in parses:
                        if isinstance(p, dict):
                            ans_raw.extend(p.get("Answers") or [])
                    qa_pairs.append(
                        {
                            "qid": qid,
                            "question": question,
                            "answer": _normalize_answers(ans_raw),
                            **parse_fields,
                        }
                    )
            elif _is_lcquad2_array(raw):
                for i, q in enumerate(raw):
                    if not isinstance(q, dict):
                        continue
                    qid = q.get("uid") or q.get("qid") or f"lcquad2_{i}"
                    question = (q.get("question") or q.get("paraphrased_question") or q.get("NNQT_question") or "").strip()
                    ans_raw = q.get("answer") or q.get("answers") or []
                    qa_pairs.append(
                        {
                            "qid": qid,
                            "question": question,
                            "answer": _normalize_answers(ans_raw),
                            "sparql": q.get("sparql_wikidata") or q.get("sparql") or "",
                            "sparql_dbpedia18": q.get("sparql_dbpedia18") or "",
                            "template_id": q.get("template_id"),
                            "subgraph": q.get("subgraph"),
                        }
                    )
            else:
                with jsonlines.open(qa_file, "r") as r:
                    for obj in r:
                        qa_pairs.append(obj)
    except json.JSONDecodeError:
        with jsonlines.open(qa_file, "r") as r:
            for obj in r:
                qa_pairs.append(obj)
    # 可选：固定种子随机抽样，便于快速子集评估
    sample_size = getattr(args, "sample_size", None)
    if sample_size and sample_size > 0 and len(qa_pairs) > sample_size:
        total = len(qa_pairs)
        seed = getattr(args, "sample_seed", 42)
        rng = random.Random(seed)
        qa_pairs = rng.sample(qa_pairs, sample_size)
        logging.info("Sampled %d QA pairs (seed=%s) from total %d", sample_size, seed, total)
    return qa_pairs


def _split_qa_pairs(qa_pairs: List[Dict[str, Any]], total_shards: int) -> List[List[Dict[str, Any]]]:
    if total_shards <= 1:
        return [qa_pairs]
    shards: List[List[Dict[str, Any]]] = []
    n = len(qa_pairs)
    base = n // total_shards
    remainder = n % total_shards
    start = 0
    for shard_id in range(total_shards):
        extra = 1 if shard_id < remainder else 0
        end = start + base + extra
        shards.append(qa_pairs[start:end])
        start = end
    return shards


def _parallel_gpu_groups(value: Optional[str], total: int, visible_devices: Optional[str]) -> Optional[List[str]]:
    """Pin explicit, disjoint GPU groups before workers initialize CUDA.

    Selectors use the same device identifiers as CUDA_VISIBLE_DEVICES, not
    positions within that list. Omission preserves the existing environment.
    """
    if value is None:
        return None
    groups = [group.split(",") for group in value.split(";")]
    if total < 2 or len(groups) != total:
        raise ValueError("--parallel-gpu-groups requires one group per parallel worker (at least two)")
    allowed = None if visible_devices is None else {item.strip() for item in visible_devices.split(",")}
    seen = set()
    result = []
    for group in groups:
        devices = [item.strip() for item in group]
        for device in devices:
            if not re.fullmatch(r"(?:0|[1-9][0-9]*|GPU-[A-Za-z0-9-]+|MIG-[A-Za-z0-9/-]+)", device):
                raise ValueError(f"invalid GPU selector in --parallel-gpu-groups: {device!r}")
            if device in seen:
                raise ValueError(f"overlapping GPU selector in --parallel-gpu-groups: {device}")
            if allowed is not None and device not in allowed:
                raise ValueError(f"GPU selector {device} is outside CUDA_VISIBLE_DEVICES")
            seen.add(device)
        result.append(",".join(devices))
    return result


def _derive_worker_paths(base_save_file: str, shard_id: int, total_shards: int) -> Tuple[str, str]:
    base_dir = os.path.dirname(base_save_file) or "."
    if total_shards <= 1:
        return base_save_file, os.path.join(base_dir, "logs")

    base_name = os.path.basename(base_save_file)
    root, ext = os.path.splitext(base_name)
    if not ext:
        ext = ".jsonl"
    save_file = os.path.join(base_dir, f"{root}.shard{shard_id}{ext}")
    log_dir = os.path.join(base_dir, f"logs_shard_{shard_id}")
    return save_file, log_dir


def _merge_shard_outputs(base_save_file: str, shard_files: List[str]) -> None:
    merged: Dict[str, Dict[str, Any]] = {}
    for path in shard_files:
        if not os.path.isfile(path):
            continue
        try:
            with jsonlines.open(path, "r") as reader:
                for obj in reader:
                    qid = obj.get("qid")
                    if qid is not None:
                        merged[qid] = obj
        except Exception as exc:
            logging.warning("Skip merging shard %s due to error: %s", path, exc)
    if not merged:
        logging.info("No shard outputs merged; result file unchanged.")
        return
    tmp_path = base_save_file + ".merged"
    with jsonlines.open(tmp_path, "w") as writer:
        for obj in merged.values():
            writer.write(obj)
    os.replace(tmp_path, base_save_file)


def _maybe_download_cwq_files(args) -> None:
    dataset = (args.dataset or "").strip().upper()
    if dataset != "CWQ":
        return
    if args.kg_backend != "freebase_sparql":
        return
    if getattr(args, "skip_cwq_download", False):
        return
    target_dir = args.path
    if not target_dir:
        return
    os.makedirs(target_dir, exist_ok=True)
    repo = args.cwq_data_repo
    if not repo:
        return
    filenames = [
        "ComplexWebQuestions_train.json",
        "ComplexWebQuestions_dev.json",
        "ComplexWebQuestions_test.json",
    ]
    missing = [
        fname for fname in filenames if not os.path.isfile(os.path.join(target_dir, fname))
    ]
    if not missing:
        return
    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:  # pragma: no cover - optional dep
        logging.warning("CWQ auto-download skipped (huggingface_hub missing): %s", exc)
        return
    token = (
        args.cwq_data_token
        or os.getenv("TOT_CWQ_DATA_TOKEN")
        or os.getenv("HF_TOKEN")
        or os.getenv("HUGGINGFACE_TOKEN")
        or os.getenv("HUGGINGFACEHUB_API_TOKEN")
    )
    for fname in missing:
        try:
            hf_hub_download(
                repo_id=repo,
                filename=fname,
                repo_type="dataset",
                local_dir=target_dir,
                local_dir_use_symlinks=False,
                token=token,
            )
            logging.info("[CWQ] Downloaded %s from %s", fname, repo)
        except Exception as exc:
            logging.warning("[CWQ] Failed to download %s from %s: %s", fname, repo, exc)


def main():
    ap = argparse.ArgumentParser("Run the ActView graph agent")
    ap.add_argument("--dataset", "--data", dest="dataset", default="biomedical",
                    help="数据集名（对应 tot/data/<dataset>）")
    ap.add_argument("--path", default=None,
                    help="数据集目录（含 graph.json 与 data.json）; 默认 tot/data/<dataset>")
    ap.add_argument("--qa_file", default=None,
                    help="QA 文件路径。支持 jsonlines(一行一个对象) 或 CWQ 的 JSON 数组。")
    ap.add_argument("--sample_size", type=int, default=None,
                    help="可选：固定种子随机抽样 N 条 QA 运行（默认全量）")
    ap.add_argument("--sample_seed", type=int, default=42,
                    help="随机抽样的种子（配合 --sample_size）")
    ap.add_argument("--cwq_eval_from_sparql", action="store_true",
                    help="当样本没有 answers 字段时，用样本的 sparql 到 Freebase 端点查询得到 gold。")
    ap.add_argument("--cwq-data-repo",
                    default=os.getenv("TOT_CWQ_DATA_REPO"),
                    help="CWQ 数据（train/dev/test）所在的 HuggingFace dataset repo，仅在指定后下载。")
    ap.add_argument("--cwq-data-token",
                    default=os.getenv("TOT_CWQ_DATA_TOKEN"),
                    help="可选：下载 CWQ 数据时使用的 HuggingFace token。")
    ap.add_argument("--skip-cwq-download", action="store_true",
                    help="禁用 CWQ 数据文件的自动下载。")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--openai_api_key", help="OpenAI API Key")
    group.add_argument("--model_path",    help="本地 HF 模型路径")

    ap.add_argument("--llm_backend", choices=["openai","hf_local","hf_chat","sglang"], default="openai")
    ap.add_argument("--sglang-url", default=None,
                    help="Opt-in SGLang service root, e.g. http://127.0.0.1:30000; requires --llm_backend sglang")
    ap.add_argument("--sglang-lora", default=None,
                    help="Adapter name already loaded by the SGLang server (native lora_path)")
    ap.add_argument("--sglang-timeout", type=float, default=300.0,
                    help="SGLang request timeout in seconds (default 300)")
    ap.add_argument("--llm_version", default="gpt-3.5-turbo")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_steps", type=int, default=10)
    ap.add_argument("--repeated-error-stop-n", type=int, default=0,
                    help="Stop a rollout after N consecutive errors with the same action family, source scope and exact error code; 0 disables. Full traces are retained by the usual policy.")
    ap.add_argument("--reason-max", type=int, default=50)
    ap.add_argument("--json-max", type=int, default=70)
    # 修复 action 写法，允许通过环境变量控制默认值
    ap.add_argument("--zero_shot", action="store_true",
                    default=(os.getenv("TOT_ZERO_SHOT", "0") == "1"))
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--save_file", required=True)
    ap.add_argument(
        "--trace-retention-policy",
        choices=TRACE_RETENTION_POLICIES,
        default=None,
        help=(
            "Full-trace retention policy. CLI overrides TOT_TRACE_RETENTION_POLICY; "
            "default is failures. Every question still gets a compact manifest."
        ),
    )
    ap.add_argument(
        "--trace-success-sample-rate",
        type=float,
        default=None,
        help=(
            "Deterministic [0,1] full-trace sample rate for successful questions. "
            "CLI overrides TOT_TRACE_SUCCESS_SAMPLE_RATE; default 0."
        ),
    )
    ap.add_argument(
        "--trace-compression",
        choices=["gzip", "none"],
        default=None,
        help=(
            "Full-trace compression. CLI overrides TOT_TRACE_COMPRESSION; "
            "new runs default to gzip."
        ),
    )
    ap.add_argument(
        "--trace-drop-proxy-successes",
        action="store_true",
        default=None,
        help=(
            "Discard full traces for runtime-proxy successes before an official "
            "strict evaluator attests them. Off by default (fail-closed)."
        ),
    )

    ap.add_argument("--kg_backend", default="json", choices=["json", "freebase_sparql", "wikidata_sparql", "kqapro"],
                    help="知识库后端：json(默认), freebase_sparql, wikidata_sparql, kqapro")
    ap.add_argument("--schema_mode", default=None, choices=["strict", "light"],
                    help="覆盖默认校验模式：json=strict, freebase_sparql=light")
    ap.add_argument("--freebase_sparql_url", default=None,
                    help="Freebase SPARQL HTTP 端点（可选，ODBC 失败时兜底）")
    ap.add_argument("--freebase_odbc_dsn", default=None,
                    help="可选：ODBC DSN 名称；缺省使用 Virtuoso 驱动直连")
    ap.add_argument("--freebase_odbc_host", default=None,
                    help="ODBC 直连主机，默认 localhost")
    ap.add_argument("--freebase_odbc_port", default=None,
                    help="ODBC 直连端口，默认 1111")
    ap.add_argument("--freebase_alias", default=None,
                    help="可选：名称→MID 别名表，制表符分隔")
    ap.add_argument("--wikidata_sparql_url", default=os.getenv("WIKIDATA_SPARQL_URL"),
                    help="Wikidata SPARQL HTTP endpoint, default https://query.wikidata.org/sparql")
    ap.add_argument("--wikidata_cache_dir", default=os.getenv("WIKIDATA_CACHE_DIR"),
                    help="Wikidata SPARQL/property cache directory")
    ap.add_argument("--kqapro_kb_path", default=os.getenv("KQAPRO_KB_PATH"),
                    help="KQA Pro frozen kb.json; defaults to <path>/kb.json")

    # === 只读索引 ===
    ap.add_argument("--index_dir", "--index-dir", required=False,
                    help="retrieve_tree: entity retrieval artifact directory; legacy JSON: flatip.index and meta.pkl")
    ap.add_argument("--index_metric", choices=["ip","cosine"], default="ip",
                    help="与你合并索引时一致：ip(默认) 或 cosine")
    ap.add_argument("--embed_model_name", default="sentence-transformers/all-mpnet-base-v2",
                    help="查询向量模型")
    ap.add_argument("--faiss_gpu", action="store_true",
                    help="将索引拷到 GPU（可选）")
    relation_filter_group = ap.add_mutually_exclusive_group()
    relation_filter_group.add_argument(
        "--relation-filter",
        dest="relation_filter_mode",
        choices=["off", "on", "inherit"],
        default="off",
        help=(
            "RelationFilter mode. Defaults to off, so an ambient "
            "TOT_ENABLE_REL_FILTER does not alter inference. Use inherit only "
            "to reproduce legacy environment-controlled runs."
        ),
    )
    relation_filter_group.add_argument(
        "--enable-relation-filter",
        dest="relation_filter_mode",
        action="store_const",
        const="on",
        help="Legacy alias for --relation-filter on.",
    )
    ap.add_argument("--relation-embed-repo", default=None,
                    dest="relation_embedding_repo",
                    help="关系向量所在的 HuggingFace 数据集仓库")
    ap.add_argument("--relation-embed-filename", default=None,
                    dest="relation_embedding_filename",
                    help="关系向量 NPZ 文件在仓库内的路径")
    ap.add_argument("--relation-embed-meta", default=None,
                    dest="relation_embedding_meta_filename",
                    help="可选：关系向量元数据 JSON 在仓库内的路径")
    ap.add_argument("--relation-embed-local-dir", default=None,
                    dest="relation_embedding_local_dir",
                    help="把关系向量下载/查找在该本地目录下（默认数据集目录）")
    ap.add_argument("--relation-embed-local-path", default=None,
                    dest="relation_embedding_local_path",
                    help="关系向量 NPZ 的本地完整路径（优先级最高）")
    ap.add_argument("--relation-embed-meta-local", default=None,
                    dest="relation_embedding_meta_local",
                    help="关系向量元数据 JSON 的本地完整路径")
    ap.add_argument("--relation-embed-token", default=None,
                    dest="relation_embedding_token",
                    help="可选：覆盖用于下载关系向量的 HF token（默认读环境变量）")
    ap.add_argument("--disable-relation-grouping", action="store_true",
                    help="关闭 relation 分组展示（默认开启）")
    ap.add_argument("--relation-grouping-threshold", type=int, default=20,
                    help="relation 数量超过该阈值时启用分组展示（默认 20）")
    ap.add_argument("--relation-grouping-two-level-threshold", type=int, default=50,
                    help="relation 数量超过该阈值时启用两层分组（默认 50）")
    ap.add_argument(
        "--disable-relation-expand-transaction-compress",
        action="store_true",
        help="关闭 relation expand 事务化压缩（默认开启：成功 Hop 后可折叠已消费 Expand 历史）",
    )

    # 规划器额外参数（保留）
    ap.add_argument("--no_fallback_resolve", action="store_true")
    ap.add_argument(
        "--oracle-plan-runtime",
        action="store_true",
        default=None,
        help=(
            "OFFLINE ONLY: allow gold-plan attestation/state binding. Normal "
            "inference leaves this unset even when TOT_STRICT_PLAN=1."
        ),
    )
    ap.add_argument("--eval_mode", default="exact", choices=["exact","gpt4"])
    ap.add_argument(
        "--eval_backend",
        default=os.getenv("TOT_EVAL_BACKEND", "openai"),
        choices=["openai", "local"],
        help="Semantic judge backend when --eval_mode gpt4: openai uses gpt4_eval; local reuses the inference LLM.",
    )
    ap.add_argument(
        "--eval_max_new_tokens",
        type=int,
        default=int(os.getenv("TOT_EVAL_MAX_NEW_TOKENS", "64")),
        help="Max new tokens for local semantic judge.",
    )
    ap.add_argument("--stage_budget", type=int, default=6)
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--max_combo", type=int, default=2048)
    ap.add_argument("--max_hops", type=int, default=8)
    ap.add_argument(
        "--planner",
        choices=["auto", "strong", "linear-cwq"],
        default="auto",
        help="auto: freebase+sparql 时使用轻量线性规划，否则退回强规划",
    )
    # 新增：推理时动态加载 LoRA
    ap.add_argument("--lora_dir", default=None,
                    help="LoRA 适配器目录或 HF Repo ID（仅 hf_local 时可选）")
    ap.add_argument("--peft_subfolder", default=None,
                    help="当 lora_dir 为 HF 仓库时的子目录，如 step_000030_upload")
    ap.add_argument("--peft_revision", default=None,
                    help="当 lora_dir 为 HF 仓库时的 revision（tag/branch/commit）")
    ap.add_argument("--lora_step", type=int, default=None,
                    help="语法糖：如 30 将映射为 step_000030_upload（除非显式指定 --peft_subfolder）")
    ap.add_argument("--merge_lora", action="store_true",
                    help="将 LoRA 合并进基座（仅在未 --load_in_4bit 时生效）")
    ap.add_argument("--save_merged_to", default=None,
                    help="把合并后的整模保存到该目录（可配 --exit_after_merge）")
    ap.add_argument("--exit_after_merge", action="store_true",
                    help="保存合并整模后直接退出")
    ap.add_argument("--parallel-workers", type=int, default=1,
                    help="并行 worker 数，>1 时主进程按份切数据并多进程执行")
    ap.add_argument("--parallel-gpu-groups", default=None,
                    help="每个自动 worker 的 CUDA_VISIBLE_DEVICES，分号分组；如 '0;1;2;3' 或 '0,1;2,3'。编号沿用父进程可见设备标识。")
    ap.add_argument("--parallel-index", type=int, default=None,
                    help="手动指定当前分片索引（配合 --parallel-total 使用）")
    ap.add_argument("--parallel-total", type=int, default=None,
                    help="总分片数（配合 --parallel-index 使用，手动并行时可无需 --parallel-workers）")

    ap.add_argument("--model-data-manifest", default=None,
                    help="Training data_manifest.json for the selected model/adapter (also binds a SGLang adapter alias)")
    ap.add_argument("--allow-starting-policy-migration", action="store_true",
                    help="Record an explicit cross-policy model evaluation; default rejects a mismatched training policy")
    args = ap.parse_args()
    if args.llm_backend == "sglang":
        if not args.model_path or not args.sglang_url:
            ap.error("SGLang requires --model_path for matching tokenizer/config and --sglang-url")
        if not 0 < args.sglang_timeout < float("inf"):
            ap.error("--sglang-timeout must be finite and positive")
        if (args.lora_dir or args.peft_subfolder or args.peft_revision or args.lora_step is not None
                or args.merge_lora or args.save_merged_to or args.exit_after_merge or args.load_in_4bit):
            ap.error("SGLang loads weights/quantization/LoRA on the server; use --sglang-lora "
                     "instead of local loading/merging options")
        if args.parallel_gpu_groups is not None:
            ap.error("SGLang GPU assignment belongs to the server; clients may use --parallel-workers")
    elif args.sglang_url is not None or args.sglang_lora is not None:
        ap.error("--sglang-url and --sglang-lora require --llm_backend sglang")
    if args.parallel_gpu_groups is not None and args.parallel_index is not None:
        ap.error("--parallel-gpu-groups belongs to the automatic parent; use CUDA_VISIBLE_DEVICES for a manual shard")
    try:
        gpu_groups = _parallel_gpu_groups(args.parallel_gpu_groups, args.parallel_workers,
                                          os.environ.get("CUDA_VISIBLE_DEVICES"))
    except ValueError as exc:
        ap.error(str(exc))
    if (
        args.trace_success_sample_rate is not None
        and not 0.0 <= args.trace_success_sample_rate <= 1.0
    ):
        ap.error("--trace-success-sample-rate must be between 0 and 1")
    trace_retention_config = configure_trace_retention(
        policy=args.trace_retention_policy,
        success_sample_rate=args.trace_success_sample_rate,
        compression=args.trace_compression,
        drop_proxy_successes=args.trace_drop_proxy_successes,
    )
    args.trace_retention_policy = trace_retention_config["policy"]
    args.trace_success_sample_rate = trace_retention_config[
        "success_sample_rate"
    ]
    args.trace_compression = trace_retention_config["compression"]
    args.trace_drop_proxy_successes = trace_retention_config[
        "drop_proxy_successes"
    ]
    if args.merge_lora and not args.lora_dir:
        logging.warning("--merge_lora 已指定，但未提供 --lora_dir；将忽略合并。")

    def _strip_parallel_tokens(tokens: List[str]) -> List[str]:
        result: List[str] = []
        skip_next = False
        for tok in tokens:
            if skip_next:
                skip_next = False
                continue
            if tok in {"--parallel-workers", "--parallel-index", "--parallel-total", "--parallel-gpu-groups"}:
                skip_next = True
                continue
            if tok.startswith("--parallel-workers=") or tok.startswith(
                "--parallel-index="
            ) or tok.startswith("--parallel-total=") or tok.startswith("--parallel-gpu-groups="):
                continue
            result.append(tok)
        return result

    if args.parallel_index is None and args.parallel_workers > 1:
        total = args.parallel_workers
        filtered_args = _strip_parallel_tokens(sys.argv[1:])
        processes = []
        shard_files = []
        logging.info(
            "Spawning %d workers for parallel execution (base save_file=%s)",
            total,
            args.save_file,
        )
        for shard_id in range(total):
            shard_cmd = (
                [sys.executable, "-m", "tot.run"]
                + filtered_args
                + [
                    f"--parallel-index={shard_id}",
                    f"--parallel-total={total}",
                ]
            )
            env = os.environ.copy()
            env["TOT_PARALLEL_SHARD"] = str(shard_id)
            if gpu_groups is not None:
                env["CUDA_VISIBLE_DEVICES"] = gpu_groups[shard_id]
                logging.info("Shard %d CUDA_VISIBLE_DEVICES=%s", shard_id, gpu_groups[shard_id])
            proc = subprocess.Popen(shard_cmd, env=env)
            processes.append((proc, shard_id))
            shard_files.append(
                _derive_worker_paths(args.save_file, shard_id, total)[0]
            )
        exit_code = 0
        try:
            for proc, shard_id in processes:
                ret = proc.wait()
                if ret != 0:
                    logging.error("Shard %d exited with status %d", shard_id, ret)
                    exit_code = ret
        except KeyboardInterrupt:
            logging.warning("Received KeyboardInterrupt. Terminating workers...")
            for proc, _ in processes:
                proc.terminate()
            for proc, shard_id in processes:
                proc.wait()
            raise
        if exit_code != 0:
            sys.exit(exit_code)
        _merge_shard_outputs(args.save_file, shard_files)
        base_output_dir = os.path.dirname(args.save_file) or "."
        merged_log_dir = os.path.join(base_output_dir, "logs")
        merged_manifest_path = os.path.join(
            merged_log_dir, "trace_retention_manifest.jsonl"
        )
        shard_manifest_paths = [
            os.path.join(
                _derive_worker_paths(args.save_file, shard_id, total)[1],
                "trace_retention_manifest.jsonl",
            )
            for shard_id in range(total)
        ]
        merged_retention_records = merge_trace_retention_manifests(
            merged_manifest_path,
            shard_manifest_paths,
        )
        merged_retention_counts = summarize_trace_retention_manifest(
            merged_manifest_path
        )
        write_trace_retention_run_summary(
            os.path.join(merged_log_dir, "trace_retention_summary.json"),
            config=trace_retention_config,
            counts=merged_retention_counts,
            manifest_path=merged_manifest_path,
        )
        logging.info(
            "All shards completed; merged outputs into %s and %d retention records into %s",
            args.save_file,
            merged_retention_records,
            merged_manifest_path,
        )
        return

    # ===== TIMER: 启动计时 =====
    t0 = time.time()
    logging.info("TIMER start")

    # 数据根
    if args.path is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        args.path = os.path.join(base_dir, "data", args.dataset)

    _maybe_download_cwq_files(args)

    # LLM
    from tot.runtime_starting_points import resolve_starting_point_policy, check_model_starting_policy
    starting_policy = resolve_starting_point_policy()
    model_artifact = (args.sglang_lora if args.llm_backend == "sglang" and args.sglang_lora
                      else args.lora_dir or args.model_path)
    manifest_subfolder = args.peft_subfolder or (f"step_{args.lora_step:06d}_upload" if args.lora_step is not None else None)
    args.model_starting_point_check = check_model_starting_policy(
        model_artifact, starting_policy.name, manifest_path=args.model_data_manifest,
        subfolder=manifest_subfolder if args.lora_dir else None,
        revision=args.peft_revision if args.lora_dir else None,
        allow_migration=args.allow_starting_policy_migration)
    logger.info("Model starting-point contract: %s", args.model_starting_point_check)
    from tot.llm_factory import get_llm
    if args.llm_backend == "openai":
        os.environ["OPENAI_API_KEY"] = args.openai_api_key
        llm = get_llm("openai", api_key=args.openai_api_key, model=args.llm_version)
    elif args.llm_backend == "sglang":
        llm = get_llm("sglang", model_path=args.model_path, server_url=args.sglang_url,
                      lora_path=args.sglang_lora, timeout=args.sglang_timeout)
    elif args.llm_backend == "hf_local":
        subfolder = args.peft_subfolder
        if subfolder is None and args.lora_step is not None:
            subfolder = f"step_{args.lora_step:06d}_upload"
        llm = get_llm(
            "hf_local",
            model_path=args.model_path,
            load_in_4bit=args.load_in_4bit,
            lora_dir=args.lora_dir,
            peft_subfolder=subfolder,
            peft_revision=args.peft_revision,
            merge_lora=args.merge_lora,
            save_merged_to=args.save_merged_to,
        )
    else:
        subfolder = args.peft_subfolder
        if subfolder is None and args.lora_step is not None:
            subfolder = f"step_{args.lora_step:06d}_upload"
        llm = get_llm(
            "hf_chat",
            model_path=args.model_path,
            load_in_4bit=args.load_in_4bit,
            lora_dir=args.lora_dir,
            peft_subfolder=subfolder,
            peft_revision=args.peft_revision,
            merge_lora=args.merge_lora,
            save_merged_to=args.save_merged_to,
        )
        if args.merge_lora and args.load_in_4bit:
            raise ValueError("--merge_lora 不能与 --load_in_4bit 同时使用（4bit 无法合并）。")

    if args.save_merged_to and args.model_starting_point_check.get("manifest"):
        import shutil
        from pathlib import Path
        source_manifest = Path(args.model_starting_point_check["manifest"])
        target_manifest = Path(args.save_merged_to) / "data_manifest.json"
        if target_manifest.parent.is_dir() and source_manifest.resolve() != target_manifest.resolve():
            shutil.copyfile(source_manifest, target_manifest)
    if args.exit_after_merge and args.save_merged_to:
        logging.info("Merged model saved to %s; exit as requested.", args.save_merged_to)
        return

    # 数据文件
    graph_file = os.path.join(args.path, "graph.json")

    # 选择并读取 QA 文件
    qa_pairs = _load_qa_pairs(args)
    worker_log_dir = None
    if args.parallel_index is not None:
        if args.parallel_total is None or args.parallel_total <= 0:
            raise ValueError("--parallel-total must be provided when using --parallel-index")
        total = args.parallel_total
        if not (0 <= args.parallel_index < total):
            raise ValueError(
                f"--parallel-index must be in [0, {total}); got {args.parallel_index}"
            )
        splits = _split_qa_pairs(qa_pairs, total)
        qa_pairs = splits[args.parallel_index]
        original_save = args.save_file
        args.save_file, worker_log_dir = _derive_worker_paths(
            original_save, args.parallel_index, total
        )
        logging.info(
            "Shard %d/%d assigned %d samples. Output -> %s",
            args.parallel_index,
            total,
            len(qa_pairs),
            args.save_file,
        )

    graph = None

    if (not starting_policy.query_retrieval
            and args.kg_backend not in {"freebase_sparql", "wikidata_sparql", "kqapro"}):
        assert os.path.isfile(graph_file), f"缺少 {graph_file}"
        with open(graph_file, "r", encoding="utf-8") as f:
            graph = json.load(f)
    if args.test:
        qa_pairs = qa_pairs[:1]
        args.max_steps = min(args.max_steps, 2)
        logger.info("Test mode: only 1 sample, max_steps=%d", args.max_steps)

    # 输出目录
    out_dir = os.path.dirname(args.save_file) or "."
    os.makedirs(out_dir, exist_ok=True)
    log_dir = worker_log_dir or os.path.join(out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    trace_retention_manifest_path = os.path.join(
        log_dir, "trace_retention_manifest.jsonl"
    )
    trace_retention_summary_path = os.path.join(
        log_dir, "trace_retention_summary.json"
    )

    # （可选）把日志落盘
    agent_log_name = (
        "agent.log"
        if args.parallel_index is None or not args.parallel_total
        else f"agent_shard_{args.parallel_index}.log"
    )
    fh = logging.FileHandler(os.path.join(out_dir, agent_log_name))
    file_log_level_name = str(
        os.getenv("TOT_FILE_LOG_LEVEL", _LOG_LEVEL_NAME) or _LOG_LEVEL_NAME
    ).upper()
    fh.setLevel(getattr(logging, file_log_level_name, logging.DEBUG))
    fh.setFormatter(logging.Formatter("%(asctime)s [%(name)s] %(levelname)s: %(message)s"))
    logging.getLogger().addHandler(fh)

    # Prompt
    prompt_tmpl = graph_agent_prompt_zeroshot if args.zero_shot else graph_agent_prompt

    # Agent
    agent = GraphAgent(llm, args, prompt_tmpl)
    agent._log_dir = log_dir

    # === 注入“只读索引”检索器 ===
    if args.kg_backend not in {"freebase_sparql", "wikidata_sparql", "kqapro"}:
        assert args.index_dir and os.path.isdir(args.index_dir), (
            f"--index_dir 不存在或未提供（仅 json 后端需要）: {args.index_dir}"
        )
        from tot.agent.retriever import Retriever as IndexRetriever

        t1 = time.time()
        retriever = IndexRetriever(
            index_dir=args.index_dir,
            graph=graph,
            embed_model_name=args.embed_model_name,
            faiss_gpu=args.faiss_gpu,
            metric=args.index_metric,
        )
        logging.info("TIMER faiss.Index load: %.1fs", time.time() - t1)

        t2 = time.time()
        try:
            _ = retriever.search_and_filter("warmup", k=1)
        except Exception as e:
            logging.debug("warmup search failed: %s", e)
        logging.info("TIMER first search: %.1fs", time.time() - t2)

        if hasattr(agent, "set_retriever"):
            agent.set_retriever(retriever)
        else:
            setattr(agent, "retriever", retriever)
    else:
        logging.info("Use Freebase SPARQL backend — skip vector index.")

    # 总初始化耗时
    logging.info("TIMER total init: %.1fs", time.time() - t0)

    # Planner logger 绑定
    planner_logger = logging.getLogger("tot.planner")
    planner_logger.setLevel(getattr(logging, _LOG_LEVEL_NAME, logging.DEBUG))

    stats = {"score_sum": 0.0, "halted": 0}
    score_field = "gpt4_score" if args.eval_mode == "gpt4" else "exact_score"
    if args.eval_mode == "gpt4":
        score_label = (
            "Local semantic score"
            if str(args.eval_backend).strip().lower() == "local"
            else "GPT-4 semantic score"
        )
    else:
        score_label = "Exact score"

    def _attach_eval_score(result: Dict[str, Any], score: float = 0.0, *, score_error: Optional[str] = None) -> None:
        result["eval_mode"] = args.eval_mode
        if args.eval_mode == "gpt4":
            result["eval_backend"] = args.eval_backend
        result[score_field] = float(score or 0.0)
        if args.eval_mode == "gpt4" and score_error:
            result["gpt4_score_error"] = str(score_error)

    trace_retention_stats = Counter()

    def _persist_current_trace(base_trace_path: str) -> Optional[Dict[str, Any]]:
        analytics_obj = getattr(agent, "analytics", None)
        if analytics_obj is None or not hasattr(analytics_obj, "export_trace"):
            return None

        record = persist_trace_artifact(
            analytics=analytics_obj,
            trace_path=base_trace_path,
            manifest_path=trace_retention_manifest_path,
        )
        retention = record.get("trace_retention") or {}
        artifact = record.get("artifact") or {}
        trace_retention_stats["manifest_records"] += 1
        trace_retention_stats[
            f"policy:{retention.get('policy') or 'unknown'}"
        ] += 1
        trace_retention_stats[
            f"reason:{retention.get('retention_reason') or 'unknown'}"
        ] += 1
        trace_retention_stats[
            f"terminal:{retention.get('terminal_category') or 'unknown'}"
        ] += 1
        if bool(artifact.get("full_trace_written")):
            trace_retention_stats["full_trace_written"] += 1
            trace_retention_stats["full_trace_bytes"] += int(
                artifact.get("full_trace_bytes") or 0
            )
        else:
            trace_retention_stats["compact_only"] += 1
        return record

    outputs = []

    # === 恢复模式：如果 save_file 已存在，跳过已完成的 qid ===
    done_qids, _existing_records = _load_existing(args.save_file)
    if done_qids:
        logger.info(
            "Resume mode: %d records already exist in %s; will skip them.",
            len(done_qids),
            args.save_file,
        )

    # === 读取 graph_config.py；在 Freebase 模式下允许缺省并动态合成 ===
    from types import SimpleNamespace

    cfg_path = os.path.join(args.path, "graph_config.py")
    graph_cfg = None
    if args.kg_backend in {"freebase_sparql", "wikidata_sparql", "kqapro"} and not os.path.isfile(cfg_path):
        # 没有静态 schema；基于 FBGraphFuncs 动态构造一个“迷你 schema”
        rm = getattr(getattr(agent, "gfunc", None), "reverse_map", {}) or {}
        # 反向关系的键天然就是“可自动反向”的候选集合
        undirected = set(rm.keys())
        # 类型词表（能拿到什么就用什么）
        type_vocab = set()
        for attr in ("type_vocab", "types", "type_vocabulary"):
            tv = getattr(agent.gfunc, attr, None) if getattr(agent, "gfunc", None) else None
            if tv:
                try:
                    type_vocab = set(tv)
                    break
                except Exception:
                    pass
        # 若仍然缺失，则尝试从 reverse_map 的结构里兜底挖掘类型信息
        if not type_vocab and isinstance(rm, dict):
            for v in rm.values():
                if isinstance(v, (tuple, list)) and len(v) >= 2:
                    s, d = v[0], v[1]
                    if isinstance(s, str):
                        type_vocab.add(s)
                    if isinstance(d, str):
                        type_vocab.add(d)
                elif isinstance(v, dict):
                    for k in ("domain", "range", "src", "dst", "source_type", "target_type"):
                        t = v.get(k)
                        if isinstance(t, str):
                            type_vocab.add(t)
        graph_cfg = SimpleNamespace(
            NODE_TYPES=type_vocab,
            TYPE_CONSTRAINTS={},             # Freebase 走“轻 schema”，不做全局类型→关系约束
            REVERSE_MAP=rm,
            UNDIRECTED_RELATIONS=undirected, # 若空，GraphAgent 内仍会在 light 模式下动态放行
            AUTO_REVERSE_SOURCE="reverse_map",
            AUTO_REVERSE_ENABLED=True,
            NODETYPE_KEYWORDS=set(),
        )
        try:
            # 让分类器知道可能的 node types（对 planner 的提示很重要）
            from tot.planner.type_classifier import set_node_types

            set_node_types(list(graph_cfg.NODE_TYPES))
        except Exception:
            pass
        logger.info(
            "Freebase dynamic schema: types=%d, reverse=%d, undirected=%d, mode=%s",
            len(graph_cfg.NODE_TYPES),
            len(graph_cfg.REVERSE_MAP),
            len(graph_cfg.UNDIRECTED_RELATIONS),
            graph_cfg.AUTO_REVERSE_SOURCE,
        )
    else:
        spec = importlib.util.spec_from_file_location("graph_config", cfg_path)
        graph_cfg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(graph_cfg)  # type: ignore[attr-defined]

    plan_strong_for_question: Optional[Any] = None
    inject_boot_log: Optional[Any] = None

    def _load_strong_planner():
        nonlocal plan_strong_for_question, inject_boot_log
        if plan_strong_for_question is None or inject_boot_log is None:
            from tot.planner.plan_driver_strong import (
                plan_strong_for_question as _plan_strong,
                inject_boot_log as _inject_boot,
            )

            plan_strong_for_question = _plan_strong
            inject_boot_log = _inject_boot
        return plan_strong_for_question, inject_boot_log

    tqdm_desc = "Running TOT"
    if args.parallel_index is not None and args.parallel_total:
        tqdm_desc = f"Running TOT (shard {args.parallel_index}/{args.parallel_total})"
    for idx, qa in tqdm(enumerate(qa_pairs), desc=tqdm_desc, total=len(qa_pairs)):
        qid = qa.get("qid", f"item_{idx}")
        if qid in done_qids:
            logger.info("Skip existing qid=%s", qid)
            continue
        question = qa["question"]
        gt_answer = qa["answer"]
        agent._qid = qid

        agent._hard_reset()
        # Compact retention manifests also cover failures before agent.run().
        agent.question = question
        # 每题清掉「已注入」标记
        if hasattr(agent, "_planner_injected"):
            delattr(agent, "_planner_injected")

        list_handler = ListHandler(agent.debug_log)
        planner_logger.addHandler(list_handler)

        # ===== Planner 阶段 =====
        if idx == 0:
            t3 = time.time()

        pipeline_output = None
        pipeline_error: Optional[Exception] = None
        bundle: Optional[Dict[str, Any]] = None
        inject_strong_fn: Optional[Any] = None
        declared_plan_attempted = False

        protocol_profile = getattr(agent, "protocol_profile", None)
        if (
            protocol_profile is None
            and args.kg_backend in {"freebase_sparql", "wikidata_sparql", "kqapro"}
        ):
            protocol_profile = profile_registry.resolve(
                args.dataset,
                backend=args.kg_backend,
            )
            agent.protocol_profile = protocol_profile

        if (
            protocol_profile is not None
            and args.planner in {"auto", "linear-cwq"}
        ):
            declared_plan_attempted = True
            if idx == 0:
                logging.info(
                    "planner=%s (profile=%s, no LLM call)",
                    protocol_profile.plan_adapter,
                    protocol_profile.key,
                )
            try:
                services = collect_runtime_plan_services(
                    agent,
                    backend_snapshot_hash=str(
                        os.getenv("TOT_FREEBASE_SNAPSHOT_HASH", "") or ""
                    ),
                )
                compiled_bundle, pipeline_output = compile_profile_plan(
                    protocol_profile,
                    raw=qa,
                    question=question,
                    qid=str(qid),
                    **services,
                )
                bundle = compiled_bundle.to_dict()
            except PlanSourceError as exc:
                pipeline_error = exc
                pipeline_output = None
                bundle = None
                logging.warning(
                    "declared planner source missing for qid=%s adapter=%s: %s",
                    qid,
                    protocol_profile.plan_adapter,
                    exc,
                )
            except Exception as exc:
                pipeline_error = exc
                pipeline_output = None
                bundle = None
                logging.warning(
                    "declared planner failed for qid=%s adapter=%s: %s",
                    qid,
                    protocol_profile.plan_adapter,
                    exc,
                )
        # Declared profile adapter failures default to an empty online plan.
        # 可用环境变量 TOT_LINEAR_CWQ_FAIL_POLICY 控制：
        #   - noplan (默认): 继续跑，但 plan_linear 为空
        #   - skip: 写入 skipped 结果并跳过该题
        #   - strong: 回退到 strong planner
        if pipeline_output is None and (
            args.planner == "linear-cwq"
            or (declared_plan_attempted and pipeline_error is not None)
        ):
            reason = (
                "missing_planner_source"
                if isinstance(pipeline_error, PlanSourceError)
                else "linear_compile_failed"
            )
            linear_fail_policy = os.getenv("TOT_LINEAR_CWQ_FAIL_POLICY", "noplan").strip().lower()
            if linear_fail_policy in {"skip", "0", "false", "no"}:
                logger.warning("Skip qid=%s : planner=%s and %s", qid, args.planner, reason)
                stats["halted"] += 1
                err_result = {
                    "qid": qid,
                    "question": question,
                    "model_answer": None,
                    "gt_answer": gt_answer,
                    "finished": False,
                    "skipped": True,
                    "error": reason,
                    "error_detail": (str(pipeline_error) if pipeline_error else ""),
                    "rouge_l": 0.0,
                    "compiler_status": "invalid_plan",
                    "runtime_plan_status": "skipped",
                    "terminal_outcome": make_terminal_outcome(
                        "system_failure",
                        reason,
                        detail=(str(pipeline_error) if pipeline_error else ""),
                    ),
                }
                _attach_eval_score(err_result, 0.0)
                outputs.append(err_result)
                stats["score_sum"] += 0.0
                agent.terminal_outcome = err_result["terminal_outcome"]
                agent.compiler_status = err_result["compiler_status"]
                agent.runtime_plan_status = err_result["runtime_plan_status"]
                try:
                    _persist_current_trace(
                        os.path.join(log_dir, f"{qid}_trace.json")
                    )
                except Exception as trace_exc:
                    logger.error(
                        "Write planner failure retention manifest failed for qid=%s: %s",
                        qid,
                        trace_exc,
                    )
                try:
                    _upsert_jsonl_atomic(args.save_file, err_result)
                except Exception as e2:
                    logger.error("Upsert to %s failed for qid=%s: %s", args.save_file, qid, e2)
                try:
                    planner_logger.removeHandler(list_handler)
                except Exception:
                    pass
                continue
            if linear_fail_policy in {"strong", "fallback"}:
                # 交给后续逻辑触发 strong planner
                pass
            else:
                # 默认：无 plan 继续跑
                try:
                    bundle = bundle or {
                        "linear": [],
                        "resolved_entities": {},
                        "planner": args.planner,
                        "error": reason,
                        "error_detail": (str(pipeline_error) if pipeline_error else ""),
                    }
                    pipeline_output = SimpleNamespace(
                        plan_text=f"({args.planner}) {reason}; running without plan (max_steps={args.max_steps})",
                        L2_native_plan_text="",
                    )
                except Exception:
                    bundle = bundle or {"linear": [], "resolved_entities": {}}
                    pipeline_output = object()
                logger.warning(
                    "planner=%s: %s for qid=%s; continue with empty plan_linear",
                    args.planner,
                    reason,
                    qid,
                )

        if pipeline_output is None:
            plan_strong, inject_strong_fn = _load_strong_planner()
            bundle = plan_strong(
                question=question,
                agent=agent,         # ★ 把 GraphAgent 传入
                graph_cfg=graph_cfg,
                max_combo=args.max_combo,
                max_hops=args.max_hops,
                temperature=agent.temperature,
            )
            if idx == 0:
                logging.info("TIMER first LLM call: %.1fs", time.time() - t3)

        # Keep gold-derived planning on the offline annotation side. Normal
        # inference receives only the start-only projection and owns every
        # subsequent set/action through backend execution.
        assert bundle is not None, "Planner bundle should not be None at this point."
        oracle_plan_linear = list(bundle.get("linear") or [])
        runtime_starting_points = _project_runtime_starting_points(bundle, qa, policy=agent.starting_point_policy)
        agent.runtime_starting_points = runtime_starting_points
        oracle_annotation_path = _write_offline_oracle_annotation(
            log_dir=log_dir,
            qid=qid,
            question=question,
            bundle=bundle,
        )
        if getattr(agent, "oracle_plan_runtime", False):
            agent.plan_linear = oracle_plan_linear
            agent.planner_source = str(
                bundle.get("planner_source") or bundle.get("planner") or ""
            )
            agent.entity_hint = bundle.get("resolved_entities", {}) or {}
        else:
            agent.plan_linear = []
            agent.planner_source = "online_oracle_free"
            agent.entity_hint = {
                str(row.get("keyword") or row.get("id")): str(row.get("id"))
                for row in runtime_starting_points.get("anchors", [])
                if isinstance(row, dict) and row.get("id")
            }
        agent.compiler_status = str(bundle.get("compiler_status") or "executable")
        agent.runtime_plan_status = (
            str(bundle.get("runtime_plan_status") or agent.compiler_status)
            if getattr(agent, "oracle_plan_runtime", False)
            else "online_oracle_free"
        )
        agent.planner_diagnostics = (
            {
                "gated_reasons": list(bundle.get("gated_reasons") or []),
                "plan_validation_issues": list(
                    bundle.get("plan_validation_issues") or []
                ),
                "fallback_provenance": bundle.get("fallback_provenance"),
            }
            if getattr(agent, "oracle_plan_runtime", False)
            else {}
        )
        agent.offline_oracle_annotation_path = oracle_annotation_path
        if (
            getattr(agent, "oracle_plan_runtime", False)
            and agent.compiler_status in {"unsupported", "invalid_plan"}
        ):
            agent.terminal_outcome = make_terminal_outcome(
                "system_failure",
                f"planner_{agent.compiler_status}",
                compiler_status=agent.compiler_status,
                runtime_plan_status=agent.runtime_plan_status,
            )
        else:
            agent.terminal_outcome = None

        # Strict starting-id(anchor pool) retrieve mode: if pool is empty, skip this question.
        try:
            strict_anchor = bool(getattr(agent, "retrieve_anchor_pool", False))
        except Exception:
            strict_anchor = False
        from tot.question_understanding import question_only_enabled
        if strict_anchor and args.kg_backend != "kqapro" and not question_only_enabled():
            anchors = []
            seen = set()
            has_classset_step = False
            if getattr(agent, "oracle_plan_runtime", False):
                for step_obj in list(agent.plan_linear or []):
                    if not isinstance(step_obj, dict):
                        continue
                    kind_norm = str(step_obj.get("kind") or "").lower()
                    if kind_norm in {"classset", "class_set", "class"}:
                        has_classset_step = True
                    if kind_norm != "retrieve":
                        continue
                    spec = step_obj.get("retrieve") or {}
                    if not isinstance(spec, dict):
                        continue
                    aid = spec.get("anchor_id")
                    if not aid:
                        continue
                    try:
                        mid = agent._normalize_mid(str(aid))
                    except Exception:
                        mid = str(aid)
                    if not mid or mid in seen:
                        continue
                    seen.add(mid)
                    anchors.append(mid)
            else:
                for row in runtime_starting_points.get("anchors", []):
                    if not isinstance(row, dict):
                        continue
                    mid = str(row.get("id") or "").strip()
                    if mid and mid not in seen:
                        seen.add(mid)
                        anchors.append(mid)
                has_classset_step = bool(runtime_starting_points.get("classes"))
            if not anchors and not has_classset_step:
                logger.warning("Skip qid=%s : starting-id(anchor pool) is empty", qid)
                stats["halted"] += 1
                err_result = {
                    "qid": qid,
                    "question": question,
                    "model_answer": None,
                    "gt_answer": gt_answer,
                    "finished": False,
                    "skipped": True,
                    "error": "anchor_pool_empty",
                    "rouge_l": 0.0,
                    "compiler_status": getattr(
                        agent, "compiler_status", None
                    ),
                    "runtime_plan_status": getattr(
                        agent, "runtime_plan_status", None
                    ),
                    "runtime_contract": getattr(
                        agent, "runtime_contract_name", None
                    ),
                    "terminal_outcome": make_terminal_outcome(
                        "system_failure", "anchor_pool_empty"
                    ),
                }
                _attach_eval_score(err_result, 0.0)
                outputs.append(err_result)
                stats["score_sum"] += 0.0
                agent.terminal_outcome = err_result["terminal_outcome"]
                try:
                    _persist_current_trace(
                        os.path.join(log_dir, f"{qid}_trace.json")
                    )
                except Exception as trace_exc:
                    logger.error(
                        "Write anchor failure retention manifest failed for qid=%s: %s",
                        qid,
                        trace_exc,
                    )
                try:
                    _upsert_jsonl_atomic(args.save_file, err_result)
                except Exception as e2:
                    logger.error("Upsert to %s failed for qid=%s: %s", args.save_file, qid, e2)
                continue

        # 在 driver 里已尝试注入；此处仅在尚未注入时再注入一次（去重）
        if not getattr(agent, "_planner_injected", False):
            try:
                if not getattr(agent, "oracle_plan_runtime", False):
                    _dlog(
                        agent,
                        "[RUNTIME] online_oracle_free: gold plan retained only in "
                        f"offline annotation {oracle_annotation_path}",
                    )
                elif pipeline_output is not None:
                    _inject_sql_linear_boot_log(
                        agent=agent,
                        qid=qid,
                        question=question,
                        bundle=bundle,
                        pipeline_output=pipeline_output,
                    )
                else:
                    _, inject_fn = _load_strong_planner()
                    if inject_strong_fn is None:
                        inject_strong_fn = inject_fn
                    if inject_strong_fn is not None:
                        inject_strong_fn(
                            agent=agent,
                            qid=qid,
                            question=question,
                            bundle=bundle,
                            extra={"max_combo": args.max_combo, "max_hops": args.max_hops},
                        )
            except Exception:
                # 线性 planner 可能缺少强规划器依赖字段；忽略注入失败以保持流程
                pass
            setattr(agent, "_planner_injected", True)

        # 分隔线：切换到 Agent 执行段
        _dlog(agent, "\n---------- [SWITCH → AGENT/RUN BEGIN] ----------")

        try:
            # Gold stays outside the online execution state.  Evaluation is a
            # separate post-run consumer of the finished answer.
            agent.run(question)
            agent.evaluate_answer(gt_answer)
            if agent.terminal_outcome is None:
                finished_preview = bool(agent.is_finished())
                score_preview = float(agent.get_score() or 0.0)
                score_error = str(getattr(agent, "score_error", "") or "").strip()
                if score_error:
                    agent.terminal_outcome = make_terminal_outcome(
                        "system_failure",
                        "evaluator_error",
                        detail=score_error,
                    )
                elif finished_preview and score_preview >= 0.5:
                    agent.terminal_outcome = make_terminal_outcome(
                        "task_success",
                        "score_pass",
                        score=score_preview,
                    )
                elif finished_preview:
                    agent.terminal_outcome = make_terminal_outcome(
                        "task_failure",
                        "answer_mismatch",
                        score=score_preview,
                    )
                else:
                    agent.terminal_outcome = make_terminal_outcome(
                        "model_action_failure",
                        "not_finished",
                        score=score_preview,
                    )
        except (HTTPStatusError, BadRequestError, RuntimeError) as e:
            msg = str(e)
            if "context length" in msg or "prompt too long" in msg:
                logger.warning("Skip qid=%s : prompt too long (%s)", qid, e)
                agent.terminal_outcome = make_terminal_outcome(
                    "system_failure",
                    "context_length_exceeded",
                    detail=msg,
                )
                overflow_log_prefix = _dump_context_exceeded_logs(
                    agent=agent,
                    log_dir=log_dir,
                    qid=qid,
                    question=question,
                    gt_answer=gt_answer,
                    exc=e,
                )
                try:
                    _persist_current_trace(overflow_log_prefix + "_trace.json")
                except Exception as trace_exc:
                    logger.error(
                        "Write context overflow trace/manifest failed for qid=%s: %s",
                        qid,
                        trace_exc,
                    )
                stats["halted"] += 1
                err_result = {
                    "qid": qid, "question": question,
                    "model_answer": None, "gt_answer": gt_answer,
                    "finished": False, "error": "context_length_exceeded",
                    "error_detail": msg,
                    "error_log_prefix": overflow_log_prefix,
                    "rouge_l": 0.0,
                    "compiler_status": getattr(agent, "compiler_status", None),
                    "runtime_plan_status": getattr(
                        agent, "runtime_plan_status", None
                    ),
                    "runtime_contract": getattr(
                        agent, "runtime_contract_name", None
                    ),
                    "terminal_outcome": agent.terminal_outcome,
                }
                _attach_eval_score(err_result, 0.0)
                outputs.append(err_result)
                stats["score_sum"] += 0.0
                # === 增量写入（异常场景也立即原子 upsert 并跳过后续流程） ===
                try:
                    _upsert_jsonl_atomic(args.save_file, err_result)
                except Exception as e2:
                    logger.error("Upsert to %s failed for qid=%s: %s", args.save_file, qid, e2)
                continue
            else:
                planner_logger.removeHandler(list_handler)
                raise
        finally:
            # 分隔线：Agent 执行段结束
            _dlog(agent, "---------- [AGENT/RUN END] ----------")
            try:
                planner_logger.removeHandler(list_handler)
            except Exception:
                pass

        # ===== 题目级显存清理（稳定长跑） =====
        try:
            import torch as _torch, gc as _gc
            flag = os.getenv("TOT_CUDA_GC", "0").lower()
            if flag == "1":
                _torch.cuda.empty_cache()
                _torch.cuda.reset_peak_memory_stats()
                _gc.collect()
            elif flag == "auto":
                if _torch.cuda.is_available():
                    alloc = _torch.cuda.memory_allocated()
                    reserv = _torch.cuda.memory_reserved()
                    frag = reserv - alloc
                    if frag > 6 * 1024**3 or (reserv > 0 and frag / reserv > 0.40):
                        _torch.cuda.empty_cache()
                        _torch.cuda.reset_peak_memory_stats()
                        _gc.collect()
        except Exception:
            pass

        # 保存链路与日志
        if not hasattr(agent, "root") or agent.root is None:
            raise RuntimeError("agent has no root node; ensure agent.run(...) sets self.root")

        skip_redundant_text_logs = str(
            os.getenv("TOT_SKIP_REDUNDANT_TEXT_LOGS", "0") or "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
        if not skip_redundant_text_logs:
            chain_nodes = _trace_single_chain(agent.root)
            with open(os.path.join(log_dir, f"{qid}_chain.txt"), "w", encoding="utf-8") as fp:
                for i, nd in enumerate(chain_nodes):
                    fp.write(f"----- Node {i}, depth={nd.depth}, failed={nd.failed}, finished={nd.finished}\n")
                    fp.write(nd.scratchpad + "\n\n")

            if hasattr(agent, "debug_log"):
                with open(os.path.join(log_dir, f"{qid}_debug.txt"), "w", encoding="utf-8") as fp:
                    for seg in agent.debug_log:
                        fp.write(seg + "\n\n")

            if hasattr(agent, "full_log"):
                with open(os.path.join(log_dir, f"{qid}_full.txt"), "w", encoding="utf-8") as fp:
                    for seg in agent.full_log:
                        fp.write(seg + "\n\n")

        skip_analysis_artifacts = str(
            os.getenv("TOT_SKIP_ANALYSIS_ARTIFACTS", "0") or "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
        if hasattr(agent, "export_analysis") and not skip_analysis_artifacts:
            try:
                analysis = agent.export_analysis()
            except Exception as e:
                logger.error("Export analysis failed for qid=%s: %s", qid, e)
            else:
                try:
                    persist_analysis_artifacts(
                        log_dir=log_dir,
                        qid=qid,
                        analysis=analysis,
                        analytics=getattr(agent, "analytics", None),
                        question=question,
                        skip_redundant_text_logs=skip_redundant_text_logs,
                    )
                except Exception as e:
                    logger.error(
                        "Write analysis artifacts failed for qid=%s: %s", qid, e
                    )
        # Full trace or compact-only manifest, independently of analysis rendering.
        try:
            _persist_current_trace(os.path.join(log_dir, f"{qid}_trace.json"))
        except Exception as e:
            logger.error("Write trace/retention manifest failed for qid=%s: %s", qid, e)

        finished = agent.is_finished()
        if not finished:
            stats["halted"] += 1

        # 约束：未 Finish 的样本一律记 0 分，避免“空答案但判对”污染统计。
        # Only write gpt4_score when --eval_mode gpt4 was explicitly requested;
        # exact-mode scores use exact_score so pred.jsonl is not misleading.
        eval_score_raw = agent.get_score()
        eval_score = eval_score_raw if finished else 0.0
        stats["score_sum"] += eval_score
        ref_answer = gt_answer  # 可能是 str 或 list[str]
        model_answer = agent.answer
        steps_used = getattr(agent, "total_steps", None)
        steps_total = getattr(agent, "max_steps", None)
        steps_progress = (
            f"{steps_used}/{steps_total}" if steps_used is not None and steps_total is not None else None
        )
        is_fallback = bool(getattr(agent, "final_guess_used", False))

        def _best_rouge(refs, pred):
            if is_empty_answer(refs):
                return 1.0 if bool(getattr(agent, "finished", False)) and is_empty_answer(pred) else 0.0
            if isinstance(refs, (list, tuple, set)):
                return max((rouge_l_f1(r, pred) for r in refs), default=0.0)
            return rouge_l_f1(refs, pred)

        try:
            rouge = _best_rouge(ref_answer, model_answer)
        except Exception as e:
            logger.error(f"QID={qid}: Rouge-L failed: {e}")
            rouge = 0.0

        result = {
            "qid": qid,
            "question": question,
            "model_answer": agent.answer,
            "gt_answer": gt_answer,
            "finished": finished,
            "steps_used": steps_used,
            "max_steps": steps_total,
            "steps_progress": steps_progress,
            "is_fallback": is_fallback,
            "rouge_l": rouge,
            "compiler_status": getattr(agent, "compiler_status", None),
            "runtime_plan_status": getattr(agent, "runtime_plan_status", None),
            "runtime_contract": getattr(agent, "runtime_contract_name", None),
            "terminal_outcome": getattr(agent, "terminal_outcome", None),
        }
        _attach_eval_score(
            result,
            eval_score,
            score_error=getattr(agent, "score_error", None),
        )
        outputs.append(result)

        # === 增量写入：每题完成即原子 upsert（qid 去重） ===
        try:
            _upsert_jsonl_atomic(args.save_file, result)
        except Exception as e:
            logger.error("Upsert to %s failed for qid=%s: %s", args.save_file, qid, e)

    # 不再在末尾整体覆盖写文件；结果已在循环中逐条落盘

    try:
        write_trace_retention_run_summary(
            trace_retention_summary_path,
            config=trace_retention_config,
            counts=dict(trace_retention_stats),
            manifest_path=trace_retention_manifest_path,
        )
    except Exception as exc:
        logger.error("Write trace retention summary failed: %s", exc)

    N = len(outputs)
    if args.parallel_index is not None and args.parallel_total:
        print(f"===== Statistics (shard {args.parallel_index}/{args.parallel_total}) =====")
    else:
        print("===== Statistics =====")
    print(f"Samples: {N}   halted: {stats['halted']}")
    avg_eval = sum(float(o.get(score_field, 0.0) or 0.0) for o in outputs)/N if N else 0.0
    avg_rl   = sum(o["rouge_l"] for o in outputs)/N if N else 0.0
    hit_eval = sum(int(float(o.get(score_field, 0.0) or 0.0) >= 0.5) for o in outputs)/N if N else 0.0
    hit_rl   = sum(int(o["rouge_l"]>=0.5) for o in outputs)/N if N else 0.0
    print(f"{score_label}: avg={avg_eval:.4f}  accuracy(≥0.5)={hit_eval:.3%}")
    print(f"Rouge-L F1:           avg={avg_rl:.4f}     accuracy(≥0.5)={hit_rl:.3%}")
    print(f"Trace retention manifest: {trace_retention_manifest_path}")
    print(f"Trace retention summary: {trace_retention_summary_path}")


if __name__ == "__main__":
    main()
